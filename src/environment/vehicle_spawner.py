"""Spawn-point selection and NPC spawning for Phase 2 traffic validation."""
from __future__ import annotations

from collections import Counter
import math
import random

from contracts import ActorRole, TransformSpec
from contracts.traffic_types import (
    ProtectedRegionSpec,
    RouteCorridorCandidate,
    RouteLaneGroup,
    SpawnAttemptRecord,
    SpawnReport,
    SpawnSelectionRecord,
    TrafficProfile,
)
from .actor_registry import build_project_role_name
from .settings import transform_to_spec
from .vehicle_blueprints import choose_vehicle_blueprint

ROUTE_CORRIDOR_SPAWN_Z_OFFSET_M = 0.35
ROUTE_TRAFFIC_BUCKET_SPECS = (
    ("behind", 0.25, -150.0, -50.0, -100.0),
    ("ahead", 0.35, 50.0, 220.0, 135.0),
    ("adjacent", 0.25, -100.0, 150.0, 25.0),
    ("far", 0.15, 220.0, None, 260.0),
)


def filter_spawn_points(
    spawn_points,
    *,
    protected_regions: tuple[ProtectedRegionSpec, ...],
    minimum_spacing_m: float,
    max_selected: int,
) -> tuple[tuple, tuple[SpawnSelectionRecord, ...]]:
    selected = []
    records = []
    for index, transform in enumerate(spawn_points):
        spec = transform_to_spec(transform)
        if spec is None:
            continue
        reason = None
        if _inside_protected_region(spec, protected_regions):
            reason = "inside_protected_region"
        elif _too_close_to_selected(spec, selected, minimum_spacing_m):
            reason = "too_close_to_selected_spawn"

        accepted = reason is None and len(selected) < max_selected
        if accepted:
            selected.append(transform)
            reason = "selected"
        elif reason is None:
            reason = "selection_limit_reached"
        records.append(
            SpawnSelectionRecord(
                candidate_index=index,
                x=spec.x,
                y=spec.y,
                z=spec.z,
                accepted=accepted,
                reason=reason,
            )
        )
        if len(selected) >= max_selected:
            break
    return tuple(selected), tuple(records)


def filter_route_corridor_candidates(
    candidates: tuple[RouteCorridorCandidate, ...],
    *,
    protected_regions: tuple[ProtectedRegionSpec, ...],
    minimum_spacing_m: float,
    max_selected: int,
    minimum_cross_lane_spacing_m: float = 1.5,
) -> tuple[tuple[RouteCorridorCandidate, ...], tuple[SpawnSelectionRecord, ...]]:
    protected_candidates: list[RouteCorridorCandidate] = []
    protected_ids: set[int] = set()
    for candidate in candidates:
        if _inside_protected_region(candidate.transform, protected_regions):
            protected_ids.add(candidate.candidate_index)
            continue
        protected_candidates.append(candidate)

    selection_target = min(max_selected, len(protected_candidates))
    selected = _select_route_corridor_candidates_with_distribution(
        tuple(protected_candidates),
        selection_target=selection_target,
        minimum_same_lane_spacing_m=minimum_spacing_m,
        minimum_cross_lane_spacing_m=minimum_cross_lane_spacing_m,
    )
    selected_ids = {candidate.candidate_index for candidate in selected}

    records = []
    for candidate in candidates:
        if candidate.candidate_index in protected_ids:
            accepted = False
            reason = "inside_protected_region"
        elif candidate.candidate_index in selected_ids:
            accepted = True
            reason = "selected_for_spawn"
        elif _too_close_to_selected_route_candidate(
            candidate,
            list(selected),
            minimum_same_lane_spacing_m=minimum_spacing_m,
            minimum_cross_lane_spacing_m=minimum_cross_lane_spacing_m,
        ):
            accepted = False
            reason = "too_close_to_selected_spawn"
        elif len(selected) >= max_selected:
            accepted = False
            reason = "selection_limit_reached"
        else:
            accepted = False
            reason = "distribution_not_selected"

        records.append(
            SpawnSelectionRecord(
                candidate_index=candidate.candidate_index,
                x=candidate.transform.x,
                y=candidate.transform.y,
                z=candidate.transform.z,
                accepted=accepted,
                reason=reason,
                map_name=candidate.map_name,
                road_id=candidate.road_id,
                section_id=candidate.section_id,
                lane_id=candidate.lane_id,
                lane_type=candidate.lane_type,
                same_direction=candidate.same_direction,
                lane_group=candidate.lane_group.value,
                lane_rank=candidate.lane_rank,
                route_longitudinal_m=candidate.route_longitudinal_m,
                distance_from_route_point_m=candidate.distance_from_route_point_m,
                distance_from_ego_start_m=candidate.distance_from_ego_start_m,
            )
        )
    return tuple(selected), tuple(records)


class BackgroundVehicleSpawner:
    """Spawn and register background vehicles using filtered map spawn points."""

    def __init__(
        self,
        *,
        world,
        registry,
        role_prefix: str,
        rng: random.Random,
        traffic_manager_controller,
        traffic_profile: TrafficProfile,
    ) -> None:
        self.world = world
        self.registry = registry
        self.role_prefix = role_prefix
        self.rng = rng
        self.traffic_manager_controller = traffic_manager_controller
        self.traffic_profile = traffic_profile

    def spawn(
        self,
        *,
        allowed_blueprints: tuple,
        protected_regions: tuple[ProtectedRegionSpec, ...],
        map_name: str,
        created_timestamp_s: float,
        route_corridor_candidates: tuple[RouteCorridorCandidate, ...] | None = None,
        route_selection_records: tuple[SpawnSelectionRecord, ...] | None = None,
    ) -> tuple[tuple, SpawnReport]:
        if route_corridor_candidates:
            selection_target = min(
                len(route_corridor_candidates),
                max(self.traffic_profile.requested_vehicle_count, self.traffic_profile.max_spawn_attempts),
            )
            selected_candidates, route_filter_records = filter_route_corridor_candidates(
                route_corridor_candidates,
                protected_regions=protected_regions,
                minimum_spacing_m=self.traffic_profile.minimum_spawn_spacing_m,
                max_selected=selection_target,
            )
            spawn_points = [
                _spec_to_transform(candidate.transform, z_offset_m=ROUTE_CORRIDOR_SPAWN_Z_OFFSET_M)
                for candidate in route_corridor_candidates
            ]
            selected_points = tuple(
                _spec_to_transform(candidate.transform, z_offset_m=ROUTE_CORRIDOR_SPAWN_Z_OFFSET_M)
                for candidate in selected_candidates
            )
            selection_records = tuple(route_selection_records or ()) + tuple(route_filter_records)
            route_candidate_count = len(route_corridor_candidates)
        else:
            spawn_points = list(self.world.get_map().get_spawn_points())
            self.rng.shuffle(spawn_points)
            selection_target = min(
                len(spawn_points),
                max(self.traffic_profile.requested_vehicle_count, self.traffic_profile.max_spawn_attempts),
            )
            selected_points, selection_records = filter_spawn_points(
                spawn_points,
                protected_regions=protected_regions,
                minimum_spacing_m=self.traffic_profile.minimum_spawn_spacing_m,
                max_selected=selection_target,
            )
            route_candidate_count = None

        spawned = []
        attempt_records = []
        selected_blueprints = []
        failure_reasons = Counter()
        max_attempts = min(len(selected_points), self.traffic_profile.max_spawn_attempts)
        attempted_points = 0

        while attempted_points < max_attempts and len(spawned) < self.traffic_profile.requested_vehicle_count:
            transform = selected_points[attempted_points]
            attempted_points += 1

            actor, attempt_record = self.spawn_actor_at_transform(
                allowed_blueprints=allowed_blueprints,
                map_name=map_name,
                created_timestamp_s=created_timestamp_s,
                transform=transform,
            )
            if actor is None:
                failure_reasons[str(attempt_record.failure_reason or "spawn_failed")] += 1
                attempt_records.append(attempt_record)
                continue

            spawned.append(actor)
            selected_blueprints.append(str(attempt_record.blueprint_id))
            attempt_records.append(attempt_record)

        report = SpawnReport(
            requested_vehicle_count=self.traffic_profile.requested_vehicle_count,
            available_spawn_points=len(spawn_points),
            candidate_spawn_points=len(spawn_points),
            selected_spawn_points=min(len(selected_points), max_attempts),
            successful_spawns=len(spawned),
            failed_spawns=sum(failure_reasons.values()),
            max_spawn_attempts=max_attempts,
            failed_spawn_reasons=dict(sorted(failure_reasons.items())),
            selected_blueprints=tuple(selected_blueprints),
            selection_records=selection_records,
            attempt_records=tuple(attempt_records),
            route_centered_candidate_count=route_candidate_count,
        )
        return tuple(spawned), report

    def spawn_actor_at_transform(
        self,
        *,
        allowed_blueprints: tuple,
        map_name: str,
        created_timestamp_s: float,
        transform,
    ) -> tuple[object | None, SpawnAttemptRecord]:
        spawn_spec = transform_to_spec(transform)
        role_name = build_project_role_name(self.role_prefix, ActorRole.BACKGROUND_VEHICLE)
        if spawn_spec is None:
            return None, SpawnAttemptRecord(
                actor_id=None,
                blueprint_id=None,
                role_name=role_name,
                spawn_transform=TransformSpec(0.0, 0.0, 0.0),
                success=False,
                failure_reason="invalid_transform",
            )

        blueprint = choose_vehicle_blueprint(allowed_blueprints, self.rng, role_name)
        blueprint_id = str(getattr(blueprint, "id", getattr(blueprint, "type_id", "unknown")))
        actor = self.world.try_spawn_actor(blueprint, transform)
        if actor is None:
            return None, SpawnAttemptRecord(
                actor_id=None,
                blueprint_id=blueprint_id,
                role_name=role_name,
                spawn_transform=spawn_spec,
                success=False,
                failure_reason="spawn_occupied_or_invalid",
            )

        actor_id = int(getattr(actor, "id"))
        self.registry.register(
            actor=actor,
            project_role=ActorRole.BACKGROUND_VEHICLE,
            map_name=map_name,
            created_timestamp_s=created_timestamp_s,
        )
        try:
            self.traffic_manager_controller.enable_actor_autopilot(actor)
        except Exception as exc:
            destroyed_successfully = False
            try:
                destroy_result = actor.destroy()
                destroyed_successfully = True if destroy_result is None else bool(destroy_result)
            except Exception:
                destroyed_successfully = False
            self.registry.mark_destroyed(
                actor_id,
                destroyed_successfully,
                "autopilot_assignment_failed",
            )
            return None, SpawnAttemptRecord(
                actor_id=actor_id,
                blueprint_id=blueprint_id,
                role_name=role_name,
                spawn_transform=spawn_spec,
                success=False,
                failure_reason=f"autopilot_assignment_failed:{exc}",
            )

        return actor, SpawnAttemptRecord(
            actor_id=actor_id,
            blueprint_id=blueprint_id,
            role_name=role_name,
            spawn_transform=spawn_spec,
            success=True,
            failure_reason=None,
        )

    def spawn_actor_at_spec(
        self,
        *,
        allowed_blueprints: tuple,
        map_name: str,
        created_timestamp_s: float,
        spawn_spec: TransformSpec,
        z_offset_m: float = ROUTE_CORRIDOR_SPAWN_Z_OFFSET_M,
    ) -> tuple[object | None, SpawnAttemptRecord]:
        return self.spawn_actor_at_transform(
            allowed_blueprints=allowed_blueprints,
            map_name=map_name,
            created_timestamp_s=created_timestamp_s,
            transform=_spec_to_transform(spawn_spec, z_offset_m=z_offset_m),
        )


def _inside_protected_region(
    transform: TransformSpec,
    regions: tuple[ProtectedRegionSpec, ...],
) -> bool:
    for region in regions:
        if _distance_xy(transform, region.center) < region.radius_m:
            return True
    return False


def _too_close_to_selected(transform: TransformSpec, selected_transforms: list, minimum_spacing_m: float) -> bool:
    if minimum_spacing_m <= 0.0:
        return False
    for selected in selected_transforms:
        selected_spec = transform_to_spec(selected)
        if selected_spec is None:
            continue
        if _distance_xy(transform, selected_spec) < minimum_spacing_m:
            return True
    return False


def _too_close_to_selected_route_candidate(
    candidate: RouteCorridorCandidate,
    selected_candidates: list[RouteCorridorCandidate],
    *,
    minimum_same_lane_spacing_m: float,
    minimum_cross_lane_spacing_m: float,
) -> bool:
    for selected in selected_candidates:
        same_lane = (
            candidate.road_id == selected.road_id
            and candidate.section_id == selected.section_id
            and candidate.lane_id == selected.lane_id
        )
        if same_lane:
            longitudinal_gap_m = abs(float(candidate.route_longitudinal_m) - float(selected.route_longitudinal_m))
            if longitudinal_gap_m < minimum_same_lane_spacing_m:
                return True
            continue
        if _distance_xy(candidate.transform, selected.transform) < minimum_cross_lane_spacing_m:
            return True
    return False


def _select_route_corridor_candidates_with_distribution(
    candidates: tuple[RouteCorridorCandidate, ...],
    *,
    selection_target: int,
    minimum_same_lane_spacing_m: float,
    minimum_cross_lane_spacing_m: float,
) -> tuple[RouteCorridorCandidate, ...]:
    if selection_target <= 0 or not candidates:
        return ()

    selected: list[RouteCorridorCandidate] = []
    selected_ids: set[int] = set()

    def try_select_from_pool(pool: tuple[RouteCorridorCandidate, ...]) -> bool:
        for candidate in pool:
            if candidate.candidate_index in selected_ids:
                continue
            if _too_close_to_selected_route_candidate(
                candidate,
                selected,
                minimum_same_lane_spacing_m=minimum_same_lane_spacing_m,
                minimum_cross_lane_spacing_m=minimum_cross_lane_spacing_m,
            ):
                continue
            selected.append(candidate)
            selected_ids.add(candidate.candidate_index)
            return True
        return False

    anchor_pools = (
        _sorted_candidate_pool(candidates, lane_groups=(RouteLaneGroup.EGO,), target_distance_m=0.0),
        _sorted_candidate_pool(candidates, lane_groups=(RouteLaneGroup.FIRST_LEFT,), target_distance_m=20.0),
        _sorted_candidate_pool(candidates, lane_groups=(RouteLaneGroup.SECOND_LEFT, RouteLaneGroup.RIGHT), target_distance_m=20.0),
        _sorted_candidate_pool(candidates, distance_range_m=(-150.0, -50.0), target_distance_m=-100.0),
        _sorted_candidate_pool(candidates, distance_range_m=(50.0, 220.0), target_distance_m=135.0),
    )
    for pool in anchor_pools:
        if len(selected) >= selection_target:
            break
        try_select_from_pool(pool)

    if selection_target >= 8:
        quota_specs = (
            ("behind", 2, _sorted_candidate_pool(candidates, distance_range_m=(-150.0, -50.0), target_distance_m=-100.0)),
            ("home_ahead", 2, _sorted_candidate_pool(candidates, lane_groups=(RouteLaneGroup.EGO,), distance_range_m=(50.0, 250.0), target_distance_m=120.0)),
            ("passing_lane", 2, _sorted_candidate_pool(candidates, lane_groups=(RouteLaneGroup.FIRST_LEFT,), distance_range_m=(-100.0, 180.0), target_distance_m=35.0)),
            ("third_lane", 2, _sorted_candidate_pool(candidates, lane_groups=(RouteLaneGroup.SECOND_LEFT,), distance_range_m=(-100.0, 180.0), target_distance_m=35.0)),
        )
        for _quota_name, target_count, pool in quota_specs:
            if len(selected) >= selection_target:
                break
            current_count = sum(1 for candidate in selected if candidate in pool)
            while len(selected) < selection_target and current_count < target_count:
                if not try_select_from_pool(pool):
                    break
                current_count += 1

    bucket_targets = _route_distribution_targets(selection_target)
    for bucket_name, _fraction, min_distance_m, max_distance_m, center_distance_m in ROUTE_TRAFFIC_BUCKET_SPECS:
        if len(selected) >= selection_target:
            break
        target_count = bucket_targets[bucket_name]
        pool = _sorted_candidate_pool(
            candidates,
            distance_range_m=(min_distance_m, max_distance_m),
            target_distance_m=center_distance_m,
            adjacent_only=(bucket_name == "adjacent"),
        )
        bucket_selected_count = sum(
            1
            for candidate in selected
            if _candidate_in_distance_range(candidate, min_distance_m, max_distance_m)
            and (bucket_name != "adjacent" or candidate.lane_group != RouteLaneGroup.EGO)
        )
        while len(selected) < selection_target and bucket_selected_count < target_count:
            if not try_select_from_pool(pool):
                break
            bucket_selected_count += 1

    fallback_pool = _sorted_candidate_pool(candidates, target_distance_m=35.0)
    while len(selected) < selection_target:
        if not try_select_from_pool(fallback_pool):
            break

    return tuple(selected)


def _route_distribution_targets(selection_target: int) -> dict[str, int]:
    raw_targets = [(name, selection_target * fraction) for name, fraction, *_rest in ROUTE_TRAFFIC_BUCKET_SPECS]
    targets = {name: int(math.floor(value)) for name, value in raw_targets}
    assigned = sum(targets.values())
    for name, _value in sorted(raw_targets, key=lambda item: item[1] - math.floor(item[1]), reverse=True):
        if assigned >= selection_target:
            break
        targets[name] += 1
        assigned += 1
    return targets


def _sorted_candidate_pool(
    candidates: tuple[RouteCorridorCandidate, ...],
    *,
    lane_groups: tuple = (),
    distance_range_m: tuple[float | None, float | None] | None = None,
    target_distance_m: float = 0.0,
    adjacent_only: bool = False,
) -> tuple[RouteCorridorCandidate, ...]:
    pool = []
    for candidate in candidates:
        if lane_groups and candidate.lane_group not in lane_groups:
            continue
        if adjacent_only and candidate.lane_group == RouteLaneGroup.EGO:
            continue
        if distance_range_m is not None and not _candidate_in_distance_range(
            candidate,
            distance_range_m[0],
            distance_range_m[1],
        ):
            continue
        pool.append(candidate)
    return tuple(
        sorted(
            pool,
            key=lambda candidate: (
                _lane_group_priority(candidate.lane_group),
                abs(float(candidate.distance_from_ego_start_m) - float(target_distance_m)),
                abs(float(candidate.distance_from_ego_start_m)),
                float(candidate.route_longitudinal_m),
            ),
        )
    )


def _candidate_in_distance_range(
    candidate: RouteCorridorCandidate,
    minimum_distance_m: float | None,
    maximum_distance_m: float | None,
) -> bool:
    distance_m = float(candidate.distance_from_ego_start_m)
    if minimum_distance_m is not None and distance_m < float(minimum_distance_m):
        return False
    if maximum_distance_m is not None and distance_m > float(maximum_distance_m):
        return False
    return True


def _lane_group_priority(lane_group) -> int:
    ordering = {
        RouteLaneGroup.EGO: 0,
        RouteLaneGroup.FIRST_LEFT: 1,
        RouteLaneGroup.SECOND_LEFT: 2,
        RouteLaneGroup.RIGHT: 3,
        RouteLaneGroup.OTHER: 4,
    }
    return ordering.get(lane_group, 99)


def _distance_xy(left: TransformSpec, right: TransformSpec) -> float:
    return math.hypot(float(left.x) - float(right.x), float(left.y) - float(right.y))


def _spec_to_transform(spec: TransformSpec, *, z_offset_m: float = 0.0):
    try:
        import carla
    except ImportError as exc:  # pragma: no cover - depends on local CARLA install.
        raise RuntimeError("CARLA Python API is required to build spawn transforms.") from exc
    return carla.Transform(
        carla.Location(x=float(spec.x), y=float(spec.y), z=float(spec.z) + float(z_offset_m)),
        carla.Rotation(
            pitch=float(spec.pitch),
            yaw=float(spec.yaw),
            roll=float(spec.roll),
        ),
    )
