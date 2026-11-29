"""Route-aware controllable traffic planning and diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import csv
import json
import math
import random
from pathlib import Path
from typing import Iterable

from contracts import QualifiedRoute, TransformSpec
from environment.route_centered import is_same_direction_lane
from scenarios.controlled_traffic_profiles import (
    ControlledTrafficProfile,
    resolve_controlled_traffic_profile,
    speed_fraction_for_lane_rank,
)

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


DEFAULT_ROUTE_BANK_ROOT = Path("artifacts/route_bank/town04_reviewed_v1")
DEFAULT_SPEED_LIMIT_KPH = 90.0
DEFAULT_OPPORTUNITY_MODE = "default"
CHAIN_OPPORTUNITY_MODE = "chain"
CHAIN_OPPORTUNITY_ROUTE_IDS = frozenset(
    {
        "town04_candidate_002",
        "town04_candidate_005",
        "town04_candidate_020",
        "town04_candidate_022",
    }
)


@dataclass(frozen=True)
class RouteTrafficCandidate:
    candidate_index: int
    transform: TransformSpec
    road_id: int | None
    section_id: int | None
    physical_lane_id: int | None
    lane_rank: int
    route_s_m: float
    distance_from_ego_m: float
    local_speed_limit_kph: float
    lane_continues_m: float
    is_junction: bool
    same_direction: bool = True


@dataclass(frozen=True)
class PlannedTrafficActor:
    actor_index: int
    candidate_index: int
    transform: TransformSpec
    road_id: int | None
    section_id: int | None
    physical_lane_id: int | None
    lane_rank: int
    route_s_m: float
    distance_from_ego_m: float
    requested_speed_mps: float
    requested_speed_kph: float
    local_speed_limit_kph: float
    bucket: str


@dataclass(frozen=True)
class RouteTrafficPlan:
    route_id: str
    map_name: str
    profile_name: str
    requested_count: int
    spawned_plan_count: int
    candidate_count: int
    route_length_m: float
    available_lane_count: int
    actors: tuple[PlannedTrafficActor, ...]
    rejected_candidate_reasons: dict[str, int]
    unsupported_profile_reasons: tuple[str, ...]
    opportunity_estimates: tuple[dict[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "route_id": self.route_id,
            "map_name": self.map_name,
            "profile_name": self.profile_name,
            "requested_count": self.requested_count,
            "spawned_plan_count": self.spawned_plan_count,
            "candidate_count": self.candidate_count,
            "route_length_m": self.route_length_m,
            "available_lane_count": self.available_lane_count,
            "actors": [asdict(actor) for actor in self.actors],
            "rejected_candidate_reasons": dict(self.rejected_candidate_reasons),
            "unsupported_profile_reasons": list(self.unsupported_profile_reasons),
            "opportunity_estimates": list(self.opportunity_estimates),
        }


def logical_lane_rank_from_waypoint(waypoint) -> int | None:
    """Compute rank 0 as the rightmost same-direction driving lane."""

    if waypoint is None:
        return None
    cursor = waypoint
    rank = 0
    while True:
        right = _neighbor_lane(cursor, "right")
        if right is None:
            break
        if _lane_type_name(right) != "Driving":
            break
        if not is_same_direction_lane(waypoint, right):
            break
        cursor = right
    while cursor is not waypoint:
        left = _neighbor_lane(cursor, "left")
        if left is None:
            break
        rank += 1
        if _same_waypoint_lane(left, waypoint):
            return rank
        cursor = left
    return 0 if _same_waypoint_lane(cursor, waypoint) else rank


def waypoint_for_logical_lane_rank(base_waypoint, lane_rank: int):
    """Return the same-direction waypoint at rank 0/1/2/3 from a route waypoint."""

    if base_waypoint is None:
        return None
    rightmost = base_waypoint
    while True:
        right = _neighbor_lane(rightmost, "right")
        if right is None or _lane_type_name(right) != "Driving" or not is_same_direction_lane(base_waypoint, right):
            break
        rightmost = right
    cursor = rightmost
    for _rank in range(int(lane_rank)):
        cursor = _neighbor_lane(cursor, "left")
        if cursor is None or _lane_type_name(cursor) != "Driving" or not is_same_direction_lane(base_waypoint, cursor):
            return None
    return cursor


def same_direction_lane_count(waypoint, *, max_lanes: int = 8) -> int:
    if waypoint is None:
        return 0
    rightmost = waypoint
    while True:
        right = _neighbor_lane(rightmost, "right")
        if right is None or _lane_type_name(right) != "Driving" or not is_same_direction_lane(waypoint, right):
            break
        rightmost = right
    count = 0
    cursor = rightmost
    for _ in range(max_lanes):
        if cursor is None or _lane_type_name(cursor) != "Driving" or not is_same_direction_lane(waypoint, cursor):
            break
        count += 1
        cursor = _neighbor_lane(cursor, "left")
    return count


def build_route_traffic_candidates(
    *,
    world_map,
    route: QualifiedRoute,
    profile: ControlledTrafficProfile,
    ego_route_s_m: float = 0.0,
    include_lane_ranks: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[tuple[RouteTrafficCandidate, ...], dict[str, int]]:
    """Build reusable same-direction route-corridor spawn candidates."""

    if world_map is None:
        return _offline_candidates_from_route(route, profile=profile, ego_route_s_m=ego_route_s_m)

    rejected_reasons = Counter()
    candidates: list[RouteTrafficCandidate] = []
    allowed_ranks = {int(rank) for rank in include_lane_ranks}
    unique_keys: set[tuple[int | None, int | None, int | None, int]] = set()
    route_length_m = float(route.metrics.route_length_m)
    for sample in route.sampled_waypoints:
        route_s = float(sample.distance_m)
        if route_s < float(profile.spawn_start_offset_m):
            rejected_reasons["before_spawn_start_offset"] += 1
            continue
        if route_length_m - route_s < float(profile.spawn_end_offset_m):
            rejected_reasons["inside_spawn_end_offset"] += 1
            continue
        if abs(route_s - float(ego_route_s_m)) < 25.0:
            rejected_reasons["too_close_to_ego_spawn"] += 1
            continue
        base_waypoint = world_map.get_waypoint(
            _location_from_spec(sample.transform),
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if base_waypoint is None:
            rejected_reasons["no_driving_waypoint"] += 1
            continue
        if not _route_sample_matches_waypoint(sample, base_waypoint):
            rejected_reasons["route_waypoint_mismatch"] += 1
            continue
        route_yaw_deg = float(sample.yaw_deg if sample.yaw_deg is not None else sample.transform.yaw)
        if abs(_angle_delta_deg(float(base_waypoint.transform.rotation.yaw), route_yaw_deg)) > 25.0:
            rejected_reasons["route_heading_mismatch"] += 1
            continue
        for lane_rank in sorted(allowed_ranks):
            waypoint = waypoint_for_logical_lane_rank(base_waypoint, lane_rank)
            if waypoint is None:
                rejected_reasons["lane_rank_unavailable"] += 1
                continue
            if _lane_type_name(waypoint) != "Driving":
                rejected_reasons["not_driving_lane"] += 1
                continue
            if not is_same_direction_lane(base_waypoint, waypoint):
                rejected_reasons["opposite_direction_lane"] += 1
                continue
            if abs(_angle_delta_deg(float(waypoint.transform.rotation.yaw), route_yaw_deg)) > 25.0:
                rejected_reasons["lane_heading_mismatch"] += 1
                continue
            if not _lane_center_offset_plausible(sample.transform, waypoint, int(lane_rank)):
                rejected_reasons["lane_center_offset_implausible"] += 1
                continue
            if bool(getattr(waypoint, "is_junction", False)):
                rejected_reasons["junction_or_near_junction"] += 1
                continue
            lane_continues_m = estimate_lane_continuity_m(waypoint, max_distance_m=float(profile.lane_continuity_m))
            if lane_continues_m + 1e-3 < float(profile.lane_continuity_m):
                rejected_reasons["lane_continuity_too_short"] += 1
                continue
            bucket = int(round(route_s / 7.5))
            key = (
                getattr(waypoint, "road_id", None),
                getattr(waypoint, "section_id", None),
                getattr(waypoint, "lane_id", None),
                bucket,
            )
            if key in unique_keys:
                rejected_reasons["duplicate_route_lane_candidate"] += 1
                continue
            unique_keys.add(key)
            speed_limit_kph = _valid_speed_limit_kph(_safe_get_speed_limit(waypoint), DEFAULT_SPEED_LIMIT_KPH)
            transform_spec = _transform_spec_from_waypoint(waypoint)
            candidates.append(
                RouteTrafficCandidate(
                    candidate_index=len(candidates),
                    transform=transform_spec,
                    road_id=getattr(waypoint, "road_id", None),
                    section_id=getattr(waypoint, "section_id", None),
                    physical_lane_id=getattr(waypoint, "lane_id", None),
                    lane_rank=int(lane_rank),
                    route_s_m=route_s,
                    distance_from_ego_m=route_s - float(ego_route_s_m),
                    local_speed_limit_kph=float(speed_limit_kph),
                    lane_continues_m=float(lane_continues_m),
                    is_junction=False,
                    same_direction=True,
                )
            )
    return tuple(candidates), dict(sorted(rejected_reasons.items()))


def plan_route_aware_traffic(
    *,
    route: QualifiedRoute,
    profile_name: str,
    seed: int,
    world_map=None,
    ego_route_s_m: float = 0.0,
    opportunity_mode: str = DEFAULT_OPPORTUNITY_MODE,
) -> RouteTrafficPlan:
    profile = resolve_controlled_traffic_profile(profile_name)
    candidates, rejected = build_route_traffic_candidates(
        world_map=world_map,
        route=route,
        profile=profile,
        ego_route_s_m=ego_route_s_m,
    )
    actors = select_traffic_actors_from_candidates(
        candidates,
        profile=profile,
        route_length_m=float(route.metrics.route_length_m),
        seed=int(seed),
        opportunity_mode=opportunity_mode,
        route_id=str(route.route_definition.route_id),
    )
    available_lane_count = 0
    if candidates:
        available_lane_count = max(candidate.lane_rank for candidate in candidates) + 1
    unsupported = compatibility_reasons(
        route=route,
        profile=profile,
        candidate_count=len(candidates),
        selected_count=len(actors),
        available_lane_count=available_lane_count,
    )
    opportunities = estimate_overtaking_opportunities(
        actors,
        reference_speed_mps=_route_reference_speed_mps(route),
        lane_count=available_lane_count,
        **_opportunity_gap_requirements(profile.name),
    )
    return RouteTrafficPlan(
        route_id=route.route_definition.route_id,
        map_name=route.route_definition.map_name,
        profile_name=profile.name,
        requested_count=profile.vehicle_count,
        spawned_plan_count=len(actors),
        candidate_count=len(candidates),
        route_length_m=float(route.metrics.route_length_m),
        available_lane_count=available_lane_count,
        actors=tuple(actors),
        rejected_candidate_reasons=dict(rejected),
        unsupported_profile_reasons=tuple(unsupported),
        opportunity_estimates=tuple(opportunities),
    )


def select_traffic_actors_from_candidates(
    candidates: Iterable[RouteTrafficCandidate],
    *,
    profile: ControlledTrafficProfile,
    route_length_m: float,
    seed: int,
    opportunity_mode: str = DEFAULT_OPPORTUNITY_MODE,
    route_id: str | None = None,
) -> tuple[PlannedTrafficActor, ...]:
    rng = random.Random(int(seed))
    pools = sorted(list(candidates), key=lambda item: (item.lane_rank, item.route_s_m, item.candidate_index))
    selected: list[RouteTrafficCandidate] = []
    selected_by_lane: dict[int, list[RouteTrafficCandidate]] = defaultdict(list)
    lane_targets = _lane_targets(
        profile.vehicle_count,
        profile.lane_occupancy_weights,
        available_ranks=sorted({candidate.lane_rank for candidate in pools}),
    )
    lane_spacing_m = _adaptive_lane_spacing_by_rank(pools, lane_targets, profile=profile)
    reserved_windows: list[tuple[int, float, float, float]] = []
    seeded_lead = _preferred_overtake_seed_lead(pools, profile=profile, lane_targets=lane_targets)
    seeded_leads = [seeded_lead] if seeded_lead is not None else []
    if _chain_opportunity_enabled(opportunity_mode, route_id=route_id):
        seeded_leads = list(
            _preferred_chain_seed_leads(
                pools,
                profile=profile,
                lane_targets=lane_targets,
                route_length_m=float(route_length_m),
            )
        )
        seeded_lead = seeded_leads[0] if seeded_leads else None
    for lead in seeded_leads:
        if lead in selected:
            continue
        selected.append(lead)
        selected_by_lane[lead.lane_rank].append(lead)
        reserved_windows.extend(_reserved_overtake_windows_for_seed(lead, profile=profile, lane_targets=lane_targets))

    local_window_start_m, local_window_end_m = _local_traffic_window_m(profile)
    for lane_rank, target_count in sorted(lane_targets.items()):
        if len(selected_by_lane[lane_rank]) >= target_count:
            continue
        local_target_count = min(int(target_count), _local_target_count(int(target_count), profile=profile))
        if local_target_count <= 0:
            continue
        lane_pool = [
            candidate for candidate in pools
            if candidate.lane_rank == lane_rank
            and local_window_start_m <= float(candidate.distance_from_ego_m) <= local_window_end_m
            and not _inside_reserved_passing_window(candidate, reserved_windows)
            and not _before_any_seeded_lead(candidate, seeded_leads)
        ]
        if not lane_pool:
            continue
        targets = _staggered_longitudinal_targets(
            lane_pool,
            target_count=local_target_count,
            lane_rank=lane_rank,
            profile=profile,
            rng=rng,
        )
        for target_s in targets:
            ranked = sorted(
                lane_pool,
                key=lambda candidate: (
                    abs(float(candidate.route_s_m) - target_s),
                    abs(float(candidate.distance_from_ego_m) - 75.0),
                    candidate.candidate_index,
                ),
            )
            for candidate in ranked:
                if candidate in selected:
                    continue
                if _too_close_to_selected(candidate, selected, profile=profile, lane_spacing_m=lane_spacing_m):
                    continue
                selected.append(candidate)
                selected_by_lane[candidate.lane_rank].append(candidate)
                break

    for lane_rank, target_count in sorted(lane_targets.items()):
        if target_count <= 0:
            continue
        lane_pool = [candidate for candidate in pools if candidate.lane_rank == lane_rank]
        lane_pool = [
            candidate for candidate in lane_pool
            if not _inside_reserved_passing_window(candidate, reserved_windows)
            and not _before_any_seeded_lead(candidate, seeded_leads)
        ]
        if not lane_pool:
            continue
        targets = _staggered_longitudinal_targets(
            lane_pool,
            target_count=target_count,
            lane_rank=lane_rank,
            profile=profile,
            rng=rng,
        )
        used_indexes: set[int] = set()
        for target_s in targets:
            if len(selected_by_lane[lane_rank]) >= target_count:
                break
            ranked = sorted(
                lane_pool,
                key=lambda candidate: (
                    abs(float(candidate.route_s_m) - target_s),
                    abs(float(candidate.distance_from_ego_m) - 120.0),
                    candidate.candidate_index,
                ),
            )
            for candidate in ranked:
                if candidate.candidate_index in used_indexes:
                    continue
                if candidate in selected:
                    continue
                if _too_close_to_selected(candidate, selected, profile=profile, lane_spacing_m=lane_spacing_m):
                    continue
                selected.append(candidate)
                selected_by_lane[candidate.lane_rank].append(candidate)
                used_indexes.add(candidate.candidate_index)
                break

    if len(selected) < profile.vehicle_count:
        for candidate in sorted(pools, key=lambda item: (abs(item.distance_from_ego_m - 140.0), item.lane_rank, item.route_s_m)):
            if _inside_reserved_passing_window(candidate, reserved_windows):
                continue
            if _before_any_seeded_lead(candidate, seeded_leads):
                continue
            if candidate in selected:
                continue
            if len(selected_by_lane[candidate.lane_rank]) >= lane_targets.get(candidate.lane_rank, profile.vehicle_count):
                continue
            if _too_close_to_selected(candidate, selected, profile=profile, lane_spacing_m=lane_spacing_m):
                continue
            selected.append(candidate)
            selected_by_lane[candidate.lane_rank].append(candidate)
            if len(selected) >= profile.vehicle_count:
                break

    if len(selected) < profile.vehicle_count:
        compact_spacing_m = {
            lane_rank: max(_compact_spacing_floor(profile), float(spacing_m) * 0.68)
            for lane_rank, spacing_m in lane_spacing_m.items()
        }
        for lane_rank, target_count in sorted(lane_targets.items()):
            if len(selected_by_lane[lane_rank]) >= target_count:
                continue
            lane_pool = [candidate for candidate in pools if candidate.lane_rank == lane_rank and candidate not in selected]
            lane_pool = [
                candidate for candidate in lane_pool
                if not _inside_reserved_passing_window(candidate, reserved_windows)
                and not _before_any_seeded_lead(candidate, seeded_leads)
            ]
            lane_pool.sort(
                key=lambda candidate: (
                    -_nearest_same_lane_gap(candidate, selected_by_lane[lane_rank]),
                    abs(candidate.distance_from_ego_m - 160.0),
                    candidate.candidate_index,
                )
            )
            for candidate in lane_pool:
                if len(selected_by_lane[lane_rank]) >= target_count:
                    break
                if _too_close_to_selected(
                    candidate,
                    selected,
                    profile=profile,
                    lane_spacing_m=compact_spacing_m,
                    cross_lane_spacing_m=1.5,
                ):
                    continue
                selected.append(candidate)
                selected_by_lane[candidate.lane_rank].append(candidate)
                if len(selected) >= profile.vehicle_count:
                    break

    if len(selected) < profile.vehicle_count:
        overflow_spacing_m = {
            lane_rank: max(_overflow_spacing_floor(profile), float(spacing_m) * 0.52)
            for lane_rank, spacing_m in lane_spacing_m.items()
        }
        overflow_pool = [candidate for candidate in pools if candidate not in selected]
        overflow_pool = [
            candidate for candidate in overflow_pool
            if not _inside_reserved_passing_window(candidate, reserved_windows)
            and not _before_any_seeded_lead(candidate, seeded_leads)
        ]
        overflow_pool.sort(
            key=lambda candidate: (
                -_nearest_same_lane_gap(candidate, selected_by_lane[candidate.lane_rank]),
                candidate.lane_rank,
                abs(candidate.distance_from_ego_m - 170.0),
                candidate.candidate_index,
            )
        )
        for candidate in overflow_pool:
            if len(selected) >= profile.vehicle_count:
                break
            if _too_close_to_selected(
                candidate,
                selected,
                profile=profile,
                lane_spacing_m=overflow_spacing_m,
                cross_lane_spacing_m=0.0,
            ):
                continue
            selected.append(candidate)
            selected_by_lane[candidate.lane_rank].append(candidate)

    selected.sort(key=lambda item: (item.route_s_m, item.lane_rank))
    lane_count = max((candidate.lane_rank for candidate in selected), default=0) + 1
    speed_by_candidate = _speed_assignments_by_candidate(selected, profile=profile, lane_count=lane_count, rng=rng)
    actors = []
    for index, candidate in enumerate(selected):
        speed_mps = speed_by_candidate[candidate.candidate_index]
        actors.append(
            PlannedTrafficActor(
                actor_index=index,
                candidate_index=candidate.candidate_index,
                transform=candidate.transform,
                road_id=candidate.road_id,
                section_id=candidate.section_id,
                physical_lane_id=candidate.physical_lane_id,
                lane_rank=candidate.lane_rank,
                route_s_m=round(float(candidate.route_s_m), 3),
                distance_from_ego_m=round(float(candidate.distance_from_ego_m), 3),
                requested_speed_mps=round(float(speed_mps), 3),
                requested_speed_kph=round(float(speed_mps) * 3.6, 3),
                local_speed_limit_kph=round(float(candidate.local_speed_limit_kph), 3),
                bucket="ahead" if candidate.distance_from_ego_m >= 0.0 else "behind",
            )
        )
    return tuple(actors)


def requested_speed_for_candidate(
    candidate: RouteTrafficCandidate,
    *,
    profile: ControlledTrafficProfile,
    lane_count: int,
    rng: random.Random,
) -> float:
    low, high = speed_fraction_for_lane_rank(candidate.lane_rank, lane_count)
    fraction = rng.uniform(low, high)
    fraction += rng.uniform(-profile.speed_jitter_fraction, profile.speed_jitter_fraction)
    lower_floor = max(0.35, low - profile.speed_jitter_fraction)
    upper_cap = min(1.0, high + profile.speed_jitter_fraction)
    fraction = max(lower_floor, min(upper_cap, fraction))
    return max(2.0, float(candidate.local_speed_limit_kph) * fraction / 3.6)


def _speed_assignments_by_candidate(
    selected: list[RouteTrafficCandidate],
    *,
    profile: ControlledTrafficProfile,
    lane_count: int,
    rng: random.Random,
) -> dict[int, float]:
    speeds: dict[int, float] = {}
    by_lane: dict[int, list[RouteTrafficCandidate]] = defaultdict(list)
    for candidate in selected:
        by_lane[candidate.lane_rank].append(candidate)
    for lane_rank, lane_candidates in by_lane.items():
        lane_candidates.sort(key=lambda item: item.route_s_m)
        low, high = speed_fraction_for_lane_rank(lane_rank, lane_count)
        base = low + 0.42 * (high - low)
        previous_speed_mps = None
        for index, candidate in enumerate(lane_candidates):
            normalized_s = index / max(1, len(lane_candidates) - 1)
            # Front vehicles are kept equal or slightly faster than vehicles
            # behind them to avoid self-inflicted lane queues.
            fraction = base + 0.018 * normalized_s
            fraction += rng.uniform(-profile.speed_jitter_fraction, profile.speed_jitter_fraction)
            fraction = max(low, min(high, fraction))
            speed_mps = max(2.0, float(candidate.local_speed_limit_kph) * fraction / 3.6)
            if previous_speed_mps is not None:
                speed_mps = max(speed_mps, float(previous_speed_mps) - 0.35)
            speeds[candidate.candidate_index] = speed_mps
            previous_speed_mps = speed_mps
    return speeds


def estimate_overtaking_opportunities(
    actors: Iterable[PlannedTrafficActor],
    *,
    reference_speed_mps: float,
    lane_count: int,
    detection_range_m: float = 250.0,
    min_speed_delta_mps: float = 1.0,
    min_front_gap_m: float = 20.0,
    min_rear_gap_m: float = 16.0,
) -> list[dict[str, object]]:
    actor_list = sorted(actors, key=lambda item: (item.route_s_m, item.lane_rank))
    opportunities = []
    for lead in actor_list:
        if lead.lane_rank < 0 or lead.lane_rank + 1 >= max(lane_count, 1):
            continue
        if lead.distance_from_ego_m <= 0.0 or lead.distance_from_ego_m > detection_range_m:
            continue
        if reference_speed_mps - lead.requested_speed_mps < min_speed_delta_mps:
            continue
        target_rank = lead.lane_rank + 1
        same_target_lane = [actor for actor in actor_list if actor.lane_rank == target_rank]
        front_gap = min(
            (actor.route_s_m - lead.route_s_m for actor in same_target_lane if actor.route_s_m > lead.route_s_m),
            default=math.inf,
        )
        rear_gap = min(
            (lead.route_s_m - actor.route_s_m for actor in same_target_lane if actor.route_s_m < lead.route_s_m),
            default=math.inf,
        )
        if front_gap < min_front_gap_m or rear_gap < min_rear_gap_m:
            continue
        relative_speed = max(reference_speed_mps - lead.requested_speed_mps, 0.1)
        opportunities.append(
            {
                "route_position_m": round(float(lead.route_s_m), 3),
                "lead_actor_index": lead.actor_index,
                "lead_speed_mps": lead.requested_speed_mps,
                "reference_speed_mps": round(float(reference_speed_mps), 3),
                "target_lane_rank": target_rank,
                "front_gap_m": "inf" if math.isinf(front_gap) else round(float(front_gap), 3),
                "rear_gap_m": "inf" if math.isinf(rear_gap) else round(float(rear_gap), 3),
                "estimated_ttc_s": round(float(lead.distance_from_ego_m) / relative_speed, 3),
                "opportunity_duration_s": round(min(8.0, max(1.0, float(front_gap if not math.isinf(front_gap) else 80.0) / 12.0)), 3),
            }
        )
    return opportunities


def _opportunity_gap_requirements(profile_name: str) -> dict[str, float]:
    key = str(profile_name or "").lower()
    if key == "dense":
        return {"min_front_gap_m": 62.0, "min_rear_gap_m": 48.0}
    if key == "medium":
        return {"min_front_gap_m": 42.0, "min_rear_gap_m": 32.0}
    return {"min_front_gap_m": 26.0, "min_rear_gap_m": 20.0}


def compatibility_reasons(
    *,
    route: QualifiedRoute,
    profile: ControlledTrafficProfile,
    candidate_count: int,
    selected_count: int,
    available_lane_count: int,
) -> list[str]:
    reasons = []
    route_length_m = float(route.metrics.route_length_m)
    if route_length_m < 180.0:
        reasons.append("route_too_short")
    if available_lane_count < 2:
        reasons.append("insufficient_same_direction_lanes")
    if selected_count < profile.vehicle_count:
        reasons.append("insufficient_safe_spawn_capacity")
    if candidate_count <= 0:
        reasons.append("no_route_traffic_candidates")
    return reasons


def scan_route_profile_compatibility(*, routes: Iterable[QualifiedRoute], profile_names: Iterable[str]) -> list[dict[str, object]]:
    rows = []
    for route in routes:
        for profile_name in profile_names:
            plan = plan_route_aware_traffic(route=route, profile_name=profile_name, seed=1, world_map=None)
            rows.append(
                {
                    "route_id": route.route_definition.route_id,
                    "profile": profile_name,
                    "route_length_m": round(float(route.metrics.route_length_m), 3),
                    "available_same_direction_lane_count": plan.available_lane_count,
                    "valid_spawn_capacity": plan.candidate_count,
                    "requested_count": plan.requested_count,
                    "planned_count": plan.spawned_plan_count,
                    "junction_count": int(getattr(route.metrics, "junction_count", 0) or 0),
                    "supported": not plan.unsupported_profile_reasons,
                    "unsupported_profile_reasons": ";".join(plan.unsupported_profile_reasons),
                }
            )
    return rows


def write_plan_artifacts(plan: RouteTrafficPlan, output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plan_json = output / "route_aware_traffic_plan.json"
    actors_csv = output / "traffic_actor_plan.csv"
    opportunities_json = output / "overtaking_opportunities.json"
    summary_json = output / "traffic_plan_summary.json"
    plan_json.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    _write_actor_csv(actors_csv, plan.actors)
    opportunities_json.write_text(json.dumps(list(plan.opportunity_estimates), indent=2), encoding="utf-8")
    summary = {
        "route_id": plan.route_id,
        "profile": plan.profile_name,
        "requested_count": plan.requested_count,
        "planned_count": plan.spawned_plan_count,
        "lane_counts": dict(Counter(str(actor.lane_rank) for actor in plan.actors)),
        "mean_speed_by_lane_rank_mps": _mean_speed_by_lane(plan.actors),
        "opportunity_count": len(plan.opportunity_estimates),
        "unsupported_profile_reasons": list(plan.unsupported_profile_reasons),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "plan_json": str(plan_json),
        "actors_csv": str(actors_csv),
        "opportunities_json": str(opportunities_json),
        "summary_json": str(summary_json),
    }


def estimate_lane_continuity_m(waypoint, *, max_distance_m: float, step_m: float = 5.0) -> float:
    if waypoint is None:
        return 0.0
    distance = 0.0
    current = waypoint
    base_lane_id = getattr(waypoint, "lane_id", None)
    base_road_id = getattr(waypoint, "road_id", None)
    base_section_id = getattr(waypoint, "section_id", None)
    while distance < max_distance_m:
        next_candidates = current.next(float(step_m))
        if not next_candidates:
            break
        same_lane = [
            item for item in next_candidates
            if getattr(item, "lane_id", None) == base_lane_id
            and getattr(item, "road_id", None) == base_road_id
            and getattr(item, "section_id", None) == base_section_id
        ]
        if not same_lane:
            break
        current = same_lane[0]
        distance += float(step_m)
    return min(float(distance), float(max_distance_m))


def _offline_candidates_from_route(
    route: QualifiedRoute,
    *,
    profile: ControlledTrafficProfile,
    ego_route_s_m: float,
) -> tuple[tuple[RouteTrafficCandidate, ...], dict[str, int]]:
    candidates = []
    rejected = Counter()
    samples = tuple(route.sampled_waypoints)
    route_length_m = float(route.metrics.route_length_m)
    for sample in samples:
        route_s = float(sample.distance_m)
        if route_s < float(profile.spawn_start_offset_m):
            rejected["before_spawn_start_offset"] += 1
            continue
        if route_length_m - route_s < float(profile.spawn_end_offset_m):
            rejected["inside_spawn_end_offset"] += 1
            continue
        if bool(sample.is_junction):
            rejected["junction_or_near_junction"] += 1
            continue
        base_rank = int(sample.lane_rank or 0)
        same_direction_count = max(1, int(sample.same_direction_lane_count or 1))
        for lane_rank in range(base_rank, min(same_direction_count, 4)):
            offset = float(lane_rank - base_rank) * 3.6
            transform = TransformSpec(
                x=float(sample.transform.x) - offset * math.sin(math.radians(float(sample.yaw_deg))),
                y=float(sample.transform.y) + offset * math.cos(math.radians(float(sample.yaw_deg))),
                z=float(sample.transform.z),
                pitch=float(sample.transform.pitch),
                yaw=float(sample.transform.yaw),
                roll=float(sample.transform.roll),
            )
            candidates.append(
                RouteTrafficCandidate(
                    candidate_index=len(candidates),
                    transform=transform,
                    road_id=sample.road_id,
                    section_id=sample.section_id,
                    physical_lane_id=None if sample.lane_id is None else int(sample.lane_id) - lane_rank,
                    lane_rank=lane_rank,
                    route_s_m=route_s,
                    distance_from_ego_m=route_s - float(ego_route_s_m),
                    local_speed_limit_kph=DEFAULT_SPEED_LIMIT_KPH,
                    lane_continues_m=float(profile.lane_continuity_m),
                    is_junction=False,
                    same_direction=True,
                )
            )
    return tuple(candidates), dict(sorted(rejected.items()))


def _selection_key(candidate: RouteTrafficCandidate, *, profile: ControlledTrafficProfile, rng: random.Random):
    ahead_bias = 0 if candidate.distance_from_ego_m >= 0.0 else 1
    lane_weight = _lane_weight(candidate.lane_rank, profile.lane_occupancy_weights)
    lane_score = -lane_weight
    # Slight deterministic noise avoids identical selection when candidate
    # distances tie after route-bank sampling.
    return (ahead_bias, lane_score, abs(candidate.distance_from_ego_m - 120.0), rng.random())


def _staggered_longitudinal_targets(
    lane_pool: list[RouteTrafficCandidate],
    *,
    target_count: int,
    lane_rank: int,
    profile: ControlledTrafficProfile,
    rng: random.Random,
) -> list[float]:
    if target_count <= 0 or not lane_pool:
        return []
    min_s = min(float(candidate.route_s_m) for candidate in lane_pool)
    max_s = max(float(candidate.route_s_m) for candidate in lane_pool)
    if target_count == 1:
        return [(min_s + max_s) * 0.5]
    span = max_s - min_s
    phase = (0.19 + 0.31 * (int(lane_rank) % 4)) % 1.0
    jitter_limit = min(float(profile.minimum_spacing_m) * 0.22, span / max(8.0, target_count * 2.0))
    targets = []
    for index in range(target_count):
        fraction = (index + 0.5 + phase) / float(target_count)
        fraction = fraction - math.floor(fraction)
        target_s = min_s + fraction * span
        target_s += rng.uniform(-jitter_limit, jitter_limit)
        targets.append(max(min_s, min(max_s, target_s)))
    return sorted(targets)


def _lane_targets(vehicle_count: int, weights: tuple[float, ...], *, available_ranks: list[int]) -> dict[int, int]:
    if vehicle_count <= 0 or not available_ranks:
        return {}
    usable = [rank for rank in available_ranks if rank >= 0]
    active_weights = _active_lane_weights(usable, weights)
    total_weight = sum(active_weights.values())
    if total_weight <= 0.0:
        return {rank: 0 for rank in usable}
    raw = {
        rank: float(vehicle_count) * active_weights[rank] / total_weight
        for rank in usable
    }
    targets = {rank: int(math.floor(value)) for rank, value in raw.items()}
    assigned = sum(targets.values())
    for rank, _value in sorted(raw.items(), key=lambda item: item[1] - math.floor(item[1]), reverse=True):
        if assigned >= vehicle_count:
            break
        targets[rank] += 1
        assigned += 1
    return targets


def _active_lane_weights(usable_ranks: list[int], weights: tuple[float, ...]) -> dict[int, float]:
    ordered = sorted(rank for rank in usable_ranks if rank >= 0)
    if len(ordered) == 3:
        values = (0.34, 0.33, 0.33)
    elif len(ordered) >= 4:
        values = (0.30, 0.30, 0.30, 0.10)
    else:
        values = weights
    return {rank: _lane_weight(index, values) for index, rank in enumerate(ordered)}


def _adaptive_lane_spacing_by_rank(
    candidates: list[RouteTrafficCandidate],
    lane_targets: dict[int, int],
    *,
    profile: ControlledTrafficProfile,
) -> dict[int, float]:
    floor_by_profile = {
        "light": 16.0,
        "medium": 10.0,
        "dense": 7.5,
    }
    floor = float(floor_by_profile.get(str(profile.name).lower(), 8.5))
    spacing = {}
    for lane_rank, target_count in lane_targets.items():
        lane_candidates = [candidate for candidate in candidates if candidate.lane_rank == lane_rank]
        if target_count <= 1 or len(lane_candidates) <= 1:
            spacing[lane_rank] = float(profile.minimum_spacing_m)
            continue
        min_s = min(float(candidate.route_s_m) for candidate in lane_candidates)
        max_s = max(float(candidate.route_s_m) for candidate in lane_candidates)
        available_spacing = 0.78 * (max_s - min_s)
        route_spacing = available_spacing / max(1, int(target_count) - 1)
        spacing[lane_rank] = max(floor, min(float(profile.minimum_spacing_m), route_spacing))
    return spacing


def _local_traffic_window_m(profile: ControlledTrafficProfile) -> tuple[float, float]:
    key = str(profile.name).lower()
    if key == "light":
        return (-95.0, 145.0)
    if key == "medium":
        return (-110.0, 170.0)
    return (-125.0, 195.0)


def _local_target_count(target_count: int, *, profile: ControlledTrafficProfile) -> int:
    if target_count <= 0:
        return 0
    key = str(profile.name).lower()
    fraction = {
        "light": 0.36,
        "medium": 0.42,
        "dense": 0.48,
    }.get(key, 0.40)
    return max(1, int(math.ceil(float(target_count) * fraction)))


def _preferred_overtake_seed_lead(
    candidates: list[RouteTrafficCandidate],
    *,
    profile: ControlledTrafficProfile,
    lane_targets: dict[int, int],
) -> RouteTrafficCandidate | None:
    key = str(profile.name).lower()
    if key not in {"light", "medium", "dense"}:
        return None
    if lane_targets.get(0, 0) <= 0 or lane_targets.get(1, 0) <= 0:
        return None
    if key == "light":
        preferred_center_m, preferred_min_m, preferred_max_m = 55.0, 40.0, 85.0
    elif key == "medium":
        preferred_center_m, preferred_min_m, preferred_max_m = 65.0, 45.0, 95.0
    else:
        preferred_center_m, preferred_min_m, preferred_max_m = 52.0, 38.0, 78.0
    lane_zero_ahead = [
        candidate for candidate in candidates
        if int(candidate.lane_rank) == 0
        and preferred_min_m <= float(candidate.distance_from_ego_m) <= preferred_max_m
    ]
    if not lane_zero_ahead:
        return None
    return min(
        lane_zero_ahead,
        key=lambda candidate: (
            abs(float(candidate.distance_from_ego_m) - preferred_center_m),
            candidate.candidate_index,
        ),
    )


def _chain_opportunity_enabled(opportunity_mode: str, *, route_id: str | None) -> bool:
    if str(opportunity_mode or DEFAULT_OPPORTUNITY_MODE).strip().lower() != CHAIN_OPPORTUNITY_MODE:
        return False
    if route_id is None:
        return True
    return str(route_id) in CHAIN_OPPORTUNITY_ROUTE_IDS


def _preferred_chain_seed_leads(
    candidates: list[RouteTrafficCandidate],
    *,
    profile: ControlledTrafficProfile,
    lane_targets: dict[int, int],
    route_length_m: float,
) -> tuple[RouteTrafficCandidate, ...]:
    first = _preferred_overtake_seed_lead(candidates, profile=profile, lane_targets=lane_targets)
    if first is None:
        return tuple()
    leads = [first]
    if lane_targets.get(1, 0) <= 0 or lane_targets.get(2, 0) <= 0:
        return tuple(leads)
    second = _preferred_second_chain_seed_lead(
        candidates,
        first_seed=first,
        profile=profile,
        lane_targets=lane_targets,
        route_length_m=float(route_length_m),
    )
    if second is not None:
        leads.append(second)
    return tuple(leads)


def _preferred_second_chain_seed_lead(
    candidates: list[RouteTrafficCandidate],
    *,
    first_seed: RouteTrafficCandidate,
    profile: ControlledTrafficProfile,
    lane_targets: dict[int, int],
    route_length_m: float,
) -> RouteTrafficCandidate | None:
    key = str(profile.name).lower()
    first_windows = _reserved_overtake_windows_for_seed(first_seed, profile=profile, lane_targets=lane_targets)
    first_front_gap_m = max(
        (float(front_gap_m) for lane_rank, _center_s, _rear_gap_m, front_gap_m in first_windows if int(lane_rank) == 1),
        default=80.0,
    )
    preferred_delta_m = {
        "light": 145.0,
        "medium": 150.0,
        "dense": 140.0,
    }.get(key, 145.0)
    min_distance_m = float(first_seed.distance_from_ego_m) + first_front_gap_m + 20.0
    preferred_distance_m = max(min_distance_m, float(first_seed.distance_from_ego_m) + preferred_delta_m)
    max_distance_m = preferred_distance_m + 45.0
    lane_one_ahead = [
        candidate for candidate in candidates
        if int(candidate.lane_rank) == 1
        and min_distance_m <= float(candidate.distance_from_ego_m) <= max_distance_m
        and float(route_length_m) - float(candidate.route_s_m) >= 130.0
    ]
    if not lane_one_ahead:
        return None
    return min(
        lane_one_ahead,
        key=lambda candidate: (
            abs(float(candidate.distance_from_ego_m) - preferred_distance_m),
            candidate.candidate_index,
        ),
    )


def _reserved_overtake_windows_for_seed(
    seeded_lead: RouteTrafficCandidate,
    *,
    profile: ControlledTrafficProfile,
    lane_targets: dict[int, int],
) -> list[tuple[int, float, float, float]]:
    key = str(profile.name).lower()
    if key == "light":
        rear_gap_m, front_gap_m = 48.0, 96.0
    elif key == "medium":
        rear_gap_m, front_gap_m = 52.0, 92.0
    elif key == "dense":
        rear_gap_m, front_gap_m = 44.0, 82.0
    else:
        return []
    # Reserve only the immediate passing lane. Higher lanes remain populated,
    # so the scene still looks realistic and route capacity is preserved.
    target_lane = int(seeded_lead.lane_rank) + 1
    if lane_targets.get(target_lane, 0) <= 0:
        return []
    return [(target_lane, float(seeded_lead.route_s_m), rear_gap_m, front_gap_m)]


def _reserve_preserves_lane_capacity(
    candidates: list[RouteTrafficCandidate],
    lane_targets: dict[int, int],
    windows: list[tuple[int, float, float, float]],
) -> bool:
    if not windows:
        return True
    for lane_rank, target_count in lane_targets.items():
        if target_count <= 0:
            continue
        available = [
            candidate for candidate in candidates
            if candidate.lane_rank == lane_rank
            and not _inside_reserved_passing_window(candidate, windows)
        ]
        if len(available) < int(target_count):
            return False
    return True


def _compact_spacing_floor(profile: ControlledTrafficProfile) -> float:
    key = str(profile.name).lower()
    if key == "light":
        return 9.5
    if key == "medium":
        return 6.5
    return 5.5


def _overflow_spacing_floor(profile: ControlledTrafficProfile) -> float:
    key = str(profile.name).lower()
    if key == "light":
        return 8.0
    if key == "medium":
        return 5.5
    return 4.5


def _nearest_same_lane_gap(
    candidate: RouteTrafficCandidate,
    lane_selected: list[RouteTrafficCandidate],
) -> float:
    if not lane_selected:
        return math.inf
    return min(abs(float(candidate.route_s_m) - float(item.route_s_m)) for item in lane_selected)


def _lane_weight(lane_rank: int, weights: tuple[float, ...]) -> float:
    if lane_rank < len(weights):
        return float(weights[lane_rank])
    return float(weights[-1])


def _too_close_to_selected(
    candidate: RouteTrafficCandidate,
    selected: list[RouteTrafficCandidate],
    *,
    profile: ControlledTrafficProfile,
    lane_spacing_m: dict[int, float] | None = None,
    cross_lane_spacing_m: float | None = None,
) -> bool:
    lane_spacing_m = lane_spacing_m or {}
    minimum_cross_lane_spacing = (
        float(profile.minimum_cross_lane_spacing_m)
        if cross_lane_spacing_m is None
        else max(0.0, float(cross_lane_spacing_m))
    )
    for item in selected:
        same_lane = (
            item.road_id == candidate.road_id
            and item.section_id == candidate.section_id
            and item.lane_rank == candidate.lane_rank
        )
        longitudinal_gap = abs(float(item.route_s_m) - float(candidate.route_s_m))
        minimum_same_lane_spacing = float(lane_spacing_m.get(candidate.lane_rank, profile.minimum_spacing_m))
        if same_lane and longitudinal_gap < minimum_same_lane_spacing:
            return True
        if not same_lane and longitudinal_gap < minimum_cross_lane_spacing:
            return True
        if longitudinal_gap < float(profile.minimum_cross_lane_spacing_m) and _distance_xy(item.transform, candidate.transform) < 2.8:
            return True
    return False


def _inside_reserved_passing_window(
    candidate: RouteTrafficCandidate,
    windows: list[tuple[int, float, float, float]],
) -> bool:
    for lane_rank, center_s, rear_gap_m, front_gap_m in windows:
        if candidate.lane_rank != lane_rank:
            continue
        delta_s = float(candidate.route_s_m) - center_s
        if -float(rear_gap_m) < delta_s < float(front_gap_m):
            return True
    return False


def _before_seeded_lead(
    candidate: RouteTrafficCandidate,
    seeded_lead: RouteTrafficCandidate | None,
) -> bool:
    if seeded_lead is None:
        return False
    if candidate.candidate_index == seeded_lead.candidate_index:
        return False
    if int(candidate.lane_rank) != int(seeded_lead.lane_rank):
        return False
    seed_distance_m = float(seeded_lead.distance_from_ego_m)
    candidate_distance_m = float(candidate.distance_from_ego_m)
    return 0.0 < candidate_distance_m < max(0.0, seed_distance_m - 10.0)


def _before_any_seeded_lead(
    candidate: RouteTrafficCandidate,
    seeded_leads: Iterable[RouteTrafficCandidate | None],
) -> bool:
    return any(_before_seeded_lead(candidate, seeded_lead) for seeded_lead in seeded_leads)


def _route_reference_speed_mps(route: QualifiedRoute) -> float:
    # Reference ego speed for opportunity diagnostics only. The controlled
    # traffic profiles use 75-96% of a clean multi-lane speed limit, so a
    # low development-speed reference would incorrectly report no passing gaps.
    difficulty = str(getattr(route, "difficulty", "")).upper()
    if "HARD" in difficulty:
        return 22.0
    if "MEDIUM" in difficulty:
        return 23.0
    return 24.0


def _mean_speed_by_lane(actors: Iterable[PlannedTrafficActor]) -> dict[str, float]:
    buckets = defaultdict(list)
    for actor in actors:
        buckets[str(actor.lane_rank)].append(float(actor.requested_speed_mps))
    return {
        lane: round(sum(values) / len(values), 3)
        for lane, values in sorted(buckets.items(), key=lambda item: int(item[0]))
        if values
    }


def _write_actor_csv(path: Path, actors: tuple[PlannedTrafficActor, ...]) -> None:
    fields = list(asdict(actors[0]).keys()) if actors else [
        "actor_index",
        "candidate_index",
        "lane_rank",
        "route_s_m",
        "distance_from_ego_m",
        "requested_speed_mps",
        "requested_speed_kph",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for actor in actors:
            writer.writerow(asdict(actor))


def _neighbor_lane(waypoint, direction: str):
    if waypoint is None:
        return None
    return waypoint.get_left_lane() if direction == "left" else waypoint.get_right_lane()


def _same_waypoint_lane(left, right) -> bool:
    return (
        left is not None
        and right is not None
        and getattr(left, "road_id", None) == getattr(right, "road_id", None)
        and getattr(left, "section_id", None) == getattr(right, "section_id", None)
        and getattr(left, "lane_id", None) == getattr(right, "lane_id", None)
    )


def _route_sample_matches_waypoint(sample, waypoint) -> bool:
    if waypoint is None:
        return False
    for attr_name, waypoint_attr in (
        ("road_id", "road_id"),
        ("section_id", "section_id"),
        ("lane_id", "lane_id"),
    ):
        expected = getattr(sample, attr_name, None)
        if expected is None:
            continue
        actual = getattr(waypoint, waypoint_attr, None)
        if actual is not None and int(actual) != int(expected):
            return False
    return True


def _lane_center_offset_plausible(route_transform: TransformSpec, waypoint, lane_rank: int) -> bool:
    location = waypoint.transform.location
    distance_m = math.hypot(float(location.x) - float(route_transform.x), float(location.y) - float(route_transform.y))
    rank = max(0, int(lane_rank))
    lane_width_m = _valid_lane_width_m(getattr(waypoint, "lane_width", None))
    if rank == 0:
        return distance_m <= max(2.2, lane_width_m * 0.65)
    lower_bound_m = max(0.0, (rank - 0.55) * lane_width_m)
    upper_bound_m = (rank + 0.75) * lane_width_m
    return lower_bound_m <= distance_m <= upper_bound_m


def _valid_lane_width_m(value) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 3.6
    if not math.isfinite(numeric) or numeric < 2.5 or numeric > 5.0:
        return 3.6
    return numeric


def _angle_delta_deg(left: float, right: float) -> float:
    delta = (float(left) - float(right) + 180.0) % 360.0 - 180.0
    return delta


def _lane_type_name(waypoint) -> str:
    lane_type = getattr(waypoint, "lane_type", None)
    return str(lane_type).split(".")[-1] if lane_type is not None else ""


def _location_from_spec(spec: TransformSpec):
    return carla.Location(x=float(spec.x), y=float(spec.y), z=float(spec.z))


def _transform_spec_from_waypoint(waypoint) -> TransformSpec:
    transform = waypoint.transform
    location = transform.location
    rotation = transform.rotation
    return TransformSpec(
        x=float(location.x),
        y=float(location.y),
        z=float(location.z),
        pitch=float(rotation.pitch),
        yaw=float(rotation.yaw),
        roll=float(rotation.roll),
    )


def _safe_get_speed_limit(waypoint) -> float | None:
    try:
        return float(waypoint.get_speed_limit())
    except Exception:
        return None


def _valid_speed_limit_kph(value: float | None, default: float) -> float:
    try:
        numeric = float(value)
    except Exception:
        return float(default)
    if not math.isfinite(numeric) or numeric <= 0.0 or numeric > 200.0:
        return float(default)
    return numeric


def _distance_xy(left: TransformSpec, right: TransformSpec) -> float:
    return math.hypot(float(left.x) - float(right.x), float(left.y) - float(right.y))
