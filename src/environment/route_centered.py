"""Route-centered traffic helpers for Phase 2B validation."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import csv
import json
import math

from contracts import (
    ProtectedRegionSpec,
    RouteCenteredConfig,
    RouteCenteredTrafficSummary,
    RouteCorridorCandidate,
    RouteDensityWindowSummary,
    RouteLaneGroup,
    RouteLaneOccupancySummary,
    RouteRelevantDensityResult,
    ReferenceRouteDefinition,
    SpawnSelectionRecord,
    TrafficActorState,
    TrafficRunStatus,
    TransformSpec,
)
from .reports import write_json
from .settings import map_names_match, normalize_map_name, transform_to_spec

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None

try:  # pragma: no cover - plotting is exercised in live use, not unit tests.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional at runtime.
    plt = None


def load_reference_route(route_file: str | Path) -> ReferenceRouteDefinition:
    path = Path(route_file)
    if not path.exists():
        raise FileNotFoundError(f"Route file does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    route_id = str(payload.get("route_id") or path.stem)
    map_name = str(payload.get("map_name") or "")
    start_transform = _parse_transform(payload.get("start_transform"), field_name="start_transform")
    destination_transform = _parse_transform(
        payload.get("destination_transform"),
        field_name="destination_transform",
    )
    sampled_points = payload.get("sampled_route_waypoints") or payload.get("sampled_route_points") or ()
    if not sampled_points:
        sampled_points = (payload.get("start_transform"), payload.get("destination_transform"))
    route_waypoints = tuple(
        _parse_transform(item, field_name="sampled_route_waypoints")
        for item in sampled_points
    )
    return ReferenceRouteDefinition(
        route_id=route_id,
        map_name=map_name,
        start_transform=start_transform,
        destination_transform=destination_transform,
        sampled_route_waypoints=route_waypoints,
    )


def ensure_route_matches_map(route_definition: ReferenceRouteDefinition, requested_map_name: str) -> None:
    if not map_names_match(route_definition.map_name, requested_map_name):
        raise RuntimeError(
            f"Route map mismatch: route file targets {route_definition.map_name}, "
            f"but the requested map is {requested_map_name}."
        )


def build_route_corridor_candidates(
    world_map,
    *,
    route_definition: ReferenceRouteDefinition,
    route_config: RouteCenteredConfig,
    protected_regions: tuple[ProtectedRegionSpec, ...],
) -> tuple[tuple[RouteCorridorCandidate, ...], tuple[SpawnSelectionRecord, ...], tuple[TransformSpec, ...]]:
    sampled_route_points = densify_route_points(
        route_definition.sampled_route_waypoints,
        sampling_interval_m=route_config.route_sampling_interval_m,
    )
    route_length_m = _route_length(sampled_route_points)
    accepted: list[RouteCorridorCandidate] = []
    selection_records: list[SpawnSelectionRecord] = []
    unique_keys: set[tuple[int | None, int | None, int | None, int]] = set()

    for point_index, route_point in enumerate(sampled_route_points):
        route_longitudinal_m = _route_distance_at_index(sampled_route_points, point_index)
        if route_longitudinal_m < route_config.spawn_start_offset_m:
            selection_records.append(
                _selection_record_from_route_point(
                    point_index,
                    route_point,
                    accepted=False,
                    reason="before_spawn_start_offset",
                )
            )
            continue
        if route_length_m - route_longitudinal_m < route_config.spawn_end_offset_m:
            selection_records.append(
                _selection_record_from_route_point(
                    point_index,
                    route_point,
                    accepted=False,
                    reason="inside_spawn_end_offset",
                )
            )
            continue

        base_waypoint = _get_driving_waypoint(world_map, route_point)
        if base_waypoint is None:
            selection_records.append(
                _selection_record_from_route_point(
                    point_index,
                    route_point,
                    accepted=False,
                    reason="route_point_not_on_driving_lane",
                )
            )
            continue

        lane_group_waypoints = collect_route_lane_group_waypoints(
            base_waypoint,
            route_config=route_config,
        )
        if not lane_group_waypoints:
            selection_records.append(
                _selection_record_from_route_point(
                    point_index,
                    route_point,
                    accepted=False,
                    reason="no_usable_same_direction_lanes",
                    road_id=getattr(base_waypoint, "road_id", None),
                    section_id=getattr(base_waypoint, "section_id", None),
                    lane_id=getattr(base_waypoint, "lane_id", None),
                    lane_type=_lane_type_name(base_waypoint),
                    same_direction=True,
                )
            )
            continue

        for lane_group, lane_rank, waypoint in lane_group_waypoints:
            transform_spec = transform_to_spec(getattr(waypoint, "transform", None))
            if transform_spec is None:
                continue
            projected_base_spec = transform_to_spec(getattr(base_waypoint, "transform", None))
            road_id = getattr(waypoint, "road_id", None)
            section_id = getattr(waypoint, "section_id", None)
            lane_id = getattr(waypoint, "lane_id", None)
            same_direction = is_same_direction_lane(base_waypoint, waypoint)
            lane_type = _lane_type_name(waypoint)
            distance_from_route_point_m = _distance_xy(route_point, transform_spec)
            distance_from_projected_route_lane_m = (
                _distance_xy(projected_base_spec, transform_spec)
                if projected_base_spec is not None
                else distance_from_route_point_m
            )
            if distance_from_projected_route_lane_m > float(route_config.corridor_half_width_m):
                selection_records.append(
                    SpawnSelectionRecord(
                        candidate_index=point_index,
                        x=transform_spec.x,
                        y=transform_spec.y,
                        z=transform_spec.z,
                        accepted=False,
                        reason="outside_corridor_half_width",
                        map_name=route_definition.map_name,
                        road_id=road_id,
                        section_id=section_id,
                        lane_id=lane_id,
                        lane_type=lane_type,
                        same_direction=same_direction,
                        lane_group=lane_group.value,
                        lane_rank=lane_rank,
                        route_longitudinal_m=route_longitudinal_m,
                        distance_from_route_point_m=distance_from_route_point_m,
                        distance_from_ego_start_m=route_longitudinal_m,
                    )
                )
                continue

            if route_config.same_direction_only and not same_direction:
                selection_records.append(
                    SpawnSelectionRecord(
                        candidate_index=point_index,
                        x=transform_spec.x,
                        y=transform_spec.y,
                        z=transform_spec.z,
                        accepted=False,
                        reason="opposite_direction_lane",
                        map_name=route_definition.map_name,
                        road_id=road_id,
                        section_id=section_id,
                        lane_id=lane_id,
                        lane_type=lane_type,
                        same_direction=False,
                        lane_group=lane_group.value,
                        lane_rank=lane_rank,
                        route_longitudinal_m=route_longitudinal_m,
                        distance_from_route_point_m=distance_from_route_point_m,
                        distance_from_ego_start_m=route_longitudinal_m,
                    )
                )
                continue

            if route_config.exclude_junction_points and bool(getattr(waypoint, "is_junction", False)):
                selection_records.append(
                    SpawnSelectionRecord(
                        candidate_index=point_index,
                        x=transform_spec.x,
                        y=transform_spec.y,
                        z=transform_spec.z,
                        accepted=False,
                        reason="junction_point_excluded",
                        map_name=route_definition.map_name,
                        road_id=road_id,
                        section_id=section_id,
                        lane_id=lane_id,
                        lane_type=lane_type,
                        same_direction=same_direction,
                        lane_group=lane_group.value,
                        lane_rank=lane_rank,
                        route_longitudinal_m=route_longitudinal_m,
                        distance_from_route_point_m=distance_from_route_point_m,
                        distance_from_ego_start_m=route_longitudinal_m,
                    )
                )
                continue

            if _inside_protected_region(transform_spec, protected_regions):
                selection_records.append(
                    SpawnSelectionRecord(
                        candidate_index=point_index,
                        x=transform_spec.x,
                        y=transform_spec.y,
                        z=transform_spec.z,
                        accepted=False,
                        reason="inside_protected_ego_radius",
                        map_name=route_definition.map_name,
                        road_id=road_id,
                        section_id=section_id,
                        lane_id=lane_id,
                        lane_type=lane_type,
                        same_direction=same_direction,
                        lane_group=lane_group.value,
                        lane_rank=lane_rank,
                        route_longitudinal_m=route_longitudinal_m,
                        distance_from_route_point_m=distance_from_route_point_m,
                        distance_from_ego_start_m=route_longitudinal_m,
                    )
                )
                continue

            dedupe_bucket = int(round(route_longitudinal_m / max(route_config.route_sampling_interval_m, 1.0)))
            dedupe_key = (road_id, section_id, lane_id, dedupe_bucket)
            if dedupe_key in unique_keys:
                selection_records.append(
                    SpawnSelectionRecord(
                        candidate_index=point_index,
                        x=transform_spec.x,
                        y=transform_spec.y,
                        z=transform_spec.z,
                        accepted=False,
                        reason="duplicate_route_lane_candidate",
                        map_name=route_definition.map_name,
                        road_id=road_id,
                        section_id=section_id,
                        lane_id=lane_id,
                        lane_type=lane_type,
                        same_direction=same_direction,
                        lane_group=lane_group.value,
                        lane_rank=lane_rank,
                        route_longitudinal_m=route_longitudinal_m,
                        distance_from_route_point_m=distance_from_route_point_m,
                        distance_from_ego_start_m=route_longitudinal_m,
                    )
                )
                continue

            unique_keys.add(dedupe_key)
            candidate = RouteCorridorCandidate(
                candidate_index=len(accepted),
                map_name=route_definition.map_name,
                transform=transform_spec,
                road_id=road_id,
                section_id=section_id,
                lane_id=lane_id,
                lane_type=lane_type,
                lane_group=lane_group,
                lane_rank=lane_rank,
                same_direction=same_direction,
                route_longitudinal_m=route_longitudinal_m,
                distance_from_route_point_m=distance_from_route_point_m,
                distance_from_ego_start_m=route_longitudinal_m,
            )
            accepted.append(candidate)
            selection_records.append(
                SpawnSelectionRecord(
                    candidate_index=point_index,
                    x=transform_spec.x,
                    y=transform_spec.y,
                    z=transform_spec.z,
                    accepted=True,
                    reason="route_corridor_candidate",
                    map_name=route_definition.map_name,
                    road_id=road_id,
                    section_id=section_id,
                    lane_id=lane_id,
                    lane_type=lane_type,
                    same_direction=same_direction,
                    lane_group=lane_group.value,
                    lane_rank=lane_rank,
                    route_longitudinal_m=route_longitudinal_m,
                    distance_from_route_point_m=distance_from_route_point_m,
                    distance_from_ego_start_m=route_longitudinal_m,
                )
            )

    return tuple(accepted), tuple(selection_records), sampled_route_points


def extend_route_points_with_backward_context(
    world_map,
    route_points: tuple[TransformSpec, ...],
    *,
    backward_distance_m: float,
    sampling_interval_m: float,
) -> tuple[tuple[TransformSpec, ...], float]:
    if world_map is None or not route_points or float(backward_distance_m) <= 0.0:
        return tuple(route_points), 0.0
    start_waypoint = _get_driving_waypoint(world_map, route_points[0])
    if start_waypoint is None:
        return tuple(route_points), 0.0

    step_m = max(float(sampling_interval_m), 1.0)
    prefix_points: list[TransformSpec] = []
    accumulated_distance_m = 0.0
    current_waypoint = start_waypoint
    current_spec = transform_to_spec(getattr(current_waypoint, "transform", None))
    if current_spec is None:
        return tuple(route_points), 0.0

    while accumulated_distance_m < float(backward_distance_m):
        previous_candidates = getattr(current_waypoint, "previous", lambda _step: [])(step_m)
        previous_waypoint = _choose_backward_waypoint(current_waypoint, previous_candidates)
        if previous_waypoint is None:
            break
        previous_spec = transform_to_spec(getattr(previous_waypoint, "transform", None))
        if previous_spec is None:
            break
        segment_distance_m = _distance_xy(previous_spec, current_spec)
        if segment_distance_m <= 0.0:
            break
        prefix_points.append(previous_spec)
        accumulated_distance_m += segment_distance_m
        current_waypoint = previous_waypoint
        current_spec = previous_spec

    prefix_points.reverse()
    if prefix_points and _distance_xy(prefix_points[-1], route_points[0]) < 0.25:
        prefix_points = prefix_points[:-1]
    return tuple(prefix_points) + tuple(route_points), float(accumulated_distance_m)


def collect_route_lane_group_waypoints(base_waypoint, *, route_config: RouteCenteredConfig):
    lane_groups = []
    if route_config.include_ego_lane:
        lane_groups.append((RouteLaneGroup.EGO, 0, base_waypoint))

    left_waypoint = _neighbor_lane(base_waypoint, direction="left")
    if route_config.include_first_left_lane and left_waypoint is not None:
        if not route_config.same_direction_only or is_same_direction_lane(base_waypoint, left_waypoint):
            lane_groups.append((RouteLaneGroup.FIRST_LEFT, 1, left_waypoint))

    second_left_waypoint = _neighbor_lane(left_waypoint, direction="left") if left_waypoint is not None else None
    if route_config.include_second_left_lane and second_left_waypoint is not None:
        if not route_config.same_direction_only or is_same_direction_lane(base_waypoint, second_left_waypoint):
            lane_groups.append((RouteLaneGroup.SECOND_LEFT, 2, second_left_waypoint))

    right_waypoint = _neighbor_lane(base_waypoint, direction="right")
    if route_config.include_right_lane and right_waypoint is not None:
        if not route_config.same_direction_only or is_same_direction_lane(base_waypoint, right_waypoint):
            lane_groups.append((RouteLaneGroup.RIGHT, -1, right_waypoint))
    return tuple(lane_groups)


def is_same_direction_lane(base_waypoint, candidate_waypoint) -> bool:
    base_lane_id = getattr(base_waypoint, "lane_id", None)
    candidate_lane_id = getattr(candidate_waypoint, "lane_id", None)
    if base_lane_id is None or candidate_lane_id is None:
        return True
    if base_lane_id == 0 or candidate_lane_id == 0:
        return True
    return (int(base_lane_id) > 0) == (int(candidate_lane_id) > 0)


def _choose_backward_waypoint(current_waypoint, previous_candidates):
    if not previous_candidates:
        return None
    current_lane_id = getattr(current_waypoint, "lane_id", None)
    current_road_id = getattr(current_waypoint, "road_id", None)
    current_section_id = getattr(current_waypoint, "section_id", None)
    filtered = [
        candidate
        for candidate in previous_candidates
        if _lane_type_name(candidate).lower() == "driving"
        and is_same_direction_lane(current_waypoint, candidate)
    ]
    if not filtered:
        return None
    exact_match = [
        candidate
        for candidate in filtered
        if getattr(candidate, "lane_id", None) == current_lane_id
        and getattr(candidate, "road_id", None) == current_road_id
        and getattr(candidate, "section_id", None) == current_section_id
    ]
    if exact_match:
        return exact_match[0]
    same_lane = [candidate for candidate in filtered if getattr(candidate, "lane_id", None) == current_lane_id]
    if same_lane:
        return same_lane[0]
    return filtered[0]


def densify_route_points(route_points: tuple[TransformSpec, ...], *, sampling_interval_m: float) -> tuple[TransformSpec, ...]:
    if len(route_points) <= 1:
        return tuple(route_points)
    dense = [route_points[0]]
    step = max(float(sampling_interval_m), 0.5)
    for left, right in zip(route_points[:-1], route_points[1:]):
        segment_distance = _distance_xy(left, right)
        if segment_distance <= step:
            dense.append(right)
            continue
        segments = max(1, int(math.ceil(segment_distance / step)))
        for index in range(1, segments + 1):
            alpha = index / float(segments)
            dense.append(
                TransformSpec(
                    x=(1.0 - alpha) * left.x + alpha * right.x,
                    y=(1.0 - alpha) * left.y + alpha * right.y,
                    z=(1.0 - alpha) * left.z + alpha * right.z,
                    pitch=(1.0 - alpha) * left.pitch + alpha * right.pitch,
                    yaw=(1.0 - alpha) * left.yaw + alpha * right.yaw,
                    roll=(1.0 - alpha) * left.roll + alpha * right.roll,
                )
            )
    deduped = []
    for point in dense:
        if deduped and _distance_xy(deduped[-1], point) < 0.25:
            continue
        deduped.append(point)
    return tuple(deduped)


def summarize_route_centered_traffic(
    *,
    latest_sample_rows: tuple[dict, ...],
    route_definition: ReferenceRouteDefinition,
    route_config: RouteCenteredConfig,
    corridor_candidates: tuple[RouteCorridorCandidate, ...],
    sampled_route_points: tuple[TransformSpec, ...],
    profile_name: str,
) -> tuple[RouteCenteredTrafficSummary, tuple[dict, ...]]:
    route_length_m = _route_length(sampled_route_points)
    assignments = _assign_rows_to_route_corridor(latest_sample_rows, corridor_candidates)
    assignment_by_actor = {item["actor_id"]: item for item in assignments}
    available_lane_groups = {candidate.lane_group for candidate in corridor_candidates}
    relevant_rows = [
        row
        for row in latest_sample_rows
        if int(row.get("actor_id", -1)) in assignment_by_actor
    ]
    moving_states = {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
    stopped_states = {
        TrafficActorState.TEMPORARILY_STOPPED,
        TrafficActorState.TRAFFIC_LIGHT_STOP,
        TrafficActorState.JUNCTION_QUEUE,
        TrafficActorState.BLOCKED_BY_VEHICLE,
        TrafficActorState.POSSIBLY_STUCK,
        TrafficActorState.CONFIRMED_STUCK,
    }
    moving_count = sum(1 for row in relevant_rows if row["health_state"] in moving_states)
    stopped_count = sum(1 for row in relevant_rows if row["health_state"] in stopped_states)
    vehicles_per_km = (len(relevant_rows) / max(route_length_m / 1000.0, 1e-6)) if route_length_m > 0.0 else 0.0
    moving_per_km = (moving_count / max(route_length_m / 1000.0, 1e-6)) if route_length_m > 0.0 else 0.0

    lane_summaries = []
    ahead_by_group = {}
    nearest_by_group = {}
    for lane_group, lane_rank in (
        (RouteLaneGroup.EGO, 0),
        (RouteLaneGroup.FIRST_LEFT, 1),
        (RouteLaneGroup.SECOND_LEFT, 2),
        (RouteLaneGroup.RIGHT, -1),
    ):
        lane_rows = [
            row
            for row in relevant_rows
            if assignment_by_actor[int(row["actor_id"])]["lane_group"] == lane_group.value
        ]
        lane_assignments = [
            assignment_by_actor[int(row["actor_id"])]
            for row in lane_rows
            if assignment_by_actor[int(row["actor_id"])]["distance_from_ego_start_m"] >= 0.0
        ]
        vehicles_ahead = len(lane_assignments)
        nearest_ahead = min(
            (item["distance_from_ego_start_m"] for item in lane_assignments),
            default=None,
        )
        ahead_by_group[lane_group] = vehicles_ahead
        nearest_by_group[lane_group] = nearest_ahead
        lane_summaries.append(
            RouteLaneOccupancySummary(
                lane_group=lane_group,
                lane_rank=lane_rank,
                vehicle_count=len(lane_rows),
                moving_count=sum(1 for row in lane_rows if row["health_state"] in moving_states),
                stopped_count=sum(1 for row in lane_rows if row["health_state"] in stopped_states),
                vehicles_ahead_count=vehicles_ahead,
                nearest_ahead_distance_m=nearest_ahead,
            )
        )

    windows = []
    previous_edge = 0.0
    for window_edge in route_config.ahead_distance_windows_m:
        window_rows = [
            row
            for row in relevant_rows
            if previous_edge <= assignment_by_actor[int(row["actor_id"])]["distance_from_ego_start_m"] < window_edge
        ]
        windows.append(
            RouteDensityWindowSummary(
                window_start_m=previous_edge,
                window_end_m=float(window_edge),
                vehicle_count=len(window_rows),
                moving_count=sum(1 for row in window_rows if row["health_state"] in moving_states),
            )
        )
        previous_edge = float(window_edge)

    route_section_length_m = _route_section_length_m(route_config)
    occupied_sections = _occupied_route_sections(
        assignments,
        route_length_m=route_length_m,
        section_length_m=route_section_length_m,
    )
    route_section_count = max(int(math.ceil(route_length_m / max(route_section_length_m, 1.0))), 1)
    route_sections_with_traffic_percentage = 100.0 * len(occupied_sections) / float(route_section_count)
    maximum_empty_route_segment_m = _maximum_empty_route_segment_m(
        occupied_sections=occupied_sections,
        route_length_m=route_length_m,
        section_length_m=route_section_length_m,
    )

    density_result, status, notes = classify_route_relevant_density(
        profile_name=profile_name,
        route_length_m=route_length_m,
        route_corridor_vehicle_count=len(relevant_rows),
        route_corridor_moving_count=moving_count,
        moving_vehicles_per_route_km=moving_per_km,
        vehicles_ahead_in_ego_lane=ahead_by_group.get(RouteLaneGroup.EGO, 0),
        vehicles_ahead_in_first_left_lane=ahead_by_group.get(RouteLaneGroup.FIRST_LEFT, 0),
        maximum_empty_route_segment_m=maximum_empty_route_segment_m,
        route_sections_with_traffic_percentage=route_sections_with_traffic_percentage,
        has_first_left_lane=RouteLaneGroup.FIRST_LEFT in available_lane_groups,
        lane_occupancy=tuple(lane_summaries),
    )

    summary = RouteCenteredTrafficSummary(
        route_id=route_definition.route_id,
        map_name=normalize_map_name(route_definition.map_name),
        status=status,
        route_length_observed_m=route_length_m,
        route_corridor_vehicle_count=len(relevant_rows),
        route_corridor_moving_count=moving_count,
        route_corridor_stopped_count=stopped_count,
        vehicles_per_route_km=vehicles_per_km,
        moving_vehicles_per_route_km=moving_per_km,
        ego_lane_vehicle_count=_lane_vehicle_count(lane_summaries, RouteLaneGroup.EGO),
        first_left_lane_vehicle_count=_lane_vehicle_count(lane_summaries, RouteLaneGroup.FIRST_LEFT),
        second_left_lane_vehicle_count=_lane_vehicle_count(lane_summaries, RouteLaneGroup.SECOND_LEFT),
        right_lane_vehicle_count=_lane_vehicle_count(lane_summaries, RouteLaneGroup.RIGHT),
        vehicles_ahead_in_ego_lane=ahead_by_group.get(RouteLaneGroup.EGO, 0),
        vehicles_ahead_in_first_left_lane=ahead_by_group.get(RouteLaneGroup.FIRST_LEFT, 0),
        vehicles_ahead_in_second_left_lane=ahead_by_group.get(RouteLaneGroup.SECOND_LEFT, 0),
        nearest_ahead_distance_ego_lane=nearest_by_group.get(RouteLaneGroup.EGO),
        nearest_ahead_distance_first_left_lane=nearest_by_group.get(RouteLaneGroup.FIRST_LEFT),
        nearest_ahead_distance_second_left_lane=nearest_by_group.get(RouteLaneGroup.SECOND_LEFT),
        route_sections_with_traffic_percentage=route_sections_with_traffic_percentage,
        maximum_empty_route_segment_m=maximum_empty_route_segment_m,
        route_relevant_density_result=density_result,
        lane_occupancy=tuple(lane_summaries),
        distance_windows=tuple(windows),
        notes=tuple(notes),
    )
    return summary, tuple(assignments)


def classify_route_relevant_density(
    *,
    profile_name: str,
    route_length_m: float,
    route_corridor_vehicle_count: int,
    route_corridor_moving_count: int,
    moving_vehicles_per_route_km: float,
    vehicles_ahead_in_ego_lane: int,
    vehicles_ahead_in_first_left_lane: int,
    maximum_empty_route_segment_m: float,
    route_sections_with_traffic_percentage: float,
    has_first_left_lane: bool,
    lane_occupancy: tuple[RouteLaneOccupancySummary, ...],
) -> tuple[RouteRelevantDensityResult, TrafficRunStatus, tuple[str, ...]]:
    if route_length_m <= 0.0 or route_corridor_vehicle_count <= 0:
        return (
            RouteRelevantDensityResult.NO_ROUTE_CORRIDOR_TRAFFIC,
            TrafficRunStatus.ENVIRONMENT_INVALID,
            ("no route-corridor vehicles were observed in the final validation snapshot",),
        )
    if route_corridor_moving_count <= 0:
        return (
            RouteRelevantDensityResult.NO_ROUTE_CORRIDOR_TRAFFIC,
            TrafficRunStatus.ENVIRONMENT_INVALID,
            ("route-corridor vehicles existed but none were meaningfully moving",),
        )

    thresholds = {
        "light": {"moving_per_km": 4.0, "section_pct": 20.0, "max_empty_m": 190.0, "ahead_total": 1},
        "medium": {"moving_per_km": 8.0, "section_pct": 35.0, "max_empty_m": 170.0, "ahead_total": 2},
        "dense": {"moving_per_km": 14.0, "section_pct": 50.0, "max_empty_m": 170.0, "ahead_total": 3},
    }.get(str(profile_name).lower(), {"moving_per_km": 6.0, "section_pct": 30.0, "max_empty_m": 170.0, "ahead_total": 2})

    ahead_total = int(vehicles_ahead_in_ego_lane) + int(vehicles_ahead_in_first_left_lane)
    if ahead_total < int(thresholds["ahead_total"]):
        return (
            RouteRelevantDensityResult.INSUFFICIENT_AHEAD_ROUTE_TRAFFIC,
            TrafficRunStatus.ENVIRONMENT_INVALID,
            ("too few vehicles were present ahead of the future ego position in the relevant route lanes",),
        )
    if has_first_left_lane and vehicles_ahead_in_first_left_lane <= 0 and str(profile_name).lower() in {"medium", "dense"}:
        return (
            RouteRelevantDensityResult.LANE_COVERAGE_INSUFFICIENT,
            TrafficRunStatus.PARTIAL,
            ("the first left passing lane was available but had no useful ahead-route traffic",),
        )
    if moving_vehicles_per_route_km < float(thresholds["moving_per_km"]):
        return (
            RouteRelevantDensityResult.SPARSE_ROUTE_TRAFFIC,
            TrafficRunStatus.PARTIAL,
            ("moving route-corridor traffic density stayed below the provisional route-length threshold",),
        )
    if route_sections_with_traffic_percentage < float(thresholds["section_pct"]):
        return (
            RouteRelevantDensityResult.SPARSE_ROUTE_TRAFFIC,
            TrafficRunStatus.PARTIAL,
            ("too few route sections were populated by route-centered traffic",),
        )
    if maximum_empty_route_segment_m > float(thresholds["max_empty_m"]):
        return (
            RouteRelevantDensityResult.EXCESSIVE_EMPTY_ROUTE_SEGMENT,
            TrafficRunStatus.PARTIAL,
            ("a long empty segment remained along the route corridor",),
        )
    return (
        RouteRelevantDensityResult.HEALTHY,
        TrafficRunStatus.SUCCESS,
        ("route-centered traffic stayed present in the relevant route lanes",),
    )


def write_route_centered_artifacts(
    *,
    artifact_dir: Path,
    route_definition: ReferenceRouteDefinition,
    route_config: RouteCenteredConfig,
    sampled_route_points: tuple[TransformSpec, ...],
    corridor_candidates: tuple[RouteCorridorCandidate, ...],
    route_summary: RouteCenteredTrafficSummary,
    assignments: tuple[dict, ...],
) -> tuple[str, ...]:
    artifact_paths = []
    artifact_paths.append(write_json(artifact_dir / "reference_route.json", route_definition))
    artifact_paths.append(write_json(artifact_dir / "route_centered_config.json", route_config))
    artifact_paths.append(write_json(artifact_dir / "route_corridor_candidates.json", corridor_candidates))
    artifact_paths.append(write_json(artifact_dir / "route_spawn_distribution.json", assignments))
    artifact_paths.append(write_json(artifact_dir / "route_centered_summary.json", route_summary))

    density_summary_path = artifact_dir / "route_density_summary.csv"
    with density_summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "route_id",
                "map_name",
                "status",
                "route_length_observed_m",
                "route_corridor_vehicle_count",
                "route_corridor_moving_count",
                "route_corridor_stopped_count",
                "vehicles_per_route_km",
                "moving_vehicles_per_route_km",
                "ego_lane_vehicle_count",
                "first_left_lane_vehicle_count",
                "second_left_lane_vehicle_count",
                "vehicles_ahead_in_ego_lane",
                "vehicles_ahead_in_first_left_lane",
                "vehicles_ahead_in_second_left_lane",
                "maximum_empty_route_segment_m",
                "route_sections_with_traffic_percentage",
                "route_relevant_density_result",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "route_id": route_summary.route_id,
                "map_name": route_summary.map_name,
                "status": route_summary.status.value,
                "route_length_observed_m": round(route_summary.route_length_observed_m, 3),
                "route_corridor_vehicle_count": route_summary.route_corridor_vehicle_count,
                "route_corridor_moving_count": route_summary.route_corridor_moving_count,
                "route_corridor_stopped_count": route_summary.route_corridor_stopped_count,
                "vehicles_per_route_km": round(route_summary.vehicles_per_route_km, 3),
                "moving_vehicles_per_route_km": round(route_summary.moving_vehicles_per_route_km, 3),
                "ego_lane_vehicle_count": route_summary.ego_lane_vehicle_count,
                "first_left_lane_vehicle_count": route_summary.first_left_lane_vehicle_count,
                "second_left_lane_vehicle_count": route_summary.second_left_lane_vehicle_count,
                "vehicles_ahead_in_ego_lane": route_summary.vehicles_ahead_in_ego_lane,
                "vehicles_ahead_in_first_left_lane": route_summary.vehicles_ahead_in_first_left_lane,
                "vehicles_ahead_in_second_left_lane": route_summary.vehicles_ahead_in_second_left_lane,
                "maximum_empty_route_segment_m": round(route_summary.maximum_empty_route_segment_m, 3),
                "route_sections_with_traffic_percentage": round(route_summary.route_sections_with_traffic_percentage, 3),
                "route_relevant_density_result": route_summary.route_relevant_density_result.value,
            }
        )
    artifact_paths.append(str(density_summary_path))

    lane_occupancy_path = artifact_dir / "route_lane_occupancy.csv"
    with lane_occupancy_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "lane_group",
                "lane_rank",
                "vehicle_count",
                "moving_count",
                "stopped_count",
                "vehicles_ahead_count",
                "nearest_ahead_distance_m",
            ),
        )
        writer.writeheader()
        for item in route_summary.lane_occupancy:
            writer.writerow(
                {
                    "lane_group": item.lane_group.value,
                    "lane_rank": item.lane_rank,
                    "vehicle_count": item.vehicle_count,
                    "moving_count": item.moving_count,
                    "stopped_count": item.stopped_count,
                    "vehicles_ahead_count": item.vehicles_ahead_count,
                    "nearest_ahead_distance_m": item.nearest_ahead_distance_m,
                }
            )
    artifact_paths.append(str(lane_occupancy_path))

    plot_path = artifact_dir / "route_density_plot.png"
    if plt is not None:
        figure, axis = plt.subplots(figsize=(12, 4))
        axis.plot(
            [0.0, route_summary.route_length_observed_m],
            [0.0, 0.0],
            color="steelblue",
            linewidth=2.0,
            label="route centerline",
        )
        scatter_x = [item["distance_from_ego_start_m"] for item in assignments]
        scatter_y = [item["lane_rank"] for item in assignments]
        colors = ["tab:green" if item["is_moving"] else "tab:red" for item in assignments]
        axis.scatter(scatter_x, scatter_y, c=colors, s=28, alpha=0.8, label="vehicles")
        axis.set_xlabel("Route-relative distance from future ego start (m)")
        axis.set_ylabel("Lane rank")
        axis.set_title(f"Route-centered traffic distribution: {route_definition.route_id}")
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right")
        figure.tight_layout()
        figure.savefig(plot_path, dpi=150)
        plt.close(figure)
        artifact_paths.append(str(plot_path))

    sampled_points_path = artifact_dir / "route_sampled_points.json"
    artifact_paths.append(write_json(sampled_points_path, sampled_route_points))
    return tuple(artifact_paths)


def set_spectator_route_view(world, *, route_definition: ReferenceRouteDefinition, spectator_mode: str) -> bool:
    if spectator_mode in {"off", "", None}:
        return False
    if carla is None:
        return False
    spectator = getattr(world, "get_spectator", lambda: None)()
    if spectator is None:
        return False
    route_points = route_definition.sampled_route_waypoints
    center = route_points[len(route_points) // 2]
    altitude = 90.0 if spectator_mode == "topdown" else 45.0
    rotation = carla.Rotation(pitch=-90.0 if spectator_mode == "topdown" else -60.0, yaw=center.yaw, roll=0.0)
    location = carla.Location(x=center.x, y=center.y, z=center.z + altitude)
    spectator.set_transform(carla.Transform(location, rotation))
    return True


def draw_route_corridor_debug(
    world,
    *,
    route_definition: ReferenceRouteDefinition,
    corridor_candidates: tuple[RouteCorridorCandidate, ...],
    life_time_s: float = 20.0,
) -> int:
    if carla is None or world is None or not hasattr(world, "debug"):
        return 0
    drawn = 0
    debug = world.debug
    route_points = route_definition.sampled_route_waypoints
    for left, right in zip(route_points[:-1], route_points[1:]):
        debug.draw_line(
            carla.Location(x=left.x, y=left.y, z=left.z + 0.4),
            carla.Location(x=right.x, y=right.y, z=right.z + 0.4),
            thickness=0.10,
            color=carla.Color(40, 110, 255),
            life_time=life_time_s,
            persistent_lines=False,
        )
        drawn += 1
    for candidate in corridor_candidates:
        debug.draw_point(
            carla.Location(x=candidate.transform.x, y=candidate.transform.y, z=candidate.transform.z + 0.5),
            size=0.08,
            color=_lane_group_color(candidate.lane_group),
            life_time=life_time_s,
            persistent_lines=False,
        )
        drawn += 1
    debug.draw_string(
        carla.Location(
            x=route_definition.start_transform.x,
            y=route_definition.start_transform.y,
            z=route_definition.start_transform.z + 1.5,
        ),
        "future_ego_start",
        draw_shadow=False,
        color=carla.Color(0, 255, 0),
        life_time=life_time_s,
        persistent_lines=False,
    )
    debug.draw_string(
        carla.Location(
            x=route_definition.destination_transform.x,
            y=route_definition.destination_transform.y,
            z=route_definition.destination_transform.z + 1.5,
        ),
        "route_end",
        draw_shadow=False,
        color=carla.Color(255, 50, 50),
        life_time=life_time_s,
        persistent_lines=False,
    )
    return drawn


def _assign_rows_to_route_corridor(latest_sample_rows: tuple[dict, ...], corridor_candidates: tuple[RouteCorridorCandidate, ...]) -> tuple[dict, ...]:
    candidates_by_lane: dict[tuple[int | None, int | None, int | None], list[RouteCorridorCandidate]] = defaultdict(list)
    for candidate in corridor_candidates:
        key = (candidate.road_id, candidate.section_id, candidate.lane_id)
        candidates_by_lane[key].append(candidate)

    assignments = []
    for row in latest_sample_rows:
        key = (row.get("road_id"), row.get("section_id"), row.get("lane_id"))
        lane_candidates = candidates_by_lane.get(key)
        if not lane_candidates:
            continue
        x = float(row.get("x") or 0.0)
        y = float(row.get("y") or 0.0)
        candidate = min(
            lane_candidates,
            key=lambda item: math.hypot(float(item.transform.x) - x, float(item.transform.y) - y),
        )
        assignments.append(
            {
                "actor_id": int(row["actor_id"]),
                "road_id": row.get("road_id"),
                "section_id": row.get("section_id"),
                "lane_id": row.get("lane_id"),
                "lane_group": candidate.lane_group.value,
                "lane_rank": candidate.lane_rank,
                "route_longitudinal_m": candidate.route_longitudinal_m,
                "distance_from_ego_start_m": max(0.0, candidate.distance_from_ego_start_m),
                "distance_from_route_point_m": candidate.distance_from_route_point_m,
                "speed_mps": float(row.get("speed_mps") or 0.0),
                "health_state": row["health_state"].value if hasattr(row["health_state"], "value") else str(row["health_state"]),
                "is_moving": row["health_state"] in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING},
            }
        )
    return tuple(assignments)


def _occupied_route_sections(
    assignments: tuple[dict, ...],
    *,
    route_length_m: float,
    section_length_m: float,
) -> set[int]:
    occupied = set()
    route_section_count = max(int(math.ceil(route_length_m / max(section_length_m, 1.0))), 1)
    for item in assignments:
        section_index = int(float(item["route_longitudinal_m"]) // max(section_length_m, 1.0))
        occupied.add(min(section_index, max(route_section_count - 1, 0)))
    return occupied


def _maximum_empty_route_segment_m(
    *,
    occupied_sections: set[int],
    route_length_m: float,
    section_length_m: float,
) -> float:
    if route_length_m <= 0.0:
        return 0.0
    if not occupied_sections:
        return max(route_length_m, 0.0)
    route_section_count = max(int(math.ceil(route_length_m / max(section_length_m, 1.0))), 1)
    occupied_distances = [
        min(route_length_m, float(index) * float(section_length_m))
        for index in sorted(occupied_sections)
        if 0 <= int(index) < route_section_count
    ]
    gaps = [occupied_distances[0]]
    gaps.extend(
        max(0.0, right - left)
        for left, right in zip(occupied_distances[:-1], occupied_distances[1:])
    )
    gaps.append(max(0.0, route_length_m - occupied_distances[-1]))
    return max(gaps or [section_length_m])


def _route_section_length_m(route_config: RouteCenteredConfig) -> float:
    return max(
        float(route_config.route_sampling_interval_m) * 3.0,
        float(route_config.corridor_half_width_m) * 2.0,
        20.0,
    )


def _lane_vehicle_count(lane_summaries: tuple[RouteLaneOccupancySummary, ...], lane_group: RouteLaneGroup) -> int:
    for item in lane_summaries:
        if item.lane_group == lane_group:
            return item.vehicle_count
    return 0


def _selection_record_from_route_point(
    candidate_index: int,
    route_point: TransformSpec,
    *,
    accepted: bool,
    reason: str,
    road_id: int | None = None,
    section_id: int | None = None,
    lane_id: int | None = None,
    lane_type: str | None = None,
    same_direction: bool | None = None,
) -> SpawnSelectionRecord:
    return SpawnSelectionRecord(
        candidate_index=candidate_index,
        x=route_point.x,
        y=route_point.y,
        z=route_point.z,
        accepted=accepted,
        reason=reason,
        road_id=road_id,
        section_id=section_id,
        lane_id=lane_id,
        lane_type=lane_type,
        same_direction=same_direction,
    )


def _parse_transform(payload, *, field_name: str) -> TransformSpec:
    if payload is None:
        raise ValueError(f"{field_name} must not be empty.")
    if isinstance(payload, dict):
        return TransformSpec(
            x=float(payload.get("x", 0.0)),
            y=float(payload.get("y", 0.0)),
            z=float(payload.get("z", 0.0)),
            pitch=float(payload.get("pitch", 0.0)),
            yaw=float(payload.get("yaw", 0.0)),
            roll=float(payload.get("roll", 0.0)),
        )
    if isinstance(payload, (list, tuple)) and len(payload) in {3, 6}:
        floats = [float(item) for item in payload]
        if len(floats) == 3:
            floats.extend([0.0, 0.0, 0.0])
        return TransformSpec(*floats)
    raise ValueError(f"{field_name} must be a transform object or coordinate list.")


def _route_length(route_points: tuple[TransformSpec, ...]) -> float:
    if len(route_points) <= 1:
        return 0.0
    return sum(_distance_xy(left, right) for left, right in zip(route_points[:-1], route_points[1:]))


def _route_distance_at_index(route_points: tuple[TransformSpec, ...], point_index: int) -> float:
    if point_index <= 0:
        return 0.0
    return sum(_distance_xy(left, right) for left, right in zip(route_points[:point_index], route_points[1 : point_index + 1]))


def _get_driving_waypoint(world_map, transform_spec: TransformSpec):
    if world_map is None:
        return None
    location = _to_location(transform_spec)
    try:
        lane_type = carla.LaneType.Driving if carla is not None else None
        if lane_type is not None:
            return world_map.get_waypoint(location, project_to_road=True, lane_type=lane_type)
        return world_map.get_waypoint(location, project_to_road=True)
    except Exception:
        return None


def _neighbor_lane(waypoint, *, direction: str):
    if waypoint is None:
        return None
    getter = getattr(waypoint, "get_left_lane" if direction == "left" else "get_right_lane", None)
    if getter is None:
        return None
    try:
        neighbor = getter()
    except Exception:
        return None
    if neighbor is None:
        return None
    if _lane_type_name(neighbor).lower() != "driving":
        return None
    return neighbor


def _lane_type_name(waypoint) -> str:
    lane_type = getattr(waypoint, "lane_type", None)
    if lane_type is None:
        return "unknown"
    return getattr(lane_type, "name", str(lane_type))


def _inside_protected_region(transform: TransformSpec, regions: tuple[ProtectedRegionSpec, ...]) -> bool:
    for region in regions:
        if _distance_xy(transform, region.center) < float(region.radius_m):
            return True
    return False


def _distance_xy(left: TransformSpec, right: TransformSpec) -> float:
    return math.hypot(float(left.x) - float(right.x), float(left.y) - float(right.y))


def _to_location(transform: TransformSpec):
    if carla is None:
        return None
    return carla.Location(x=float(transform.x), y=float(transform.y), z=float(transform.z))


def _lane_group_color(lane_group: RouteLaneGroup):
    if carla is None:
        return None
    mapping = {
        RouteLaneGroup.EGO: carla.Color(40, 110, 255),
        RouteLaneGroup.FIRST_LEFT: carla.Color(160, 80, 255),
        RouteLaneGroup.SECOND_LEFT: carla.Color(220, 120, 255),
        RouteLaneGroup.RIGHT: carla.Color(80, 180, 255),
    }
    return mapping.get(lane_group, carla.Color(180, 180, 180))
