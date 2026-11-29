"""Pure route-topology analysis helpers for Phase 3."""
from __future__ import annotations

import math

from contracts import (
    OvertakingCorridorSegment,
    RoutePlan,
    RouteRegionSegment,
    RouteSamplingQualityStatus,
    RouteValidationConfig,
    RouteTopologyEvent,
    RouteTopologyEventType,
    RouteWaypointSample,
    TransformSpec,
)

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


def map_name_aliases(map_name: str) -> tuple[str, ...]:
    token = str(map_name or "").strip().replace("\\", "/").split("/")[-1]
    if not token:
        return ()
    aliases = [token.lower()]
    if token.lower().endswith("_opt"):
        aliases.append(token[:-4].lower())
    else:
        aliases.append(f"{token}_Opt".lower())
    return tuple(dict.fromkeys(aliases))


def map_names_match(left: str, right: str) -> bool:
    return bool(set(map_name_aliases(left)).intersection(map_name_aliases(right)))


def project_route_waypoints(world_map, route_plan: RoutePlan):
    projected = []
    for transform in route_plan.sampled_waypoints:
        projected.append(world_map.get_waypoint(_to_location(transform), project_to_road=True))
    return tuple(projected)


def lane_direction_sign(lane_id) -> int:
    lane_id = int(lane_id or 0)
    if lane_id > 0:
        return 1
    if lane_id < 0:
        return -1
    return 0


def is_same_direction_lane(base_waypoint, candidate_waypoint) -> bool:
    base_sign = lane_direction_sign(getattr(base_waypoint, "lane_id", 0))
    candidate_sign = lane_direction_sign(getattr(candidate_waypoint, "lane_id", 0))
    return base_sign == 0 or candidate_sign == 0 or base_sign == candidate_sign


def count_same_direction_lanes(waypoint, *, direction: str) -> int:
    count = 0
    current = waypoint
    while current is not None:
        getter = getattr(current, "get_left_lane" if direction == "left" else "get_right_lane", None)
        if getter is None:
            break
        try:
            neighbor = getter()
        except Exception:
            break
        if neighbor is None:
            break
        if _lane_type_name(neighbor).lower() != "driving":
            break
        if not is_same_direction_lane(waypoint, neighbor):
            break
        count += 1
        current = neighbor
    return count


def compute_lane_rank(waypoint) -> int | None:
    if waypoint is None:
        return None
    return count_same_direction_lanes(waypoint, direction="right")


def build_route_waypoint_samples(world_map, route_plan: RoutePlan, config: RouteValidationConfig | None = None):
    config = config or RouteValidationConfig()
    projected = project_route_waypoints(world_map, route_plan)
    samples = []
    previous_yaw = None
    distance_m = 0.0
    previous_transform = None
    for index, (transform, waypoint) in enumerate(zip(route_plan.sampled_waypoints, projected)):
        sample_spacing_m = 0.0
        if previous_transform is not None:
            sample_spacing_m = distance_xy(previous_transform, transform)
            distance_m += sample_spacing_m
        yaw = float(getattr(getattr(getattr(waypoint, "transform", None), "rotation", None), "yaw", transform.yaw))
        curvature_step_deg = 0.0 if previous_yaw is None else abs(normalized_yaw_delta_deg(yaw, previous_yaw))
        previous_yaw = yaw
        previous_transform = transform
        left_count = count_same_direction_lanes(waypoint, direction="left") if waypoint is not None else 0
        right_count = count_same_direction_lanes(waypoint, direction="right") if waypoint is not None else 0
        samples.append(
            RouteWaypointSample(
                index=index,
                distance_m=round(distance_m, 3),
                transform=transform,
                road_id=getattr(waypoint, "road_id", None),
                section_id=getattr(waypoint, "section_id", None),
                lane_id=getattr(waypoint, "lane_id", None),
                lane_rank=compute_lane_rank(waypoint),
                same_direction_lane_count=1 + left_count + right_count if waypoint is not None else 0,
                left_same_direction_lane_count=left_count,
                right_same_direction_lane_count=right_count,
                is_junction=bool(getattr(waypoint, "is_junction", False)) if waypoint is not None else False,
                has_traffic_light=waypoint_has_traffic_light(waypoint),
                yaw_deg=round(yaw, 3),
                sample_spacing_m=round(sample_spacing_m, 3),
                curvature_step_deg=round(curvature_step_deg, 3),
            )
        )
    return attach_curvature_profile(tuple(samples), config=config)


def attach_curvature_profile(samples: tuple[RouteWaypointSample, ...], *, config: RouteValidationConfig):
    if not samples:
        return ()
    unwrapped_yaws = unwrap_yaws([float(sample.yaw_deg) for sample in samples])
    raw_curvatures = []
    for index, sample in enumerate(samples):
        left_index, right_index = _curvature_window_indices(samples, index, config=config)
        travelled_distance = float(samples[right_index].distance_m) - float(samples[left_index].distance_m)
        if travelled_distance < float(config.curvature_min_distance_m):
            raw_curvatures.append(0.0)
            continue
        delta_yaw = unwrapped_yaws[right_index] - unwrapped_yaws[left_index]
        if abs(delta_yaw) < float(config.heading_noise_threshold_deg):
            raw_curvatures.append(0.0)
            continue
        raw_curvatures.append(abs(delta_yaw) / max(travelled_distance, 1e-6))
    smoothed_curvatures = moving_average(raw_curvatures, int(config.curvature_smoothing_samples))
    return tuple(
        RouteWaypointSample(
            index=sample.index,
            distance_m=sample.distance_m,
            transform=sample.transform,
            road_id=sample.road_id,
            section_id=sample.section_id,
            lane_id=sample.lane_id,
            lane_rank=sample.lane_rank,
            same_direction_lane_count=sample.same_direction_lane_count,
            left_same_direction_lane_count=sample.left_same_direction_lane_count,
            right_same_direction_lane_count=sample.right_same_direction_lane_count,
            is_junction=sample.is_junction,
            has_traffic_light=sample.has_traffic_light,
            yaw_deg=sample.yaw_deg,
            sample_spacing_m=sample.sample_spacing_m,
            curvature_step_deg=sample.curvature_step_deg,
            raw_curvature=round(float(raw_curvatures[index]), 6),
            smoothed_curvature=round(float(smoothed_curvatures[index]), 6),
        )
        for index, sample in enumerate(samples)
    )


def analyze_route_segments(samples: tuple[RouteWaypointSample, ...], config: RouteValidationConfig):
    junction_regions = _expand_regions(
        samples,
        _build_regions_from_predicate(samples, lambda sample: bool(sample.is_junction), segment_type="JUNCTION_REGION"),
        buffer_m=float(config.junction_buffer_m),
        segment_type="JUNCTION_REGION",
    )
    traffic_light_regions = _expand_regions(
        samples,
        _build_regions_from_predicate(samples, lambda sample: bool(sample.has_traffic_light), segment_type="TRAFFIC_LIGHT_REGION"),
        buffer_m=float(config.traffic_light_buffer_m),
        segment_type="TRAFFIC_LIGHT_REGION",
    )
    curve_regions = _build_regions_from_predicate(
        samples,
        lambda sample: float(sample.smoothed_curvature) >= float(config.local_curve_exclusion_threshold_deg_per_m),
        segment_type="CURVE_REGION",
    )
    lane_ending_regions = _build_lane_ending_regions(samples, config=config)
    merge_split_regions = _build_merge_split_regions(samples, config=config)
    topology_events = _build_topology_events(
        samples,
        junction_regions=junction_regions,
        traffic_light_regions=traffic_light_regions,
        curve_regions=curve_regions,
        lane_ending_regions=lane_ending_regions,
        merge_split_regions=merge_split_regions,
    )
    corridors, no_overtake_segments = _build_corridors_and_no_overtake(
        samples,
        config=config,
        junction_regions=junction_regions,
        traffic_light_regions=traffic_light_regions,
        curve_regions=curve_regions,
        lane_ending_regions=lane_ending_regions,
        merge_split_regions=merge_split_regions,
    )
    return {
        "overtaking_corridors": tuple(corridors),
        "no_overtake_segments": tuple(no_overtake_segments),
        "junction_regions": tuple(junction_regions),
        "traffic_light_regions": tuple(traffic_light_regions),
        "curve_regions": tuple(curve_regions),
        "lane_ending_regions": tuple(lane_ending_regions),
        "merge_split_regions": tuple(merge_split_regions),
        "topology_events": tuple(topology_events),
    }


def build_overtaking_corridors(samples: tuple[RouteWaypointSample, ...], config: RouteValidationConfig):
    return analyze_route_segments(samples, config)["overtaking_corridors"]


def determine_road_type(samples: tuple[RouteWaypointSample, ...]) -> str:
    if not samples:
        return "unknown"
    max_lane_count = max(int(sample.same_direction_lane_count) for sample in samples)
    signs = {lane_direction_sign(sample.lane_id) for sample in samples if sample.lane_id is not None}
    if max_lane_count >= 2 and len(signs) <= 1:
        return "multi_lane_same_direction"
    if max_lane_count == 1 and len(signs) <= 1:
        return "single_lane_same_direction"
    if len(signs) > 1:
        return "mixed_direction_topology"
    return "mixed_topology"


def lane_direction_consistent(samples: tuple[RouteWaypointSample, ...]) -> bool:
    signs = {lane_direction_sign(sample.lane_id) for sample in samples if sample.lane_id is not None}
    return len(signs) <= 1


def lane_rank_continuity(samples: tuple[RouteWaypointSample, ...], *, max_jump: int) -> tuple[bool, int]:
    discontinuities = 0
    previous_rank = None
    for sample in samples:
        if sample.lane_rank is None:
            discontinuities += 1
            continue
        if previous_rank is not None and abs(int(sample.lane_rank) - int(previous_rank)) > int(max_jump):
            discontinuities += 1
        previous_rank = sample.lane_rank
    return discontinuities == 0, discontinuities


def lane_count_transitions(samples: tuple[RouteWaypointSample, ...]) -> tuple[int, int, int]:
    lane_disappearance_count = 0
    lane_reduction_count = 0
    split_count = 0
    previous = None
    for sample in samples:
        current = int(sample.same_direction_lane_count)
        if previous is not None:
            if current < previous:
                lane_disappearance_count += previous - current
                lane_reduction_count += 1
            elif current > previous:
                split_count += 1
        previous = current
    return lane_disappearance_count, lane_reduction_count, split_count


def first_feature_distance(samples: tuple[RouteWaypointSample, ...], *, predicate) -> float | None:
    for sample in samples:
        if predicate(sample):
            return float(sample.distance_m)
    return None


def feature_segment_count(samples: tuple[RouteWaypointSample, ...], *, predicate) -> int:
    count = 0
    active = False
    for sample in samples:
        matches = bool(predicate(sample))
        if matches and not active:
            count += 1
        active = matches
    return count


def curvature_metrics(samples: tuple[RouteWaypointSample, ...]) -> tuple[float, float]:
    total = sum(abs(float(sample.curvature_step_deg)) for sample in samples)
    maximum = max((abs(float(sample.curvature_step_deg)) for sample in samples), default=0.0)
    return round(total, 3), round(maximum, 3)


def curvature_summary(samples: tuple[RouteWaypointSample, ...]):
    if not samples:
        return {
            "raw_max": 0.0,
            "smoothed_max": 0.0,
            "mean": 0.0,
            "p95": 0.0,
            "straight_pct": 0.0,
            "gentle_pct": 0.0,
            "moderate_pct": 0.0,
            "sharp_pct": 0.0,
        }
    raw_values = [float(sample.raw_curvature) for sample in samples]
    smoothed_values = [float(sample.smoothed_curvature) for sample in samples]
    total_count = max(len(smoothed_values), 1)
    straight = sum(1 for value in smoothed_values if value < 0.25)
    gentle = sum(1 for value in smoothed_values if 0.25 <= value < 1.0)
    moderate = sum(1 for value in smoothed_values if 1.0 <= value < 2.5)
    sharp = sum(1 for value in smoothed_values if value >= 2.5)
    return {
        "raw_max": round(max(raw_values, default=0.0), 6),
        "smoothed_max": round(max(smoothed_values, default=0.0), 6),
        "mean": round(sum(smoothed_values) / total_count, 6),
        "p95": round(percentile(smoothed_values, 95.0), 6),
        "straight_pct": round(100.0 * straight / total_count, 3),
        "gentle_pct": round(100.0 * gentle / total_count, 3),
        "moderate_pct": round(100.0 * moderate / total_count, 3),
        "sharp_pct": round(100.0 * sharp / total_count, 3),
    }


def spacing_summary(samples: tuple[RouteWaypointSample, ...]):
    spacings = [float(sample.sample_spacing_m) for sample in samples[1:]]
    if not spacings:
        return {"average": 0.0, "maximum": 0.0, "minimum": 0.0}
    return {
        "average": round(sum(spacings) / len(spacings), 3),
        "maximum": round(max(spacings), 3),
        "minimum": round(min(spacings), 3),
    }


def sampling_quality_status(route_plan: RoutePlan, samples: tuple[RouteWaypointSample, ...], config: RouteValidationConfig) -> RouteSamplingQualityStatus:
    if int(route_plan.densification_failures) > 0:
        return RouteSamplingQualityStatus.FAILED
    spacing = spacing_summary(samples)
    maximum_spacing = float(spacing["maximum"])
    average_spacing = float(spacing["average"])
    target = float(config.edge_sampling_interval_m)
    if maximum_spacing <= target * 1.35 and average_spacing <= target * 1.15:
        return RouteSamplingQualityStatus.GOOD
    if maximum_spacing <= target * 2.0 and average_spacing <= target * 1.5:
        return RouteSamplingQualityStatus.ACCEPTABLE
    if maximum_spacing <= target * 3.5:
        return RouteSamplingQualityStatus.POOR
    return RouteSamplingQualityStatus.FAILED


def _build_corridors_and_no_overtake(
    samples: tuple[RouteWaypointSample, ...],
    *,
    config: RouteValidationConfig,
    junction_regions,
    traffic_light_regions,
    curve_regions,
    lane_ending_regions,
    merge_split_regions,
):
    if not samples:
        return (), ()
    region_sets = (
        ("junction_zone", junction_regions),
        ("traffic_light_zone", traffic_light_regions),
        ("curve_zone", curve_regions),
        ("lane_ending_zone", lane_ending_regions),
        ("merge_split_zone", merge_split_regions),
    )
    corridors = []
    no_overtake_segments = []
    active_type = None
    active_start_index = 0
    active_reason_key = ()
    active_minimum_lane_count = None

    def _emit_active(end_index: int):
        nonlocal active_type, active_start_index, active_reason_key, active_minimum_lane_count
        if active_type is None:
            return
        start_sample = samples[active_start_index]
        end_sample = samples[end_index]
        start_distance = float(start_sample.distance_m)
        end_distance = float(end_sample.distance_m)
        length_m = round(max(0.0, end_distance - start_distance), 3)
        if active_type == "corridor":
            if length_m >= float(config.min_overtaking_corridor_m):
                corridors.append(
                    OvertakingCorridorSegment(
                        start_distance_m=start_distance,
                        end_distance_m=end_distance,
                        length_m=length_m,
                        minimum_lane_count=max(1, int(active_minimum_lane_count or start_sample.same_direction_lane_count)),
                        traffic_light_free=True,
                        junction_free=True,
                    )
                )
            else:
                no_overtake_segments.append(
                    RouteRegionSegment(
                        segment_type="SHORT_CORRIDOR_WINDOW",
                        start_distance_m=start_distance,
                        end_distance_m=end_distance,
                        length_m=length_m,
                        start_index=int(active_start_index),
                        end_index=int(end_index),
                        note="short_valid_window",
                    )
                )
        else:
            no_overtake_segments.append(
                RouteRegionSegment(
                    segment_type="NO_OVERTAKE_REGION",
                    start_distance_m=start_distance,
                    end_distance_m=end_distance,
                    length_m=length_m,
                    start_index=int(active_start_index),
                    end_index=int(end_index),
                    note=";".join(active_reason_key),
                )
            )
        active_type = None
        active_start_index = 0
        active_reason_key = ()
        active_minimum_lane_count = None

    for index, sample in enumerate(samples):
        reasons = []
        if int(sample.same_direction_lane_count) < int(config.minimum_lane_count_for_corridor):
            reasons.append("insufficient_lane_count")
        if int(sample.left_same_direction_lane_count) < int(config.minimum_start_left_lanes):
            reasons.append("left_lane_unavailable")
        for reason_name, regions in region_sets:
            if _distance_in_regions(float(sample.distance_m), regions):
                reasons.append(reason_name)
        remaining_distance = float(samples[-1].distance_m) - float(sample.distance_m)
        if remaining_distance < float(config.minimum_route_tail_after_corridor_m):
            reasons.append("insufficient_remaining_distance")
        valid_for_overtake = not reasons
        reason_key = tuple(sorted(set(reasons)))
        if active_type is None:
            active_type = "corridor" if valid_for_overtake else "blocked"
            active_start_index = index
            active_reason_key = reason_key
            active_minimum_lane_count = int(sample.same_direction_lane_count)
            continue
        if active_type == "corridor" and valid_for_overtake:
            active_minimum_lane_count = min(int(active_minimum_lane_count), int(sample.same_direction_lane_count))
            continue
        if active_type == "blocked" and not valid_for_overtake and active_reason_key == reason_key:
            continue
        _emit_active(index - 1)
        active_type = "corridor" if valid_for_overtake else "blocked"
        active_start_index = index
        active_reason_key = reason_key
        active_minimum_lane_count = int(sample.same_direction_lane_count)
    _emit_active(len(samples) - 1)
    return tuple(corridors), _merge_region_segments(no_overtake_segments)


def _build_regions_from_predicate(samples, predicate, *, segment_type: str, note: str = ""):
    regions = []
    start_index = None
    for index, sample in enumerate(samples):
        if predicate(sample):
            if start_index is None:
                start_index = index
            continue
        if start_index is not None:
            regions.append(_make_region_segment(samples, start_index, index - 1, segment_type=segment_type, note=note))
            start_index = None
    if start_index is not None:
        regions.append(_make_region_segment(samples, start_index, len(samples) - 1, segment_type=segment_type, note=note))
    return tuple(regions)


def _expand_regions(samples, regions, *, buffer_m: float, segment_type: str):
    expanded = []
    for region in regions:
        start_index, end_index = _expand_region_indices(
            samples,
            region.start_index,
            region.end_index,
            buffer_m=float(buffer_m),
        )
        expanded.append(
            _make_region_segment(
                samples,
                start_index,
                end_index,
                segment_type=segment_type,
                note=region.note,
            )
        )
    return _merge_region_segments(expanded)


def _build_lane_ending_regions(samples, *, config: RouteValidationConfig):
    regions = []
    for index in range(1, len(samples)):
        previous = samples[index - 1]
        current = samples[index]
        if int(current.left_same_direction_lane_count) < int(previous.left_same_direction_lane_count):
            start_index, end_index = _expand_region_indices(
                samples,
                max(0, index - 1),
                index,
                buffer_m=float(config.lane_ending_exclusion_buffer_m),
            )
            regions.append(
                _make_region_segment(
                    samples,
                    start_index,
                    end_index,
                    segment_type="LANE_ENDING_REGION",
                    note="left_lane_disappears",
                )
            )
    return _merge_region_segments(regions)


def _build_merge_split_regions(samples, *, config: RouteValidationConfig):
    regions = []
    for index in range(1, len(samples)):
        previous = samples[index - 1]
        current = samples[index]
        if int(current.same_direction_lane_count) == int(previous.same_direction_lane_count):
            continue
        region_type = "MERGE_SPLIT_REGION"
        note = "lane_reduction" if int(current.same_direction_lane_count) < int(previous.same_direction_lane_count) else "lane_split"
        start_index = max(0, index - 1)
        end_index = index
        if note == "lane_reduction":
            start_index = index
        if note == "lane_split":
            # Once the additional lane is available again, let the next sample
            # reopen corridor eligibility instead of suppressing the recovered lane.
            end_index = max(start_index, index - 1)
        start_index, end_index = _expand_region_indices(
            samples,
            start_index,
            end_index,
            buffer_m=float(config.merge_split_exclusion_buffer_m),
        )
        regions.append(
            _make_region_segment(
                samples,
                start_index,
                end_index,
                segment_type=region_type,
                note=note,
            )
        )
    return _merge_region_segments(regions)


def _build_topology_events(
    samples,
    *,
    junction_regions,
    traffic_light_regions,
    curve_regions,
    lane_ending_regions,
    merge_split_regions,
):
    events = []
    for index in range(1, len(samples)):
        previous = samples[index - 1]
        current = samples[index]
        if previous.road_id != current.road_id:
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.ROAD_CHANGE, note=f"{previous.road_id}->{current.road_id}"))
        if previous.section_id != current.section_id:
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.SECTION_CHANGE, note=f"{previous.section_id}->{current.section_id}"))
        if previous.lane_id != current.lane_id:
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.RAW_LANE_ID_CHANGE, note=f"{previous.lane_id}->{current.lane_id}"))
        if previous.lane_rank != current.lane_rank:
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.LANE_RANK_CHANGE, note=f"{previous.lane_rank}->{current.lane_rank}"))
        if int(previous.left_same_direction_lane_count) == 0 and int(current.left_same_direction_lane_count) > 0:
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.LEFT_LANE_APPEARS))
        if int(previous.left_same_direction_lane_count) > int(current.left_same_direction_lane_count):
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.LEFT_LANE_DISAPPEARS))
        if int(previous.same_direction_lane_count) > int(current.same_direction_lane_count):
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.LANE_REDUCTION))
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.MERGE))
        elif int(previous.same_direction_lane_count) < int(current.same_direction_lane_count):
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.SPLIT))
        if not bool(previous.is_junction) and bool(current.is_junction):
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.JUNCTION_ENTRY))
        if bool(previous.is_junction) and not bool(current.is_junction):
            events.append(_make_topology_event(samples, index - 1, index, RouteTopologyEventType.JUNCTION_EXIT))
    for region in traffic_light_regions:
        events.append(_make_topology_event(samples, region.start_index, region.end_index, RouteTopologyEventType.TRAFFIC_LIGHT_ZONE, note=region.note))
    for region in curve_regions:
        events.append(_make_topology_event(samples, region.start_index, region.end_index, RouteTopologyEventType.CURVE_ENTRY, note=region.note))
        events.append(_make_topology_event(samples, region.end_index, region.end_index, RouteTopologyEventType.CURVE_EXIT, note=region.note))
    return tuple(events)


def _make_region_segment(samples, start_index: int, end_index: int, *, segment_type: str, note: str = ""):
    start_sample = samples[start_index]
    end_sample = samples[end_index]
    return RouteRegionSegment(
        segment_type=segment_type,
        start_distance_m=float(start_sample.distance_m),
        end_distance_m=float(end_sample.distance_m),
        length_m=round(max(0.0, float(end_sample.distance_m) - float(start_sample.distance_m)), 3),
        start_index=int(start_index),
        end_index=int(end_index),
        note=str(note or ""),
    )


def _merge_region_segments(regions):
    if not regions:
        return ()
    ordered = sorted(regions, key=lambda region: (region.segment_type, region.note, region.start_distance_m, region.end_distance_m))
    merged = [ordered[0]]
    for region in ordered[1:]:
        previous = merged[-1]
        if (
            previous.segment_type == region.segment_type
            and previous.note == region.note
            and float(region.start_distance_m) <= float(previous.end_distance_m) + 1e-6
        ):
            merged[-1] = RouteRegionSegment(
                segment_type=previous.segment_type,
                start_distance_m=float(previous.start_distance_m),
                end_distance_m=max(float(previous.end_distance_m), float(region.end_distance_m)),
                length_m=round(max(0.0, max(float(previous.end_distance_m), float(region.end_distance_m)) - float(previous.start_distance_m)), 3),
                start_index=min(int(previous.start_index), int(region.start_index)),
                end_index=max(int(previous.end_index), int(region.end_index)),
                note=previous.note,
            )
            continue
        merged.append(region)
    return tuple(merged)


def _expand_region_indices(samples, start_index: int, end_index: int, *, buffer_m: float):
    start_distance = max(0.0, float(samples[start_index].distance_m) - float(buffer_m))
    end_distance = min(float(samples[-1].distance_m), float(samples[end_index].distance_m) + float(buffer_m))
    expanded_start = start_index
    expanded_end = end_index
    while expanded_start > 0 and float(samples[expanded_start - 1].distance_m) >= start_distance:
        expanded_start -= 1
    while expanded_end < len(samples) - 1 and float(samples[expanded_end + 1].distance_m) <= end_distance:
        expanded_end += 1
    return expanded_start, expanded_end


def _distance_in_regions(distance_m: float, regions) -> bool:
    for region in regions:
        if float(region.start_distance_m) <= float(distance_m) <= float(region.end_distance_m):
            return True
    return False


def _make_topology_event(samples, start_index: int, end_index: int, event_type: RouteTopologyEventType, note: str = ""):
    start_sample = samples[start_index]
    end_sample = samples[end_index]
    return RouteTopologyEvent(
        event_type=event_type.value,
        start_distance_m=float(start_sample.distance_m),
        end_distance_m=float(end_sample.distance_m),
        start_index=int(start_index),
        end_index=int(end_index),
        road_id=end_sample.road_id,
        section_id=end_sample.section_id,
        lane_id=end_sample.lane_id,
        note=str(note or ""),
    )


def distance_xy(left: TransformSpec, right: TransformSpec) -> float:
    return math.hypot(float(left.x) - float(right.x), float(left.y) - float(right.y))


def normalized_yaw_delta_deg(current_yaw_deg: float, previous_yaw_deg: float) -> float:
    delta = float(current_yaw_deg) - float(previous_yaw_deg)
    while delta > 180.0:
        delta -= 360.0
    while delta < -180.0:
        delta += 360.0
    return delta


def unwrap_yaws(yaws_deg):
    if not yaws_deg:
        return []
    values = [float(yaws_deg[0])]
    for yaw in yaws_deg[1:]:
        values.append(values[-1] + normalized_yaw_delta_deg(float(yaw), values[-1]))
    return values


def moving_average(values, window_size: int):
    if not values:
        return []
    window_size = max(int(window_size), 1)
    smoothed = []
    radius = window_size // 2
    for index in range(len(values)):
        left = max(0, index - radius)
        right = min(len(values), index + radius + 1)
        chunk = values[left:right]
        smoothed.append(sum(chunk) / max(len(chunk), 1))
    return smoothed


def percentile(values, pct: float):
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * float(pct) / 100.0
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def waypoint_has_traffic_light(waypoint, detection_distance_m: float = 30.0) -> bool:
    if waypoint is None:
        return False
    getter = getattr(waypoint, "get_landmarks", None)
    landmarks = ()
    if getter is not None:
        try:
            landmarks = getter(float(detection_distance_m), True)
        except TypeError:
            try:
                landmarks = getter(float(detection_distance_m))
            except Exception:
                landmarks = ()
        except Exception:
            landmarks = ()
    for landmark in landmarks or ():
        if landmark_is_traffic_light(landmark):
            return True
    return False


def landmark_is_traffic_light(landmark) -> bool:
    values = [
        str(getattr(landmark, "type", "")).lower(),
        str(getattr(landmark, "name", "")).lower(),
        str(getattr(landmark, "id", "")).lower(),
    ]
    return any(token in value for value in values for token in ("trafficlight", "traffic_light", "signal"))


def _curvature_window_indices(samples: tuple[RouteWaypointSample, ...], index: int, *, config: RouteValidationConfig):
    current_distance = float(samples[index].distance_m)
    left_target = current_distance - float(config.curvature_window_m) / 2.0
    right_target = current_distance + float(config.curvature_window_m) / 2.0
    left_index = index
    right_index = index
    while left_index > 0 and float(samples[left_index].distance_m) > left_target:
        left_index -= 1
    while right_index < len(samples) - 1 and float(samples[right_index].distance_m) < right_target:
        right_index += 1
    if float(samples[right_index].distance_m) - float(samples[left_index].distance_m) < float(config.curvature_min_distance_m):
        left_index = max(0, index - 1)
        right_index = min(len(samples) - 1, index + 1)
    return left_index, right_index


def _lane_type_name(waypoint) -> str:
    lane_type = getattr(waypoint, "lane_type", None)
    return getattr(lane_type, "name", str(lane_type or "unknown"))


def _to_location(transform: TransformSpec):
    if carla is not None:
        return carla.Location(x=float(transform.x), y=float(transform.y), z=float(transform.z))

    class _Location:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    return _Location(float(transform.x), float(transform.y), float(transform.z))
