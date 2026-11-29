"""Generic route qualification for Phase 3."""
from __future__ import annotations

from pathlib import Path
import json

from contracts import (
    QualifiedRoute,
    RouteDefinition,
    RouteDifficulty,
    RoutePrimaryFailure,
    RoutePlan,
    RouteSamplingQualityStatus,
    RouteUsageCategory,
    RouteValidationConfig,
    RouteValidationIssue,
    RouteValidationMetrics,
    RouteValidationStatus,
    TransformSpec,
)
from .planner import RoadNetworkRoutePlanner
from .topology import (
    analyze_route_segments,
    build_overtaking_corridors,
    build_route_waypoint_samples,
    curvature_metrics,
    curvature_summary,
    determine_road_type,
    distance_xy,
    feature_segment_count,
    first_feature_distance,
    lane_count_transitions,
    lane_direction_consistent,
    lane_rank_continuity,
    map_names_match,
    sampling_quality_status,
    spacing_summary,
)


def load_route_definition(path: str | Path) -> RouteDefinition:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RouteDefinition(
        route_id=str(payload.get("route_id") or Path(path).stem),
        map_name=str(payload.get("map_name") or ""),
        start_transform=_parse_transform(payload.get("start_transform")),
        destination_transform=_parse_transform(payload.get("destination_transform")),
    )


def validate_reference_route(
    world_map,
    route_definition: RouteDefinition,
    *,
    config: RouteValidationConfig | None = None,
    planner: RoadNetworkRoutePlanner | None = None,
    usage_category: RouteUsageCategory | None = RouteUsageCategory.REFERENCE,
) -> QualifiedRoute:
    config = config or RouteValidationConfig()
    if not map_names_match(getattr(world_map, "name", route_definition.map_name), route_definition.map_name):
        raise RuntimeError(
            f"Route map mismatch: route file targets {route_definition.map_name}, "
            f"but the loaded map is {getattr(world_map, 'name', 'unknown')}."
        )
    planner = planner or RoadNetworkRoutePlanner(world_map, config=config)
    route_plan = planner.plan_route(route_definition)
    reproduced_plan = planner.plan_route(route_definition)
    return qualify_route_plan(
        world_map,
        route_plan,
        config=config,
        reproduced_plan=reproduced_plan,
        usage_category=usage_category,
    )


def qualify_route_plan(
    world_map,
    route_plan: RoutePlan,
    *,
    config: RouteValidationConfig | None = None,
    reproduced_plan: RoutePlan | None = None,
    usage_category: RouteUsageCategory | None = RouteUsageCategory.DEVELOPMENT,
) -> QualifiedRoute:
    config = config or RouteValidationConfig()
    samples = build_route_waypoint_samples(world_map, route_plan, config=config)
    segment_analysis = analyze_route_segments(samples, config)
    corridors = segment_analysis["overtaking_corridors"]
    total_curvature_deg, max_curve_step_deg = curvature_metrics(samples)
    curvature_stats = curvature_summary(samples)
    spacing_stats = spacing_summary(samples)
    lane_rank_is_continuous, lane_rank_discontinuities = lane_rank_continuity(
        samples,
        max_jump=config.max_lane_rank_jump,
    )
    lane_disappearance_count, lane_reduction_count, split_count = lane_count_transitions(samples)
    merge_count = lane_reduction_count
    first_junction_distance_m = first_feature_distance(samples, predicate=lambda sample: sample.is_junction)
    first_traffic_light_distance_m = first_feature_distance(samples, predicate=lambda sample: sample.has_traffic_light)
    junction_count = feature_segment_count(samples, predicate=lambda sample: sample.is_junction)
    traffic_light_count = feature_segment_count(samples, predicate=lambda sample: sample.has_traffic_light)
    rightmost_lane_start = bool(samples and samples[0].lane_rank == 0)
    left_lane_available = bool(samples and samples[0].left_same_direction_lane_count >= config.minimum_start_left_lanes)
    route_reachable = bool(route_plan.sampled_waypoints and route_plan.total_distance_m > 0.0)
    destination_valid = bool(route_plan.sampled_waypoints) and (
        distance_xy(route_plan.sampled_waypoints[-1], route_plan.route_definition.destination_transform)
        <= float(config.destination_snap_tolerance_m)
    )
    reproducible = _plans_match(route_plan, reproduced_plan or route_plan)
    road_type = determine_road_type(samples)
    overtaking_corridor_count = len(corridors)
    longest_overtaking_corridor_m = max((float(segment.length_m) for segment in corridors), default=0.0)
    total_overtaking_corridor_m = round(sum(float(segment.length_m) for segment in corridors), 3)
    tail_after_last_corridor_m = round(
        max(
            0.0,
            float(route_plan.total_distance_m) - float(corridors[-1].end_distance_m),
        ) if corridors else float(route_plan.total_distance_m),
        3,
    )
    quality_status = sampling_quality_status(route_plan, samples, config)
    scenario_spawn_quality_score = _scenario_spawn_quality_score(
        rightmost_lane_start=rightmost_lane_start,
        left_lane_available=left_lane_available,
        first_junction_distance_m=first_junction_distance_m,
        first_traffic_light_distance_m=first_traffic_light_distance_m,
        tail_after_last_corridor_m=tail_after_last_corridor_m,
        config=config,
    )
    traffic_spawn_quality_score = _traffic_spawn_quality_score(
        overtaking_corridor_count=overtaking_corridor_count,
        longest_overtaking_corridor_m=longest_overtaking_corridor_m,
        lane_rank_is_continuous=lane_rank_is_continuous,
        lane_disappearance_count=lane_disappearance_count,
        sampling_quality=quality_status,
    )
    spawn_quality_score = round((scenario_spawn_quality_score + traffic_spawn_quality_score) / 2.0, 3)
    expected_tactical_difficulty = _accepted_difficulty_score(
        route_length_m=float(route_plan.total_distance_m),
        longest_overtaking_corridor_m=longest_overtaking_corridor_m,
        total_overtaking_corridor_m=total_overtaking_corridor_m,
        curvature_mean=curvature_stats["mean"],
        curvature_smoothed_max=curvature_stats["smoothed_max"],
        junction_count=junction_count,
        traffic_light_count=traffic_light_count,
        lane_reduction_count=lane_reduction_count,
        merge_count=merge_count,
        split_count=split_count,
        spawn_quality_score=spawn_quality_score,
    )
    metrics = RouteValidationMetrics(
        route_length_m=round(float(route_plan.total_distance_m), 3),
        sampled_waypoint_count=len(samples),
        route_reachable=route_reachable,
        destination_valid=destination_valid,
        reproducible=reproducible,
        road_type=road_type,
        start_lane_rank=(samples[0].lane_rank if samples else None),
        rightmost_lane_start=rightmost_lane_start,
        left_lane_available=left_lane_available,
        left_same_direction_lanes_at_start=(samples[0].left_same_direction_lane_count if samples else 0),
        lane_direction_consistent=lane_direction_consistent(samples),
        lane_rank_continuous=lane_rank_is_continuous,
        lane_disappearance_count=lane_disappearance_count,
        lane_reduction_count=lane_reduction_count,
        merge_count=merge_count,
        split_count=split_count,
        first_junction_distance_m=first_junction_distance_m,
        junction_count=junction_count,
        first_traffic_light_distance_m=first_traffic_light_distance_m,
        traffic_light_count=traffic_light_count,
        tail_after_last_corridor_m=tail_after_last_corridor_m,
        overtaking_corridor_count=overtaking_corridor_count,
        longest_overtaking_corridor_m=round(longest_overtaking_corridor_m, 3),
        total_overtaking_corridor_m=total_overtaking_corridor_m,
        curvature_total_abs_deg=total_curvature_deg,
        curvature_max_step_deg=max_curve_step_deg,
        spawn_quality_score=spawn_quality_score,
        scenario_spawn_quality_score=round(scenario_spawn_quality_score, 3),
        traffic_spawn_quality_score=round(traffic_spawn_quality_score, 3),
        expected_tactical_difficulty=round(expected_tactical_difficulty, 3),
        original_route_point_count=int(route_plan.original_route_point_count or len(samples)),
        densified_route_point_count=int(route_plan.densified_route_point_count or len(samples)),
        average_sample_spacing_m=float(spacing_stats["average"]),
        maximum_sample_spacing_m=float(spacing_stats["maximum"]),
        minimum_sample_spacing_m=float(spacing_stats["minimum"]),
        long_edge_count=int(route_plan.long_edge_count),
        densification_failures=int(route_plan.densification_failures),
        sampling_quality_status=quality_status,
        curvature_raw_max=float(curvature_stats["raw_max"]),
        curvature_smoothed_max=float(curvature_stats["smoothed_max"]),
        curvature_mean=float(curvature_stats["mean"]),
        curvature_p95=float(curvature_stats["p95"]),
        straight_route_percentage=float(curvature_stats["straight_pct"]),
        gentle_route_percentage=float(curvature_stats["gentle_pct"]),
        moderate_route_percentage=float(curvature_stats["moderate_pct"]),
        sharp_route_percentage=float(curvature_stats["sharp_pct"]),
    )
    issues = _collect_issues(
        metrics,
        config=config,
        lane_rank_discontinuities=lane_rank_discontinuities,
        sampling_events=route_plan.sampling_events,
    )
    status = determine_route_status(metrics, config=config, issues=issues)
    difficulty = classify_route_difficulty(metrics, status=status, config=config)
    normalized_usage = determine_usage_category(usage_category, status=status)
    primary_failure, affected_context = classify_primary_failure(
        metrics,
        issues=issues,
        sampling_events=route_plan.sampling_events,
    )
    secondary_flags = rejection_categories_for_validated_route(metrics, issues=issues)
    score = _route_score(metrics, status=status)
    notes = _build_notes(metrics, issues, difficulty=difficulty, primary_failure=primary_failure)
    return QualifiedRoute(
        route_definition=route_plan.route_definition,
        status=status,
        difficulty=difficulty,
        usage_category=normalized_usage,
        score=score,
        metrics=metrics,
        primary_failure=primary_failure,
        secondary_flags=secondary_flags,
        affected_sample_index=affected_context["sample_index"],
        affected_route_distance_m=affected_context["distance_m"],
        affected_road_id=affected_context["road_id"],
        affected_section_id=affected_context["section_id"],
        affected_lane_id=affected_context["lane_id"],
        expected_continuation=affected_context["expected_continuation"],
        selected_continuation=affected_context["selected_continuation"],
        issues=issues,
        sampled_waypoints=samples,
        topology_events=segment_analysis["topology_events"],
        overtaking_corridors=corridors,
        no_overtake_segments=segment_analysis["no_overtake_segments"],
        junction_regions=segment_analysis["junction_regions"],
        traffic_light_regions=segment_analysis["traffic_light_regions"],
        curve_regions=segment_analysis["curve_regions"],
        lane_ending_regions=segment_analysis["lane_ending_regions"],
        merge_split_regions=segment_analysis["merge_split_regions"],
        notes=notes,
        sampling_events=route_plan.sampling_events,
    )


def determine_route_status(
    metrics: RouteValidationMetrics,
    *,
    config: RouteValidationConfig,
    issues: tuple[RouteValidationIssue, ...],
) -> RouteValidationStatus:
    if any(issue.code == "planning_failed" and issue.severity == "error" for issue in issues):
        return RouteValidationStatus.VALIDATOR_ERROR
    fatal_issue_codes = {
        "route_unreachable",
        "destination_invalid",
        "route_not_reproducible",
        "not_rightmost_start",
        "no_left_passing_lane",
        "no_valid_overtaking_corridor",
        "sampling_quality_failed",
        "unexpected_direction_change",
        "edge_endpoint_not_reached",
        "edge_sampling_loop",
        "backward_progress_detected",
    }
    if any(issue.severity == "error" and issue.code in fatal_issue_codes for issue in issues):
        return RouteValidationStatus.REJECTED
    if metrics.sampling_quality_status == RouteSamplingQualityStatus.POOR:
        return RouteValidationStatus.PROVISIONAL
    return RouteValidationStatus.ACCEPTED


def classify_route_difficulty(
    metrics: RouteValidationMetrics,
    *,
    status: RouteValidationStatus,
    config: RouteValidationConfig,
) -> RouteDifficulty | None:
    if status != RouteValidationStatus.ACCEPTED:
        return None
    score = float(metrics.expected_tactical_difficulty)
    if score <= float(config.easy_max_difficulty_score):
        return RouteDifficulty.EASY
    if score <= float(config.medium_max_difficulty_score):
        return RouteDifficulty.MEDIUM
    return RouteDifficulty.HARD


def determine_usage_category(
    requested_category: RouteUsageCategory | None,
    *,
    status: RouteValidationStatus,
) -> RouteUsageCategory | None:
    if status != RouteValidationStatus.ACCEPTED:
        return None
    return requested_category or RouteUsageCategory.DEVELOPMENT


def rejection_categories_for_validated_route(
    metrics: RouteValidationMetrics,
    *,
    issues: tuple[RouteValidationIssue, ...],
) -> tuple[str, ...]:
    issue_codes = {issue.code for issue in issues}
    reasons = []
    if "sampling_quality_failed" in issue_codes or "edge_endpoint_not_reached" in issue_codes:
        reasons.append("SAMPLING_FAILURE")
    if "route_not_reproducible" in issue_codes:
        reasons.append("REPRODUCIBILITY_FAILURE")
    if "destination_invalid" in issue_codes:
        reasons.append("INVALID_DESTINATION")
    if "not_rightmost_start" in issue_codes:
        reasons.append("INVALID_START")
    if "no_left_passing_lane" in issue_codes:
        reasons.append("NO_LEFT_LANE")
    if "no_valid_overtaking_corridor" in issue_codes:
        reasons.append("NO_VALID_OVERTAKING_CORRIDOR")
    if "route_unreachable" in issue_codes:
        reasons.append("UNREACHABLE")
    if "unexpected_direction_change" in issue_codes:
        reasons.append("WRONG_DIRECTION_JUMP")
    if "insufficient_spawn_quality" in issue_codes:
        reasons.append("INSUFFICIENT_SPAWN_QUALITY")
    if not reasons and metrics.overtaking_corridor_count <= 0:
        reasons.append("NO_VALID_OVERTAKING_CORRIDOR")
    return tuple(dict.fromkeys(reasons))


def classify_primary_failure(
    metrics: RouteValidationMetrics,
    *,
    issues: tuple[RouteValidationIssue, ...],
    sampling_events,
):
    issue_codes = {issue.code for issue in issues}
    event_codes = {str(getattr(event, "code", "")) for event in sampling_events}
    if not any(issue.severity == "error" for issue in issues):
        return None, _failure_context_from_events(sampling_events)
    if "route_not_reproducible" in issue_codes:
        return RoutePrimaryFailure.REPRODUCIBILITY_ERROR, _failure_context_from_events(sampling_events)
    if "not_rightmost_start" in issue_codes or "no_left_passing_lane" in issue_codes:
        return RoutePrimaryFailure.CANDIDATE_TOO_BROAD, _failure_context_from_events(sampling_events)
    if "unexpected_direction_change" in issue_codes or "UNEXPECTED_DIRECTION_CHANGE" in event_codes:
        return RoutePrimaryFailure.PLANNER_BRANCH_ERROR, _failure_context_from_events(sampling_events, preferred_codes=("UNEXPECTED_DIRECTION_CHANGE",))
    if "edge_endpoint_not_reached" in issue_codes or "EDGE_ENDPOINT_NOT_REACHED" in event_codes:
        return RoutePrimaryFailure.ENDPOINT_MATCH_ERROR, _failure_context_from_events(sampling_events, preferred_codes=("EDGE_ENDPOINT_NOT_REACHED",))
    if "sampling_quality_failed" in issue_codes:
        return RoutePrimaryFailure.DENSIFICATION_ERROR, _failure_context_from_events(sampling_events)
    if "no_valid_overtaking_corridor" in issue_codes:
        if metrics.junction_count or metrics.traffic_light_count or metrics.lane_reduction_count or metrics.merge_count or metrics.split_count:
            return RoutePrimaryFailure.CANDIDATE_TOO_BROAD, _failure_context_from_events(sampling_events)
        return RoutePrimaryFailure.REAL_ROUTE_LIMITATION, _failure_context_from_events(sampling_events)
    if "route_unreachable" in issue_codes or "destination_invalid" in issue_codes:
        return RoutePrimaryFailure.ENDPOINT_MATCH_ERROR, _failure_context_from_events(sampling_events)
    if "lane_rank_discontinuity" in issue_codes:
        return RoutePrimaryFailure.LANE_RANK_ERROR, _failure_context_from_events(sampling_events)
    return RoutePrimaryFailure.REAL_ROUTE_LIMITATION, _failure_context_from_events(sampling_events)


def _failure_context_from_events(sampling_events, preferred_codes=()):
    preferred_codes = tuple(preferred_codes or ())
    chosen = None
    if preferred_codes:
        for event in sampling_events:
            if str(getattr(event, "code", "")) in preferred_codes:
                chosen = event
                break
    if chosen is None:
        for event in sampling_events:
            if str(getattr(event, "severity", "")) == "error":
                chosen = event
                break
    if chosen is None:
        chosen = sampling_events[0] if sampling_events else None
    return {
        "sample_index": None if chosen is None else getattr(chosen, "sample_index", None),
        "distance_m": None if chosen is None else getattr(chosen, "distance_m", None),
        "road_id": None if chosen is None else getattr(chosen, "road_id", None),
        "section_id": None if chosen is None else getattr(chosen, "section_id", None),
        "lane_id": None if chosen is None else getattr(chosen, "lane_id", None),
        "expected_continuation": None if chosen is None else getattr(chosen, "expected_continuation", None),
        "selected_continuation": None if chosen is None else getattr(chosen, "selected_continuation", None),
    }


def _collect_issues(
    metrics: RouteValidationMetrics,
    *,
    config: RouteValidationConfig,
    lane_rank_discontinuities: int,
    sampling_events,
):
    issues = []
    if not metrics.route_reachable:
        issues.append(RouteValidationIssue("route_unreachable", "error", "the route planner could not build a traversable path"))
    if metrics.route_length_m < float(config.min_route_length_m):
        issues.append(RouteValidationIssue("route_too_short", "warning", "the route is shorter than the preferred development target"))
    if not metrics.destination_valid:
        issues.append(RouteValidationIssue("destination_invalid", "error", "the route destination could not be validated on-lane"))
    if not metrics.reproducible:
        issues.append(RouteValidationIssue("route_not_reproducible", "error", "replanning the same route did not reproduce the same path"))
    if not metrics.rightmost_lane_start:
        issues.append(RouteValidationIssue("not_rightmost_start", "error", "the route does not start in the rightmost same-direction lane"))
    if not metrics.left_lane_available:
        issues.append(RouteValidationIssue("no_left_passing_lane", "error", "the route start does not provide a usable left passing lane"))
    if metrics.overtaking_corridor_count <= 0:
        issues.append(RouteValidationIssue("no_valid_overtaking_corridor", "error", "the route does not provide any valid overtaking corridor"))
    if not metrics.lane_direction_consistent:
        issues.append(RouteValidationIssue("lane_direction_inconsistent", "warning", "raw lane-direction signs changed along the route topology"))
    if not metrics.lane_rank_continuous:
        issues.append(RouteValidationIssue("lane_rank_discontinuity", "warning", f"lane rank continuity broke {lane_rank_discontinuities} time(s)"))
    if metrics.longest_overtaking_corridor_m < float(config.min_overtaking_corridor_m) and metrics.overtaking_corridor_count > 0:
        issues.append(RouteValidationIssue("corridor_too_short", "warning", "the route contains only short overtaking windows"))
    if metrics.first_junction_distance_m is not None and metrics.first_junction_distance_m < float(config.junction_buffer_m):
        issues.append(RouteValidationIssue("junction_too_close", "warning", "a junction appears close to the route start", metrics.first_junction_distance_m))
    if metrics.first_traffic_light_distance_m is not None and metrics.first_traffic_light_distance_m < float(config.traffic_light_buffer_m):
        issues.append(RouteValidationIssue("traffic_light_too_close", "warning", "a traffic light appears close to the route start", metrics.first_traffic_light_distance_m))
    if metrics.tail_after_last_corridor_m < float(config.minimum_route_tail_after_corridor_m):
        issues.append(RouteValidationIssue("destination_clearance_too_short", "warning", "the route ends too soon after the last overtaking corridor"))
    if metrics.curvature_smoothed_max > float(config.maximum_smoothed_curvature_deg_per_m):
        issues.append(RouteValidationIssue("high_curvature_step", "warning", "smoothed route curvature reaches the high-difficulty regime"))
    if metrics.sampling_quality_status == RouteSamplingQualityStatus.POOR:
        issues.append(RouteValidationIssue("sampling_quality_poor", "warning", "dense route sampling quality is poor and should be reprocessed"))
    if metrics.sampling_quality_status == RouteSamplingQualityStatus.FAILED:
        issues.append(RouteValidationIssue("sampling_quality_failed", "error", "dense route sampling failed and the route cannot be trusted"))
    if metrics.scenario_spawn_quality_score < 60.0:
        issues.append(RouteValidationIssue("insufficient_spawn_quality", "warning", "spawn quality is weak for reliable route validation"))
    for event in sampling_events:
        if event.severity == "error":
            issues.append(RouteValidationIssue(event.code.lower(), "error", event.message, event.distance_m))
        elif event.severity == "warning" and event.code in {"AMBIGUOUS_EDGE_CONTINUATION"}:
            issues.append(RouteValidationIssue(event.code.lower(), "warning", event.message, event.distance_m))
    return tuple(_dedupe_issues(issues))


def _route_score(metrics: RouteValidationMetrics, *, status: RouteValidationStatus) -> float:
    score = (
        float(metrics.route_length_m) * 0.08
        + float(metrics.longest_overtaking_corridor_m) * 0.28
        + float(metrics.total_overtaking_corridor_m) * 0.05
        + float(metrics.spawn_quality_score) * 1.0
        - float(metrics.curvature_mean) * 18.0
        - float(metrics.junction_count) * 5.0
        - float(metrics.traffic_light_count) * 4.0
        - float(metrics.lane_reduction_count) * 8.0
        - float(metrics.merge_count) * 6.0
        - float(metrics.densification_failures) * 25.0
    )
    if metrics.sampling_quality_status == RouteSamplingQualityStatus.GOOD:
        score += 15.0
    elif metrics.sampling_quality_status == RouteSamplingQualityStatus.ACCEPTABLE:
        score += 5.0
    elif metrics.sampling_quality_status == RouteSamplingQualityStatus.POOR:
        score -= 15.0
    else:
        score -= 45.0
    if status == RouteValidationStatus.ACCEPTED:
        score += 25.0
    elif status == RouteValidationStatus.PROVISIONAL:
        score -= 10.0
    elif status == RouteValidationStatus.VALIDATOR_ERROR:
        score -= 90.0
    else:
        score -= 60.0
    return round(score, 3)


def _scenario_spawn_quality_score(
    *,
    rightmost_lane_start: bool,
    left_lane_available: bool,
    first_junction_distance_m: float | None,
    first_traffic_light_distance_m: float | None,
    tail_after_last_corridor_m: float,
    config: RouteValidationConfig,
) -> float:
    score = 100.0
    if not rightmost_lane_start:
        score -= 50.0
    if not left_lane_available:
        score -= 35.0
    if first_junction_distance_m is not None:
        score -= max(0.0, float(config.junction_buffer_m) - float(first_junction_distance_m)) * 0.8
    if first_traffic_light_distance_m is not None:
        score -= max(0.0, float(config.traffic_light_buffer_m) - float(first_traffic_light_distance_m)) * 0.8
    if tail_after_last_corridor_m < float(config.minimum_route_tail_after_corridor_m):
        score -= (float(config.minimum_route_tail_after_corridor_m) - float(tail_after_last_corridor_m)) * 0.9
    return max(0.0, min(100.0, score))


def _traffic_spawn_quality_score(
    *,
    overtaking_corridor_count: int,
    longest_overtaking_corridor_m: float,
    lane_rank_is_continuous: bool,
    lane_disappearance_count: int,
    sampling_quality: RouteSamplingQualityStatus,
) -> float:
    score = 40.0 + float(longest_overtaking_corridor_m) * 0.35 + float(overtaking_corridor_count) * 8.0
    if not lane_rank_is_continuous:
        score -= 20.0
    score -= float(lane_disappearance_count) * 5.0
    if sampling_quality == RouteSamplingQualityStatus.GOOD:
        score += 10.0
    elif sampling_quality == RouteSamplingQualityStatus.ACCEPTABLE:
        score += 5.0
    elif sampling_quality == RouteSamplingQualityStatus.POOR:
        score -= 10.0
    elif sampling_quality == RouteSamplingQualityStatus.FAILED:
        score -= 35.0
    return max(0.0, min(100.0, score))


def _accepted_difficulty_score(
    *,
    route_length_m: float,
    longest_overtaking_corridor_m: float,
    total_overtaking_corridor_m: float,
    curvature_mean: float,
    curvature_smoothed_max: float,
    junction_count: int,
    traffic_light_count: int,
    lane_reduction_count: int,
    merge_count: int,
    split_count: int,
    spawn_quality_score: float,
) -> float:
    score = 0.0
    if longest_overtaking_corridor_m < 140.0:
        score += 22.0
    elif longest_overtaking_corridor_m < 220.0:
        score += 12.0
    if total_overtaking_corridor_m < 220.0:
        score += 10.0
    elif total_overtaking_corridor_m < 360.0:
        score += 5.0
    score += min(float(junction_count) * 6.0, 24.0)
    score += min(float(traffic_light_count) * 5.0, 20.0)
    score += min(float(curvature_mean) * 36.0, 16.0)
    score += min(float(curvature_smoothed_max) * 8.0, 16.0)
    score += float(lane_reduction_count) * 10.0
    score += float(merge_count) * 7.0
    score += float(split_count) * 5.0
    score += min(max(0.0, 85.0 - float(spawn_quality_score)) * 0.45, 12.0)
    if route_length_m > 650.0:
        score += 6.0
    elif route_length_m > 450.0:
        score += 3.0
    return round(max(0.0, min(100.0, score)), 3)


def _plans_match(left: RoutePlan, right: RoutePlan, *, tolerance_m: float = 2.0) -> bool:
    if len(left.sampled_waypoints) != len(right.sampled_waypoints):
        return False
    if abs(float(left.total_distance_m) - float(right.total_distance_m)) > tolerance_m:
        return False
    for left_transform, right_transform in zip(left.sampled_waypoints, right.sampled_waypoints):
        if distance_xy(left_transform, right_transform) > tolerance_m:
            return False
    return True


def _build_notes(
    metrics: RouteValidationMetrics,
    issues: tuple[RouteValidationIssue, ...],
    *,
    difficulty: RouteDifficulty | None,
    primary_failure: RoutePrimaryFailure | None,
) -> tuple[str, ...]:
    notes = []
    if metrics.rightmost_lane_start and metrics.left_lane_available:
        notes.append("route starts in the rightmost lane with a usable left passing lane")
    if metrics.longest_overtaking_corridor_m > 0.0:
        notes.append(f"longest overtaking corridor {metrics.longest_overtaking_corridor_m:.1f} m")
    if metrics.junction_count:
        notes.append(f"junction events {metrics.junction_count}")
    if metrics.traffic_light_count:
        notes.append(f"traffic-light events {metrics.traffic_light_count}")
    if difficulty is not None:
        notes.append(f"difficulty {difficulty.value}")
    if primary_failure is not None:
        notes.append(f"primary_failure {primary_failure.value}")
    notes.append(f"sampling quality {metrics.sampling_quality_status.value}")
    notes.extend(issue.code for issue in issues)
    return tuple(notes)


def _parse_transform(payload) -> TransformSpec:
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
        values = [float(item) for item in payload]
        if len(values) == 3:
            values.extend([0.0, 0.0, 0.0])
        return TransformSpec(*values)
    raise ValueError("route transforms must be dicts or numeric coordinate lists.")


def _dedupe_issues(issues):
    seen = set()
    for issue in issues:
        key = (issue.code, issue.severity, issue.message, issue.distance_m)
        if key in seen:
            continue
        seen.add(key)
        yield issue
