"""Phase 3 route-bank generation, deduplication, classification, and split helpers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import random

from contracts import (
    QualifiedRoute,
    RouteBank,
    RouteDefinition,
    RouteDifficulty,
    RoutePrimaryFailure,
    RouteSamplingEvent,
    RouteSamplingQualityStatus,
    RouteUsageCategory,
    RouteValidationConfig,
    RouteValidationIssue,
    RouteValidationMetrics,
    RouteValidationStatus,
    TransformSpec,
)
from .planner import RoadNetworkRoutePlanner
from .topology import compute_lane_rank, count_same_direction_lanes, distance_xy, waypoint_has_traffic_light
from .validator import qualify_route_plan


REJECTION_REASON_ORDER = (
    "UNREACHABLE",
    "INVALID_START",
    "INVALID_DESTINATION",
    "WRONG_DIRECTION_JUMP",
    "NO_LEFT_LANE",
    "NO_VALID_OVERTAKING_CORRIDOR",
    "SAMPLING_FAILURE",
    "PLANNER_BRANCH_ERROR",
    "DENSIFICATION_ERROR",
    "ENDPOINT_MATCH_ERROR",
    "REAL_ROUTE_LIMITATION",
    "CANDIDATE_TOO_BROAD",
    "DUPLICATE_ROUTE",
    "REPRODUCIBILITY_FAILURE",
)


@dataclass(frozen=True)
class _SpawnCandidate:
    transform: TransformSpec
    road_id: int | None
    section_id: int | None
    lane_id: int | None
    lane_rank: int | None
    left_lane_count: int
    same_direction_lane_count: int
    forward_clearance_m: float
    region_key: str
    is_junction: bool
    has_traffic_light: bool


def generate_candidate_route_definitions(
    world_map,
    *,
    map_name: str,
    seed: int,
    candidate_count: int,
    config: RouteValidationConfig | None = None,
) -> tuple[RouteDefinition, ...]:
    config = config or RouteValidationConfig()
    spawn_points = list(getattr(world_map, "get_spawn_points", lambda: [])())
    start_candidates = _select_start_candidates(world_map, spawn_points, config=config)
    destination_candidates = _select_destination_candidates(world_map, spawn_points, config=config)
    if len(start_candidates) < 2 or len(destination_candidates) < 2:
        return ()

    bucketed_pairs = {}
    seen_pairs = set()
    for start in start_candidates:
        for destination in destination_candidates:
            if start.transform == destination.transform:
                continue
            distance_m = distance_xy(start.transform, destination.transform)
            if distance_m < float(config.candidate_pair_min_distance_m):
                continue
            if distance_m > float(config.candidate_pair_max_distance_m):
                continue
            pair_key = (
                round(start.transform.x, 1),
                round(start.transform.y, 1),
                round(destination.transform.x, 1),
                round(destination.transform.y, 1),
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            bucket_key = _pair_bucket(start, destination, distance_m=distance_m, config=config)
            pair_score = _pair_priority_score(start, destination, distance_m=distance_m, config=config)
            bucketed_pairs.setdefault(bucket_key, []).append((pair_score, start, destination))

    ordered_bucket_keys = sorted(bucketed_pairs)
    for bucket_key in ordered_bucket_keys:
        bucketed_pairs[bucket_key].sort(
            key=lambda item: (
                -float(item[0]),
                item[1].road_id if item[1].road_id is not None else -1,
                item[2].road_id if item[2].road_id is not None else -1,
                item[1].transform.x,
                item[1].transform.y,
                item[2].transform.x,
                item[2].transform.y,
            )
        )

    rng = random.Random(int(seed))
    candidates = []
    bucket_positions = {bucket_key: 0 for bucket_key in ordered_bucket_keys}
    active_bucket_keys = list(ordered_bucket_keys)
    rng.shuffle(active_bucket_keys)
    while active_bucket_keys and len(candidates) < int(candidate_count):
        next_active = []
        for bucket_key in active_bucket_keys:
            position = bucket_positions[bucket_key]
            bucket = bucketed_pairs[bucket_key]
            if position >= len(bucket):
                continue
            _pair_score_value, start, destination = bucket[position]
            bucket_positions[bucket_key] += 1
            route_id = f"{_safe_slug(map_name)}_candidate_{len(candidates) + 1:03d}"
            candidates.append(
                RouteDefinition(
                    route_id=route_id,
                    map_name=map_name,
                    start_transform=start.transform,
                    destination_transform=destination.transform,
                )
            )
            if bucket_positions[bucket_key] < len(bucket):
                next_active.append(bucket_key)
            if len(candidates) >= int(candidate_count):
                break
        active_bucket_keys = next_active
    return tuple(candidates)


def build_route_bank(
    world_map,
    *,
    map_name: str,
    seed: int,
    candidate_count: int = 40,
    config: RouteValidationConfig | None = None,
    reference_route_id: str | None = None,
) -> RouteBank:
    config = config or RouteValidationConfig()
    planner = RoadNetworkRoutePlanner(world_map, config=config)
    all_routes = []
    for route_definition in generate_candidate_route_definitions(
        world_map,
        map_name=map_name,
        seed=seed,
        candidate_count=candidate_count,
        config=config,
    ):
        try:
            route_plan = planner.plan_route(route_definition)
            all_routes.append(
                qualify_route_plan(
                    world_map,
                    route_plan,
                    config=config,
                    reproduced_plan=planner.plan_route(route_definition),
                )
            )
        except Exception as exc:
            all_routes.append(_failed_route(route_definition, str(exc).strip() or type(exc).__name__))
    accepted_routes = tuple(route for route in all_routes if route.status == RouteValidationStatus.ACCEPTED)
    retained_routes, _duplicate_groups, _removed_routes = deduplicate_routes(accepted_routes, config=config)
    categorized_routes = assign_route_usage_categories(
        retained_routes,
        reference_route_id=reference_route_id,
        split_seed=config.split_seed,
        minimum_holdout_routes=config.minimum_holdout_routes,
        config=config,
    )
    return RouteBank(
        bank_id=f"{_safe_slug(map_name)}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        map_name=map_name,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        seed=int(seed),
        routes=tuple(categorized_routes[: int(config.max_bank_routes_per_map)]),
    )


def deduplicate_routes(routes, *, config: RouteValidationConfig):
    ranked_routes = sorted(routes, key=_route_rank_key)
    assigned = set()
    retained_routes = []
    duplicate_groups = []
    removed_routes = []
    group_index = 1
    for base_route in ranked_routes:
        base_route_id = base_route.route_definition.route_id
        if base_route_id in assigned:
            continue
        group_id = f"dup_{group_index:03d}"
        group_index += 1
        duplicates = []
        for candidate in ranked_routes:
            candidate_id = candidate.route_definition.route_id
            if candidate_id == base_route_id or candidate_id in assigned:
                continue
            similarity = route_similarity(base_route, candidate)
            if similarity >= float(config.route_similarity_threshold):
                duplicates.append((candidate, similarity))
                assigned.add(candidate_id)
        assigned.add(base_route_id)
        retained_routes.append(
            _copy_route(
                base_route,
                duplicate_group_id=group_id,
                similarity_score=1.0,
                retained_route_id=base_route_id,
            )
        )
        duplicate_groups.append(
            {
                "duplicate_group_id": group_id,
                "retained_route_id": base_route_id,
                "retained_status": base_route.status.value,
                "removed_route_ids": [route.route_definition.route_id for route, _ in duplicates],
                "similarity_scores": {
                    route.route_definition.route_id: round(float(score), 6)
                    for route, score in duplicates
                },
                "retained_reason": _duplicate_retention_reason(base_route),
            }
        )
        for route, similarity in duplicates:
            removed_routes.append(
                _copy_route(
                    route,
                    duplicate_group_id=group_id,
                    similarity_score=round(float(similarity), 6),
                    retained_route_id=base_route_id,
                )
            )
    return tuple(retained_routes), tuple(duplicate_groups), tuple(removed_routes)


def assign_route_usage_categories(
    routes: list[QualifiedRoute] | tuple[QualifiedRoute, ...],
    *,
    reference_route_id: str | None = None,
    split_seed: int = 21,
    minimum_holdout_routes: int = 3,
    config: RouteValidationConfig | None = None,
) -> tuple[QualifiedRoute, ...]:
    config = config or RouteValidationConfig()
    accepted_routes = [route for route in routes if route.status == RouteValidationStatus.ACCEPTED]
    if not accepted_routes:
        return ()

    reference_route = None
    if reference_route_id:
        for route in accepted_routes:
            if route.route_definition.route_id == reference_route_id:
                reference_route = route
                break
    if reference_route is None:
        easy_candidates = [route for route in accepted_routes if route.difficulty == RouteDifficulty.EASY]
        reference_route = sorted(easy_candidates or accepted_routes, key=_route_rank_key)[0]

    remaining_routes = [route for route in accepted_routes if route.route_definition.route_id != reference_route.route_definition.route_id]
    similarity_groups = _build_similarity_groups(remaining_routes, config=config)
    rng = random.Random(int(split_seed))
    ranked_groups = sorted(similarity_groups, key=_group_rank_key)
    shuffled_tail = ranked_groups[1:]
    rng.shuffle(shuffled_tail)
    group_pool = [ranked_groups[0]] + shuffled_tail if ranked_groups else []

    total_accepted = len(accepted_routes)
    targets = _usage_targets(total_accepted, minimum_holdout_routes=int(minimum_holdout_routes))
    category_lookup = {reference_route.route_definition.route_id: RouteUsageCategory.REFERENCE}

    assigned_counts = {category: 0 for category in RouteUsageCategory}
    assigned_counts[RouteUsageCategory.REFERENCE] = 1
    ordered_categories = (
        RouteUsageCategory.DEVELOPMENT,
        RouteUsageCategory.REGRESSION,
        RouteUsageCategory.TUNING,
        RouteUsageCategory.EVALUATION,
        RouteUsageCategory.HOLDOUT,
    )
    for group in group_pool:
        target_category = None
        for category in ordered_categories:
            if assigned_counts[category] < targets[category]:
                target_category = category
                break
        if target_category is None:
            target_category = RouteUsageCategory.EVALUATION
        for route in group:
            category_lookup[route.route_definition.route_id] = target_category
        assigned_counts[target_category] += len(group)

    categorized = []
    for route in accepted_routes:
        categorized.append(
            _copy_route(
                route,
                usage_category=category_lookup.get(route.route_definition.route_id, RouteUsageCategory.EVALUATION),
            )
        )
    return tuple(sorted(categorized, key=_route_rank_key))


def route_similarity(left: QualifiedRoute, right: QualifiedRoute) -> float:
    left_signature = _signature_tokens(left)
    right_signature = _signature_tokens(right)
    if not left_signature or not right_signature:
        return 0.0
    overlap = len(left_signature.intersection(right_signature)) / max(len(left_signature.union(right_signature)), 1)
    start_distance = distance_xy(left.route_definition.start_transform, right.route_definition.start_transform)
    destination_distance = distance_xy(left.route_definition.destination_transform, right.route_definition.destination_transform)
    length_score = 1.0 - min(
        1.0,
        abs(float(left.metrics.route_length_m) - float(right.metrics.route_length_m))
        / max(float(left.metrics.route_length_m), float(right.metrics.route_length_m), 1.0),
    )
    corridor_score = 1.0 - min(
        1.0,
        abs(float(left.metrics.longest_overtaking_corridor_m) - float(right.metrics.longest_overtaking_corridor_m))
        / max(float(left.metrics.longest_overtaking_corridor_m), float(right.metrics.longest_overtaking_corridor_m), 1.0),
    )
    start_score = math.exp(-start_distance / 25.0)
    destination_score = math.exp(-destination_distance / 25.0)
    similarity = (
        0.45 * overlap
        + 0.2 * start_score
        + 0.2 * destination_score
        + 0.1 * length_score
        + 0.05 * corridor_score
    )
    return round(float(similarity), 6)


def build_split_similarity_report(routes, *, config: RouteValidationConfig | None = None):
    config = config or RouteValidationConfig()
    report_rows = []
    grouped = {}
    for route in routes:
        if route.usage_category is None:
            continue
        grouped.setdefault(route.usage_category.value, []).append(route)
    for category, category_routes in grouped.items():
        for route in category_routes:
            nearest_route = None
            nearest_similarity = 0.0
            for other_category, other_routes in grouped.items():
                if other_category == category:
                    continue
                for other in other_routes:
                    similarity = route_similarity(route, other)
                    if similarity > nearest_similarity:
                        nearest_similarity = similarity
                        nearest_route = other
            report_rows.append(
                {
                    "route_id": route.route_definition.route_id,
                    "category": category,
                    "nearest_cross_split_route_id": None if nearest_route is None else nearest_route.route_definition.route_id,
                    "nearest_cross_split_category": None if nearest_route is None else nearest_route.usage_category.value,
                    "similarity_score": round(float(nearest_similarity), 6),
                    "warning_threshold": float(config.holdout_warning_similarity_threshold),
                    "leakage_threshold": float(config.holdout_leakage_similarity_threshold),
                    "warning_threshold_violated": bool(nearest_similarity >= float(config.holdout_warning_similarity_threshold)),
                    "leakage_threshold_violated": bool(nearest_similarity >= float(config.holdout_leakage_similarity_threshold)),
                }
            )
    return tuple(sorted(report_rows, key=lambda row: (-float(row["similarity_score"]), row["route_id"])))


def summarize_rejection_reasons(routes, *, config: RouteValidationConfig | None = None, duplicate_routes=()):
    config = config or RouteValidationConfig()
    counts = {reason: 0 for reason in REJECTION_REASON_ORDER}
    for route in routes:
        for reason in rejection_categories_for_route(route, config=config):
            counts[reason] = counts.get(reason, 0) + 1
    duplicate_count = len(tuple(duplicate_routes))
    if duplicate_count:
        counts["DUPLICATE_ROUTE"] = counts.get("DUPLICATE_ROUTE", 0) + duplicate_count
    return {reason: count for reason, count in counts.items() if count > 0}


def rejection_categories_for_route(route: QualifiedRoute, *, config: RouteValidationConfig | None = None) -> tuple[str, ...]:
    config = config or RouteValidationConfig()
    reasons = []
    metrics = route.metrics
    if route.status == RouteValidationStatus.ACCEPTED:
        return ()
    issue_codes = {issue.code for issue in route.issues}
    if "route_unreachable" in issue_codes:
        reasons.append("UNREACHABLE")
    if "destination_invalid" in issue_codes:
        reasons.append("INVALID_DESTINATION")
    if "not_rightmost_start" in issue_codes:
        reasons.append("INVALID_START")
    if "no_left_passing_lane" in issue_codes:
        reasons.append("NO_LEFT_LANE")
    if "unexpected_direction_change" in issue_codes:
        reasons.append("WRONG_DIRECTION_JUMP")
    if "sampling_quality_failed" in issue_codes or "edge_endpoint_not_reached" in issue_codes:
        reasons.append("SAMPLING_FAILURE")
    if "route_not_reproducible" in issue_codes:
        reasons.append("REPRODUCIBILITY_FAILURE")
    if metrics.overtaking_corridor_count <= 0 or "no_valid_overtaking_corridor" in issue_codes:
        reasons.append("NO_VALID_OVERTAKING_CORRIDOR")
    if route.primary_failure == RoutePrimaryFailure.PLANNER_BRANCH_ERROR:
        reasons.append("PLANNER_BRANCH_ERROR")
    elif route.primary_failure == RoutePrimaryFailure.DENSIFICATION_ERROR:
        reasons.append("DENSIFICATION_ERROR")
    elif route.primary_failure == RoutePrimaryFailure.ENDPOINT_MATCH_ERROR:
        reasons.append("ENDPOINT_MATCH_ERROR")
    elif route.primary_failure == RoutePrimaryFailure.REAL_ROUTE_LIMITATION:
        reasons.append("REAL_ROUTE_LIMITATION")
    elif route.primary_failure == RoutePrimaryFailure.CANDIDATE_TOO_BROAD:
        reasons.append("CANDIDATE_TOO_BROAD")
    ordered = []
    for reason in REJECTION_REASON_ORDER:
        if reason in reasons:
            ordered.append(reason)
    return tuple(ordered)


def _build_similarity_groups(routes, *, config: RouteValidationConfig):
    remaining = {route.route_definition.route_id: route for route in routes}
    groups = []
    while remaining:
        route_id, route = remaining.popitem()
        group = [route]
        queue = [route]
        while queue:
            current = queue.pop()
            linked_ids = []
            for candidate_id, candidate in remaining.items():
                if route_similarity(current, candidate) >= float(config.holdout_warning_similarity_threshold):
                    linked_ids.append(candidate_id)
            for candidate_id in linked_ids:
                candidate = remaining.pop(candidate_id)
                group.append(candidate)
                queue.append(candidate)
        groups.append(tuple(sorted(group, key=_route_rank_key)))
    return tuple(groups)


def _usage_targets(total_accepted: int, minimum_holdout_routes: int):
    remaining = max(int(total_accepted) - 1, 0)
    holdout = min(max(int(minimum_holdout_routes), 0), max(remaining // 4, 1) if remaining else 0)
    development = min(max(4, round(total_accepted * 0.16)), max(0, remaining - holdout))
    regression = min(max(4, round(total_accepted * 0.16)), max(0, remaining - holdout - development))
    tuning = min(max(6, round(total_accepted * 0.24)), max(0, remaining - holdout - development - regression))
    evaluation = max(0, remaining - holdout - development - regression - tuning)
    return {
        RouteUsageCategory.REFERENCE: 1,
        RouteUsageCategory.DEVELOPMENT: development,
        RouteUsageCategory.REGRESSION: regression,
        RouteUsageCategory.TUNING: tuning,
        RouteUsageCategory.EVALUATION: evaluation,
        RouteUsageCategory.HOLDOUT: holdout,
    }


def _route_rank_key(route: QualifiedRoute):
    difficulty_rank = {
        RouteDifficulty.EASY: 0,
        RouteDifficulty.MEDIUM: 1,
        RouteDifficulty.HARD: 2,
        None: 3,
    }[route.difficulty]
    sampling_rank = {
        RouteSamplingQualityStatus.GOOD: 0,
        RouteSamplingQualityStatus.ACCEPTABLE: 1,
        RouteSamplingQualityStatus.POOR: 2,
        RouteSamplingQualityStatus.FAILED: 3,
    }[route.metrics.sampling_quality_status]
    return (
        difficulty_rank,
        sampling_rank,
        -float(route.score),
        float(route.metrics.expected_tactical_difficulty),
        route.route_definition.route_id,
    )


def _group_rank_key(group):
    representative = sorted(group, key=_route_rank_key)[0]
    difficulty_rank = max(
        {
            RouteDifficulty.EASY: 0,
            RouteDifficulty.MEDIUM: 1,
            RouteDifficulty.HARD: 2,
            None: 0,
        }[route.difficulty]
        for route in group
    )
    return (
        difficulty_rank,
        len(group),
        _route_rank_key(representative),
    )


def _copy_route(route: QualifiedRoute, **overrides):
    return QualifiedRoute(
        route_definition=overrides.get("route_definition", route.route_definition),
        status=overrides.get("status", route.status),
        difficulty=overrides.get("difficulty", route.difficulty),
        usage_category=overrides.get("usage_category", route.usage_category),
        score=overrides.get("score", route.score),
        metrics=overrides.get("metrics", route.metrics),
        primary_failure=overrides.get("primary_failure", route.primary_failure),
        secondary_flags=overrides.get("secondary_flags", route.secondary_flags),
        affected_sample_index=overrides.get("affected_sample_index", route.affected_sample_index),
        affected_route_distance_m=overrides.get("affected_route_distance_m", route.affected_route_distance_m),
        affected_road_id=overrides.get("affected_road_id", route.affected_road_id),
        affected_section_id=overrides.get("affected_section_id", route.affected_section_id),
        affected_lane_id=overrides.get("affected_lane_id", route.affected_lane_id),
        expected_continuation=overrides.get("expected_continuation", route.expected_continuation),
        selected_continuation=overrides.get("selected_continuation", route.selected_continuation),
        issues=overrides.get("issues", route.issues),
        sampled_waypoints=overrides.get("sampled_waypoints", route.sampled_waypoints),
        topology_events=overrides.get("topology_events", route.topology_events),
        overtaking_corridors=overrides.get("overtaking_corridors", route.overtaking_corridors),
        no_overtake_segments=overrides.get("no_overtake_segments", route.no_overtake_segments),
        junction_regions=overrides.get("junction_regions", route.junction_regions),
        traffic_light_regions=overrides.get("traffic_light_regions", route.traffic_light_regions),
        curve_regions=overrides.get("curve_regions", route.curve_regions),
        lane_ending_regions=overrides.get("lane_ending_regions", route.lane_ending_regions),
        merge_split_regions=overrides.get("merge_split_regions", route.merge_split_regions),
        notes=overrides.get("notes", route.notes),
        sampling_events=overrides.get("sampling_events", route.sampling_events),
        duplicate_group_id=overrides.get("duplicate_group_id", route.duplicate_group_id),
        similarity_score=overrides.get("similarity_score", route.similarity_score),
        retained_route_id=overrides.get("retained_route_id", route.retained_route_id),
    )


def _signature_tokens(route: QualifiedRoute):
    return {
        (
            sample.road_id,
            sample.section_id,
            sample.lane_id,
        )
        for sample in route.sampled_waypoints
        if sample.road_id is not None and sample.section_id is not None and sample.lane_id is not None
    }


def _failed_route(route_definition: RouteDefinition, error_text: str) -> QualifiedRoute:
    return QualifiedRoute(
        route_definition=route_definition,
        status=RouteValidationStatus.VALIDATOR_ERROR,
        difficulty=None,
        usage_category=None,
        score=-100.0,
        metrics=RouteValidationMetrics(
            route_length_m=0.0,
            sampled_waypoint_count=0,
            route_reachable=False,
            destination_valid=False,
            reproducible=False,
            road_type="unknown",
            start_lane_rank=None,
            rightmost_lane_start=False,
            left_lane_available=False,
            left_same_direction_lanes_at_start=0,
            lane_direction_consistent=False,
            lane_rank_continuous=False,
            lane_disappearance_count=0,
            lane_reduction_count=0,
            merge_count=0,
            split_count=0,
            first_junction_distance_m=None,
            junction_count=0,
            first_traffic_light_distance_m=None,
            traffic_light_count=0,
            tail_after_last_corridor_m=0.0,
            overtaking_corridor_count=0,
            longest_overtaking_corridor_m=0.0,
            total_overtaking_corridor_m=0.0,
            curvature_total_abs_deg=0.0,
            curvature_max_step_deg=0.0,
            spawn_quality_score=0.0,
            scenario_spawn_quality_score=0.0,
            traffic_spawn_quality_score=0.0,
            expected_tactical_difficulty=100.0,
            original_route_point_count=0,
            densified_route_point_count=0,
            average_sample_spacing_m=0.0,
            maximum_sample_spacing_m=0.0,
            minimum_sample_spacing_m=0.0,
            long_edge_count=0,
            densification_failures=1,
            sampling_quality_status=RouteSamplingQualityStatus.FAILED,
            curvature_raw_max=0.0,
            curvature_smoothed_max=0.0,
            curvature_mean=0.0,
            curvature_p95=0.0,
            straight_route_percentage=0.0,
            gentle_route_percentage=0.0,
            moderate_route_percentage=0.0,
            sharp_route_percentage=0.0,
        ),
        primary_failure=RoutePrimaryFailure.DENSIFICATION_ERROR,
        secondary_flags=("SAMPLING_FAILURE",),
        issues=(RouteValidationIssue("planning_failed", "error", error_text),),
        notes=("planning_failed", error_text),
        sampling_events=(RouteSamplingEvent(code="PLANNING_FAILED", severity="error", message=error_text),),
    )


def _select_start_candidates(world_map, spawn_points, *, config: RouteValidationConfig):
    candidates = []
    for transform in spawn_points:
        waypoint = _project_spawn_waypoint(world_map, transform)
        if waypoint is None:
            continue
        if bool(getattr(waypoint, "is_junction", False)):
            continue
        lane_rank = compute_lane_rank(waypoint)
        if lane_rank != 0:
            continue
        left_lane_count = count_same_direction_lanes(waypoint, direction="left")
        if left_lane_count < int(config.minimum_start_left_lanes):
            continue
        forward_clearance_m = _estimate_forward_clearance(waypoint, config=config, limit_m=max(config.min_route_length_m, 90.0))
        if forward_clearance_m < max(45.0, float(config.junction_buffer_m)):
            continue
        if waypoint_has_traffic_light(waypoint, detection_distance_m=float(config.traffic_light_buffer_m)):
            continue
        if not _spawn_has_clean_launch_corridor(waypoint, config=config):
            continue
        candidates.append(_spawn_candidate_from_waypoint(transform, waypoint, forward_clearance_m=forward_clearance_m))
    return tuple(candidates)


def _select_destination_candidates(world_map, spawn_points, *, config: RouteValidationConfig):
    candidates = []
    for transform in spawn_points:
        waypoint = _project_spawn_waypoint(world_map, transform)
        if waypoint is None:
            continue
        if bool(getattr(waypoint, "is_junction", False)):
            continue
        lane_rank = compute_lane_rank(waypoint)
        if lane_rank != 0:
            continue
        forward_clearance_m = _estimate_forward_clearance(
            waypoint,
            config=config,
            limit_m=max(float(config.min_destination_clearance_m), float(config.minimum_route_tail_after_corridor_m)),
        )
        if forward_clearance_m < float(config.min_destination_clearance_m):
            continue
        if waypoint_has_traffic_light(waypoint, detection_distance_m=float(config.traffic_light_buffer_m)):
            continue
        candidates.append(_spawn_candidate_from_waypoint(transform, waypoint, forward_clearance_m=forward_clearance_m))
    return tuple(candidates)


def _spawn_candidate_from_waypoint(transform, waypoint, *, forward_clearance_m: float):
    return _SpawnCandidate(
        transform=_transform_to_spec(transform),
        road_id=getattr(waypoint, "road_id", None),
        section_id=getattr(waypoint, "section_id", None),
        lane_id=getattr(waypoint, "lane_id", None),
        lane_rank=compute_lane_rank(waypoint),
        left_lane_count=count_same_direction_lanes(waypoint, direction="left"),
        same_direction_lane_count=1 + count_same_direction_lanes(waypoint, direction="left") + count_same_direction_lanes(waypoint, direction="right"),
        forward_clearance_m=round(float(forward_clearance_m), 3),
        region_key=_region_key(waypoint),
        is_junction=bool(getattr(waypoint, "is_junction", False)),
        has_traffic_light=waypoint_has_traffic_light(waypoint),
    )


def _estimate_forward_clearance(waypoint, *, config: RouteValidationConfig, limit_m: float) -> float:
    current = waypoint
    travelled = 0.0
    step = max(float(config.edge_sampling_interval_m) * 2.0, 5.0)
    while current is not None and travelled < float(limit_m):
        candidates = list(getattr(current, "next", lambda *_: [])(step) or [])
        same_lane_candidates = [
            item
            for item in candidates
            if int(getattr(item, "lane_id", 0)) == int(getattr(current, "lane_id", 0))
        ]
        if not same_lane_candidates:
            break
        next_waypoint = min(
            same_lane_candidates,
            key=lambda item: (
                abs(float(getattr(item.transform.location, "x", 0.0)) - float(getattr(current.transform.location, "x", 0.0)))
                + abs(float(getattr(item.transform.location, "y", 0.0)) - float(getattr(current.transform.location, "y", 0.0)))
            ),
        )
        travelled += (
            (
                (float(getattr(next_waypoint.transform.location, "x", 0.0)) - float(getattr(current.transform.location, "x", 0.0))) ** 2
                + (float(getattr(next_waypoint.transform.location, "y", 0.0)) - float(getattr(current.transform.location, "y", 0.0))) ** 2
            )
            ** 0.5
        )
        current = next_waypoint
        if bool(getattr(current, "is_junction", False)):
            break
    return travelled


def _pair_bucket(start: _SpawnCandidate, destination: _SpawnCandidate, *, distance_m: float, config: RouteValidationConfig) -> str:
    target = min(config.candidate_distance_targets_m, key=lambda value: abs(float(value) - float(distance_m)))
    road_relation = "same_road" if start.road_id == destination.road_id else "cross_road"
    region_relation = "same_region" if start.region_key == destination.region_key else "cross_region"
    left_bucket = min(start.left_lane_count, 2)
    return f"d{int(target):03d}_{road_relation}_{region_relation}_l{left_bucket}"


def _pair_priority_score(start: _SpawnCandidate, destination: _SpawnCandidate, *, distance_m: float, config: RouteValidationConfig) -> float:
    target = min(config.candidate_distance_targets_m, key=lambda value: abs(float(value) - float(distance_m)))
    distance_score = 1.0 - min(1.0, abs(float(distance_m) - float(target)) / max(float(target), 1.0))
    road_score = 0.18 if start.road_id != destination.road_id else 0.24
    region_score = 0.08 if start.region_key != destination.region_key else 0.2
    lane_score = min(float(start.left_lane_count) * 0.12, 0.36)
    clearance_score = min(float(start.forward_clearance_m) / 400.0, 0.25) + min(float(destination.forward_clearance_m) / 200.0, 0.15)
    destination_lane_score = 0.15 if destination.lane_rank == 0 else 0.0
    return round(distance_score + road_score + region_score + lane_score + clearance_score + destination_lane_score, 6)


def _duplicate_retention_reason(route: QualifiedRoute) -> str:
    return (
        f"retained for higher score ({route.score}), "
        f"sampling={route.metrics.sampling_quality_status.value}, "
        f"reproducible={route.metrics.reproducible}, "
        f"spawn_quality={route.metrics.spawn_quality_score}"
    )


def _project_spawn_waypoint(world_map, transform):
    location = getattr(transform, "location", None)
    if location is None:
        return None
    try:
        return world_map.get_waypoint(location, project_to_road=True)
    except TypeError:
        try:
            return world_map.get_waypoint(location)
        except Exception:
            return None
    except Exception:
        return None


def _spawn_has_clean_launch_corridor(waypoint, *, config: RouteValidationConfig):
    launch_distance_target = max(
        float(config.junction_buffer_m),
        float(config.min_overtaking_corridor_m) * 0.6,
        45.0,
    )
    step = max(float(config.edge_sampling_interval_m) * 2.0, 5.0)
    travelled = 0.0
    current = waypoint
    while current is not None and travelled <= launch_distance_target:
        if bool(getattr(current, "is_junction", False)):
            return False
        if waypoint_has_traffic_light(current, detection_distance_m=20.0):
            return False
        if count_same_direction_lanes(current, direction="left") < int(config.minimum_start_left_lanes):
            return False
        candidates = list(getattr(current, "next", lambda *_: [])(step) or [])
        if not candidates:
            break
        next_waypoint = min(
            candidates,
            key=lambda item: (
                0 if int(getattr(item, "lane_id", 0)) == int(getattr(current, "lane_id", 0)) else 1,
                abs(float(getattr(item.transform.location, "x", 0.0)) - float(getattr(current.transform.location, "x", 0.0)))
                + abs(float(getattr(item.transform.location, "y", 0.0)) - float(getattr(current.transform.location, "y", 0.0))),
            ),
        )
        travelled += max(
            0.0,
            (
                (
                    float(getattr(next_waypoint.transform.location, "x", 0.0)) - float(getattr(current.transform.location, "x", 0.0))
                ) ** 2
                + (
                    float(getattr(next_waypoint.transform.location, "y", 0.0)) - float(getattr(current.transform.location, "y", 0.0))
                ) ** 2
            )
            ** 0.5,
        )
        current = next_waypoint
    return travelled >= min(launch_distance_target, 30.0)


def _transform_to_spec(transform) -> TransformSpec:
    location = getattr(transform, "location", None)
    rotation = getattr(transform, "rotation", None)
    return TransformSpec(
        x=float(getattr(location, "x", 0.0)),
        y=float(getattr(location, "y", 0.0)),
        z=float(getattr(location, "z", 0.0)),
        pitch=float(getattr(rotation, "pitch", 0.0)),
        yaw=float(getattr(rotation, "yaw", 0.0)),
        roll=float(getattr(rotation, "roll", 0.0)),
    )


def _region_key(waypoint) -> str:
    location = getattr(getattr(waypoint, "transform", None), "location", None)
    x = float(getattr(location, "x", 0.0))
    y = float(getattr(location, "y", 0.0))
    return f"{int(round(x / 150.0))}_{int(round(y / 150.0))}"


def _safe_slug(value: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value or "").strip())
    compact = "_".join(part for part in text.split("_") if part)
    return compact or "route"
