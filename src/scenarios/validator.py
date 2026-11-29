"""CARLA-free scenario geometry and validity checks for Phase 4."""
from __future__ import annotations

import math

from contracts import (
    ActorSpawnSpec,
    ControlledActorRole,
    GapRangeM,
    OvertakingCorridorSegment,
    QualifiedRoute,
    RouteWaypointSample,
    ScenarioDefinition,
    ScenarioInvalidReason,
    ScenarioResultState,
    ScenarioValidationCheck,
    ScenarioValidationResult,
)


def select_corridor(
    route: QualifiedRoute,
    *,
    corridor_index: int | None,
    minimum_length_m: float,
) -> tuple[str, int, OvertakingCorridorSegment] | None:
    corridors = [
        (index, corridor)
        for index, corridor in enumerate(route.overtaking_corridors)
        if float(corridor.length_m) >= float(minimum_length_m)
    ]
    if not corridors:
        return None
    if corridor_index is not None:
        for index, corridor in corridors:
            if index == int(corridor_index):
                return f"corridor_{index + 1:02d}", index, corridor
        return None
    index, corridor = max(corridors, key=lambda item: (float(item[1].length_m), -item[0]))
    return f"corridor_{index + 1:02d}", index, corridor


def sample_at_distance(
    route: QualifiedRoute,
    distance_m: float,
    *,
    preferred_lane_rank: int | None = None,
) -> RouteWaypointSample:
    samples = tuple(route.sampled_waypoints)
    if not samples:
        raise RuntimeError(f"route {route.route_definition.route_id} has no sampled waypoints.")
    if preferred_lane_rank is not None:
        preferred_samples = tuple(
            sample
            for sample in samples
            if sample.lane_rank is not None and int(sample.lane_rank) == int(preferred_lane_rank)
        )
        if preferred_samples:
            samples = preferred_samples
    target = float(distance_m)
    return min(
        samples,
        key=lambda sample: abs(float(sample.distance_m) - target),
    )


def build_spawn_spec(
    route: QualifiedRoute,
    *,
    route_distance_m: float,
    target_lane_rank: int | None,
) -> ActorSpawnSpec:
    sample = sample_at_distance(route, route_distance_m, preferred_lane_rank=target_lane_rank)
    lane_delta = 0
    if sample.lane_rank is not None and target_lane_rank is not None:
        lane_delta = int(target_lane_rank) - int(sample.lane_rank)
    spawn_transform = lateral_offset_transform(sample, lane_delta)
    return ActorSpawnSpec(
        transform=spawn_transform,
        route_distance_m=float(route_distance_m),
        road_id=sample.road_id,
        section_id=sample.section_id,
        lane_id=sample.lane_id,
        base_lane_rank=sample.lane_rank,
        target_lane_rank=target_lane_rank,
        route_sample_index=sample.index,
        route_distance_remaining_m=max(0.0, float(route.metrics.route_length_m) - float(route_distance_m)),
    )


def validate_gap(value_m: float, minimum_gap_m: float, *, reason: ScenarioInvalidReason, label: str) -> ScenarioValidationCheck:
    passed = float(value_m) >= float(minimum_gap_m)
    return ScenarioValidationCheck(
        name=label,
        passed=passed,
        detail=(
            f"{label}={value_m:.3f} m (minimum {minimum_gap_m:.3f} m)"
            if passed
            else f"{label}={value_m:.3f} m below minimum {minimum_gap_m:.3f} m"
        ),
    )


def validate_closing_speed(value_mps: float, allowed_range: tuple[float, float]) -> ScenarioValidationCheck:
    lower, upper = float(allowed_range[0]), float(allowed_range[1])
    passed = lower <= float(value_mps) <= upper
    return ScenarioValidationCheck(
        name="rear_closing_speed_range",
        passed=passed,
        detail=(
            f"rear_closing_speed_mps={value_mps:.3f} inside [{lower:.3f}, {upper:.3f}]"
            if passed
            else f"rear_closing_speed_mps={value_mps:.3f} outside [{lower:.3f}, {upper:.3f}]"
        ),
    )


def validate_ego_lead_order(ego_distance_m: float, lead_distance_m: float) -> ScenarioValidationCheck:
    passed = float(lead_distance_m) > float(ego_distance_m)
    return ScenarioValidationCheck(
        name="ego_before_lead",
        passed=passed,
        detail=(
            f"ego_distance={ego_distance_m:.3f} m lead_distance={lead_distance_m:.3f} m"
            if passed
            else f"lead_distance={lead_distance_m:.3f} m is not ahead of ego_distance={ego_distance_m:.3f} m"
        ),
    )


def validate_route_distance_remaining(
    route: QualifiedRoute,
    *,
    corridor: OvertakingCorridorSegment,
    required_tail_after_corridor_m: float,
    lead_distance_m: float,
) -> tuple[ScenarioValidationCheck, ScenarioValidationCheck]:
    route_tail_after_corridor = max(0.0, float(route.metrics.route_length_m) - float(corridor.end_distance_m))
    lead_distance_remaining = max(0.0, float(route.metrics.route_length_m) - float(lead_distance_m))
    corridor_check = ScenarioValidationCheck(
        name="route_tail_after_corridor",
        passed=route_tail_after_corridor >= float(required_tail_after_corridor_m),
        detail=(
            f"tail_after_corridor={route_tail_after_corridor:.3f} m"
            if route_tail_after_corridor >= float(required_tail_after_corridor_m)
            else f"tail_after_corridor={route_tail_after_corridor:.3f} m below required {required_tail_after_corridor_m:.3f} m"
        ),
    )
    lead_check = ScenarioValidationCheck(
        name="lead_distance_remaining",
        passed=lead_distance_remaining > 0.0,
        detail=f"lead_distance_remaining={lead_distance_remaining:.3f} m",
    )
    return corridor_check, lead_check


def lateral_offset_transform(sample: RouteWaypointSample, lane_delta: int, lane_width_m: float = 3.5):
    if int(lane_delta) == 0:
        return sample.transform
    yaw_rad = math.radians(float(sample.yaw_deg or sample.transform.yaw))
    lateral_heading = yaw_rad + (math.pi / 2.0)
    offset = float(lane_width_m) * float(lane_delta)
    return type(sample.transform)(
        x=float(sample.transform.x) - offset * math.sin(yaw_rad),
        y=float(sample.transform.y) + offset * math.cos(yaw_rad),
        z=float(sample.transform.z),
        pitch=float(sample.transform.pitch),
        yaw=float(sample.transform.yaw),
        roll=float(sample.transform.roll),
    )


def validate_geometry(
    *,
    ego_distance_m: float,
    lead_distance_m: float,
    initial_gap_m: float,
    minimum_ego_lead_gap_m: float,
    corridor_tail_required_m: float,
    route: QualifiedRoute,
    corridor: OvertakingCorridorSegment,
    front_gap_m: float | None = None,
    minimum_front_gap_m: float | None = None,
    rear_gap_m: float | None = None,
    minimum_rear_gap_m: float | None = None,
    rear_closing_speed_mps: float | None = None,
    rear_closing_speed_range_mps: tuple[float, float] | None = None,
) -> ScenarioValidationResult:
    checks = [
        validate_ego_lead_order(ego_distance_m, lead_distance_m),
        validate_gap(initial_gap_m, minimum_ego_lead_gap_m, reason=ScenarioInvalidReason.LEAD_NOT_AHEAD, label="initial_ego_lead_gap"),
    ]
    checks.extend(
        validate_route_distance_remaining(
            route,
            corridor=corridor,
            required_tail_after_corridor_m=corridor_tail_required_m,
            lead_distance_m=lead_distance_m,
        )
    )
    if front_gap_m is not None and minimum_front_gap_m is not None:
        checks.append(
            validate_gap(
                front_gap_m,
                minimum_front_gap_m,
                reason=ScenarioInvalidReason.INVALID_FRONT_GAP,
                label="passing_lane_front_gap",
            )
        )
    if rear_gap_m is not None and minimum_rear_gap_m is not None:
        checks.append(
            validate_gap(
                rear_gap_m,
                minimum_rear_gap_m,
                reason=ScenarioInvalidReason.INVALID_REAR_GAP,
                label="passing_lane_rear_gap",
            )
        )
    if rear_closing_speed_mps is not None and rear_closing_speed_range_mps is not None:
        checks.append(validate_closing_speed(rear_closing_speed_mps, rear_closing_speed_range_mps))

    primary_reason = None
    secondary_reasons = []
    for check in checks:
        if check.passed:
            continue
        if check.name == "ego_before_lead":
            reason = ScenarioInvalidReason.LEAD_NOT_AHEAD
        elif check.name == "initial_ego_lead_gap":
            reason = ScenarioInvalidReason.LEAD_NOT_AHEAD
        elif check.name == "route_tail_after_corridor":
            reason = ScenarioInvalidReason.INSUFFICIENT_ROUTE_DISTANCE
        elif check.name == "passing_lane_front_gap":
            reason = ScenarioInvalidReason.INVALID_FRONT_GAP
        elif check.name == "passing_lane_rear_gap":
            reason = ScenarioInvalidReason.INVALID_REAR_GAP
        elif check.name == "rear_closing_speed_range":
            reason = ScenarioInvalidReason.INVALID_CLOSING_SPEED
        else:
            reason = ScenarioInvalidReason.PHYSICALLY_IMPOSSIBLE_SETUP
        if primary_reason is None:
            primary_reason = reason
        elif reason not in secondary_reasons:
            secondary_reasons.append(reason)

    status = (
        ScenarioResultState.SCENARIO_VALID
        if primary_reason is None
        else ScenarioResultState.ENVIRONMENT_INVALID
    )
    return ScenarioValidationResult(
        status=status,
        primary_invalid_reason=primary_reason,
        secondary_invalid_reasons=tuple(secondary_reasons),
        checks=tuple(checks),
        notes=(),
    )


def validate_scenario_definition(
    definition: ScenarioDefinition,
    route: QualifiedRoute,
) -> ScenarioValidationResult:
    corridor = _corridor_from_definition(route, definition)
    front_actor = _actor_by_role(definition, ControlledActorRole.PASSING_LANE_FRONT)
    rear_actor = _actor_by_role(definition, ControlledActorRole.PASSING_LANE_REAR)
    front_gap_m = None
    rear_gap_m = None
    rear_closing_speed_mps = None
    if front_actor is not None:
        front_gap_m = float(front_actor.spawn_spec.route_distance_m) - float(definition.lead_actor.spawn_spec.route_distance_m)
    if rear_actor is not None:
        rear_gap_m = float(definition.ego_actor.spawn_spec.route_distance_m) - float(rear_actor.spawn_spec.route_distance_m)
        if rear_actor.profile_parameters is not None and rear_actor.profile_parameters.get("requested_rear_closing_speed_mps") is not None:
            rear_closing_speed_mps = float(rear_actor.profile_parameters["requested_rear_closing_speed_mps"])
    return validate_geometry(
        ego_distance_m=float(definition.ego_actor.spawn_spec.route_distance_m),
        lead_distance_m=float(definition.lead_actor.spawn_spec.route_distance_m),
        initial_gap_m=float(definition.lead_actor.spawn_spec.route_distance_m) - float(definition.ego_actor.spawn_spec.route_distance_m),
        minimum_ego_lead_gap_m=float(definition.validation_thresholds.get("minimum_ego_lead_gap_m", 15.0)),
        corridor_tail_required_m=float(definition.validation_thresholds.get("minimum_distance_after_corridor_m", 40.0)),
        route=route,
        corridor=corridor,
        front_gap_m=front_gap_m,
        minimum_front_gap_m=_optional_threshold(definition.validation_thresholds, "minimum_front_passing_gap_m"),
        rear_gap_m=rear_gap_m,
        minimum_rear_gap_m=_optional_threshold(definition.validation_thresholds, "minimum_rear_passing_gap_m"),
        rear_closing_speed_mps=rear_closing_speed_mps,
        rear_closing_speed_range_mps=_closing_speed_range(definition.validation_thresholds),
    )


def _actor_by_role(definition: ScenarioDefinition, role: ControlledActorRole):
    for actor in definition.controlled_actors:
        if actor.role == role:
            return actor
    return None


def _corridor_from_definition(route: QualifiedRoute, definition: ScenarioDefinition) -> OvertakingCorridorSegment:
    corridors = tuple(route.overtaking_corridors)
    if 0 <= int(definition.corridor_index) < len(corridors):
        return corridors[int(definition.corridor_index)]
    raise RuntimeError(
        f"Scenario {definition.scenario_id} references missing corridor index {definition.corridor_index} "
        f"for route {route.route_definition.route_id}"
    )


def _optional_threshold(thresholds: dict[str, float], key: str) -> float | None:
    value = thresholds.get(key)
    if value is None:
        return None
    return float(value)


def _closing_speed_range(thresholds: dict[str, float]) -> tuple[float, float] | None:
    lower = thresholds.get("minimum_rear_closing_speed_mps")
    upper = thresholds.get("maximum_rear_closing_speed_mps")
    if lower is None or upper is None:
        return None
    return float(lower), float(upper)
