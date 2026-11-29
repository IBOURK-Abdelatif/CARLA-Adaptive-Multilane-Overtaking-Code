"""Scenario-definition planning and constrained randomization for Phase 4."""
from __future__ import annotations

import math

from contracts import (
    ActorMotionProfile,
    ControlledActorRole,
    FixedScenarioRequest,
    PassingLaneState,
    QualifiedRoute,
    RouteDifficulty,
    RouteUsageCategory,
    ScenarioActorCategory,
    ScenarioActorSpec,
    ScenarioConfig,
    ScenarioDefinition,
    ScenarioLevel,
)
from environment.reports import safe_slug

from .profiles import build_motion_profile_parameters, weather_parameters_for_category
from .reproducibility import build_seed_bundle, rng_from_seed
from .validator import build_spawn_spec, select_corridor, validate_geometry


def build_fixed_scenario_definition(config: ScenarioConfig, route: QualifiedRoute, request: FixedScenarioRequest) -> ScenarioDefinition:
    threshold_min_corridor_m = config.validation_thresholds.get("minimum_overtaking_corridor_m", 40.0)
    corridor_selection = select_corridor(
        route,
        corridor_index=request.corridor_index,
        minimum_length_m=threshold_min_corridor_m,
    )
    if corridor_selection is None:
        raise RuntimeError(f"no corridor found for fixed scenario {request.scenario_id}")
    corridor_id, corridor_index, corridor = corridor_selection

    ego_distance = max(0.0, float(corridor.start_distance_m) - float(config.spawn_start_offset_m))
    lead_distance = max(
        float(corridor.start_distance_m) + 5.0,
        float(ego_distance) + float(request.initial_ego_lead_gap_m),
    )
    lead_distance = min(
        lead_distance,
        max(float(corridor.start_distance_m) + 5.0, float(corridor.end_distance_m) - 10.0),
    )
    front_distance, actual_front_gap_m, rear_distance, actual_rear_gap_m = _resolved_passing_lane_geometry(
        route_length_m=float(route.metrics.route_length_m),
        lead_distance=lead_distance,
        ego_distance=ego_distance,
        front_gap_m=request.passing_lane_front_gap_m,
        rear_gap_m=request.passing_lane_rear_gap_m,
    )
    validation = validate_geometry(
        ego_distance_m=ego_distance,
        lead_distance_m=lead_distance,
        initial_gap_m=float(lead_distance) - float(ego_distance),
        minimum_ego_lead_gap_m=float(config.validation_thresholds.get("minimum_ego_lead_gap_m", 15.0)),
        corridor_tail_required_m=float(config.validation_thresholds.get("minimum_distance_after_corridor_m", 40.0)),
        route=route,
        corridor=corridor,
        front_gap_m=actual_front_gap_m,
        minimum_front_gap_m=config.validation_thresholds.get("minimum_front_passing_gap_m"),
        rear_gap_m=actual_rear_gap_m,
        minimum_rear_gap_m=config.validation_thresholds.get("minimum_rear_passing_gap_m"),
        rear_closing_speed_mps=request.rear_closing_speed_mps,
        rear_closing_speed_range_mps=(
            float(config.validation_thresholds.get("minimum_rear_closing_speed_mps", 0.0)),
            float(config.validation_thresholds.get("maximum_rear_closing_speed_mps", 8.0)),
        ),
    )
    if validation.status.value != "SCENARIO_VALID":
        raise RuntimeError(
            f"fixed scenario {request.scenario_id} failed geometry validation: "
            f"{validation.primary_invalid_reason.value if validation.primary_invalid_reason else 'unknown'}"
        )

    seed_bundle = build_seed_bundle(request.master_seed)
    actor_rng = rng_from_seed(seed_bundle.controlled_actor_seed)
    lead_speed_range = route_speed_range_for_request(config, request.lead_initial_speed_kmh)
    ego_speed_range = route_speed_range_for_request(config, request.ego_desired_speed_kmh)
    ego_spec = ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=ControlledActorRole.EGO,
        blueprint_id=request.ego_blueprint_id,
        color=request.ego_color,
        spawn_spec=build_spawn_spec(route, route_distance_m=ego_distance, target_lane_rank=0),
        motion_profile=ActorMotionProfile.STATIONARY,
        initial_speed_kmh=0.0,
        speed_range_kmh=ego_speed_range,
        desired_speed_kmh=float(request.ego_desired_speed_kmh),
        actor_label="EGO",
        notes=("stationary validation ego",),
    )
    lead_profile_params = build_motion_profile_parameters(
        request.lead_motion_profile,
        lead_speed_range,
        actor_rng,
    )
    lead_spec = ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=ControlledActorRole.LEAD,
        blueprint_id=request.lead_blueprint_id,
        color=request.lead_color,
        spawn_spec=build_spawn_spec(route, route_distance_m=lead_distance, target_lane_rank=0),
        motion_profile=request.lead_motion_profile,
        initial_speed_kmh=float(request.lead_initial_speed_kmh),
        speed_range_kmh=lead_speed_range,
        desired_speed_kmh=float(request.lead_initial_speed_kmh),
        actor_label="LEAD",
        profile_parameters={**lead_profile_params, "initial_speed_kmh": float(request.lead_initial_speed_kmh)},
    )
    controlled_actors = [ego_spec, lead_spec]
    controlled_actors.extend(
        _optional_passing_lane_specs(
            route=route,
            request=request,
            lead_distance=lead_distance,
            ego_distance=ego_distance,
            front_distance=front_distance,
            rear_distance=rear_distance,
            seed_bundle=seed_bundle,
            config=config,
        )
    )
    return ScenarioDefinition(
        scenario_id=request.scenario_id,
        scenario_level=ScenarioLevel.FIXED_REGRESSION,
        map_name=str(config.map_name),
        route_bank_path=str(config.route_bank_path),
        route_id=route.route_definition.route_id,
        manual_route_difficulty=route.difficulty or RouteDifficulty.MEDIUM,
        usage_category=route.usage_category,
        corridor_id=corridor_id,
        corridor_index=corridor_index,
        corridor_start_distance_m=float(corridor.start_distance_m),
        corridor_end_distance_m=float(corridor.end_distance_m),
        corridor_length_m=float(corridor.length_m),
        master_seed=int(request.master_seed),
        sub_seeds=seed_bundle,
        weather_category=str(request.weather_category).upper(),
        weather_parameters=weather_parameters_for_category(request.weather_category),
        background_profile=str(request.background_profile).upper(),
        background_requested_vehicle_count=int(request.target_route_vehicle_count or 0),
        passing_lane_state=request.passing_lane_state,
        ego_actor=ego_spec,
        lead_actor=lead_spec,
        controlled_actors=tuple(controlled_actors),
        validation_thresholds=dict(config.validation_thresholds),
    )


def build_route_traffic_scenario_definition(
    config: ScenarioConfig,
    route: QualifiedRoute,
    request: FixedScenarioRequest,
    *,
    ego_route_distance_m: float = 5.0,
) -> ScenarioDefinition:
    threshold_min_corridor_m = config.validation_thresholds.get("minimum_overtaking_corridor_m", 40.0)
    corridor_selection = select_corridor(
        route,
        corridor_index=request.corridor_index,
        minimum_length_m=threshold_min_corridor_m,
    )
    if corridor_selection is None:
        raise RuntimeError(f"no corridor found for route-traffic scenario {request.scenario_id}")
    corridor_id, corridor_index, corridor = corridor_selection

    route_length_m = float(route.metrics.route_length_m)
    ego_distance = min(max(0.0, float(ego_route_distance_m)), max(route_length_m - 20.0, 0.0))
    lead_distance = min(
        max(ego_distance + 20.0, ego_distance + float(request.initial_ego_lead_gap_m)),
        max(route_length_m - 10.0, ego_distance + 20.0),
    )

    seed_bundle = build_seed_bundle(request.master_seed)
    actor_rng = rng_from_seed(seed_bundle.controlled_actor_seed)
    lead_speed_range = route_speed_range_for_request(config, request.lead_initial_speed_kmh)
    ego_speed_range = route_speed_range_for_request(config, request.ego_desired_speed_kmh)

    ego_spec = ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=ControlledActorRole.EGO,
        blueprint_id=request.ego_blueprint_id,
        color=request.ego_color,
        spawn_spec=build_spawn_spec(route, route_distance_m=ego_distance, target_lane_rank=0),
        motion_profile=ActorMotionProfile.STATIONARY,
        initial_speed_kmh=0.0,
        speed_range_kmh=ego_speed_range,
        desired_speed_kmh=float(request.ego_desired_speed_kmh),
        actor_label="EGO",
        notes=("route_start_traffic_ego",),
    )
    lead_profile_params = build_motion_profile_parameters(
        request.lead_motion_profile,
        lead_speed_range,
        actor_rng,
    )
    lead_spec = ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=ControlledActorRole.LEAD,
        blueprint_id=request.lead_blueprint_id,
        color=request.lead_color,
        spawn_spec=build_spawn_spec(route, route_distance_m=lead_distance, target_lane_rank=0),
        motion_profile=request.lead_motion_profile,
        initial_speed_kmh=float(request.lead_initial_speed_kmh),
        speed_range_kmh=lead_speed_range,
        desired_speed_kmh=float(request.lead_initial_speed_kmh),
        actor_label="LEAD",
        profile_parameters={**lead_profile_params, "initial_speed_kmh": float(request.lead_initial_speed_kmh)},
        notes=("route_start_traffic_lead",),
    )
    validation_thresholds = dict(config.validation_thresholds)
    # Full-route traffic demos reuse the Phase 4 scenario container, but they are
    # not corridor-termination probes. Keep geometric sanity checks while
    # disabling the "tail after corridor" requirement that can invalidate short
    # yet otherwise healthy reviewed routes such as town04_candidate_006.
    validation_thresholds["minimum_distance_after_corridor_m"] = 0.0
    return ScenarioDefinition(
        scenario_id=request.scenario_id,
        scenario_level=ScenarioLevel.FIXED_REGRESSION,
        map_name=str(config.map_name),
        route_bank_path=str(config.route_bank_path),
        route_id=route.route_definition.route_id,
        manual_route_difficulty=route.difficulty or RouteDifficulty.MEDIUM,
        usage_category=route.usage_category,
        corridor_id=corridor_id,
        corridor_index=corridor_index,
        corridor_start_distance_m=float(corridor.start_distance_m),
        corridor_end_distance_m=float(corridor.end_distance_m),
        corridor_length_m=float(corridor.length_m),
        master_seed=int(request.master_seed),
        sub_seeds=seed_bundle,
        weather_category=str(request.weather_category).upper(),
        weather_parameters=weather_parameters_for_category(request.weather_category),
        background_profile=str(request.background_profile).upper(),
        background_requested_vehicle_count=int(request.target_route_vehicle_count or 0),
        passing_lane_state=PassingLaneState.PASSING_LANE_EMPTY,
        ego_actor=ego_spec,
        lead_actor=lead_spec,
        controlled_actors=(ego_spec, lead_spec),
        validation_thresholds=validation_thresholds,
    )


def generate_random_scenario_definition(
    config: ScenarioConfig,
    routes: tuple[QualifiedRoute, ...],
    *,
    master_seed: int,
) -> ScenarioDefinition:
    seed_bundle = build_seed_bundle(master_seed)
    route_rng = rng_from_seed(seed_bundle.route_seed)
    candidate_routes = _filter_routes_for_randomization(config, routes)
    if not candidate_routes:
        raise RuntimeError("no routes available for the requested randomization filters.")
    route = route_rng.choice(candidate_routes)

    corridor_seed_rng = rng_from_seed(seed_bundle.corridor_seed)
    corridor_candidates = [
        (index, corridor)
        for index, corridor in enumerate(route.overtaking_corridors)
        if float(corridor.length_m) >= float(config.validation_thresholds.get("minimum_overtaking_corridor_m", 40.0))
    ]
    if not corridor_candidates:
        raise RuntimeError(f"route {route.route_definition.route_id} has no valid Phase 4 corridor.")
    corridor_index, corridor = corridor_seed_rng.choice(corridor_candidates)
    corridor_id = f"corridor_{corridor_index + 1:02d}"

    actor_rng = rng_from_seed(seed_bundle.controlled_actor_seed)
    background_rng = rng_from_seed(seed_bundle.background_traffic_seed)
    randomization = config.randomization

    ego_speed_kmh = actor_rng.uniform(
        float(randomization.ego_desired_speed_range_kmh.min_kmh),
        float(randomization.ego_desired_speed_range_kmh.max_kmh),
    )
    initial_gap_m = actor_rng.uniform(
        float(randomization.initial_ego_lead_gap_range_m.min_m),
        float(randomization.initial_ego_lead_gap_range_m.max_m),
    )
    ego_distance = max(0.0, float(corridor.start_distance_m) - float(config.spawn_start_offset_m))
    lead_distance = max(float(corridor.start_distance_m) + 5.0, ego_distance + initial_gap_m)
    lead_distance = min(lead_distance, max(float(corridor.start_distance_m) + 5.0, float(corridor.end_distance_m) - 10.0))
    lead_profile = actor_rng.choice(tuple(randomization.lead_motion_profiles))
    passing_lane_state = actor_rng.choice(tuple(randomization.passing_lane_states))
    background_profile = actor_rng.choice(tuple(randomization.background_profiles))
    weather_category = actor_rng.choice(tuple(randomization.weather_categories))
    target_vehicle_count = background_rng.choice(tuple(randomization.target_route_vehicle_counts))

    front_gap_m = None
    rear_gap_m = None
    rear_closing_speed_mps = None
    if passing_lane_state in {PassingLaneState.PASSING_LANE_FRONT_ONLY, PassingLaneState.PASSING_LANE_FRONT_AND_REAR}:
        front_gap_m = actor_rng.uniform(
            float(randomization.passing_lane_front_gap_range_m.min_m),
            float(randomization.passing_lane_front_gap_range_m.max_m),
        )
    if passing_lane_state in {PassingLaneState.PASSING_LANE_REAR_ONLY, PassingLaneState.PASSING_LANE_FRONT_AND_REAR}:
        rear_gap_m = actor_rng.uniform(
            float(randomization.passing_lane_rear_gap_range_m.min_m),
            float(randomization.passing_lane_rear_gap_range_m.max_m),
        )
        rear_closing_speed_mps = actor_rng.uniform(
            float(randomization.rear_closing_speed_range_mps.min_value),
            float(randomization.rear_closing_speed_range_mps.max_value),
        )
    front_distance, actual_front_gap_m, rear_distance, actual_rear_gap_m = _resolved_passing_lane_geometry(
        route_length_m=float(route.metrics.route_length_m),
        lead_distance=lead_distance,
        ego_distance=ego_distance,
        front_gap_m=front_gap_m,
        rear_gap_m=rear_gap_m,
    )

    validation = validate_geometry(
        ego_distance_m=ego_distance,
        lead_distance_m=lead_distance,
        initial_gap_m=float(lead_distance) - float(ego_distance),
        minimum_ego_lead_gap_m=float(config.validation_thresholds.get("minimum_ego_lead_gap_m", 15.0)),
        corridor_tail_required_m=float(config.validation_thresholds.get("minimum_distance_after_corridor_m", 40.0)),
        route=route,
        corridor=corridor,
        front_gap_m=actual_front_gap_m,
        minimum_front_gap_m=config.validation_thresholds.get("minimum_front_passing_gap_m"),
        rear_gap_m=actual_rear_gap_m,
        minimum_rear_gap_m=config.validation_thresholds.get("minimum_rear_passing_gap_m"),
        rear_closing_speed_mps=rear_closing_speed_mps,
        rear_closing_speed_range_mps=(
            float(randomization.rear_closing_speed_range_mps.min_value),
            float(randomization.rear_closing_speed_range_mps.max_value),
        ),
    )
    if validation.status.value != "SCENARIO_VALID":
        raise RuntimeError(
            f"random scenario seed {master_seed} produced invalid geometry: "
            f"{validation.primary_invalid_reason.value if validation.primary_invalid_reason else 'unknown'}"
        )

    lead_speed_range = randomization.lead_speed_range_kmh
    lead_initial_speed_kmh = actor_rng.uniform(
        float(lead_speed_range.min_kmh),
        float(lead_speed_range.max_kmh),
    )
    ego_speed_range = route_speed_range_for_request(config, ego_speed_kmh)
    ego_spec = ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=ControlledActorRole.EGO,
        blueprint_id=None,
        color=None,
        spawn_spec=build_spawn_spec(route, route_distance_m=ego_distance, target_lane_rank=0),
        motion_profile=ActorMotionProfile.STATIONARY,
        initial_speed_kmh=0.0,
        speed_range_kmh=ego_speed_range,
        desired_speed_kmh=round(ego_speed_kmh, 3),
        actor_label="EGO",
        notes=("stationary validation ego",),
    )
    lead_profile_params = build_motion_profile_parameters(
        lead_profile,
        lead_speed_range,
        actor_rng,
    )
    lead_spec = ScenarioActorSpec(
        actor_category=ScenarioActorCategory.CONTROLLED,
        role=ControlledActorRole.LEAD,
        blueprint_id=None,
        color=None,
        spawn_spec=build_spawn_spec(route, route_distance_m=lead_distance, target_lane_rank=0),
        motion_profile=lead_profile,
        initial_speed_kmh=round(lead_initial_speed_kmh, 3),
        speed_range_kmh=lead_speed_range,
        desired_speed_kmh=round(lead_initial_speed_kmh, 3),
        actor_label="LEAD",
        profile_parameters={**lead_profile_params, "initial_speed_kmh": round(lead_initial_speed_kmh, 3)},
    )
    definition = ScenarioDefinition(
        scenario_id=_build_random_scenario_id(config.scenario_level, route.route_definition.route_id, master_seed),
        scenario_level=config.scenario_level,
        map_name=str(config.map_name),
        route_bank_path=str(config.route_bank_path),
        route_id=route.route_definition.route_id,
        manual_route_difficulty=route.difficulty or RouteDifficulty.MEDIUM,
        usage_category=route.usage_category,
        corridor_id=corridor_id,
        corridor_index=corridor_index,
        corridor_start_distance_m=float(corridor.start_distance_m),
        corridor_end_distance_m=float(corridor.end_distance_m),
        corridor_length_m=float(corridor.length_m),
        master_seed=int(master_seed),
        sub_seeds=seed_bundle,
        weather_category=str(weather_category).upper(),
        weather_parameters=weather_parameters_for_category(weather_category),
        background_profile=str(background_profile).upper(),
        background_requested_vehicle_count=int(target_vehicle_count),
        passing_lane_state=passing_lane_state,
        ego_actor=ego_spec,
        lead_actor=lead_spec,
        controlled_actors=tuple(
            [ego_spec, lead_spec]
            + _optional_random_passing_lane_specs(
                route=route,
                passing_lane_state=passing_lane_state,
                front_gap_m=front_gap_m,
                rear_gap_m=rear_gap_m,
                rear_closing_speed_mps=rear_closing_speed_mps,
                lead_distance=lead_distance,
                ego_distance=ego_distance,
                front_distance=front_distance,
                rear_distance=rear_distance,
                seed_bundle=seed_bundle,
                config=config,
            )
        ),
        validation_thresholds=dict(config.validation_thresholds),
    )
    return definition


def route_speed_range_for_request(config: ScenarioConfig, desired_speed_kmh: float):
    lower = min(float(desired_speed_kmh), float(config.randomization.ego_desired_speed_range_kmh.min_kmh))
    upper = max(float(desired_speed_kmh), float(config.randomization.ego_desired_speed_range_kmh.max_kmh))
    return type(config.randomization.ego_desired_speed_range_kmh)(lower, upper)


def _build_random_scenario_id(level: ScenarioLevel, route_id: str, master_seed: int) -> str:
    return f"{safe_slug(level.value)}__{safe_slug(route_id)}__s{int(master_seed):05d}"


def _filter_routes_for_randomization(config: ScenarioConfig, routes: tuple[QualifiedRoute, ...]) -> tuple[QualifiedRoute, ...]:
    randomization = config.randomization
    filtered = []
    route_ids = set(randomization.route_ids)
    difficulties = set(randomization.allowed_difficulties)
    usage_categories = set(randomization.allowed_usage_categories)
    for route in routes:
        if route_ids and route.route_definition.route_id not in route_ids:
            continue
        if difficulties and route.difficulty not in difficulties:
            continue
        if usage_categories and route.usage_category not in usage_categories:
            continue
        filtered.append(route)
    return tuple(filtered)


def _optional_passing_lane_specs(
    *,
    route: QualifiedRoute,
    request: FixedScenarioRequest,
    lead_distance: float,
    ego_distance: float,
    front_distance: float | None,
    rear_distance: float | None,
    seed_bundle,
    config: ScenarioConfig,
) -> list[ScenarioActorSpec]:
    return _build_optional_passing_lane_specs(
        route=route,
        passing_lane_state=request.passing_lane_state,
        front_gap_m=request.passing_lane_front_gap_m,
        rear_gap_m=request.passing_lane_rear_gap_m,
        rear_closing_speed_mps=request.rear_closing_speed_mps,
        lead_distance=lead_distance,
        ego_distance=ego_distance,
        front_distance=front_distance,
        rear_distance=rear_distance,
        seed_bundle=seed_bundle,
        config=config,
    )


def _optional_random_passing_lane_specs(
    *,
    route: QualifiedRoute,
    passing_lane_state: PassingLaneState,
    front_gap_m: float | None,
    rear_gap_m: float | None,
    rear_closing_speed_mps: float | None,
    lead_distance: float,
    ego_distance: float,
    front_distance: float | None,
    rear_distance: float | None,
    seed_bundle,
    config: ScenarioConfig,
) -> list[ScenarioActorSpec]:
    return _build_optional_passing_lane_specs(
        route=route,
        passing_lane_state=passing_lane_state,
        front_gap_m=front_gap_m,
        rear_gap_m=rear_gap_m,
        rear_closing_speed_mps=rear_closing_speed_mps,
        lead_distance=lead_distance,
        ego_distance=ego_distance,
        front_distance=front_distance,
        rear_distance=rear_distance,
        seed_bundle=seed_bundle,
        config=config,
    )


def _build_optional_passing_lane_specs(
    *,
    route: QualifiedRoute,
    passing_lane_state: PassingLaneState,
    front_gap_m: float | None,
    rear_gap_m: float | None,
    rear_closing_speed_mps: float | None,
    lead_distance: float,
    ego_distance: float,
    front_distance: float | None,
    rear_distance: float | None,
    seed_bundle,
    config: ScenarioConfig,
) -> list[ScenarioActorSpec]:
    specs = []
    actor_rng = rng_from_seed(seed_bundle.controlled_actor_seed + 17)
    lane_speed_range = config.randomization.lead_speed_range_kmh
    if passing_lane_state in {PassingLaneState.PASSING_LANE_FRONT_ONLY, PassingLaneState.PASSING_LANE_FRONT_AND_REAR} and front_gap_m is not None:
        if front_distance is None:
            front_distance = min(float(route.metrics.route_length_m) - 5.0, float(lead_distance) + float(front_gap_m))
        profile = ActorMotionProfile.CONSTANT_MODERATE
        parameters = build_motion_profile_parameters(profile, lane_speed_range, actor_rng)
        parameters["requested_front_gap_m"] = round(float(front_gap_m), 3)
        parameters["actual_front_gap_m"] = round(float(front_distance) - float(lead_distance), 3)
        specs.append(
            ScenarioActorSpec(
                actor_category=ScenarioActorCategory.CONTROLLED,
                role=ControlledActorRole.PASSING_LANE_FRONT,
                blueprint_id=None,
                color=None,
                spawn_spec=build_spawn_spec(route, route_distance_m=front_distance, target_lane_rank=1),
                motion_profile=profile,
                initial_speed_kmh=float(parameters.get("initial_speed_kmh", 0.0)),
                speed_range_kmh=lane_speed_range,
                desired_speed_kmh=float(parameters.get("initial_speed_kmh", 0.0)),
                actor_label="PL_FRONT",
                profile_parameters=parameters,
            )
        )
    if passing_lane_state in {PassingLaneState.PASSING_LANE_REAR_ONLY, PassingLaneState.PASSING_LANE_FRONT_AND_REAR} and rear_gap_m is not None:
        if rear_distance is None:
            rear_distance = max(0.0, float(ego_distance) - float(rear_gap_m))
        profile = ActorMotionProfile.CONSTANT_MODERATE
        parameters = build_motion_profile_parameters(profile, lane_speed_range, actor_rng)
        parameters["requested_rear_gap_m"] = round(float(rear_gap_m), 3)
        parameters["actual_rear_gap_m"] = round(float(ego_distance) - float(rear_distance), 3)
        if rear_closing_speed_mps is not None:
            parameters["requested_rear_closing_speed_mps"] = round(float(rear_closing_speed_mps), 3)
            parameters["initial_speed_kmh"] = round(
                max(
                    float(parameters.get("initial_speed_kmh", 0.0)),
                    float(config.validation_thresholds.get("minimum_ego_desired_speed_kmh", 40.0)) + float(rear_closing_speed_mps) * 3.6,
                ),
                3,
            )
        specs.append(
            ScenarioActorSpec(
                actor_category=ScenarioActorCategory.CONTROLLED,
                role=ControlledActorRole.PASSING_LANE_REAR,
                blueprint_id=None,
                color=None,
                spawn_spec=build_spawn_spec(route, route_distance_m=rear_distance, target_lane_rank=1),
                motion_profile=profile,
                initial_speed_kmh=float(parameters.get("initial_speed_kmh", 0.0)),
                speed_range_kmh=lane_speed_range,
                desired_speed_kmh=float(parameters.get("initial_speed_kmh", 0.0)),
                actor_label="PL_REAR",
                profile_parameters=parameters,
            )
        )
    return specs


def _resolved_passing_lane_geometry(
    *,
    route_length_m: float,
    lead_distance: float,
    ego_distance: float,
    front_gap_m: float | None,
    rear_gap_m: float | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    front_distance = None
    actual_front_gap_m = None
    rear_distance = None
    actual_rear_gap_m = None
    if front_gap_m is not None:
        front_distance = min(float(route_length_m) - 5.0, float(lead_distance) + float(front_gap_m))
        actual_front_gap_m = max(0.0, float(front_distance) - float(lead_distance))
    if rear_gap_m is not None:
        rear_distance = max(0.0, float(ego_distance) - float(rear_gap_m))
        actual_rear_gap_m = max(0.0, float(ego_distance) - float(rear_distance))
    return front_distance, actual_front_gap_m, rear_distance, actual_rear_gap_m
