"""Phase 4 background-traffic helpers built on the validated Phase 2 layer."""
from __future__ import annotations

from dataclasses import dataclass, replace
import random

from contracts import (
    ControlledActorRole,
    ProtectedRegionSpec,
    QualifiedRoute,
    ReferenceRouteDefinition,
    RouteCenteredConfig,
    RouteCorridorCandidate,
    ScenarioConfig,
    ScenarioDefinition,
    SpawnReport,
    TrafficManagerConfig,
    TrafficProfile,
    TransformSpec,
)
from environment.route_centered import (
    build_route_corridor_candidates,
    extend_route_points_with_backward_context,
    summarize_route_centered_traffic,
)
from environment.traffic_config import DEFAULT_BLUEPRINT_FILTER, resolve_traffic_profile
from environment.vehicle_blueprints import filter_vehicle_blueprints
from environment.vehicle_spawner import BackgroundVehicleSpawner


@dataclass(frozen=True)
class ScenarioBackgroundRuntime:
    route_definition: ReferenceRouteDefinition
    route_centered_config: RouteCenteredConfig
    traffic_profile: TrafficProfile
    protected_regions: tuple[ProtectedRegionSpec, ...]
    corridor_candidates: tuple[RouteCorridorCandidate, ...]
    selection_records: tuple
    sampled_route_points: tuple[TransformSpec, ...]


def reference_route_from_qualified_route(route: QualifiedRoute) -> ReferenceRouteDefinition:
    sampled_points = tuple(sample.transform for sample in route.sampled_waypoints)
    return ReferenceRouteDefinition(
        route_id=route.route_definition.route_id,
        map_name=route.route_definition.map_name,
        start_transform=route.route_definition.start_transform,
        destination_transform=route.route_definition.destination_transform,
        sampled_route_waypoints=sampled_points,
    )


def build_phase4_route_centered_config(
    scenario_config: ScenarioConfig,
    *,
    target_route_vehicle_count: int | None = None,
) -> RouteCenteredConfig:
    return RouteCenteredConfig(
        enabled=True,
        route_file="phase4_generated_from_reviewed_bank",
        route_id=None,
        corridor_half_width_m=float(scenario_config.corridor_half_width_m),
        route_sampling_interval_m=float(scenario_config.route_sampling_interval_m),
        spawn_start_offset_m=float(scenario_config.spawn_start_offset_m),
        spawn_end_offset_m=float(scenario_config.spawn_end_offset_m),
        protected_ego_radius_m=float(scenario_config.protected_ego_radius_m),
        minimum_longitudinal_spacing_m=scenario_config.minimum_longitudinal_spacing_m,
        target_route_vehicle_count=target_route_vehicle_count,
        include_ego_lane=True,
        include_first_left_lane=True,
        include_second_left_lane=True,
        include_right_lane=False,
        same_direction_only=True,
        spectator_mode=str(scenario_config.spectator_mode),
        draw_route_corridor=False,
    )


def build_controlled_actor_protected_regions(
    definition: ScenarioDefinition,
    *,
    radius_m: float,
    ego_radius_m: float | None = None,
    lead_radius_m: float | None = None,
) -> tuple[ProtectedRegionSpec, ...]:
    regions = []
    for actor in definition.controlled_actors:
        region_radius_m = float(radius_m)
        if actor.role == ControlledActorRole.EGO and ego_radius_m is not None:
            region_radius_m = float(ego_radius_m)
        elif actor.role == ControlledActorRole.LEAD and lead_radius_m is not None:
            region_radius_m = float(lead_radius_m)
        regions.append(
            ProtectedRegionSpec(
                label=f"{actor.role.value.lower()}_protected",
                center=actor.spawn_spec.transform,
                radius_m=region_radius_m,
            )
        )
    return tuple(regions)


def resolve_phase4_traffic_profile(
    profile_name: str,
    *,
    available_spawn_points: int,
    tm_seed: int,
    map_name: str,
    requested_vehicle_count: int | None = None,
    protected_radius_m: float | None = None,
    warmup_seconds: float | None = None,
    observation_seconds: float | None = None,
) -> TrafficProfile:
    key = str(profile_name or "ZERO").strip().upper()
    if key == "ZERO":
        zero_profile = resolve_traffic_profile(
            "light",
            available_spawn_points=available_spawn_points,
            tm_seed=tm_seed,
            map_name=map_name,
            requested_vehicle_count=0,
            warmup_seconds=warmup_seconds,
            observation_seconds=observation_seconds,
            protected_radius_m=protected_radius_m,
        )
        return replace(zero_profile, name="zero")
    mapping = {
        "LIGHT": "light",
        "MEDIUM": "medium",
        "DENSE": "dense",
        "HARD": "dense",
    }
    return resolve_traffic_profile(
        mapping.get(key, "light"),
        available_spawn_points=available_spawn_points,
        tm_seed=tm_seed,
        map_name=map_name,
        requested_vehicle_count=requested_vehicle_count,
        warmup_seconds=warmup_seconds,
        observation_seconds=observation_seconds,
        protected_radius_m=protected_radius_m,
    )


def prepare_background_runtime(
    *,
    world_map,
    route: QualifiedRoute,
    scenario_config: ScenarioConfig,
    definition: ScenarioDefinition,
    traffic_profile_name: str,
    tm_seed: int,
) -> ScenarioBackgroundRuntime:
    reference_route = reference_route_from_qualified_route(route)
    ego_route_distance_m = float(definition.ego_actor.spawn_spec.route_distance_m)
    route_centered_config = build_phase4_route_centered_config(
        scenario_config,
        target_route_vehicle_count=definition.background_requested_vehicle_count,
    )
    protected_regions = build_controlled_actor_protected_regions(
        definition,
        radius_m=max(float(scenario_config.protected_ego_radius_m), 10.0),
        ego_radius_m=25.0,
        lead_radius_m=35.0,
    )
    candidate_route_points, backward_context_distance_m = extend_route_points_with_backward_context(
        world_map,
        reference_route.sampled_route_waypoints,
        backward_distance_m=max(0.0, 150.0 - ego_route_distance_m),
        sampling_interval_m=route_centered_config.route_sampling_interval_m,
    )
    candidate_route_definition = replace(
        reference_route,
        sampled_route_waypoints=tuple(candidate_route_points),
    )
    corridor_candidates, selection_records, sampled_route_points = build_route_corridor_candidates(
        world_map,
        route_definition=candidate_route_definition,
        route_config=route_centered_config,
        protected_regions=protected_regions,
    )
    ego_distance_in_candidate_context_m = ego_route_distance_m + backward_context_distance_m
    corridor_candidates = tuple(
        replace(
            candidate,
            distance_from_ego_start_m=float(candidate.route_longitudinal_m) - ego_distance_in_candidate_context_m,
        )
        for candidate in corridor_candidates
    )
    selection_records = tuple(
        replace(
            record,
            distance_from_ego_start_m=None
            if record.route_longitudinal_m is None
            else float(record.route_longitudinal_m) - ego_distance_in_candidate_context_m,
        )
        for record in selection_records
    )
    traffic_profile = resolve_phase4_traffic_profile(
        traffic_profile_name,
        available_spawn_points=len(corridor_candidates),
        tm_seed=int(tm_seed),
        map_name=route.route_definition.map_name,
        requested_vehicle_count=definition.background_requested_vehicle_count,
        protected_radius_m=max(float(scenario_config.protected_ego_radius_m), 10.0),
        warmup_seconds=scenario_config.warmup_seconds,
        observation_seconds=scenario_config.observation_seconds,
    )
    return ScenarioBackgroundRuntime(
        route_definition=reference_route,
        route_centered_config=route_centered_config,
        traffic_profile=traffic_profile,
        protected_regions=protected_regions,
        corridor_candidates=corridor_candidates,
        selection_records=selection_records,
        sampled_route_points=sampled_route_points,
    )


def spawn_background_traffic(
    *,
    world,
    registry,
    role_prefix: str,
    created_timestamp_s: float,
    runtime: ScenarioBackgroundRuntime,
    seed: int,
    tm_controller,
) -> tuple[tuple, SpawnReport]:
    blueprint_library = world.get_blueprint_library()
    allowed_blueprints = filter_vehicle_blueprints(blueprint_library, DEFAULT_BLUEPRINT_FILTER)
    spawner = BackgroundVehicleSpawner(
        world=world,
        registry=registry,
        role_prefix=role_prefix,
        rng=random.Random(int(seed)),
        traffic_manager_controller=tm_controller,
        traffic_profile=runtime.traffic_profile,
    )
    actors, spawn_report = spawner.spawn(
        allowed_blueprints=allowed_blueprints,
        protected_regions=runtime.protected_regions,
        map_name=runtime.route_definition.map_name,
        created_timestamp_s=float(created_timestamp_s),
        route_corridor_candidates=runtime.corridor_candidates,
        route_selection_records=tuple(runtime.selection_records),
    )
    return actors, spawn_report


def route_centered_summary_for_background(
    *,
    latest_sample_rows: tuple[dict, ...],
    runtime: ScenarioBackgroundRuntime,
    profile_name: str,
):
    return summarize_route_centered_traffic(
        latest_sample_rows=latest_sample_rows,
        route_definition=runtime.route_definition,
        route_config=runtime.route_centered_config,
        corridor_candidates=runtime.corridor_candidates,
        sampled_route_points=runtime.sampled_route_points,
        profile_name=profile_name,
    )


def build_background_traffic_manager_config(
    traffic_profile: TrafficProfile,
    *,
    port: int,
    seed: int,
) -> TrafficManagerConfig:
    return TrafficManagerConfig(
        port=int(port),
        synchronous_mode=True,
        seed=int(seed),
        hybrid_physics_enabled=bool(traffic_profile.hybrid_physics_enabled),
        hybrid_physics_radius_m=70.0,
        automatic_lane_change=bool(traffic_profile.automatic_lane_change),
        global_speed_difference_percentage_min=float(traffic_profile.speed_difference_percentage_min),
        global_speed_difference_percentage_max=float(traffic_profile.speed_difference_percentage_max),
        follow_distance_m=float(traffic_profile.follow_distance_m),
        ignore_lights_percentage=float(traffic_profile.ignore_lights_percentage),
        ignore_signs_percentage=float(traffic_profile.ignore_signs_percentage),
    )
