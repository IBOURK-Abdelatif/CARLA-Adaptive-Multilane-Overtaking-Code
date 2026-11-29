"""Phase 2 traffic-profile configuration and map-aware count selection."""
from __future__ import annotations

from dataclasses import replace

from contracts.traffic_types import BlueprintFilterConfig, TrafficProfile, TrafficProfileDefinition


DEFAULT_BLUEPRINT_FILTER = BlueprintFilterConfig()


DEFAULT_PROFILE_DEFINITIONS = {
    "light": TrafficProfileDefinition(
        name="light",
        min_vehicle_count=10,
        max_vehicle_count=20,
        density_fraction_of_spawn_points=0.12,
        minimum_spawn_spacing_m=18.0,
        protected_radius_m=28.0,
        warmup_seconds=4.0,
        observation_seconds=8.0,
        max_spawn_attempt_multiplier=5.0,
        speed_difference_percentage_min=-5.0,
        speed_difference_percentage_max=12.0,
        follow_distance_m=8.0,
    ),
    "medium": TrafficProfileDefinition(
        name="medium",
        min_vehicle_count=25,
        max_vehicle_count=40,
        density_fraction_of_spawn_points=0.24,
        minimum_spawn_spacing_m=14.0,
        protected_radius_m=32.0,
        warmup_seconds=5.0,
        observation_seconds=10.0,
        max_spawn_attempt_multiplier=5.0,
        speed_difference_percentage_min=-8.0,
        speed_difference_percentage_max=18.0,
        follow_distance_m=7.0,
    ),
    "dense": TrafficProfileDefinition(
        name="dense",
        min_vehicle_count=45,
        max_vehicle_count=70,
        density_fraction_of_spawn_points=0.38,
        minimum_spawn_spacing_m=12.0,
        protected_radius_m=36.0,
        warmup_seconds=6.0,
        observation_seconds=12.0,
        max_spawn_attempt_multiplier=6.0,
        speed_difference_percentage_min=-10.0,
        speed_difference_percentage_max=20.0,
        follow_distance_m=6.5,
    ),
}


def get_profile_definition(name: str) -> TrafficProfileDefinition:
    key = str(name or "").strip().lower()
    if key not in DEFAULT_PROFILE_DEFINITIONS:
        raise ValueError(f"Unknown traffic profile: {name}")
    return DEFAULT_PROFILE_DEFINITIONS[key]


def resolve_map_aware_vehicle_count(
    definition: TrafficProfileDefinition,
    available_spawn_points: int,
    override_count: int | None = None,
) -> int:
    available = max(int(available_spawn_points), 0)
    if override_count is not None:
        return max(0, min(int(override_count), available))
    if available <= 0:
        return 0

    density_target = int(round(available * float(definition.density_fraction_of_spawn_points)))
    if density_target <= 0:
        density_target = definition.min_vehicle_count

    soft_cap = max(1, int(round(available * 0.70)))
    selected = max(definition.min_vehicle_count, density_target)
    selected = min(selected, definition.max_vehicle_count, soft_cap, available)
    return max(0, selected)


def resolve_traffic_profile(
    name: str,
    *,
    available_spawn_points: int,
    tm_seed: int,
    map_name: str,
    requested_vehicle_count: int | None = None,
    warmup_seconds: float | None = None,
    observation_seconds: float | None = None,
    protected_radius_m: float | None = None,
    blueprint_filter: BlueprintFilterConfig | None = None,
) -> TrafficProfile:
    definition = get_profile_definition(name)
    selected_vehicle_count = resolve_map_aware_vehicle_count(
        definition,
        available_spawn_points=available_spawn_points,
        override_count=requested_vehicle_count,
    )
    effective_definition = definition
    if warmup_seconds is not None:
        effective_definition = replace(effective_definition, warmup_seconds=float(warmup_seconds))
    if observation_seconds is not None:
        effective_definition = replace(
            effective_definition,
            observation_seconds=float(observation_seconds),
        )
    if protected_radius_m is not None:
        effective_definition = replace(
            effective_definition,
            protected_radius_m=float(protected_radius_m),
        )

    max_spawn_attempts = max(
        selected_vehicle_count,
        int(round(max(1, selected_vehicle_count) * effective_definition.max_spawn_attempt_multiplier)),
    )
    return TrafficProfile(
        name=effective_definition.name,
        requested_vehicle_count=selected_vehicle_count,
        max_spawn_attempts=max_spawn_attempts,
        minimum_spawn_spacing_m=effective_definition.minimum_spawn_spacing_m,
        protected_radius_m=effective_definition.protected_radius_m,
        warmup_seconds=effective_definition.warmup_seconds,
        observation_seconds=effective_definition.observation_seconds,
        tm_seed=int(tm_seed),
        speed_difference_percentage_min=effective_definition.speed_difference_percentage_min,
        speed_difference_percentage_max=effective_definition.speed_difference_percentage_max,
        follow_distance_m=effective_definition.follow_distance_m,
        hybrid_physics_enabled=effective_definition.hybrid_physics_enabled,
        automatic_lane_change=effective_definition.automatic_lane_change,
        ignore_lights_percentage=effective_definition.ignore_lights_percentage,
        ignore_signs_percentage=effective_definition.ignore_signs_percentage,
        blueprint_filter=blueprint_filter or DEFAULT_BLUEPRINT_FILTER,
        available_spawn_points=max(int(available_spawn_points), 0),
        map_name=str(map_name),
    )
