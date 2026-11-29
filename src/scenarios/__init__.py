"""Phase 4 valid-scenario generation and validation helpers."""

from .background_traffic import (
    ScenarioBackgroundRuntime,
    build_controlled_actor_protected_regions,
    build_phase4_route_centered_config,
    prepare_background_runtime,
    reference_route_from_qualified_route,
    resolve_phase4_traffic_profile,
    route_centered_summary_for_background,
    spawn_background_traffic,
)
from .config import ReviewedRouteBankBundle, load_reviewed_route_bank, load_scenario_config, route_lookup
from .controlled_actors import (
    ControlledActorHandle,
    apply_initial_motion_profiles,
    controlled_actor_inventory_rows,
    controlled_actor_state_rows,
    spawn_controlled_actors,
    update_motion_profiles,
    validate_controlled_actor_motion,
)
from .generator import build_fixed_scenario_definition, build_route_traffic_scenario_definition, generate_random_scenario_definition
from .manifest import (
    build_background_payload,
    build_scenario_manifest,
    planned_actor_inventory_rows,
    planned_actor_state_rows,
    planned_spawn_geometry_rows,
    write_scenario_artifacts,
)
from .profiles import apply_weather_category, build_motion_profile_parameters, initial_speed_for_actor, speed_for_motion_profile, weather_parameters_for_category
from .randomization import (
    allowed_usage_categories_for_level,
    build_level_seed_partition_summary,
    classify_invalid_reason_from_error,
    fixed_scenario_definitions,
    random_scenario_bank,
    resolve_master_seed_values,
    retry_random_scenario_definition,
    seed_space_overlap,
)
from .reproducibility import build_seed_bundle, derive_sub_seed, rng_from_seed
from .validator import build_spawn_spec, sample_at_distance, select_corridor, validate_geometry, validate_scenario_definition

__all__ = [name for name in globals() if not name.startswith("_")]
