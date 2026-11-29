"""Environment lifecycle boundary for CARLA session management."""

from .actor_registry import ProjectActorRegistry, build_project_role_name, parse_project_role_name
from .reports import make_run_id, to_serializable, utc_timestamp, write_json
from .route_centered import (
    build_route_corridor_candidates,
    classify_route_relevant_density,
    collect_route_lane_group_waypoints,
    densify_route_points,
    draw_route_corridor_debug,
    ensure_route_matches_map,
    is_same_direction_lane,
    load_reference_route,
    set_spectator_route_view,
    summarize_route_centered_traffic,
    write_route_centered_artifacts,
)
from .session import CarlaSessionManager, SessionScope
from .settings import (
    apply_session_settings,
    capture_world_settings,
    map_name_aliases,
    map_names_match,
    normalize_host,
    normalize_map_name,
    resolve_requested_map_name,
    restore_world_settings,
    world_settings_match,
)
from .traffic_clusters import StationaryClusterMonitor, classify_stationary_cluster
from .traffic_config import DEFAULT_BLUEPRINT_FILTER, DEFAULT_PROFILE_DEFINITIONS, resolve_traffic_profile
from .traffic_health import build_performance_summary, summarize_traffic_health
from .traffic_manager import TrafficManagerController
from .traffic_monitor import MovementThresholds, TrafficMonitor, classify_actor_health_state
from .traffic_validation import BackgroundTrafficValidationService, DEFAULT_PHASE2_MULTI_MAPS, TrafficValidationPlan
from .vehicle_blueprints import filter_vehicle_blueprints, is_allowed_vehicle_blueprint
from .vehicle_spawner import BackgroundVehicleSpawner, filter_route_corridor_candidates, filter_spawn_points
from .validation import DEFAULT_MULTI_MAPS, SessionValidationService, ValidationPlan

__all__ = [name for name in globals() if not name.startswith("_")]
