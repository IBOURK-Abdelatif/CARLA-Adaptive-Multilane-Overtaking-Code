"""Environment and lifecycle contracts for CARLA session management."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .routing_types import TransformSpec


def _normalize_host_value(host: str) -> str:
    normalized = str(host or "").strip()
    if not normalized or normalized.lower() == "localhost":
        return "127.0.0.1"
    return normalized


def _normalize_map_token(map_name: str) -> str:
    normalized = str(map_name or "").strip().replace("\\", "/")
    if not normalized:
        raise ValueError("map_name must not be empty.")
    return normalized.split("/")[-1]


def _map_aliases(map_name: str) -> tuple[str, ...]:
    token = _normalize_map_token(map_name)
    aliases = [token.lower()]
    if token.lower().endswith("_opt"):
        aliases.append(token[:-4].lower())
    elif token.lower().startswith("town"):
        aliases.append(f"{token}_Opt".lower())
    return tuple(dict.fromkeys(aliases))


class ActorRole(str, Enum):
    VALIDATION_ACTOR = "validation_actor"
    EGO_VEHICLE = "ego_vehicle"
    SCENARIO_VEHICLE = "scenario_vehicle"
    LEAD_VEHICLE = "lead_vehicle"
    PASSING_LANE_FRONT = "passing_lane_front"
    PASSING_LANE_REAR = "passing_lane_rear"
    TARGET_LANE_FRONT = "target_lane_front"
    TARGET_LANE_REAR = "target_lane_rear"
    BACKGROUND_VEHICLE = "background_vehicle"
    SENSOR = "sensor"
    WALKER = "walker"
    WALKER_CONTROLLER = "walker_controller"


class MapValidationStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    SKIPPED_NOT_AVAILABLE = "SKIPPED_NOT_AVAILABLE"


@dataclass(frozen=True)
class EnvironmentConfig:
    host: str
    port: int
    traffic_manager_port: int
    map_name: str
    synchronous_mode: bool
    fixed_delta_seconds: float
    seed: int
    timeout_seconds: float = 15.0
    hybrid_physics_enabled: bool = False
    hybrid_physics_radius_m: float = 70.0
    no_rendering_mode: bool = False
    validation_tick_count: int = 5
    project_role_prefix: str = "carla_rule_based_adas"

    def __post_init__(self) -> None:
        if self.port <= 0:
            raise ValueError("port must be positive.")
        if self.traffic_manager_port <= 0:
            raise ValueError("traffic_manager_port must be positive.")
        if self.fixed_delta_seconds <= 0.0:
            raise ValueError("fixed_delta_seconds must be positive.")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive.")
        if self.validation_tick_count <= 0:
            raise ValueError("validation_tick_count must be positive.")
        if not str(self.project_role_prefix or "").strip():
            raise ValueError("project_role_prefix must not be empty.")
        _normalize_map_token(self.map_name)

    @property
    def normalized_host(self) -> str:
        return _normalize_host_value(self.host)

    @property
    def normalized_map_name(self) -> str:
        return _normalize_map_token(self.map_name)

    @property
    def normalized_map_aliases(self) -> tuple[str, ...]:
        return _map_aliases(self.map_name)


@dataclass(frozen=True)
class ConnectionReport:
    reachable: bool
    requested_map_name: str
    current_map_name: str | None
    client_version: str | None
    server_version: str | None
    connection_duration_s: float
    error: str | None = None


@dataclass(frozen=True)
class MapLoadReport:
    requested_map_name: str
    resolved_map_name: str | None
    original_map_name: str | None
    final_map_name: str | None
    load_performed: bool
    load_duration_s: float
    available_maps: tuple[str, ...]
    error: str | None = None


@dataclass(frozen=True)
class TrafficManagerReport:
    port: int
    synchronous_mode: bool
    seed: int
    hybrid_physics_enabled: bool
    hybrid_physics_radius_m: float
    configuration_succeeded: bool
    error: str | None = None


@dataclass(frozen=True)
class WorldSettingsSnapshot:
    synchronous_mode: bool | None
    fixed_delta_seconds: float | None
    no_rendering_mode: bool | None
    substepping: bool | None
    max_substep_delta_time: float | None
    max_substeps: int | None
    deterministic_ragdolls: bool | None = None


@dataclass(frozen=True)
class ActorRecord:
    actor_id: int
    actor_type: str
    project_role: ActorRole
    map_name: str
    creation_timestamp_s: float
    spawn_transform: TransformSpec | None
    ownership_status: str
    destroyed: bool = False
    destruction_result: str | None = None


@dataclass(frozen=True)
class ActorInventoryEntry:
    actor_id: int
    actor_type: str
    role_name: str | None
    project_role: str | None
    alive: bool
    map_name: str


@dataclass(frozen=True)
class CleanupAction:
    actor_id: int
    actor_type: str
    role_name: str | None
    phase: str
    success: bool
    message: str | None = None


@dataclass(frozen=True)
class CleanupReport:
    pre_cleanup_stale_actor_count: int
    registered_actor_count: int
    actions: tuple[CleanupAction, ...]
    all_project_actors_destroyed: bool
    restoration_attempted: bool
    restoration_succeeded: bool
    remaining_project_actor_ids: tuple[int, ...]
    error: str | None = None


@dataclass(frozen=True)
class ExceptionReport:
    raised: bool
    exception_type: str | None
    message: str | None
    traceback_text: str | None


@dataclass(frozen=True)
class SessionSummary:
    run_id: str
    status: MapValidationStatus
    requested_map_name: str
    final_map_name: str | None
    attempt_kind: str
    expected_exception_test: bool
    tick_count_requested: int
    tick_count_completed: int
    connection_report: ConnectionReport | None
    map_load_report: MapLoadReport | None
    traffic_manager_report: TrafficManagerReport | None
    world_settings_before: WorldSettingsSnapshot | None
    world_settings_applied: WorldSettingsSnapshot | None
    world_settings_after: WorldSettingsSnapshot | None
    cleanup_report: CleanupReport | None
    exception_report: ExceptionReport
    actor_inventory_before_count: int
    actor_inventory_after_setup_count: int
    actor_inventory_after_cleanup_count: int
    artifact_paths: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MapLifecycleSummary:
    map_name: str
    status: MapValidationStatus
    attempt_run_ids: tuple[str, ...]
    normal_attempts: int
    successful_attempts: int
    failed_attempts: int
    skipped_attempts: int
    exception_cleanup_verified: bool
    artifact_paths: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SweepSummary:
    sweep_id: str
    mode: str
    status: MapValidationStatus
    map_summaries: tuple[MapLifecycleSummary, ...]
    artifact_root: str
    notes: tuple[str, ...] = ()
