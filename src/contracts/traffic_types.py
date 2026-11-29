"""Background-traffic contracts for Phase 2 environment validation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .routing_types import TransformSpec


class TrafficRunStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    ENVIRONMENT_INVALID = "ENVIRONMENT_INVALID"
    BLOCKED = "BLOCKED"


class TrafficActorState(str, Enum):
    SPAWNED = "SPAWNED"
    INITIALIZING = "INITIALIZING"
    MOVING = "MOVING"
    SLOW_MOVING = "SLOW_MOVING"
    TEMPORARILY_STOPPED = "TEMPORARILY_STOPPED"
    TRAFFIC_LIGHT_STOP = "TRAFFIC_LIGHT_STOP"
    JUNCTION_QUEUE = "JUNCTION_QUEUE"
    BLOCKED_BY_VEHICLE = "BLOCKED_BY_VEHICLE"
    POSSIBLY_STUCK = "POSSIBLY_STUCK"
    CONFIRMED_STUCK = "CONFIRMED_STUCK"
    DESTROYED = "DESTROYED"
    INVALID = "INVALID"
    UNKNOWN = "UNKNOWN"


class StationaryClusterClassification(str, Enum):
    VALID_TRAFFIC_LIGHT_QUEUE = "VALID_TRAFFIC_LIGHT_QUEUE"
    VALID_JUNCTION_QUEUE = "VALID_JUNCTION_QUEUE"
    TEMPORARY_CONGESTION = "TEMPORARY_CONGESTION"
    POSSIBLE_SPAWN_CLUSTER = "POSSIBLE_SPAWN_CLUSTER"
    UNEXPLAINED_STATIONARY_CLUSTER = "UNEXPLAINED_STATIONARY_CLUSTER"


class RouteLaneGroup(str, Enum):
    EGO = "ego_lane"
    FIRST_LEFT = "first_left_lane"
    SECOND_LEFT = "second_left_lane"
    RIGHT = "right_lane"
    OTHER = "other_lane"


class RouteRelevantDensityResult(str, Enum):
    HEALTHY = "HEALTHY"
    NO_ROUTE_CORRIDOR_TRAFFIC = "NO_ROUTE_CORRIDOR_TRAFFIC"
    SPARSE_ROUTE_TRAFFIC = "SPARSE_ROUTE_TRAFFIC"
    INSUFFICIENT_AHEAD_ROUTE_TRAFFIC = "INSUFFICIENT_AHEAD_ROUTE_TRAFFIC"
    LANE_COVERAGE_INSUFFICIENT = "LANE_COVERAGE_INSUFFICIENT"
    EXCESSIVE_EMPTY_ROUTE_SEGMENT = "EXCESSIVE_EMPTY_ROUTE_SEGMENT"


@dataclass(frozen=True)
class ProtectedRegionSpec:
    label: str
    center: TransformSpec
    radius_m: float

    def __post_init__(self) -> None:
        if self.radius_m <= 0.0:
            raise ValueError("radius_m must be positive.")


@dataclass(frozen=True)
class ObservationRegionSpec:
    label: str
    center: TransformSpec
    radius_m: float

    def __post_init__(self) -> None:
        if self.radius_m <= 0.0:
            raise ValueError("radius_m must be positive.")


@dataclass(frozen=True)
class BlueprintFilterConfig:
    include_patterns: tuple[str, ...] = ("vehicle.*",)
    excluded_keywords: tuple[str, ...] = (
        "bike",
        "bicycle",
        "motorcycle",
        "vespa",
        "yamaha",
        "kawasaki",
        "harley",
        "ambulance",
        "firetruck",
        "police",
        "truck",
        "trailer",
        "carlacola",
        "sprinter",
    )
    required_wheels: int = 4

    def __post_init__(self) -> None:
        if self.required_wheels <= 0:
            raise ValueError("required_wheels must be positive.")


@dataclass(frozen=True)
class TrafficProfileDefinition:
    name: str
    min_vehicle_count: int
    max_vehicle_count: int
    density_fraction_of_spawn_points: float
    minimum_spawn_spacing_m: float
    protected_radius_m: float
    warmup_seconds: float
    observation_seconds: float
    max_spawn_attempt_multiplier: float
    speed_difference_percentage_min: float
    speed_difference_percentage_max: float
    follow_distance_m: float
    hybrid_physics_enabled: bool = False
    automatic_lane_change: bool = False
    ignore_lights_percentage: float = 0.0
    ignore_signs_percentage: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.name or "").strip():
            raise ValueError("name must not be empty.")
        if self.min_vehicle_count < 0:
            raise ValueError("min_vehicle_count must be non-negative.")
        if self.max_vehicle_count < self.min_vehicle_count:
            raise ValueError("max_vehicle_count must be >= min_vehicle_count.")
        if self.density_fraction_of_spawn_points < 0.0:
            raise ValueError("density_fraction_of_spawn_points must be non-negative.")
        if self.minimum_spawn_spacing_m < 0.0:
            raise ValueError("minimum_spawn_spacing_m must be non-negative.")
        if self.protected_radius_m < 0.0:
            raise ValueError("protected_radius_m must be non-negative.")
        if self.warmup_seconds < 0.0:
            raise ValueError("warmup_seconds must be non-negative.")
        if self.observation_seconds <= 0.0:
            raise ValueError("observation_seconds must be positive.")
        if self.max_spawn_attempt_multiplier < 1.0:
            raise ValueError("max_spawn_attempt_multiplier must be at least 1.0.")
        if self.follow_distance_m <= 0.0:
            raise ValueError("follow_distance_m must be positive.")


@dataclass(frozen=True)
class TrafficProfile:
    name: str
    requested_vehicle_count: int
    max_spawn_attempts: int
    minimum_spawn_spacing_m: float
    protected_radius_m: float
    warmup_seconds: float
    observation_seconds: float
    tm_seed: int
    speed_difference_percentage_min: float
    speed_difference_percentage_max: float
    follow_distance_m: float
    hybrid_physics_enabled: bool
    automatic_lane_change: bool
    ignore_lights_percentage: float
    ignore_signs_percentage: float
    blueprint_filter: BlueprintFilterConfig
    available_spawn_points: int
    map_name: str

    def __post_init__(self) -> None:
        if self.requested_vehicle_count < 0:
            raise ValueError("requested_vehicle_count must be non-negative.")
        if self.max_spawn_attempts < 0:
            raise ValueError("max_spawn_attempts must be non-negative.")
        if self.available_spawn_points < 0:
            raise ValueError("available_spawn_points must be non-negative.")


@dataclass(frozen=True)
class ReferenceRouteDefinition:
    route_id: str
    map_name: str
    start_transform: TransformSpec
    destination_transform: TransformSpec
    sampled_route_waypoints: tuple[TransformSpec, ...]

    def __post_init__(self) -> None:
        if not str(self.route_id or "").strip():
            raise ValueError("route_id must not be empty.")
        if not str(self.map_name or "").strip():
            raise ValueError("map_name must not be empty.")
        if not self.sampled_route_waypoints:
            raise ValueError("sampled_route_waypoints must not be empty.")


@dataclass(frozen=True)
class RouteCenteredConfig:
    enabled: bool = False
    route_file: str | None = None
    route_id: str | None = None
    corridor_half_width_m: float = 12.0
    route_sampling_interval_m: float = 7.5
    spawn_start_offset_m: float = 20.0
    spawn_end_offset_m: float = 20.0
    protected_ego_radius_m: float = 32.0
    minimum_longitudinal_spacing_m: float | None = None
    maximum_spawn_attempts: int | None = None
    target_route_vehicle_count: int | None = None
    route_density_fraction: float | None = None
    include_ego_lane: bool = True
    include_first_left_lane: bool = True
    include_second_left_lane: bool = True
    include_right_lane: bool = False
    same_direction_only: bool = True
    exclude_junction_points: bool = True
    ahead_distance_windows_m: tuple[float, ...] = (50.0, 100.0, 200.0, 400.0)
    spectator_mode: str = "off"
    draw_route_corridor: bool = False

    def __post_init__(self) -> None:
        if self.enabled and not str(self.route_file or "").strip():
            raise ValueError("route_file must be provided when route-centered mode is enabled.")
        if self.corridor_half_width_m <= 0.0:
            raise ValueError("corridor_half_width_m must be positive.")
        if self.route_sampling_interval_m <= 0.0:
            raise ValueError("route_sampling_interval_m must be positive.")
        if self.spawn_start_offset_m < 0.0:
            raise ValueError("spawn_start_offset_m must be non-negative.")
        if self.spawn_end_offset_m < 0.0:
            raise ValueError("spawn_end_offset_m must be non-negative.")
        if self.protected_ego_radius_m <= 0.0:
            raise ValueError("protected_ego_radius_m must be positive.")
        if self.minimum_longitudinal_spacing_m is not None and self.minimum_longitudinal_spacing_m < 0.0:
            raise ValueError("minimum_longitudinal_spacing_m must be non-negative when provided.")
        if self.maximum_spawn_attempts is not None and self.maximum_spawn_attempts < 0:
            raise ValueError("maximum_spawn_attempts must be non-negative when provided.")
        if self.target_route_vehicle_count is not None and self.target_route_vehicle_count < 0:
            raise ValueError("target_route_vehicle_count must be non-negative when provided.")
        if self.route_density_fraction is not None and self.route_density_fraction < 0.0:
            raise ValueError("route_density_fraction must be non-negative when provided.")
        if not self.include_ego_lane and not self.include_first_left_lane and not self.include_second_left_lane and not self.include_right_lane:
            raise ValueError("At least one lane group must be enabled in route-centered mode.")
        if not self.ahead_distance_windows_m:
            raise ValueError("ahead_distance_windows_m must not be empty.")


@dataclass(frozen=True)
class RouteCorridorCandidate:
    candidate_index: int
    map_name: str
    transform: TransformSpec
    road_id: int | None
    section_id: int | None
    lane_id: int | None
    lane_type: str
    lane_group: RouteLaneGroup
    lane_rank: int
    same_direction: bool
    route_longitudinal_m: float
    distance_from_route_point_m: float
    distance_from_ego_start_m: float


@dataclass(frozen=True)
class RouteDensityWindowSummary:
    window_start_m: float
    window_end_m: float
    vehicle_count: int
    moving_count: int


@dataclass(frozen=True)
class RouteLaneOccupancySummary:
    lane_group: RouteLaneGroup
    lane_rank: int
    vehicle_count: int
    moving_count: int
    stopped_count: int
    vehicles_ahead_count: int
    nearest_ahead_distance_m: float | None


@dataclass(frozen=True)
class RouteCenteredTrafficSummary:
    route_id: str
    map_name: str
    status: TrafficRunStatus
    route_length_observed_m: float
    route_corridor_vehicle_count: int
    route_corridor_moving_count: int
    route_corridor_stopped_count: int
    vehicles_per_route_km: float
    moving_vehicles_per_route_km: float
    ego_lane_vehicle_count: int
    first_left_lane_vehicle_count: int
    second_left_lane_vehicle_count: int
    right_lane_vehicle_count: int
    vehicles_ahead_in_ego_lane: int
    vehicles_ahead_in_first_left_lane: int
    vehicles_ahead_in_second_left_lane: int
    nearest_ahead_distance_ego_lane: float | None
    nearest_ahead_distance_first_left_lane: float | None
    nearest_ahead_distance_second_left_lane: float | None
    route_sections_with_traffic_percentage: float
    maximum_empty_route_segment_m: float
    route_relevant_density_result: RouteRelevantDensityResult
    lane_occupancy: tuple[RouteLaneOccupancySummary, ...]
    distance_windows: tuple[RouteDensityWindowSummary, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrafficManagerConfig:
    port: int
    synchronous_mode: bool
    seed: int
    hybrid_physics_enabled: bool
    hybrid_physics_radius_m: float
    automatic_lane_change: bool
    global_speed_difference_percentage_min: float
    global_speed_difference_percentage_max: float
    follow_distance_m: float
    ignore_lights_percentage: float
    ignore_signs_percentage: float

    def __post_init__(self) -> None:
        if self.port <= 0:
            raise ValueError("port must be positive.")
        if self.hybrid_physics_radius_m <= 0.0:
            raise ValueError("hybrid_physics_radius_m must be positive.")
        if self.follow_distance_m <= 0.0:
            raise ValueError("follow_distance_m must be positive.")


@dataclass(frozen=True)
class SpawnSelectionRecord:
    candidate_index: int
    x: float
    y: float
    z: float
    accepted: bool
    reason: str
    map_name: str | None = None
    road_id: int | None = None
    section_id: int | None = None
    lane_id: int | None = None
    lane_type: str | None = None
    same_direction: bool | None = None
    lane_group: str | None = None
    lane_rank: int | None = None
    route_longitudinal_m: float | None = None
    distance_from_route_point_m: float | None = None
    distance_from_ego_start_m: float | None = None


@dataclass(frozen=True)
class SpawnAttemptRecord:
    actor_id: int | None
    blueprint_id: str | None
    role_name: str
    spawn_transform: TransformSpec
    success: bool
    failure_reason: str | None


@dataclass(frozen=True)
class SpawnReport:
    requested_vehicle_count: int
    available_spawn_points: int
    candidate_spawn_points: int
    selected_spawn_points: int
    successful_spawns: int
    failed_spawns: int
    max_spawn_attempts: int
    failed_spawn_reasons: dict[str, int]
    selected_blueprints: tuple[str, ...]
    selection_records: tuple[SpawnSelectionRecord, ...]
    attempt_records: tuple[SpawnAttemptRecord, ...]
    route_centered_candidate_count: int | None = None


@dataclass(frozen=True)
class TrafficActorSummary:
    actor_id: int
    blueprint_id: str
    spawn_transform: TransformSpec | None
    final_state: TrafficActorState
    road_id: int | None
    lane_id: int | None
    distance_travelled_m: float
    first_meaningful_motion_delay_s: float | None
    time_since_last_meaningful_movement_s: float
    max_stopped_duration_s: float
    at_traffic_light_samples: int
    at_junction_samples: int
    destroyed: bool


@dataclass(frozen=True)
class TrafficClusterRecord:
    cluster_id: str
    actor_ids: tuple[int, ...]
    classification: StationaryClusterClassification
    center_x: float
    center_y: float
    road_id: int | None
    lane_id: int | None
    duration_s: float
    nearby_traffic_light_state: str | None
    nearby_junction: bool
    moved_later: bool


@dataclass(frozen=True)
class TrafficPerformanceSummary:
    ticks_requested: int
    ticks_completed: int
    simulation_time_seconds: float
    wall_clock_time_seconds: float
    real_time_factor: float
    average_wall_clock_per_tick_s: float
    max_wall_clock_per_tick_s: float
    actor_count_peak: int
    map_name: str
    profile_name: str
    rendering_mode: str | None


@dataclass(frozen=True)
class TrafficHealthSummary:
    status: TrafficRunStatus
    map_name: str
    profile_name: str
    requested_vehicle_count: int
    spawned_vehicle_count: int
    moving_vehicle_count: int
    slow_moving_vehicle_count: int
    traffic_light_stop_count: int
    junction_queue_count: int
    blocked_by_vehicle_count: int
    possibly_stuck_count: int
    confirmed_stuck_count: int
    destroyed_count: int
    invalid_count: int
    unexplained_stationary_cluster_count: int
    candidate_exhaustion: bool
    movement_ratio: float
    exempt_stop_count: int
    cleanup_success: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackgroundTrafficRunSummary:
    run_id: str
    status: TrafficRunStatus
    map_name: str
    profile_name: str
    seed: int
    requested_vehicle_count: int
    spawned_vehicle_count: int
    warmup_seconds: float
    observation_seconds: float
    client_version: str | None
    server_version: str | None
    initial_map_name: str | None
    final_map_name: str | None
    traffic_manager_config: TrafficManagerConfig
    spawn_report: SpawnReport
    traffic_health_summary: TrafficHealthSummary
    performance_summary: TrafficPerformanceSummary
    cleanup_report_path: str
    artifact_paths: tuple[str, ...]
    route_centered_config: RouteCenteredConfig | None = None
    route_centered_summary: RouteCenteredTrafficSummary | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BackgroundTrafficSweepSummary:
    sweep_id: str
    status: TrafficRunStatus
    artifact_root: str
    run_summaries: tuple[BackgroundTrafficRunSummary, ...]
    notes: tuple[str, ...] = ()
