"""Serializable route and topology contracts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RouteValidationStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    PROVISIONAL = "PROVISIONAL"
    REJECTED = "REJECTED"
    VALIDATOR_ERROR = "VALIDATOR_ERROR"


class RouteDifficulty(str, Enum):
    EASY = "EASY"
    MEDIUM = "MEDIUM"
    HARD = "HARD"


class RouteUsageCategory(str, Enum):
    REFERENCE = "REFERENCE"
    DEVELOPMENT = "DEVELOPMENT"
    REGRESSION = "REGRESSION"
    TUNING = "TUNING"
    EVALUATION = "EVALUATION"
    HOLDOUT = "HOLDOUT"


class RouteSamplingQualityStatus(str, Enum):
    GOOD = "GOOD"
    ACCEPTABLE = "ACCEPTABLE"
    POOR = "POOR"
    FAILED = "FAILED"


class RouteReproducibilityStatus(str, Enum):
    REPRODUCIBLE = "REPRODUCIBLE"
    MINOR_NUMERICAL_VARIATION = "MINOR_NUMERICAL_VARIATION"
    STRUCTURAL_MISMATCH = "STRUCTURAL_MISMATCH"


class RoutePrimaryFailure(str, Enum):
    REAL_ROUTE_LIMITATION = "REAL_ROUTE_LIMITATION"
    PLANNER_BRANCH_ERROR = "PLANNER_BRANCH_ERROR"
    DENSIFICATION_ERROR = "DENSIFICATION_ERROR"
    ENDPOINT_MATCH_ERROR = "ENDPOINT_MATCH_ERROR"
    DIRECTION_CLASSIFICATION_ERROR = "DIRECTION_CLASSIFICATION_ERROR"
    LANE_RANK_ERROR = "LANE_RANK_ERROR"
    CURVATURE_MEASUREMENT_ERROR = "CURVATURE_MEASUREMENT_ERROR"
    REPRODUCIBILITY_ERROR = "REPRODUCIBILITY_ERROR"
    CANDIDATE_TOO_BROAD = "CANDIDATE_TOO_BROAD"


class RouteTopologyEventType(str, Enum):
    ROAD_CHANGE = "ROAD_CHANGE"
    SECTION_CHANGE = "SECTION_CHANGE"
    RAW_LANE_ID_CHANGE = "RAW_LANE_ID_CHANGE"
    LANE_RANK_CHANGE = "LANE_RANK_CHANGE"
    LEFT_LANE_APPEARS = "LEFT_LANE_APPEARS"
    LEFT_LANE_DISAPPEARS = "LEFT_LANE_DISAPPEARS"
    LANE_REDUCTION = "LANE_REDUCTION"
    MERGE = "MERGE"
    SPLIT = "SPLIT"
    JUNCTION_ENTRY = "JUNCTION_ENTRY"
    JUNCTION_EXIT = "JUNCTION_EXIT"
    TRAFFIC_LIGHT_ZONE = "TRAFFIC_LIGHT_ZONE"
    CURVE_ENTRY = "CURVE_ENTRY"
    CURVE_EXIT = "CURVE_EXIT"


@dataclass(frozen=True)
class TransformSpec:
    x: float
    y: float
    z: float
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


@dataclass(frozen=True)
class RouteDefinition:
    route_id: str
    map_name: str
    start_transform: TransformSpec
    destination_transform: TransformSpec

    def __post_init__(self):
        if not str(self.route_id or "").strip():
            raise ValueError("route_id must not be empty.")
        if not str(self.map_name or "").strip():
            raise ValueError("map_name must not be empty.")


@dataclass(frozen=True)
class RouteValidationConfig:
    sampling_resolution_m: float = 5.0
    edge_sampling_interval_m: float = 2.5
    maximum_edge_sampling_steps: int = 800
    endpoint_match_distance_m: float = 3.0
    waypoint_duplicate_distance_m: float = 0.75
    min_route_length_m: float = 120.0
    min_overtaking_corridor_m: float = 80.0
    minimum_start_left_lanes: int = 1
    junction_buffer_m: float = 35.0
    traffic_light_buffer_m: float = 25.0
    destination_snap_tolerance_m: float = 12.0
    max_lane_rank_jump: int = 1
    max_curve_step_deg: float = 18.0
    minimum_lane_count_for_corridor: int = 2
    candidate_pair_min_distance_m: float = 120.0
    candidate_pair_max_distance_m: float = 700.0
    max_bank_routes_per_map: int = 100
    curvature_window_m: float = 12.0
    curvature_min_distance_m: float = 6.0
    curvature_smoothing_samples: int = 5
    heading_noise_threshold_deg: float = 1.5
    maximum_smoothed_curvature_deg_per_m: float = 4.0
    long_edge_threshold_m: float = 25.0
    route_similarity_threshold: float = 0.88
    minimum_holdout_routes: int = 3
    split_seed: int = 21
    easy_max_difficulty_score: float = 28.0
    medium_max_difficulty_score: float = 70.0
    holdout_warning_similarity_threshold: float = 0.75
    holdout_leakage_similarity_threshold: float = 0.88
    min_destination_clearance_m: float = 25.0
    minimum_route_tail_after_corridor_m: float = 25.0
    local_curve_exclusion_threshold_deg_per_m: float = 0.65
    lane_ending_exclusion_buffer_m: float = 20.0
    merge_split_exclusion_buffer_m: float = 20.0
    checkpoint_flush_interval: int = 1
    candidate_distance_targets_m: tuple[float, ...] = (220.0, 320.0, 420.0, 560.0, 680.0)

    def __post_init__(self):
        positive_floats = {
            "sampling_resolution_m": self.sampling_resolution_m,
            "edge_sampling_interval_m": self.edge_sampling_interval_m,
            "endpoint_match_distance_m": self.endpoint_match_distance_m,
            "min_route_length_m": self.min_route_length_m,
            "curvature_window_m": self.curvature_window_m,
            "curvature_min_distance_m": self.curvature_min_distance_m,
            "maximum_smoothed_curvature_deg_per_m": self.maximum_smoothed_curvature_deg_per_m,
            "local_curve_exclusion_threshold_deg_per_m": self.local_curve_exclusion_threshold_deg_per_m,
            "long_edge_threshold_m": self.long_edge_threshold_m,
        }
        for name, value in positive_floats.items():
            if float(value) <= 0.0:
                raise ValueError(f"{name} must be positive.")
        non_negative_floats = {
            "min_overtaking_corridor_m": self.min_overtaking_corridor_m,
            "candidate_pair_max_distance_m": self.candidate_pair_max_distance_m,
            "junction_buffer_m": self.junction_buffer_m,
            "traffic_light_buffer_m": self.traffic_light_buffer_m,
            "destination_snap_tolerance_m": self.destination_snap_tolerance_m,
            "waypoint_duplicate_distance_m": self.waypoint_duplicate_distance_m,
            "heading_noise_threshold_deg": self.heading_noise_threshold_deg,
            "min_destination_clearance_m": self.min_destination_clearance_m,
            "minimum_route_tail_after_corridor_m": self.minimum_route_tail_after_corridor_m,
            "lane_ending_exclusion_buffer_m": self.lane_ending_exclusion_buffer_m,
            "merge_split_exclusion_buffer_m": self.merge_split_exclusion_buffer_m,
        }
        for name, value in non_negative_floats.items():
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        positive_ints = {
            "maximum_edge_sampling_steps": self.maximum_edge_sampling_steps,
            "minimum_lane_count_for_corridor": self.minimum_lane_count_for_corridor,
            "max_bank_routes_per_map": self.max_bank_routes_per_map,
            "curvature_smoothing_samples": self.curvature_smoothing_samples,
            "minimum_holdout_routes": self.minimum_holdout_routes,
            "checkpoint_flush_interval": self.checkpoint_flush_interval,
        }
        for name, value in positive_ints.items():
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive.")
        non_negative_ints = {
            "minimum_start_left_lanes": self.minimum_start_left_lanes,
            "max_lane_rank_jump": self.max_lane_rank_jump,
        }
        for name, value in non_negative_ints.items():
            if int(value) < 0:
                raise ValueError(f"{name} must be non-negative.")
        if not 0.0 < float(self.route_similarity_threshold) <= 1.0:
            raise ValueError("route_similarity_threshold must be in (0, 1].")
        if not 0.0 < float(self.holdout_warning_similarity_threshold) <= 1.0:
            raise ValueError("holdout_warning_similarity_threshold must be in (0, 1].")
        if not 0.0 < float(self.holdout_leakage_similarity_threshold) <= 1.0:
            raise ValueError("holdout_leakage_similarity_threshold must be in (0, 1].")
        if float(self.holdout_warning_similarity_threshold) > float(self.holdout_leakage_similarity_threshold):
            raise ValueError("holdout warning threshold must not exceed the leakage threshold.")
        if float(self.easy_max_difficulty_score) <= 0.0:
            raise ValueError("easy_max_difficulty_score must be positive.")
        if float(self.medium_max_difficulty_score) <= float(self.easy_max_difficulty_score):
            raise ValueError("medium_max_difficulty_score must exceed easy_max_difficulty_score.")
        if not self.candidate_distance_targets_m:
            raise ValueError("candidate_distance_targets_m must not be empty.")
        if any(float(value) <= 0.0 for value in self.candidate_distance_targets_m):
            raise ValueError("candidate_distance_targets_m entries must be positive.")


@dataclass(frozen=True)
class RouteSamplingEvent:
    code: str
    severity: str
    message: str
    distance_m: float | None = None
    road_id: int | None = None
    section_id: int | None = None
    lane_id: int | None = None
    sample_index: int | None = None
    expected_continuation: str | None = None
    selected_continuation: str | None = None
    heading_delta_deg: float | None = None


@dataclass(frozen=True)
class RoutePlan:
    route_definition: RouteDefinition
    sampled_waypoints: tuple[TransformSpec, ...]
    total_distance_m: float
    original_route_point_count: int = 0
    densified_route_point_count: int = 0
    long_edge_count: int = 0
    densification_failures: int = 0
    sampling_events: tuple[RouteSamplingEvent, ...] = ()

    def __post_init__(self):
        if not self.sampled_waypoints:
            raise ValueError("sampled_waypoints must not be empty.")
        if self.total_distance_m < 0.0:
            raise ValueError("total_distance_m must be non-negative.")


@dataclass(frozen=True)
class RouteWaypointSample:
    index: int
    distance_m: float
    transform: TransformSpec
    road_id: int | None
    section_id: int | None
    lane_id: int | None
    lane_rank: int | None
    same_direction_lane_count: int
    left_same_direction_lane_count: int
    right_same_direction_lane_count: int
    is_junction: bool
    has_traffic_light: bool
    yaw_deg: float = 0.0
    sample_spacing_m: float = 0.0
    curvature_step_deg: float = 0.0
    raw_curvature: float = 0.0
    smoothed_curvature: float = 0.0


@dataclass(frozen=True)
class OvertakingCorridorSegment:
    start_distance_m: float
    end_distance_m: float
    length_m: float
    minimum_lane_count: int
    traffic_light_free: bool
    junction_free: bool


@dataclass(frozen=True)
class RouteRegionSegment:
    segment_type: str
    start_distance_m: float
    end_distance_m: float
    length_m: float
    start_index: int
    end_index: int
    note: str = ""


@dataclass(frozen=True)
class RouteTopologyEvent:
    event_type: str
    start_distance_m: float
    end_distance_m: float
    start_index: int
    end_index: int
    road_id: int | None = None
    section_id: int | None = None
    lane_id: int | None = None
    note: str = ""


@dataclass(frozen=True)
class RouteValidationIssue:
    code: str
    severity: str
    message: str
    distance_m: float | None = None


@dataclass(frozen=True)
class RouteValidationMetrics:
    route_length_m: float
    sampled_waypoint_count: int
    route_reachable: bool
    destination_valid: bool
    reproducible: bool
    road_type: str
    start_lane_rank: int | None
    rightmost_lane_start: bool
    left_lane_available: bool
    left_same_direction_lanes_at_start: int
    lane_direction_consistent: bool
    lane_rank_continuous: bool
    lane_disappearance_count: int
    lane_reduction_count: int
    merge_count: int
    split_count: int
    first_junction_distance_m: float | None
    junction_count: int
    first_traffic_light_distance_m: float | None
    traffic_light_count: int
    tail_after_last_corridor_m: float
    overtaking_corridor_count: int
    longest_overtaking_corridor_m: float
    total_overtaking_corridor_m: float
    curvature_total_abs_deg: float
    curvature_max_step_deg: float
    spawn_quality_score: float
    scenario_spawn_quality_score: float
    traffic_spawn_quality_score: float
    expected_tactical_difficulty: float
    original_route_point_count: int
    densified_route_point_count: int
    average_sample_spacing_m: float
    maximum_sample_spacing_m: float
    minimum_sample_spacing_m: float
    long_edge_count: int
    densification_failures: int
    sampling_quality_status: RouteSamplingQualityStatus
    curvature_raw_max: float
    curvature_smoothed_max: float
    curvature_mean: float
    curvature_p95: float
    straight_route_percentage: float
    gentle_route_percentage: float
    moderate_route_percentage: float
    sharp_route_percentage: float


@dataclass(frozen=True)
class QualifiedRoute:
    route_definition: RouteDefinition
    status: RouteValidationStatus
    difficulty: RouteDifficulty | None
    usage_category: RouteUsageCategory | None
    score: float
    metrics: RouteValidationMetrics
    primary_failure: RoutePrimaryFailure | None = None
    secondary_flags: tuple[str, ...] = ()
    affected_sample_index: int | None = None
    affected_route_distance_m: float | None = None
    affected_road_id: int | None = None
    affected_section_id: int | None = None
    affected_lane_id: int | None = None
    expected_continuation: str | None = None
    selected_continuation: str | None = None
    issues: tuple[RouteValidationIssue, ...] = ()
    sampled_waypoints: tuple[RouteWaypointSample, ...] = ()
    topology_events: tuple[RouteTopologyEvent, ...] = ()
    overtaking_corridors: tuple[OvertakingCorridorSegment, ...] = ()
    no_overtake_segments: tuple[RouteRegionSegment, ...] = ()
    junction_regions: tuple[RouteRegionSegment, ...] = ()
    traffic_light_regions: tuple[RouteRegionSegment, ...] = ()
    curve_regions: tuple[RouteRegionSegment, ...] = ()
    lane_ending_regions: tuple[RouteRegionSegment, ...] = ()
    merge_split_regions: tuple[RouteRegionSegment, ...] = ()
    notes: tuple[str, ...] = ()
    sampling_events: tuple[RouteSamplingEvent, ...] = ()
    duplicate_group_id: str | None = None
    similarity_score: float | None = None
    retained_route_id: str | None = None


@dataclass(frozen=True)
class RouteBank:
    bank_id: str
    map_name: str
    created_at_utc: str
    seed: int
    routes: tuple[QualifiedRoute, ...]
