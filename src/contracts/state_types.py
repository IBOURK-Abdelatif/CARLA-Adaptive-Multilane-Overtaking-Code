"""Minimal realistic tactical-state contracts for Phase 5."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TrafficLightState(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    OFF = "OFF"
    UNKNOWN = "UNKNOWN"
    NONE = "NONE"


class StopRequiredReason(str, Enum):
    RED_TRAFFIC_LIGHT = "RED_TRAFFIC_LIGHT"
    YELLOW_TRAFFIC_LIGHT = "YELLOW_TRAFFIC_LIGHT"
    UNKNOWN_SIGNAL_STATE = "UNKNOWN_SIGNAL_STATE"
    NONE = "NONE"


class RiskLevel(str, Enum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class LaneAvailability(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    ENDING_SOON = "ENDING_SOON"
    UNKNOWN = "UNKNOWN"


class LeadTrafficContext(str, Enum):
    ORDINARY_TRAFFIC = "ORDINARY_TRAFFIC"
    SIGNAL_CONTROLLED = "SIGNAL_CONTROLLED"
    JUNCTION_QUEUE = "JUNCTION_QUEUE"
    UNKNOWN = "UNKNOWN"
    NONE = "NONE"


class StateQualityStatus(str, Enum):
    VALID = "VALID"
    WARNING = "WARNING"
    INVALID = "INVALID"


class StateValidationStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ENVIRONMENT_INVALID = "ENVIRONMENT_INVALID"
    STATE_INVALID = "STATE_INVALID"
    STATE_RUNTIME_ERROR = "STATE_RUNTIME_ERROR"


@dataclass(frozen=True)
class EgoState:
    ego_actor_id: int | None
    ego_speed_mps: float | None
    ego_speed_kmh: float | None
    ego_acceleration_mps2: float | None
    current_road_id: int | None
    current_section_id: int | None
    current_raw_lane_id: int | None
    current_lane_rank: int | None
    home_lane_rank: int | None
    road_speed_limit_kmh: float | None


@dataclass(frozen=True)
class LaneState:
    left_lane_availability: LaneAvailability
    right_lane_availability: LaneAvailability
    left_lane_rank: int | None
    right_lane_rank: int | None
    left_lane_continuation_m: float | None
    right_lane_continuation_m: float | None
    lane_continuation_m: float | None


@dataclass(frozen=True)
class LeadVehicleState:
    lead_exists: bool
    lead_actor_id: int | None
    lead_distance_m: float | None
    lead_speed_mps: float | None
    lead_speed_kmh: float | None
    relative_speed_mps: float | None
    lead_closing_rate_mps: float | None
    lead_traffic_context: LeadTrafficContext
    desired_follow_gap_m: float | None
    lead_ttc_s: float | None
    lead_risk_level: RiskLevel


@dataclass(frozen=True)
class AdjacentLaneState:
    left_lane_availability: LaneAvailability
    right_lane_availability: LaneAvailability
    left_lane_rank: int | None
    right_lane_rank: int | None
    left_lane_continuation_m: float | None
    right_lane_continuation_m: float | None


@dataclass(frozen=True)
class TargetLaneState:
    target_lane_exists: bool
    target_lane_rank: int | None
    target_lane_side: str | None
    target_front_actor_id: int | None
    target_front_gap_m: float | None
    target_front_speed_mps: float | None
    target_rear_actor_id: int | None
    target_rear_gap_m: float | None
    target_rear_speed_mps: float | None
    target_rear_closing_speed_mps: float | None
    target_rear_ttc_s: float | None
    target_lane_risk_level: RiskLevel


@dataclass(frozen=True)
class TrafficLightContext:
    relevant_traffic_light_exists: bool
    relevant_traffic_light_id: int | str | None
    traffic_light_state: TrafficLightState
    distance_to_traffic_light_m: float | None
    distance_to_stop_area_m: float | None
    stop_required: bool
    stop_required_reason: StopRequiredReason
    lead_near_same_stop_area: bool
    traffic_light_candidate_count: int = 0


@dataclass(frozen=True)
class JunctionContext:
    junction_ahead: bool
    distance_to_junction_m: float | None
    inside_junction: bool
    junction_id: str | None


@dataclass(frozen=True)
class RouteContext:
    route_id: str
    route_progress_m: float | None
    route_progress_ratio: float | None
    distance_to_destination_m: float | None
    inside_overtaking_corridor: bool
    current_corridor_id: str | None
    overtaking_corridor_remaining_m: float | None
    distance_to_next_corridor_m: float | None
    lane_continuation_m: float | None


@dataclass(frozen=True)
class RiskState:
    desired_follow_gap_m: float | None
    lead_ttc_s: float | None
    lead_risk_level: RiskLevel
    target_rear_ttc_s: float | None
    target_lane_risk_level: RiskLevel


@dataclass(frozen=True)
class StateQuality:
    status: StateQualityStatus
    unknown_field_count: int
    warning_codes: tuple[str, ...] = ()
    invalid_reasons: tuple[str, ...] = ()
    parameter_registry_version: str | None = None
    state_build_time_ms: float | None = None


@dataclass(frozen=True)
class StateParameterDefinition:
    name: str
    value: float | int | str | bool
    units: str
    description: str
    source: str


@dataclass(frozen=True)
class StateFieldComparison:
    field_name: str
    expected: object
    observed: object
    absolute_error: float | None
    tolerance: float | None
    passed: bool
    note: str = ""


@dataclass(frozen=True)
class StateValidationResult:
    probe_id: str
    status: StateValidationStatus
    comparisons: tuple[StateFieldComparison, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TacticalState:
    simulation_frame: int | None
    simulation_time_s: float | None
    state_timestamp_utc: str
    state_valid: bool
    state_quality: StateQuality
    ego_actor_id: int | None
    ego_speed_mps: float | None
    ego_speed_kmh: float | None
    ego_acceleration_mps2: float | None
    current_road_id: int | None
    current_section_id: int | None
    current_raw_lane_id: int | None
    current_lane_rank: int | None
    home_lane_rank: int | None
    road_speed_limit_kmh: float | None
    lead_exists: bool
    lead_actor_id: int | None
    lead_distance_m: float | None
    lead_speed_mps: float | None
    lead_speed_kmh: float | None
    relative_speed_mps: float | None
    lead_closing_rate_mps: float | None
    lead_traffic_context: LeadTrafficContext
    left_lane_availability: LaneAvailability
    right_lane_availability: LaneAvailability
    left_lane_rank: int | None
    right_lane_rank: int | None
    left_lane_continuation_m: float | None
    right_lane_continuation_m: float | None
    target_lane_exists: bool
    target_lane_rank: int | None
    target_lane_side: str | None
    target_front_actor_id: int | None
    target_front_gap_m: float | None
    target_front_speed_mps: float | None
    target_rear_actor_id: int | None
    target_rear_gap_m: float | None
    target_rear_speed_mps: float | None
    target_rear_closing_speed_mps: float | None
    target_rear_ttc_s: float | None
    target_lane_risk_level: RiskLevel
    route_id: str
    route_progress_m: float | None
    route_progress_ratio: float | None
    distance_to_destination_m: float | None
    inside_overtaking_corridor: bool
    current_corridor_id: str | None
    overtaking_corridor_remaining_m: float | None
    distance_to_next_corridor_m: float | None
    lane_continuation_m: float | None
    relevant_traffic_light_exists: bool
    relevant_traffic_light_id: int | str | None
    traffic_light_state: TrafficLightState
    distance_to_traffic_light_m: float | None
    distance_to_stop_area_m: float | None
    stop_required: bool
    stop_required_reason: StopRequiredReason
    lead_near_same_stop_area: bool
    junction_ahead: bool
    distance_to_junction_m: float | None
    inside_junction: bool
    junction_id: str | None
    desired_follow_gap_m: float | None
    lead_ttc_s: float | None
    lead_risk_level: RiskLevel
    state_build_time_ms: float | None = None
