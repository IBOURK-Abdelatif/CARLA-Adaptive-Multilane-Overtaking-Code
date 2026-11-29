"""Phase 6 tactical decision contracts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ObservationMode(str, Enum):
    OBSERVATION_ONLY = "OBSERVATION_ONLY"


class ObservationPhase(str, Enum):
    NONE = "NONE"
    INITIATE = "INITIATE"
    CONTINUE = "CONTINUE"
    RETURN = "RETURN"


class TacticalAction(str, Enum):
    FOLLOW = "FOLLOW"
    INITIATE_OVERTAKE = "INITIATE_OVERTAKE"
    CONTINUE_OVERTAKE = "CONTINUE_OVERTAKE"
    RETURN = "RETURN"
    WAIT = "WAIT"
    BRAKE = "BRAKE"
    ABORT = "ABORT"


class DecisionReason(str, Enum):
    NO_RELEVANT_LEAD = "NO_RELEVANT_LEAD"
    LEAD_TOO_FAR = "LEAD_TOO_FAR"
    LEAD_NOT_SLOW_ENOUGH = "LEAD_NOT_SLOW_ENOUGH"
    NORMAL_FOLLOWING_GAP = "NORMAL_FOLLOWING_GAP"
    SLOW_LEAD_WITHIN_TRIGGER = "SLOW_LEAD_WITHIN_TRIGGER"
    PASSING_LANE_SAFE = "PASSING_LANE_SAFE"
    LEFT_LANE_AVAILABLE = "LEFT_LANE_AVAILABLE"
    TARGET_FRONT_GAP_SAFE = "TARGET_FRONT_GAP_SAFE"
    TARGET_REAR_GAP_SAFE = "TARGET_REAR_GAP_SAFE"
    TARGET_REAR_TTC_SAFE = "TARGET_REAR_TTC_SAFE"
    SUFFICIENT_PASSING_CORRIDOR = "SUFFICIENT_PASSING_CORRIDOR"
    NO_SIGNAL_RESTRICTION = "NO_SIGNAL_RESTRICTION"
    NO_JUNCTION_CONFLICT = "NO_JUNCTION_CONFLICT"
    LEFT_LANE_UNAVAILABLE = "LEFT_LANE_UNAVAILABLE"
    TARGET_FRONT_GAP_UNSAFE = "TARGET_FRONT_GAP_UNSAFE"
    TARGET_REAR_GAP_UNSAFE = "TARGET_REAR_GAP_UNSAFE"
    TARGET_REAR_TTC_UNSAFE = "TARGET_REAR_TTC_UNSAFE"
    TARGET_LANE_RISK_UNKNOWN = "TARGET_LANE_RISK_UNKNOWN"
    RED_TRAFFIC_LIGHT = "RED_TRAFFIC_LIGHT"
    YELLOW_TRAFFIC_LIGHT = "YELLOW_TRAFFIC_LIGHT"
    STOP_REQUIRED = "STOP_REQUIRED"
    JUNCTION_CONFLICT = "JUNCTION_CONFLICT"
    INSUFFICIENT_CORRIDOR = "INSUFFICIENT_CORRIDOR"
    STATE_INVALID = "STATE_INVALID"
    CRITICAL_STATE_UNKNOWN = "CRITICAL_STATE_UNKNOWN"
    OVERTAKE_SESSION_ACTIVE = "OVERTAKE_SESSION_ACTIVE"
    TARGET_NOT_PASSED = "TARGET_NOT_PASSED"
    TARGET_PASSED = "TARGET_PASSED"
    TARGET_PASSED_RETURN_SAFE = "TARGET_PASSED_RETURN_SAFE"
    RETURN_LANE_SAFE = "RETURN_LANE_SAFE"
    RETURN_LANE_UNSAFE = "RETURN_LANE_UNSAFE"


@dataclass(frozen=True)
class RuleTraceEntry:
    rule: str
    result: bool
    detail: str = ""
    reason: DecisionReason | None = None


@dataclass(frozen=True)
class OvertakeObservationContext:
    active: bool = False
    target_actor_id: int | None = None
    start_frame: int | None = None
    start_route_progress_m: float | None = None
    starting_home_lane_rank: int | None = None
    observed_current_phase: ObservationPhase = ObservationPhase.NONE
    target_passed: bool = False
    return_desired: bool = False
    candidate_return_lane_rank: int | None = None
    passed_target_clearance_m: float | None = None
    return_lane_exists: bool | None = None
    return_front_gap_m: float | None = None
    return_rear_gap_m: float | None = None
    return_rear_ttc_s: float | None = None
    return_lane_risk_level: str | None = None
    observation_context_mode: str = "OBSERVATION_CONTEXT_ONLY"


@dataclass(frozen=True, init=False)
class TacticalDecision:
    frame: int | None
    simulation_time_s: float | None
    decision: TacticalAction
    primary_reason: DecisionReason | str
    supporting_reasons: tuple[DecisionReason, ...]
    blocking_reasons: tuple[DecisionReason, ...]
    decision_valid: bool
    observation_mode: ObservationMode
    target_actor_id: int | None
    candidate_target_lane_rank: int | None
    state_snapshot_reference: str | None
    rule_trace: tuple[RuleTraceEntry, ...]
    parameter_version: str | None
    context_active: bool = False
    context_phase: ObservationPhase = ObservationPhase.NONE
    context_target_passed: bool = False
    context_return_desired: bool = False
    context_passed_target_clearance_m: float | None = None
    context_candidate_return_lane_rank: int | None = None
    context_return_lane_exists: bool | None = None
    context_return_front_gap_m: float | None = None
    context_return_rear_gap_m: float | None = None
    context_return_rear_ttc_s: float | None = None

    def __init__(self, *args, **kwargs) -> None:
        if args and not kwargs:
            if len(args) != 5:
                raise TypeError(
                    "Legacy TacticalDecision construction expects exactly 5 positional arguments: "
                    "(action, reason, target_lane_rank, target_vehicle_id, decision_timestamp_s)."
                )
            action, reason, target_lane_rank, target_vehicle_id, decision_timestamp_s = args
            values = {
                "frame": None,
                "simulation_time_s": decision_timestamp_s,
                "decision": TacticalAction(action),
                "primary_reason": str(reason),
                "supporting_reasons": (),
                "blocking_reasons": (),
                "decision_valid": True,
                "observation_mode": ObservationMode.OBSERVATION_ONLY,
                "target_actor_id": target_vehicle_id,
                "candidate_target_lane_rank": target_lane_rank,
                "state_snapshot_reference": None,
                "rule_trace": (),
                "parameter_version": None,
                "context_active": False,
                "context_phase": ObservationPhase.NONE,
                "context_target_passed": False,
                "context_return_desired": False,
                "context_passed_target_clearance_m": None,
                "context_candidate_return_lane_rank": None,
                "context_return_lane_exists": None,
                "context_return_front_gap_m": None,
                "context_return_rear_gap_m": None,
                "context_return_rear_ttc_s": None,
            }
        else:
            values = {
                "frame": kwargs.pop("frame", None),
                "simulation_time_s": kwargs.pop("simulation_time_s", kwargs.pop("decision_timestamp_s", None)),
                "decision": kwargs.pop("decision", kwargs.pop("action", None)),
                "primary_reason": kwargs.pop("primary_reason", kwargs.pop("reason", None)),
                "supporting_reasons": kwargs.pop("supporting_reasons", ()),
                "blocking_reasons": kwargs.pop("blocking_reasons", ()),
                "decision_valid": kwargs.pop("decision_valid", True),
                "observation_mode": kwargs.pop("observation_mode", ObservationMode.OBSERVATION_ONLY),
                "target_actor_id": kwargs.pop("target_actor_id", kwargs.pop("target_vehicle_id", None)),
                "candidate_target_lane_rank": kwargs.pop("candidate_target_lane_rank", kwargs.pop("target_lane_rank", None)),
                "state_snapshot_reference": kwargs.pop("state_snapshot_reference", None),
                "rule_trace": kwargs.pop("rule_trace", ()),
                "parameter_version": kwargs.pop("parameter_version", None),
                "context_active": kwargs.pop("context_active", False),
                "context_phase": kwargs.pop("context_phase", ObservationPhase.NONE),
                "context_target_passed": kwargs.pop("context_target_passed", False),
                "context_return_desired": kwargs.pop("context_return_desired", False),
                "context_passed_target_clearance_m": kwargs.pop("context_passed_target_clearance_m", None),
                "context_candidate_return_lane_rank": kwargs.pop("context_candidate_return_lane_rank", None),
                "context_return_lane_exists": kwargs.pop("context_return_lane_exists", None),
                "context_return_front_gap_m": kwargs.pop("context_return_front_gap_m", None),
                "context_return_rear_gap_m": kwargs.pop("context_return_rear_gap_m", None),
                "context_return_rear_ttc_s": kwargs.pop("context_return_rear_ttc_s", None),
            }
            if kwargs:
                unexpected = ", ".join(sorted(kwargs.keys()))
                raise TypeError(f"Unexpected TacticalDecision keyword arguments: {unexpected}")
            if values["decision"] is None or values["primary_reason"] is None:
                raise TypeError("TacticalDecision requires at least decision/action and primary_reason/reason.")
            values["decision"] = TacticalAction(values["decision"])
            if isinstance(values["primary_reason"], DecisionReason):
                values["primary_reason"] = values["primary_reason"]
            else:
                values["primary_reason"] = str(values["primary_reason"])
            values["supporting_reasons"] = tuple(values["supporting_reasons"])
            values["blocking_reasons"] = tuple(values["blocking_reasons"])
            values["rule_trace"] = tuple(values["rule_trace"])
            values["observation_mode"] = ObservationMode(values["observation_mode"])
            values["context_phase"] = ObservationPhase(values["context_phase"])

        for field_name, value in values.items():
            object.__setattr__(self, field_name, value)

    @property
    def action(self) -> TacticalAction:
        return self.decision

    @property
    def reason(self) -> str:
        return self.primary_reason.value if isinstance(self.primary_reason, DecisionReason) else str(self.primary_reason)

    @property
    def target_lane_rank(self) -> int | None:
        return self.candidate_target_lane_rank

    @property
    def target_vehicle_id(self) -> int | None:
        return self.target_actor_id

    @property
    def decision_timestamp_s(self) -> float | None:
        return self.simulation_time_s
