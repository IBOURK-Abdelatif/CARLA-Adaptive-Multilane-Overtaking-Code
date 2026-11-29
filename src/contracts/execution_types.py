"""Phase 8 physical-execution contracts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .decision_types import TacticalAction


class LongitudinalMode(str, Enum):
    CRUISE = "CRUISE"
    FOLLOW = "FOLLOW"
    APPROACH = "APPROACH"
    PASS = "PASS"
    RETURN = "RETURN"
    TRAFFIC_LIGHT_STOP = "TRAFFIC_LIGHT_STOP"
    EMERGENCY_BRAKE = "EMERGENCY_BRAKE"
    HOLD = "HOLD"
    DECELERATE = "DECELERATE"


class LaneChangeDirection(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    NONE = "NONE"


class LaneChangeStatus(str, Enum):
    IDLE = "IDLE"
    REQUESTED = "REQUESTED"
    STARTED = "STARTED"
    COMMITTED = "COMMITTED"
    TARGET_LANE_REACHED = "TARGET_LANE_REACHED"
    STABILIZING = "STABILIZING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


@dataclass(frozen=True, init=False)
class ExecutionCommand:
    frame: int | None
    simulation_time_s: float | None
    tactical_action: TacticalAction
    episode_id: str | None
    stage_id: str | None
    target_actor_id: int | None
    current_lane_rank: int | None
    target_lane_rank: int | None
    home_lane_rank: int | None
    longitudinal_mode: LongitudinalMode
    target_speed_mps: float | None
    maximum_speed_mps: float | None
    path_reference_id: str | None
    lane_change_requested: bool
    lane_change_direction: LaneChangeDirection
    command_valid: bool
    command_reason: str
    parameter_version: str | None
    speed_policy: str

    def __init__(self, *args, **kwargs) -> None:
        if args and not kwargs:
            raise TypeError("ExecutionCommand requires keyword arguments.")
        legacy_action = kwargs.pop("approved_action", None)
        legacy_lane_rank = kwargs.pop("adjacent_target_lane_rank", None)
        legacy_reason = kwargs.pop("execution_reason", None)
        action = kwargs.pop("tactical_action", legacy_action)
        if action is None:
            raise TypeError("ExecutionCommand requires tactical_action or approved_action.")
        reason = kwargs.pop("command_reason", legacy_reason)
        if reason is None:
            raise TypeError("ExecutionCommand requires command_reason or execution_reason.")
        target_lane_rank = kwargs.pop("target_lane_rank", legacy_lane_rank)
        direction = kwargs.pop("lane_change_direction", None)
        if direction is None:
            direction = LaneChangeDirection.NONE
        direction = LaneChangeDirection(direction)
        values = {
            "frame": kwargs.pop("frame", None),
            "simulation_time_s": kwargs.pop("simulation_time_s", None),
            "tactical_action": TacticalAction(action),
            "episode_id": kwargs.pop("episode_id", None),
            "stage_id": kwargs.pop("stage_id", None),
            "target_actor_id": kwargs.pop("target_actor_id", None),
            "current_lane_rank": kwargs.pop("current_lane_rank", None),
            "target_lane_rank": target_lane_rank,
            "home_lane_rank": kwargs.pop("home_lane_rank", None),
            "longitudinal_mode": LongitudinalMode(kwargs.pop("longitudinal_mode", LongitudinalMode.CRUISE)),
            "target_speed_mps": kwargs.pop("target_speed_mps", None),
            "maximum_speed_mps": kwargs.pop("maximum_speed_mps", None),
            "path_reference_id": kwargs.pop("path_reference_id", None),
            "lane_change_requested": bool(kwargs.pop("lane_change_requested", False)),
            "lane_change_direction": direction,
            "command_valid": bool(kwargs.pop("command_valid", True)),
            "command_reason": str(reason),
            "parameter_version": kwargs.pop("parameter_version", None),
            "speed_policy": str(kwargs.pop("speed_policy", "map-limit")),
        }
        if kwargs:
            unexpected = ", ".join(sorted(kwargs.keys()))
            raise TypeError(f"Unexpected ExecutionCommand keyword arguments: {unexpected}")
        for field_name, value in values.items():
            object.__setattr__(self, field_name, value)

    @property
    def approved_action(self) -> TacticalAction:
        return self.tactical_action

    @property
    def command_id(self) -> str:
        base = self.path_reference_id or "path:none"
        frame = 0 if self.frame is None else int(self.frame)
        return f"{self.tactical_action.value}:{base}:{frame}"

    @property
    def timestamp(self) -> float | None:
        return self.simulation_time_s

    @property
    def route_reference(self) -> str | None:
        return self.path_reference_id

    @property
    def emergency_override(self) -> bool:
        return self.longitudinal_mode == LongitudinalMode.EMERGENCY_BRAKE

    @property
    def adjacent_target_lane_rank(self) -> int | None:
        return self.target_lane_rank

    @property
    def execution_reason(self) -> str:
        return self.command_reason


@dataclass(frozen=True)
class ExecutionFeedback:
    frame: int | None
    simulation_time_s: float | None
    command_active: bool
    command_completed: bool
    command_failed: bool
    current_lane_rank: int | None
    target_lane_rank: int | None
    lane_change_status: LaneChangeStatus
    lane_change_progress: float
    lane_change_committed: bool
    target_lane_reached: bool
    merge_stable: bool
    actual_speed_mps: float | None
    target_speed_mps: float | None
    speed_error_mps: float | None
    lateral_error_m: float | None
    heading_error_rad: float | None
    steering_command: float
    throttle_command: float
    brake_command: float
    failure_reason: str | None = None
