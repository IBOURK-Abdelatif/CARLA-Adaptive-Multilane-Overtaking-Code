"""Phase 7 multi-target overtaking episode memory contracts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .decision_types import TacticalAction


class EpisodePhase(str, Enum):
    IDLE = "IDLE"
    TARGET_SELECTED = "TARGET_SELECTED"
    OUTBOUND_REQUESTED = "OUTBOUND_REQUESTED"
    OUTBOUND_COMMITTED = "OUTBOUND_COMMITTED"
    PASSING = "PASSING"
    TARGET_PASSED = "TARGET_PASSED"
    FRONT_BUFFER_ESTABLISHED = "FRONT_BUFFER_ESTABLISHED"
    EXTENSION_EVALUATION = "EXTENSION_EVALUATION"
    EXTENDING = "EXTENDING"
    HOLDING_PASSING_LANE = "HOLDING_PASSING_LANE"
    RETURN_REQUESTED = "RETURN_REQUESTED"
    RETURN_COMMITTED = "RETURN_COMMITTED"
    RETURNING = "RETURNING"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


class TargetStagePhase(str, Enum):
    TARGET_SELECTED = "TARGET_SELECTED"
    LANE_CHANGE_REQUESTED = "LANE_CHANGE_REQUESTED"
    LANE_CHANGE_COMMITTED = "LANE_CHANGE_COMMITTED"
    PASSING = "PASSING"
    TARGET_PASSED = "TARGET_PASSED"
    FRONT_BUFFER_ESTABLISHED = "FRONT_BUFFER_ESTABLISHED"
    STAGE_COMPLETED = "STAGE_COMPLETED"
    STAGE_ABORTED = "STAGE_ABORTED"


class EpisodeEventCode(str, Enum):
    EPISODE_STARTED = "EPISODE_STARTED"
    TARGET_LOCKED = "TARGET_LOCKED"
    OUTBOUND_REQUEST_RECORDED = "OUTBOUND_REQUEST_RECORDED"
    OUTBOUND_COMMITTED = "OUTBOUND_COMMITTED"
    PASSING_STARTED = "PASSING_STARTED"
    TARGET_PASSED = "TARGET_PASSED"
    FRONT_BUFFER_ESTABLISHED = "FRONT_BUFFER_ESTABLISHED"
    STAGE_COMPLETED = "STAGE_COMPLETED"
    EXTENSION_REQUESTED = "EXTENSION_REQUESTED"
    NEXT_TARGET_LOCKED = "NEXT_TARGET_LOCKED"
    PASSING_LANE_HELD = "PASSING_LANE_HELD"
    RETURN_REQUESTED = "RETURN_REQUESTED"
    RETURN_COMMITTED = "RETURN_COMMITTED"
    HOME_LANE_REACHED = "HOME_LANE_REACHED"
    EPISODE_COMPLETED = "EPISODE_COMPLETED"
    EPISODE_ABORTED = "EPISODE_ABORTED"
    TARGET_TEMPORARILY_MISSING = "TARGET_TEMPORARILY_MISSING"
    TARGET_LOST = "TARGET_LOST"
    DECISION_REJECTED_SESSION_ACTIVE = "DECISION_REJECTED_SESSION_ACTIVE"
    DECISION_REJECTED_TRANSITION_ACTIVE = "DECISION_REJECTED_TRANSITION_ACTIVE"


class EpisodeRejectionReason(str, Enum):
    DECISION_NOT_APPLICABLE = "DECISION_NOT_APPLICABLE"
    ACTIVE_EPISODE_EXISTS = "ACTIVE_EPISODE_EXISTS"
    TRANSITION_ACTIVE = "TRANSITION_ACTIVE"
    TARGET_ALREADY_COMPLETED = "TARGET_ALREADY_COMPLETED"
    TARGET_STILL_UNFINISHED = "TARGET_STILL_UNFINISHED"
    NO_VALID_TARGET = "NO_VALID_TARGET"
    NO_EXTENSION_CANDIDATE = "NO_EXTENSION_CANDIDATE"
    EXTENSION_UNSAFE = "EXTENSION_UNSAFE"
    RETURN_UNSAFE = "RETURN_UNSAFE"
    MAXIMUM_TARGETS_REACHED = "MAXIMUM_TARGETS_REACHED"
    MAXIMUM_LANE_EXTENSION_REACHED = "MAXIMUM_LANE_EXTENSION_REACHED"
    TARGET_EVIDENCE_MISSING = "TARGET_EVIDENCE_MISSING"
    TARGET_LOST = "TARGET_LOST"
    STAGE_DURATION_EXCEEDED = "STAGE_DURATION_EXCEEDED"
    EPISODE_DURATION_EXCEEDED = "EPISODE_DURATION_EXCEEDED"
    TARGET_MISMATCH = "TARGET_MISMATCH"


@dataclass(frozen=True)
class OvertakeTargetStage:
    stage_id: str
    target_actor_id: int
    source_lane_rank: int | None
    destination_lane_rank: int | None
    stage_phase: TargetStagePhase
    start_frame: int | None
    start_time_s: float | None
    start_route_progress_m: float | None
    target_initial_gap_m: float | None
    target_initial_speed_mps: float | None
    lane_change_requested: bool = False
    lane_change_committed: bool = False
    target_passed: bool = False
    target_passed_frame: int | None = None
    target_passed_progress_m: float | None = None
    front_buffer_established: bool = False
    front_clearance_m: float | None = None
    stage_completed: bool = False
    stage_aborted: bool = False
    completion_reason: str | None = None
    abort_reason: str | None = None
    target_missing_frames: int = 0
    target_missing_since_frame: int | None = None
    target_missing_since_time_s: float | None = None
    lane_change_commit_seen_frames: int = 0


@dataclass(frozen=True)
class OvertakingEpisode:
    episode_id: str | None
    active: bool
    episode_phase: EpisodePhase
    home_lane_rank: int | None
    current_lane_rank: int | None
    maximum_lane_rank_reached: int | None
    current_stage_id: str | None
    current_target_actor_id: int | None
    current_target_source_lane_rank: int | None
    current_target_destination_lane_rank: int | None
    completed_target_actor_ids: frozenset[int]
    completed_stage_ids: tuple[str, ...]
    stage_history: tuple[OvertakeTargetStage, ...]
    episode_start_frame: int | None
    episode_start_time_s: float | None
    episode_start_route_progress_m: float | None
    last_update_frame: int | None
    last_update_time_s: float | None
    outbound_transition_active: bool
    return_transition_active: bool
    return_requested: bool
    final_return_completed: bool
    completion_reason: str | None
    abort_reason: str | None
    version: str
    current_stage: OvertakeTargetStage | None = None
    requested_return_lane_rank: int | None = None
    outbound_commit_seen_frames: int = 0
    return_commit_seen_frames: int = 0
    next_stage_sequence: int = 0
    last_stage_creation_time_s: float | None = None
    last_event: EpisodeEventCode | None = None
    last_event_reason: str | None = None


@dataclass(frozen=True)
class NextTargetSelection:
    actor_id: int
    source_lane_rank: int | None
    destination_lane_rank: int | None
    target_gap_m: float | None
    target_speed_mps: float | None
    reason: str


@dataclass(frozen=True)
class EpisodeUpdateResult:
    updated_episode: OvertakingEpisode
    episode_event: EpisodeEventCode | None
    stage_event: EpisodeEventCode | None
    accepted_decision: TacticalAction | None
    rejected_decision: TacticalAction | None
    rejection_reason: EpisodeRejectionReason | None
    memory_trace: tuple[str, ...]
    invariant_valid: bool
    invariant_failures: tuple[str, ...]
