"""Readable rule-based tactical decisions for the modular overtaking rebuild."""

from __future__ import annotations

from dataclasses import dataclass
import math

from overtaking.state import MinimalOvertakingState


@dataclass
class TacticalDecision:
    """One explainable tactical decision produced from minimal overtaking state."""

    previous_state: str
    tactical_state: str
    decision: str
    target_lane_side: str | None
    target_lane_id: int | None
    target_speed_mps: float
    reason_code: str
    reason_text: str


@dataclass
class RuleBasedTacticalConfig:
    """Small readable threshold set for the tactical layer."""

    cruise_speed_mps: float = 16.0
    follow_distance_m: float = 14.0
    early_scan_time_s: float = 1.15
    early_scan_buffer_m: float = 3.0
    max_scan_distance_m: float = 24.0
    min_relative_speed_mps: float = 1.0
    min_target_front_gap_m: float = 16.0
    min_target_rear_gap_m: float = 10.0
    lane_change_speed_scale: float = 0.90
    pass_speed_scale: float = 0.96
    min_return_front_gap_m: float = 20.0
    min_return_rear_gap_m: float = 10.0
    pass_completion_distance_m: float = 18.0
    prefer_left_overtake: bool = True


def _fmt_metric(value, suffix="m"):
    """Format one scalar for concise tactical logs."""

    if value is None:
        return "None"
    if isinstance(value, float) and math.isinf(value):
        return f"inf{suffix}"
    return f"{value:.2f}{suffix}"


def format_tactical_context(state: MinimalOvertakingState, tactical_state: str):
    """Return one readable context log line for the tactical layer."""

    return (
        f"[CONTEXT] tactical_state={tactical_state} "
        f"ego_speed={_fmt_metric(state.ego_speed_mps, suffix='m/s')} "
        f"current_lane={state.current_lane_id} "
        f"home_lane={state.home_lane_id} "
        f"lane_rank={state.current_lane_rank}/{state.home_lane_rank} "
        f"lead_distance={_fmt_metric(state.lead_vehicle_distance_m)} "
        f"lead_speed={_fmt_metric(state.lead_vehicle_speed_mps, suffix='m/s')} "
        f"relative_speed={_fmt_metric(state.relative_speed_mps, suffix='m/s')} "
        f"left_available={state.left_lane_available} "
        f"right_available={state.right_lane_available} "
        f"target_side={state.target_lane_side} "
        f"target_front_gap={_fmt_metric(state.target_lane_front_gap_m)} "
        f"target_rear_gap={_fmt_metric(state.target_lane_rear_gap_m)} "
        f"ttc={_fmt_metric(state.time_to_collision_s, suffix='s')} "
        f"risk={state.risk_level}"
    )


def format_tactical_decision(decision: TacticalDecision):
    """Return one readable tactical decision log line."""

    return (
        f"[TACTICAL] state={decision.previous_state}->{decision.tactical_state} "
        f"decision={decision.decision} "
        f"target_side={decision.target_lane_side} "
        f"target_lane={decision.target_lane_id} "
        f"target_speed={_fmt_metric(decision.target_speed_mps, suffix='m/s')} "
        f"reason={decision.reason_text} "
        f"code={decision.reason_code}"
    )


class ReadableRuleBasedTacticalPolicy:
    """Minimal finite-state tactical policy using only the validated minimal state."""

    def __init__(self, config: RuleBasedTacticalConfig | None = None):
        self.config = config or RuleBasedTacticalConfig()
        self.mode = "follow"
        self.active_overtake_side = "left"

    def reset(self):
        """Reset the tactical state for a fresh episode."""

        self.mode = "follow"
        self.active_overtake_side = "left"

    def can_initiate_left_overtake(self, state: MinimalOvertakingState):
        """Return True when the current lane justifies a fresh one-lane move left."""

        return (
            state.target_lane_side == "left"
            and self._lead_requires_action(state)
            and self._target_lane_safe(state)
        )

    def select_target_lane_side(self, preview_state: MinimalOvertakingState):
        """Pick the lane side to inspect next using only minimal state fields."""

        if (
            not self._is_home_lane(preview_state)
        ):
            toward_home = self._direction_toward_home_lane(preview_state)
            if toward_home is not None:
                return toward_home

        # Phase 4.5 directional policy: new overtakes may only start from the
        # right/home lane toward the left adjacent same-direction lane.
        if preview_state.left_lane_available:
            return "left"
        return None

    def decide(self, state: MinimalOvertakingState):
        """Return one explainable tactical decision from minimal state."""

        previous_state = self.mode
        current_lane_is_home = self._is_home_lane(state)

        if self.mode == "follow":
            if not current_lane_is_home:
                if self.can_initiate_left_overtake(state):
                    self.active_overtake_side = "left"
                    self.mode = "initiate_overtake"
                    return self._decision(
                        previous_state,
                        decision="initiate_nested_lane_change",
                        target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                        target_lane_side="left",
                        reason_code="slower_vehicle_in_current_passing_lane",
                        reason_text="a slower vehicle now constrains the ego in the current passing lane, and the next left lane is safe enough to open another overtake session",
                    )
                if self._should_return(state):
                    self.mode = "return"
                    return self._decision(
                        previous_state,
                        decision="return_to_home_lane",
                        target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                        target_lane_side=state.target_lane_side,
                        reason_code="home_lane_clear_after_pass",
                        reason_text="home lane is truly clear after the pass, so return to the original lane",
                    )
                self.mode = "continue_overtake"
                return self._decision(
                    previous_state,
                    decision="hold_passing_lane",
                    target_speed_mps=self.config.cruise_speed_mps * self.config.pass_speed_scale,
                    target_lane_side=state.target_lane_side,
                    reason_code="already_off_home_lane",
                    reason_text="ego is already away from the home lane, so stay committed and keep progressing safely",
                )

            if not self._lead_requires_action(state):
                self.mode = "follow"
                return self._decision(
                    previous_state,
                    decision="cruise_in_lane",
                    target_speed_mps=self.config.cruise_speed_mps,
                    target_lane_side=None,
                    reason_code="lead_not_constraining",
                    reason_text=self._follow_reason(state),
                )

            if self._target_lane_safe(state):
                self.active_overtake_side = state.target_lane_side or self.active_overtake_side
                self.mode = "initiate_overtake"
                return self._decision(
                    previous_state,
                    decision="initiate_lane_change",
                    target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                    target_lane_side=state.target_lane_side,
                    reason_code="safe_adjacent_gap",
                    reason_text="lead vehicle is slower and close enough, and the adjacent lane is safe early enough to initiate overtaking",
                )

            self.mode = "follow"
            return self._decision(
                previous_state,
                decision="follow_in_lane",
                target_speed_mps=self.config.cruise_speed_mps * 0.85,
                target_lane_side=state.target_lane_side,
                reason_code="adjacent_lane_not_safe",
                reason_text="lead vehicle is constraining the ego, but no adjacent lane is safe enough yet",
            )

        if self.mode == "initiate_overtake":
            if not current_lane_is_home:
                self.mode = "continue_overtake"
                return self._decision(
                    previous_state,
                    decision="commit_and_progress",
                    target_speed_mps=self.config.cruise_speed_mps,
                    target_lane_side=self.active_overtake_side,
                    reason_code="lane_change_committed",
                    reason_text="the ego has left the original lane, so keep progressing in the passing lane",
                )

            if self._target_lane_safe(state):
                self.mode = "initiate_overtake"
                return self._decision(
                    previous_state,
                    decision="keep_requesting_lane_change",
                    target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                    target_lane_side=state.target_lane_side,
                    reason_code="waiting_for_lane_change_commit",
                    reason_text="the adjacent lane is still safe, so keep the overtake request active until the lane change starts",
                )

            self.mode = "follow"
            return self._decision(
                previous_state,
                decision="resume_following",
                target_speed_mps=self.config.cruise_speed_mps * 0.80,
                target_lane_side=None,
                reason_code="launch_window_closed",
                reason_text="the launch window is no longer safe, so stay in lane and keep following",
            )

        if self.mode == "continue_overtake":
            if current_lane_is_home:
                self.mode = "follow"
                return self._decision(
                    previous_state,
                    decision="resume_cruise",
                    target_speed_mps=self.config.cruise_speed_mps,
                    target_lane_side=None,
                    reason_code="back_on_home_lane",
                    reason_text="the ego is already back on the original lane, so resume normal follow or cruise behavior",
                )

            if self.can_initiate_left_overtake(state):
                self.active_overtake_side = "left"
                self.mode = "initiate_overtake"
                return self._decision(
                    previous_state,
                    decision="initiate_nested_lane_change",
                    target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                    target_lane_side="left",
                    reason_code="nested_left_gap_is_safe",
                    reason_text="another slower vehicle is ahead in the current passing lane, and the next left lane is safe enough to stack one more overtake session",
                )

            if self._should_return(state):
                self.mode = "return"
                return self._decision(
                    previous_state,
                    decision="return_to_home_lane",
                    target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                    target_lane_side=state.target_lane_side,
                    reason_code="pass_complete_and_home_clear",
                    reason_text="the pass is complete and the original lane is truly clear, so begin the return",
                )

            self.mode = "continue_overtake"
            return self._decision(
                previous_state,
                decision="progress_in_passing_lane",
                target_speed_mps=self.config.cruise_speed_mps * self.config.pass_speed_scale,
                target_lane_side=self.active_overtake_side,
                reason_code="pass_in_progress",
                reason_text="the pass is still in progress or the home lane is not clear, so remain committed in the passing lane",
            )

        if self.mode == "return":
            if current_lane_is_home:
                self.mode = "follow"
                return self._decision(
                    previous_state,
                    decision="resume_cruise",
                    target_speed_mps=self.config.cruise_speed_mps,
                    target_lane_side=None,
                    reason_code="return_complete",
                    reason_text="the ego has reached the original lane again, so resume normal follow or cruise behavior",
                )

            if not self._home_lane_clear(state):
                self.mode = "continue_overtake"
                return self._decision(
                    previous_state,
                    decision="hold_passing_lane",
                    target_speed_mps=self.config.cruise_speed_mps * self.config.pass_speed_scale,
                    target_lane_side=state.target_lane_side,
                    reason_code="home_lane_not_clear_anymore",
                    reason_text="the original lane is not truly clear anymore, so stay safely in the passing lane",
                )

            self.mode = "return"
            return self._decision(
                previous_state,
                decision="keep_returning",
                target_speed_mps=self.config.cruise_speed_mps * self.config.lane_change_speed_scale,
                target_lane_side=state.target_lane_side,
                reason_code="return_window_still_open",
                reason_text="the original lane remains clear, so keep the return maneuver active",
            )

        self.mode = "follow"
        return self._decision(
            previous_state,
            decision="policy_reset_to_follow",
            target_speed_mps=self.config.cruise_speed_mps,
            target_lane_side=None,
            reason_code="unexpected_mode_reset",
            reason_text="the tactical mode was reset to follow after an unexpected state",
        )

    def _decision(
        self,
        previous_state,
        decision,
        target_speed_mps,
        target_lane_side,
        reason_code,
        reason_text,
    ):
        return TacticalDecision(
            previous_state=previous_state,
            tactical_state=self.mode,
            decision=decision,
            target_lane_side=target_lane_side,
            target_lane_id=None,
            target_speed_mps=target_speed_mps,
            reason_code=reason_code,
            reason_text=reason_text,
        )

    def _lead_requires_action(self, state: MinimalOvertakingState):
        if state.lead_vehicle_distance_m is None:
            return False
        if not self._lead_is_slower(state) and state.risk_level == "low":
            return False
        if state.risk_level in {"medium", "high"}:
            return True
        return state.lead_vehicle_distance_m <= self._scan_distance_m(state)

    def _lead_is_slower(self, state: MinimalOvertakingState):
        if state.relative_speed_mps is not None:
            return state.relative_speed_mps >= self.config.min_relative_speed_mps
        if state.lead_vehicle_speed_mps is None:
            return False
        return state.lead_vehicle_speed_mps + 0.5 < state.ego_speed_mps

    def _scan_distance_m(self, state: MinimalOvertakingState):
        dynamic_distance = (
            self.config.follow_distance_m
            + state.ego_speed_mps * self.config.early_scan_time_s
            + self.config.early_scan_buffer_m
        )
        return min(max(dynamic_distance, self.config.follow_distance_m), self.config.max_scan_distance_m)

    def _target_lane_safe(self, state: MinimalOvertakingState):
        if state.target_lane_side is None:
            return False
        if state.target_lane_side == "left" and not state.left_lane_available:
            return False
        if state.target_lane_side == "right" and not state.right_lane_available:
            return False
        if state.target_lane_front_gap_m is None or state.target_lane_rear_gap_m is None:
            return False

        required_front_gap_m = max(
            self.config.min_target_front_gap_m,
            10.0 + state.ego_speed_mps * 1.2,
        )
        required_rear_gap_m = max(
            self.config.min_target_rear_gap_m,
            6.0 + state.ego_speed_mps * 0.6,
        )
        return (
            state.target_lane_front_gap_m >= required_front_gap_m
            and state.target_lane_rear_gap_m >= required_rear_gap_m
        )

    def _home_lane_clear(self, state: MinimalOvertakingState):
        if state.target_lane_side is None:
            return False
        if state.target_lane_front_gap_m is None or state.target_lane_rear_gap_m is None:
            return False

        required_front_gap_m = max(
            self.config.min_return_front_gap_m,
            12.0 + state.ego_speed_mps * 1.4,
        )
        required_rear_gap_m = max(
            self.config.min_return_rear_gap_m,
            6.0 + state.ego_speed_mps * 0.6,
        )
        return (
            state.target_lane_front_gap_m >= required_front_gap_m
            and state.target_lane_rear_gap_m >= required_rear_gap_m
        )

    def _pass_completed(self, state: MinimalOvertakingState):
        if state.lead_vehicle_distance_m is None:
            return True
        if state.lead_vehicle_distance_m >= self.config.pass_completion_distance_m and state.risk_level == "low":
            return True
        if (
            state.relative_speed_mps is not None
            and state.relative_speed_mps <= 0.0
            and state.lead_vehicle_distance_m >= self.config.follow_distance_m
        ):
            return True
        return False

    def _should_return(self, state: MinimalOvertakingState):
        return self._pass_completed(state) and self._home_lane_clear(state)

    def _follow_reason(self, state: MinimalOvertakingState):
        if state.lead_vehicle_distance_m is None:
            return "no lead vehicle is close enough to constrain the ego, so keep cruising in lane"
        if state.lead_vehicle_distance_m > self._scan_distance_m(state) and state.risk_level == "low":
            return "the lead vehicle is still outside the early scan window, so stay in lane and cruise"
        if not self._lead_is_slower(state):
            return "the lead vehicle is not slow enough relative to the ego to justify an overtake"
        return "stay in lane and keep following until a safe adjacent-lane window opens"

    def _direction_toward_home_lane(self, preview_state: MinimalOvertakingState):
        if self._is_home_lane(preview_state):
            return None
        if (
            preview_state.current_lane_rank is not None
            and preview_state.home_lane_rank is not None
        ):
            if preview_state.current_lane_rank > preview_state.home_lane_rank:
                return "right"
            if preview_state.current_lane_rank < preview_state.home_lane_rank:
                return "left"
            return None
        if preview_state.current_lane_id is None or preview_state.home_lane_id is None:
            return None
        lane_sign = 1 if preview_state.home_lane_id >= 0 else -1
        if (preview_state.home_lane_id - preview_state.current_lane_id) * lane_sign > 0:
            return "right"
        return "left"

    def _is_home_lane(self, state: MinimalOvertakingState):
        if state.current_lane_rank is not None and state.home_lane_rank is not None:
            return state.current_lane_rank == state.home_lane_rank
        return (
            state.current_lane_id is None
            or state.home_lane_id is None
            or state.current_lane_id == state.home_lane_id
        )
