"""Stage 2 longitudinal decisions for the unified overtaking model.

This module intentionally does not command lane changes yet.  It decides only
whether to cruise, approach, follow, or wait behind the current lane lead.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from unified_rule_overtaking.episode import UnifiedEpisodeMemory
from unified_rule_overtaking.perception import LaneGaps
from unified_rule_overtaking.perception import VehicleObservation


@dataclass(frozen=True)
class FollowingConfig:
    cruise_speed_mps: float = 12.0
    stopped_speed_mps: float = 0.5
    stopped_gap_m: float = 11.0
    base_follow_gap_m: float = 8.0
    time_headway_s: float = 0.9
    approach_gap_m: float = 45.0
    follow_release_margin_m: float = 7.0
    emergency_ttc_s: float = 1.5
    emergency_gap_m: float = 5.0
    traffic_light_stop_gap_m: float = 18.0
    approach_speed_margin_mps: float = 3.0
    overtake_slow_margin_mps: float = 1.2
    overtake_trigger_gap_m: float = 38.0
    minimum_route_remaining_m: float = 120.0
    minimum_target_front_clearance_m: float = 32.0
    minimum_target_front_gap_m: float = 35.0
    minimum_target_rear_gap_m: float = 25.0
    minimum_target_front_ttc_s: float = 5.0
    minimum_rear_ttc_s: float = 4.0
    minimum_return_front_gap_m: float = 45.0
    minimum_return_rear_gap_m: float = 32.0
    minimum_return_rear_ttc_s: float = 5.0
    completion_stable_observations: int = 10
    lane_change_speed_cap_mps: float = 14.0
    pass_speed_boost_mps: float = 1.5
    pass_speed_cap_mps: float = 16.5
    return_speed_cap_mps: float = 12.0
    pass_completed_rear_gap_m: float = 12.0
    pass_completed_stable_observations: int = 8
    missing_target_pass_hold_ticks: int = 20
    next_target_return_hold_gap_m: float = 115.0
    post_pass_assessment_ticks: int = 100
    active_pass_nested_trigger_gap_m: float = 70.0
    clear_lane_advance_gap_m: float = 42.0
    blocked_outward_return_hold_gap_m: float = 55.0
    route_end_return_hold_m: float = 35.0
    maximum_overtake_lane_rank: int = 2
    return_safety_stable_observations: int = 4
    return_blocked_cooldown_ticks: int = 10


@dataclass(frozen=True)
class DecisionExplanation:
    action: str
    reason: str
    blocking_reason: str | None
    active_target_id: int | None
    current_lane_rank: int | None
    target_lane_rank: int | None
    front_gap_m: float | None
    rear_gap_m: float | None
    relative_speed_mps: float | None
    ttc_s: float | None
    target_speed_mps: float


class LongitudinalRuleDecision:
    """Minimal safe longitudinal state machine before overtaking is enabled."""

    def __init__(self, config: FollowingConfig | None = None) -> None:
        self.config = config or FollowingConfig()

    def decide(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
    ) -> DecisionExplanation:
        cfg = self.config
        if active_lead is None:
            return DecisionExplanation(
                action="CRUISE",
                reason="no valid same-lane lead ahead",
                blocking_reason=None,
                active_target_id=None,
                current_lane_rank=current_lane_rank,
                target_lane_rank=None,
                front_gap_m=None,
                rear_gap_m=None,
                relative_speed_mps=None,
                ttc_s=None,
                target_speed_mps=float(cfg.cruise_speed_mps),
            )

        front_gap = float(active_lead.longitudinal_gap_m)
        lead_speed = max(0.0, float(active_lead.speed_mps))
        desired_follow_gap = self.desired_follow_gap_m(ego_speed_mps)
        ttc = active_lead.ttc_s

        if front_gap <= float(cfg.emergency_gap_m) or (ttc is not None and ttc < float(cfg.emergency_ttc_s)):
            return self._with_lead(
                action="WAIT",
                reason="emergency front constraint",
                blocking_reason="EMERGENCY_BRAKE",
                lead=active_lead,
                current_lane_rank=current_lane_rank,
                target_speed_mps=0.0,
            )

        if lead_speed <= float(cfg.stopped_speed_mps):
            stop_buffer = max(float(cfg.stopped_gap_m), desired_follow_gap)
            # Treat a stopped lead as a hard obstacle: creep only while there is
            # substantial spare distance, then command a real stop.
            target_speed = 0.0
            if front_gap > stop_buffer:
                target_speed = min(6.0, max(1.5, (front_gap - stop_buffer) * 0.45))
            return self._with_lead(
                action="WAIT",
                reason="stopped vehicle remains valid obstacle",
                blocking_reason="STOPPED_FRONT_VEHICLE",
                lead=active_lead,
                current_lane_rank=current_lane_rank,
                target_speed_mps=target_speed,
            )

        if front_gap <= desired_follow_gap:
            return self._with_lead(
                action="FOLLOW",
                reason="inside speed-aware follow gap",
                blocking_reason="FOLLOW_GAP",
                lead=active_lead,
                current_lane_rank=current_lane_rank,
                target_speed_mps=min(float(cfg.cruise_speed_mps), lead_speed),
            )

        if front_gap <= float(cfg.approach_gap_m) and lead_speed < float(ego_speed_mps) - 0.25:
            return self._with_lead(
                action="APPROACH",
                reason="slower same-lane lead ahead",
                blocking_reason=None,
                lead=active_lead,
                current_lane_rank=current_lane_rank,
                target_speed_mps=min(
                    float(cfg.cruise_speed_mps),
                    max(lead_speed + float(cfg.approach_speed_margin_mps), lead_speed),
                ),
            )

        return self._with_lead(
            action="CRUISE",
            reason="lead is distant or not yet constraining",
            blocking_reason=None,
            lead=active_lead,
            current_lane_rank=current_lane_rank,
            target_speed_mps=float(cfg.cruise_speed_mps),
        )

    def desired_follow_gap_m(self, ego_speed_mps: float) -> float:
        return max(
            float(self.config.base_follow_gap_m),
            float(self.config.base_follow_gap_m) + max(0.0, float(ego_speed_mps)) * float(self.config.time_headway_s),
        )

    @staticmethod
    def _with_lead(
        *,
        action: str,
        reason: str,
        blocking_reason: str | None,
        lead: VehicleObservation,
        current_lane_rank: int | None,
        target_speed_mps: float,
    ) -> DecisionExplanation:
        if math.isinf(target_speed_mps):
            target_speed_mps = 0.0
        return DecisionExplanation(
            action=action,
            reason=reason,
            blocking_reason=blocking_reason,
            active_target_id=int(lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=None,
            front_gap_m=float(lead.longitudinal_gap_m) if lead.longitudinal_gap_m is not None else None,
            rear_gap_m=None,
            relative_speed_mps=float(lead.relative_speed_mps),
            ttc_s=lead.ttc_s,
            target_speed_mps=max(0.0, float(target_speed_mps)),
        )


class UnifiedRulePolicy:
    """Stage 3 policy: follow safely and request one adjacent overtake when safe."""

    def __init__(
        self,
        config: FollowingConfig | None = None,
        memory: UnifiedEpisodeMemory | None = None,
    ) -> None:
        self.config = config or FollowingConfig()
        self.memory = memory or UnifiedEpisodeMemory()
        self._longitudinal = LongitudinalRuleDecision(self.config)
        self._recent_close_lead_id: int | None = None
        self._recent_close_lead_gap_m: float | None = None
        self._recent_close_lead_lost_ticks: int = 0

    def decide(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        left_lane_available: bool,
        left_lane_gaps: LaneGaps | None,
        current_target_observation: VehicleObservation | None = None,
        home_lane_gaps: LaneGaps | None = None,
        route_remaining_m: float = math.inf,
        stopped_queue_ahead: bool = False,
        red_or_yellow_light_ahead: bool = False,
        traffic_light_gap_m: float | None = None,
        fast_rear_vehicle_approaching: bool = False,
        target_lane_became_unsafe: bool = False,
        lateral_tracking_unstable: bool = False,
    ) -> DecisionExplanation:
        self.memory.observe_lane(current_lane_rank)
        recent_close_lead_guard = self._update_recent_close_lead_guard(
            current_lane_rank=current_lane_rank,
            ego_speed_mps=ego_speed_mps,
            active_lead=active_lead,
        )
        if recent_close_lead_guard is not None:
            return recent_close_lead_guard
        if self.memory.close_if_home(
            current_lane_rank,
            required_observations=int(self.config.completion_stable_observations),
        ):
            return DecisionExplanation(
                action="COMPLETE",
                reason="returned to original home lane",
                blocking_reason=None,
                active_target_id=None,
                current_lane_rank=current_lane_rank,
                target_lane_rank=None,
                front_gap_m=None,
                rear_gap_m=None,
                relative_speed_mps=None,
                ttc_s=None,
                target_speed_mps=float(self.config.cruise_speed_mps),
            )

        if self.memory.overtaking_chain_active and self.memory.current_target_actor_id is not None:
            pass_confirmed = self._update_pass_completion_confirmation(
                current_target_observation=current_target_observation,
                active_lead=active_lead,
            )
            if pass_confirmed:
                self.memory.mark_target_passed(self.memory.current_target_actor_id)

        abort_reason = self._abort_reason(
            route_remaining_m=route_remaining_m,
            fast_rear_vehicle_approaching=fast_rear_vehicle_approaching,
            target_lane_became_unsafe=target_lane_became_unsafe,
            lateral_tracking_unstable=lateral_tracking_unstable,
        )
        if self.memory.overtaking_chain_active and abort_reason is not None:
            return self._abort_or_recover(current_lane_rank=current_lane_rank, reason=abort_reason)

        if self.memory.overtaking_chain_active and self.memory.current_target_actor_id is not None:
            if stopped_queue_ahead or red_or_yellow_light_ahead:
                return self._traffic_constraint_wait(
                    current_lane_rank=current_lane_rank,
                    active_lead=active_lead,
                    stopped_queue_ahead=stopped_queue_ahead,
                    red_or_yellow_light_ahead=red_or_yellow_light_ahead,
                    traffic_light_gap_m=traffic_light_gap_m,
                )
            nested_decision = self._assess_nested_target_during_pass(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
                left_lane_available=left_lane_available,
                left_lane_gaps=left_lane_gaps,
                home_lane_gaps=home_lane_gaps,
                route_remaining_m=route_remaining_m,
            )
            if nested_decision is not None:
                return nested_decision
            return DecisionExplanation(
                action="PASS",
                reason="preserving active overtaking target until passed",
                blocking_reason=None,
                active_target_id=int(self.memory.current_target_actor_id),
                current_lane_rank=current_lane_rank,
                target_lane_rank=current_lane_rank,
                front_gap_m=None if active_lead is None else active_lead.longitudinal_gap_m,
            rear_gap_m=None,
            relative_speed_mps=None if active_lead is None else active_lead.relative_speed_mps,
            ttc_s=None if active_lead is None else active_lead.ttc_s,
            target_speed_mps=self._pass_target_speed_mps(),
        )

        if self.memory.overtaking_chain_active and self.memory.current_target_actor_id is None:
            if stopped_queue_ahead or red_or_yellow_light_ahead:
                return self._traffic_constraint_wait(
                    current_lane_rank=current_lane_rank,
                    active_lead=active_lead,
                    stopped_queue_ahead=stopped_queue_ahead,
                    red_or_yellow_light_ahead=red_or_yellow_light_ahead,
                    traffic_light_gap_m=traffic_light_gap_m,
                )
            next_target_decision = self._assess_next_target(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
                left_lane_available=left_lane_available,
                left_lane_gaps=left_lane_gaps,
                route_remaining_m=route_remaining_m,
            )
            if next_target_decision is not None:
                fallback_return = self._return_if_outward_blocked(
                    next_target_decision=next_target_decision,
                    ego_speed_mps=ego_speed_mps,
                    current_lane_rank=current_lane_rank,
                    home_lane_gaps=home_lane_gaps,
                    active_lead=active_lead,
                    route_remaining_m=route_remaining_m,
                )
                if fallback_return is not None:
                    return fallback_return
                return next_target_decision
            return_hold_decision = self._hold_current_lane_for_next_target(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
                route_remaining_m=route_remaining_m,
            )
            if return_hold_decision is not None:
                return return_hold_decision
            post_pass_hold_decision = self._post_pass_assessment_hold(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
                route_remaining_m=route_remaining_m,
            )
            if post_pass_hold_decision is not None:
                return post_pass_hold_decision
            return self._assess_return(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                home_lane_gaps=home_lane_gaps,
                active_lead=active_lead,
                route_remaining_m=route_remaining_m,
            )

        if self._inactive_but_off_home(current_lane_rank):
            return self._assess_return(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                home_lane_gaps=home_lane_gaps,
                active_lead=active_lead,
                route_remaining_m=route_remaining_m,
            )

        base_decision = self._longitudinal.decide(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
        )
        if base_decision.blocking_reason in {"EMERGENCY_BRAKE", "STOPPED_FRONT_VEHICLE"}:
            return base_decision
        if stopped_queue_ahead or red_or_yellow_light_ahead:
            return self._traffic_constraint_wait(
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
                stopped_queue_ahead=stopped_queue_ahead,
                red_or_yellow_light_ahead=red_or_yellow_light_ahead,
                traffic_light_gap_m=traffic_light_gap_m,
            )
        if not self._overtake_is_useful(
            ego_speed_mps=ego_speed_mps,
            active_lead=active_lead,
            route_remaining_m=route_remaining_m,
        ):
            return base_decision
        if not left_lane_available or current_lane_rank is None:
            return self._blocked_from_overtake(base_decision, "NO_ADJACENT_LEFT_LANE")
        target_lane_rank = int(current_lane_rank) + 1
        if self._target_lane_exceeds_overtake_limit(target_lane_rank):
            return self._blocked_from_overtake(base_decision, "MAX_OVERTAKE_LANE_REACHED")
        if left_lane_gaps is None or int(left_lane_gaps.lane_rank) != target_lane_rank:
            return self._blocked_from_overtake(base_decision, "TARGET_LANE_GAPS_UNKNOWN")
        safety_issue = self._lane_change_safety_issue(left_lane_gaps)
        if safety_issue is not None:
            return self._blocked_from_overtake(base_decision, safety_issue)

        self.memory.start_overtake(target_actor_id=int(active_lead.actor_id), target_lane_rank=target_lane_rank)
        return DecisionExplanation(
            action="LANE_CHANGE",
            reason="slower same-lane lead and adjacent lane is safe",
            blocking_reason=None,
            active_target_id=int(active_lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=target_lane_rank,
            front_gap_m=float(active_lead.longitudinal_gap_m),
            rear_gap_m=left_lane_gaps.rear_gap_m,
            relative_speed_mps=float(active_lead.relative_speed_mps),
            ttc_s=active_lead.ttc_s,
            target_speed_mps=float(min(self.config.cruise_speed_mps, self.config.lane_change_speed_cap_mps)),
        )

    def _pass_target_speed_mps(self) -> float:
        return float(
            min(
                float(self.config.cruise_speed_mps) + float(self.config.pass_speed_boost_mps),
                float(self.config.pass_speed_cap_mps),
            )
        )

    def _update_pass_completion_confirmation(
        self,
        *,
        current_target_observation: VehicleObservation | None,
        active_lead: VehicleObservation | None,
    ) -> bool:
        if current_target_observation is not None and current_target_observation.longitudinal_gap_m is not None:
            self.memory.target_lost_during_pass_ticks = 0
            if float(current_target_observation.longitudinal_gap_m) <= -float(self.config.pass_completed_rear_gap_m):
                self.memory.target_passed_observation_count += 1
            else:
                self.memory.target_passed_observation_count = 0
            return self.memory.target_passed_observation_count >= max(
                1,
                int(self.config.pass_completed_stable_observations),
            )
        self.memory.target_passed_observation_count = 0
        if active_lead is not None:
            self.memory.target_lost_during_pass_ticks = 0
            return False
        self.memory.target_lost_during_pass_ticks += 1
        return self.memory.target_lost_during_pass_ticks >= max(
            1,
            int(self.config.missing_target_pass_hold_ticks),
        )

    def _assess_return(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        home_lane_gaps: LaneGaps | None,
        active_lead: VehicleObservation | None = None,
        route_remaining_m: float = math.inf,
    ) -> DecisionExplanation:
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return self._wait_return(current_lane_rank, "RETURN_LANE_UNKNOWN", ego_speed_mps=ego_speed_mps, active_lead=active_lead)
        if int(current_lane_rank) <= int(self.memory.original_home_lane_rank):
            self.memory.close_if_home(
                current_lane_rank,
                required_observations=int(self.config.completion_stable_observations),
            )
            return self._wait_return(current_lane_rank, "ALREADY_AT_HOME", ego_speed_mps=ego_speed_mps, active_lead=active_lead)
        if self._route_end_return_should_hold(route_remaining_m):
            return self._advance_or_wait_for_return(
                current_lane_rank,
                "ROUTE_END_HOLD_CURRENT_LANE",
                ego_speed_mps=ego_speed_mps,
                active_lead=active_lead,
            )
        target_lane_rank = int(current_lane_rank) - 1
        if self.memory.pending_return_lane_rank is not None:
            return self._continue_committed_return(
                current_lane_rank=current_lane_rank,
                target_lane_rank=int(self.memory.pending_return_lane_rank),
                home_lane_gaps=home_lane_gaps,
            )
        if home_lane_gaps is None or int(home_lane_gaps.lane_rank) != target_lane_rank:
            self._mark_return_blocked()
            return self._advance_or_wait_for_return(
                current_lane_rank,
                "RETURN_GAPS_UNKNOWN",
                ego_speed_mps=ego_speed_mps,
                active_lead=active_lead,
            )
        safety_issue = self._return_safety_issue(home_lane_gaps)
        if safety_issue is not None:
            self._mark_return_blocked()
            return self._advance_or_wait_for_return(
                current_lane_rank,
                safety_issue,
                ego_speed_mps=ego_speed_mps,
                active_lead=active_lead,
            )
        current_lane_hold = self._hold_return_for_current_lane_blocker(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
            route_remaining_m=route_remaining_m,
            blocking_reason="CURRENT_LANE_BLOCKER_BEFORE_RETURN",
        )
        if current_lane_hold is not None:
            return current_lane_hold
        stable_issue = self._return_stability_issue()
        if stable_issue is not None:
            return self._advance_or_wait_for_return(
                current_lane_rank,
                stable_issue,
                ego_speed_mps=ego_speed_mps,
                active_lead=active_lead,
            )
        self.memory.start_return(target_lane_rank=target_lane_rank)
        return DecisionExplanation(
            action="RETURN",
            reason="home lane step is safe",
            blocking_reason=None,
            active_target_id=None,
            current_lane_rank=current_lane_rank,
            target_lane_rank=target_lane_rank,
            front_gap_m=home_lane_gaps.front_gap_m,
            rear_gap_m=home_lane_gaps.rear_gap_m,
            relative_speed_mps=None,
            ttc_s=home_lane_gaps.rear_ttc_s,
            target_speed_mps=float(min(self.config.cruise_speed_mps, self.config.return_speed_cap_mps)),
        )

    def _assess_next_target(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        left_lane_available: bool,
        left_lane_gaps: LaneGaps | None,
        route_remaining_m: float,
    ) -> DecisionExplanation | None:
        if active_lead is None or active_lead.actor_id in self.memory.completed_target_actor_ids:
            return None
        lead_gap = None if active_lead.longitudinal_gap_m is None else float(active_lead.longitudinal_gap_m)
        front_constraint = (
            lead_gap is not None
            and 0.0 < lead_gap <= float(self.config.clear_lane_advance_gap_m)
            and float(active_lead.speed_mps) <= float(ego_speed_mps) + 0.5
            and float(route_remaining_m) >= float(self.config.minimum_route_remaining_m)
        )
        if not front_constraint and not self._overtake_is_useful(
            ego_speed_mps=ego_speed_mps,
            active_lead=active_lead,
            route_remaining_m=route_remaining_m,
        ):
            return None
        base_decision = self._longitudinal.decide(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
        )
        if not left_lane_available or current_lane_rank is None:
            return self._blocked_from_overtake(base_decision, "NO_ADJACENT_LEFT_LANE")
        target_lane_rank = int(current_lane_rank) + 1
        if self._target_lane_exceeds_overtake_limit(target_lane_rank):
            return self._follow_current_lead_when_overtake_blocked(
                base_decision=base_decision,
                active_lead=active_lead,
                blocking_reason="MAX_OVERTAKE_LANE_REACHED",
            )
        if left_lane_gaps is None or int(left_lane_gaps.lane_rank) != target_lane_rank:
            return self._blocked_from_overtake(base_decision, "TARGET_LANE_GAPS_UNKNOWN")
        safety_issue = self._lane_change_safety_issue(left_lane_gaps)
        if safety_issue is not None:
            return self._follow_current_lead_when_overtake_blocked(
                base_decision=base_decision,
                active_lead=active_lead,
                blocking_reason=safety_issue,
            )
        self.memory.start_overtake(target_actor_id=int(active_lead.actor_id), target_lane_rank=target_lane_rank)
        self.memory.current_state = "ASSESS_NEXT_TARGET"
        return DecisionExplanation(
            action="LANE_CHANGE",
            reason="next slower current-lane target detected after previous pass",
            blocking_reason=None,
            active_target_id=int(active_lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=target_lane_rank,
            front_gap_m=float(active_lead.longitudinal_gap_m),
            rear_gap_m=left_lane_gaps.rear_gap_m,
            relative_speed_mps=float(active_lead.relative_speed_mps),
            ttc_s=active_lead.ttc_s,
            target_speed_mps=float(min(self.config.cruise_speed_mps, self.config.lane_change_speed_cap_mps)),
        )

    def _return_if_outward_blocked(
        self,
        *,
        next_target_decision: DecisionExplanation,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        home_lane_gaps: LaneGaps | None,
        active_lead: VehicleObservation | None,
        route_remaining_m: float,
    ) -> DecisionExplanation | None:
        if next_target_decision.action != "WAIT" or next_target_decision.blocking_reason is None:
            return None
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return None
        if self.memory.pending_return_lane_rank is not None:
            return None
        if int(current_lane_rank) <= int(self.memory.original_home_lane_rank):
            return None
        if home_lane_gaps is None:
            return None
        safety_issue = self._return_safety_issue(home_lane_gaps)
        if safety_issue is not None:
            self._mark_return_blocked()
            return None
        if self._route_end_return_should_hold(route_remaining_m):
            return None
        current_lane_hold = self._hold_return_for_current_lane_blocker(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
            route_remaining_m=route_remaining_m,
            blocking_reason="OUTWARD_BLOCKED_HOLD_CURRENT_LANE",
        )
        if current_lane_hold is not None:
            return current_lane_hold
        if self._return_stability_issue() is not None:
            return None
        self.memory.start_return(target_lane_rank=int(current_lane_rank) - 1)
        return DecisionExplanation(
            action="RETURN",
            reason="outward overtake is blocked and the home-side lane is safe",
            blocking_reason="OUTWARD_BLOCKED_RETURN_SAFE",
            active_target_id=None if active_lead is None else int(active_lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=int(current_lane_rank) - 1,
            front_gap_m=home_lane_gaps.front_gap_m,
            rear_gap_m=home_lane_gaps.rear_gap_m,
            relative_speed_mps=None if active_lead is None else float(active_lead.relative_speed_mps),
            ttc_s=home_lane_gaps.rear_ttc_s,
            target_speed_mps=float(min(self.config.cruise_speed_mps, self.config.return_speed_cap_mps)),
        )

    def _mark_return_blocked(self) -> None:
        self.memory.return_safety_stable_observation_count = 0
        self.memory.return_blocked_cooldown_ticks = max(
            int(self.memory.return_blocked_cooldown_ticks),
            int(self.config.return_blocked_cooldown_ticks),
        )

    def _return_stability_issue(self) -> str | None:
        if self.memory.return_blocked_cooldown_ticks > 0:
            self.memory.return_blocked_cooldown_ticks -= 1
            self.memory.return_safety_stable_observation_count = 0
            return "RETURN_BLOCKED_COOLDOWN"
        self.memory.return_safety_stable_observation_count += 1
        if self.memory.return_safety_stable_observation_count < max(
            1,
            int(self.config.return_safety_stable_observations),
        ):
            return "RETURN_GAP_STABILIZING"
        return None

    def _continue_committed_return(
        self,
        *,
        current_lane_rank: int | None,
        target_lane_rank: int,
        home_lane_gaps: LaneGaps | None,
    ) -> DecisionExplanation:
        if current_lane_rank is not None and int(current_lane_rank) == int(target_lane_rank):
            self.memory.finish_return_step(lane_rank=int(target_lane_rank))
            return DecisionExplanation(
                action="PASS",
                reason="return step reached target lane; close return path and reassess before another return",
                blocking_reason="RETURN_STEP_COMPLETE_REASSESS",
                active_target_id=None,
                current_lane_rank=current_lane_rank,
                target_lane_rank=current_lane_rank,
                front_gap_m=None,
                rear_gap_m=None,
                relative_speed_mps=None,
                ttc_s=None,
                target_speed_mps=self._pass_target_speed_mps(),
            )
        front_gap = None
        rear_gap = None
        rear_ttc = None
        if home_lane_gaps is not None and int(home_lane_gaps.lane_rank) == int(target_lane_rank):
            safety_issue = self._return_safety_issue(home_lane_gaps)
            if safety_issue is not None:
                self.memory.abort_return(cooldown_ticks=int(self.config.return_blocked_cooldown_ticks))
                return DecisionExplanation(
                    action="PASS",
                    reason="return lane became occupied or unsafe; abort return and continue current lane",
                    blocking_reason=safety_issue,
                    active_target_id=None,
                    current_lane_rank=current_lane_rank,
                    target_lane_rank=current_lane_rank,
                    front_gap_m=None,
                    rear_gap_m=None,
                    relative_speed_mps=None,
                    ttc_s=None,
                    target_speed_mps=self._pass_target_speed_mps(),
                )
            front_gap = float(home_lane_gaps.front_gap_m)
            rear_gap = float(home_lane_gaps.rear_gap_m)
            rear_ttc = home_lane_gaps.rear_ttc_s
        else:
            self.memory.abort_return(cooldown_ticks=int(self.config.return_blocked_cooldown_ticks))
            return DecisionExplanation(
                action="PASS",
                reason="return lane gaps disappeared; abort return and continue current lane",
                blocking_reason="RETURN_GAPS_UNKNOWN",
                active_target_id=None,
                current_lane_rank=current_lane_rank,
                target_lane_rank=current_lane_rank,
                front_gap_m=None,
                rear_gap_m=None,
                relative_speed_mps=None,
                ttc_s=None,
                target_speed_mps=self._pass_target_speed_mps(),
            )
        return DecisionExplanation(
            action="RETURN",
            reason="continuing committed return after sustained safe gap",
            blocking_reason=None,
            active_target_id=None,
            current_lane_rank=current_lane_rank,
            target_lane_rank=int(target_lane_rank),
            front_gap_m=front_gap,
            rear_gap_m=rear_gap,
            relative_speed_mps=None,
            ttc_s=rear_ttc,
            target_speed_mps=float(min(self.config.cruise_speed_mps, self.config.return_speed_cap_mps)),
        )

    def _route_end_return_should_hold(self, route_remaining_m: float) -> bool:
        return math.isfinite(float(route_remaining_m)) and float(route_remaining_m) <= float(self.config.route_end_return_hold_m)

    def _hold_return_for_current_lane_blocker(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        route_remaining_m: float,
        blocking_reason: str,
    ) -> DecisionExplanation | None:
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return None
        if self.memory.pending_return_lane_rank is not None:
            return None
        if int(current_lane_rank) <= int(self.memory.original_home_lane_rank):
            return None
        if active_lead is None or active_lead.longitudinal_gap_m is None:
            return None
        if int(active_lead.actor_id) in self.memory.completed_target_actor_ids:
            return None
        if float(active_lead.longitudinal_gap_m) <= 0.0:
            return None
        if float(active_lead.longitudinal_gap_m) > float(self.config.blocked_outward_return_hold_gap_m):
            return None
        if float(active_lead.speed_mps) > float(ego_speed_mps) - float(self.config.overtake_slow_margin_mps):
            return None
        if math.isfinite(float(route_remaining_m)) and float(route_remaining_m) <= float(self.config.route_end_return_hold_m):
            reason = "near route end; hold current lane instead of starting return"
        else:
            reason = "slower current-lane blocker ahead; hold before returning"
        base_decision = self._longitudinal.decide(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
        )
        self.memory.blocking_reason = blocking_reason
        return DecisionExplanation(
            action="WAIT" if base_decision.action in {"APPROACH", "FOLLOW", "WAIT"} else "FOLLOW",
            reason=reason,
            blocking_reason=blocking_reason,
            active_target_id=int(active_lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=None,
            front_gap_m=float(active_lead.longitudinal_gap_m),
            rear_gap_m=None,
            relative_speed_mps=float(active_lead.relative_speed_mps),
            ttc_s=active_lead.ttc_s,
            target_speed_mps=float(base_decision.target_speed_mps),
        )

    def _assess_nested_target_during_pass(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        left_lane_available: bool,
        left_lane_gaps: LaneGaps | None,
        home_lane_gaps: LaneGaps | None,
        route_remaining_m: float,
    ) -> DecisionExplanation | None:
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return None
        if self.memory.pending_return_lane_rank is not None:
            return None
        if int(current_lane_rank) <= int(self.memory.original_home_lane_rank):
            return None
        if active_lead is None or active_lead.longitudinal_gap_m is None:
            return None
        if int(active_lead.actor_id) == int(self.memory.current_target_actor_id):
            return None
        if int(active_lead.actor_id) in self.memory.completed_target_actor_ids:
            return None
        lead_gap = float(active_lead.longitudinal_gap_m)
        if lead_gap <= 0.0 or lead_gap > float(self.config.active_pass_nested_trigger_gap_m):
            return None
        front_constraint = (
            lead_gap <= float(self.config.clear_lane_advance_gap_m)
            and float(active_lead.speed_mps) <= float(ego_speed_mps) + 0.5
        )
        if not front_constraint and not self._overtake_is_useful(
            ego_speed_mps=ego_speed_mps,
            active_lead=active_lead,
            route_remaining_m=route_remaining_m,
        ):
            return None
        nested_decision = self._assess_next_target(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
            left_lane_available=left_lane_available,
            left_lane_gaps=left_lane_gaps,
            route_remaining_m=route_remaining_m,
        )
        if nested_decision is None:
            return None
        fallback_return = self._return_if_outward_blocked(
            next_target_decision=nested_decision,
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            home_lane_gaps=home_lane_gaps,
            active_lead=active_lead,
            route_remaining_m=route_remaining_m,
        )
        return fallback_return if fallback_return is not None else nested_decision

    def _hold_current_lane_for_next_target(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        route_remaining_m: float,
    ) -> DecisionExplanation | None:
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return None
        if int(current_lane_rank) <= int(self.memory.original_home_lane_rank):
            return None
        if active_lead is None or active_lead.longitudinal_gap_m is None:
            return None
        if active_lead.actor_id in self.memory.completed_target_actor_ids:
            return None
        if route_remaining_m < float(self.config.minimum_route_remaining_m):
            return None
        lead_gap = float(active_lead.longitudinal_gap_m)
        if lead_gap <= 0.0 or lead_gap > float(self.config.next_target_return_hold_gap_m):
            return None
        lead_speed = max(0.0, float(active_lead.speed_mps))
        if lead_speed > float(ego_speed_mps) - float(self.config.overtake_slow_margin_mps):
            return None
        base_decision = self._longitudinal.decide(
            ego_speed_mps=ego_speed_mps,
            current_lane_rank=current_lane_rank,
            active_lead=active_lead,
        )
        target_speed = min(
            self._pass_target_speed_mps(),
            max(float(base_decision.target_speed_mps), lead_speed + float(self.config.approach_speed_margin_mps)),
        )
        self.memory.current_state = "ASSESS_NEXT_TARGET"
        self.memory.blocking_reason = "NEXT_TARGET_AHEAD_HOLD_RETURN"
        return DecisionExplanation(
            action="PASS" if lead_gap > float(self.config.overtake_trigger_gap_m) else "WAIT",
            reason="slower current-lane vehicle ahead; hold passing lane before returning",
            blocking_reason="NEXT_TARGET_AHEAD_HOLD_RETURN",
            active_target_id=int(active_lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=current_lane_rank,
            front_gap_m=lead_gap,
            rear_gap_m=None,
            relative_speed_mps=float(active_lead.relative_speed_mps),
            ttc_s=active_lead.ttc_s,
            target_speed_mps=max(0.0, float(target_speed)),
        )

    def _post_pass_assessment_hold(
        self,
        *,
        ego_speed_mps: float,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        route_remaining_m: float,
    ) -> DecisionExplanation | None:
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return None
        if self.memory.pending_return_lane_rank is not None:
            return None
        if int(current_lane_rank) <= int(self.memory.original_home_lane_rank):
            return None
        if route_remaining_m < float(self.config.minimum_route_remaining_m):
            return None
        if int(self.memory.post_pass_assessment_ticks) >= max(0, int(self.config.post_pass_assessment_ticks)):
            return None
        self.memory.post_pass_assessment_ticks += 1
        self.memory.current_state = "ASSESS_NEXT_TARGET"
        self.memory.blocking_reason = "POST_PASS_ASSESS_NEXT_TARGET"
        if active_lead is not None:
            base_decision = self._longitudinal.decide(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
            )
            target_speed = min(self._pass_target_speed_mps(), max(float(base_decision.target_speed_mps), float(ego_speed_mps)))
            return DecisionExplanation(
                action="PASS",
                reason="holding passing lane after pass to assess next target",
                blocking_reason="POST_PASS_ASSESS_NEXT_TARGET",
                active_target_id=int(active_lead.actor_id),
                current_lane_rank=current_lane_rank,
                target_lane_rank=current_lane_rank,
                front_gap_m=float(active_lead.longitudinal_gap_m),
                rear_gap_m=None,
                relative_speed_mps=float(active_lead.relative_speed_mps),
                ttc_s=active_lead.ttc_s,
                target_speed_mps=max(0.0, float(target_speed)),
            )
        return DecisionExplanation(
            action="PASS",
            reason="briefly holding passing lane after pass to scan for next target",
            blocking_reason="POST_PASS_ASSESS_NEXT_TARGET",
            active_target_id=None,
            current_lane_rank=current_lane_rank,
            target_lane_rank=current_lane_rank,
            front_gap_m=None,
            rear_gap_m=None,
            relative_speed_mps=None,
            ttc_s=None,
            target_speed_mps=self._pass_target_speed_mps(),
        )

    def _overtake_is_useful(
        self,
        *,
        ego_speed_mps: float,
        active_lead: VehicleObservation | None,
        route_remaining_m: float,
    ) -> bool:
        if active_lead is None or active_lead.longitudinal_gap_m is None:
            return False
        if route_remaining_m < float(self.config.minimum_route_remaining_m):
            return False
        if float(active_lead.longitudinal_gap_m) > float(self.config.overtake_trigger_gap_m):
            return False
        return float(active_lead.speed_mps) <= float(ego_speed_mps) - float(self.config.overtake_slow_margin_mps)

    def _target_lane_exceeds_overtake_limit(self, target_lane_rank: int) -> bool:
        return int(target_lane_rank) > int(self.config.maximum_overtake_lane_rank)

    def _update_recent_close_lead_guard(
        self,
        *,
        current_lane_rank: int | None,
        ego_speed_mps: float,
        active_lead: VehicleObservation | None,
    ) -> DecisionExplanation | None:
        if active_lead is not None and active_lead.longitudinal_gap_m is not None:
            gap = float(active_lead.longitudinal_gap_m)
            remember_gap = max(
                float(self.config.emergency_gap_m) + 3.0,
                self._longitudinal.desired_follow_gap_m(ego_speed_mps) + 2.0,
                8.0,
            )
            release_gap = max(remember_gap + 10.0, 28.0)
            if 0.0 < gap <= remember_gap:
                self._recent_close_lead_id = int(active_lead.actor_id)
                self._recent_close_lead_gap_m = gap
                self._recent_close_lead_lost_ticks = 0
            elif gap > release_gap:
                self._recent_close_lead_id = None
                self._recent_close_lead_gap_m = None
                self._recent_close_lead_lost_ticks = 0
            return None
        if self._recent_close_lead_id is None:
            return None
        self._recent_close_lead_lost_ticks += 1
        if self._recent_close_lead_lost_ticks > 20:
            self._recent_close_lead_id = None
            self._recent_close_lead_gap_m = None
            self._recent_close_lead_lost_ticks = 0
            return None
        return DecisionExplanation(
            action="WAIT",
            reason="recent close front lead disappeared from perception; hold safety brake",
            blocking_reason="RECENT_CLOSE_LEAD_LOST",
            active_target_id=self._recent_close_lead_id,
            current_lane_rank=current_lane_rank,
            target_lane_rank=None,
            front_gap_m=self._recent_close_lead_gap_m,
            rear_gap_m=None,
            relative_speed_mps=None,
            ttc_s=None,
            target_speed_mps=0.0,
        )

    def _inactive_but_off_home(self, current_lane_rank: int | None) -> bool:
        if self.memory.overtaking_chain_active:
            return False
        if current_lane_rank is None or self.memory.original_home_lane_rank is None:
            return False
        return int(current_lane_rank) > int(self.memory.original_home_lane_rank)

    def _lane_change_safety_issue(self, gaps: LaneGaps) -> str | None:
        if gaps.front_gap_m < float(self.config.minimum_target_front_clearance_m):
            return "TARGET_FRONT_GAP_TOO_SMALL"
        front_is_closing = gaps.front_ttc_s is not None and not math.isinf(float(gaps.front_ttc_s))
        if gaps.front_gap_m < float(self.config.minimum_target_front_gap_m) and (
            front_is_closing and float(gaps.front_ttc_s) < float(self.config.minimum_target_front_ttc_s)
        ):
            return "TARGET_FRONT_GAP_TOO_SMALL"
        if gaps.rear_gap_m < float(self.config.minimum_target_rear_gap_m):
            return "TARGET_REAR_GAP_TOO_SMALL"
        if gaps.rear_ttc_s is not None and gaps.rear_ttc_s < float(self.config.minimum_rear_ttc_s):
            return "TARGET_REAR_TTC_TOO_SMALL"
        return None

    def _return_safety_issue(self, gaps: LaneGaps) -> str | None:
        if gaps.front_gap_m < float(self.config.minimum_return_front_gap_m):
            return "RETURN_FRONT_GAP_TOO_SMALL"
        if gaps.rear_gap_m < float(self.config.minimum_return_rear_gap_m):
            return "RETURN_REAR_GAP_TOO_SMALL"
        if gaps.rear_ttc_s is not None and gaps.rear_ttc_s < float(self.config.minimum_return_rear_ttc_s):
            return "RETURN_REAR_TTC_TOO_SMALL"
        return None

    def _traffic_constraint_wait(
        self,
        *,
        current_lane_rank: int | None,
        active_lead: VehicleObservation | None,
        stopped_queue_ahead: bool,
        red_or_yellow_light_ahead: bool,
        traffic_light_gap_m: float | None,
    ) -> DecisionExplanation:
        blocking_reason = "STOPPED_QUEUE" if stopped_queue_ahead else "RED_OR_YELLOW_LIGHT"
        front_gap = None if active_lead is None else active_lead.longitudinal_gap_m
        if traffic_light_gap_m is not None:
            front_gap = min(float(front_gap), float(traffic_light_gap_m)) if front_gap is not None else float(traffic_light_gap_m)
        target_speed = 0.0 if front_gap is not None and front_gap <= float(self.config.traffic_light_stop_gap_m) else min(4.0, float(self.config.cruise_speed_mps))
        self.memory.blocking_reason = blocking_reason
        return DecisionExplanation(
            action="WAIT",
            reason="traffic light or stopped queue blocks overtaking",
            blocking_reason=blocking_reason,
            active_target_id=None if active_lead is None else int(active_lead.actor_id),
            current_lane_rank=current_lane_rank,
            target_lane_rank=None,
            front_gap_m=None if front_gap is None else float(front_gap),
            rear_gap_m=None,
            relative_speed_mps=None if active_lead is None else float(active_lead.relative_speed_mps),
            ttc_s=None if active_lead is None else active_lead.ttc_s,
            target_speed_mps=target_speed,
        )

    def _abort_reason(
        self,
        *,
        route_remaining_m: float,
        fast_rear_vehicle_approaching: bool,
        target_lane_became_unsafe: bool,
        lateral_tracking_unstable: bool,
    ) -> str | None:
        if lateral_tracking_unstable:
            return "LATERAL_TRACKING_UNSTABLE"
        if target_lane_became_unsafe:
            return "TARGET_LANE_BECAME_UNSAFE"
        if fast_rear_vehicle_approaching:
            return "FAST_REAR_VEHICLE_APPROACHING"
        return None

    def _abort_or_recover(self, *, current_lane_rank: int | None, reason: str) -> DecisionExplanation:
        self.memory.current_state = "RECOVER"
        self.memory.blocking_reason = reason
        return DecisionExplanation(
            action="RECOVER",
            reason="active overtaking maneuver aborted by safety monitor",
            blocking_reason=reason,
            active_target_id=self.memory.current_target_actor_id,
            current_lane_rank=current_lane_rank,
            target_lane_rank=None,
            front_gap_m=None,
            rear_gap_m=None,
            relative_speed_mps=None,
            ttc_s=None,
            target_speed_mps=0.0,
        )

    @staticmethod
    def _blocked_from_overtake(base_decision: DecisionExplanation, blocking_reason: str) -> DecisionExplanation:
        return DecisionExplanation(
            action="WAIT" if base_decision.action in {"APPROACH", "FOLLOW"} else base_decision.action,
            reason="overtake rejected by safety/eligibility gate",
            blocking_reason=blocking_reason,
            active_target_id=base_decision.active_target_id,
            current_lane_rank=base_decision.current_lane_rank,
            target_lane_rank=None,
            front_gap_m=base_decision.front_gap_m,
            rear_gap_m=base_decision.rear_gap_m,
            relative_speed_mps=base_decision.relative_speed_mps,
            ttc_s=base_decision.ttc_s,
            target_speed_mps=base_decision.target_speed_mps,
        )

    def _follow_current_lead_when_overtake_blocked(
        self,
        *,
        base_decision: DecisionExplanation,
        active_lead: VehicleObservation,
        blocking_reason: str,
    ) -> DecisionExplanation:
        lead_speed = max(0.0, float(active_lead.speed_mps))
        follow_target_speed = min(float(self.config.cruise_speed_mps), lead_speed + 0.5)
        if base_decision.action in {"FOLLOW", "WAIT"}:
            follow_target_speed = min(follow_target_speed, float(base_decision.target_speed_mps))
        self.memory.blocking_reason = blocking_reason
        return DecisionExplanation(
            action="WAIT" if base_decision.action in {"APPROACH", "FOLLOW", "WAIT"} else "FOLLOW",
            reason="next overtake blocked; matching current-lane lead instead of accelerating",
            blocking_reason=blocking_reason,
            active_target_id=int(active_lead.actor_id),
            current_lane_rank=base_decision.current_lane_rank,
            target_lane_rank=None,
            front_gap_m=float(active_lead.longitudinal_gap_m),
            rear_gap_m=base_decision.rear_gap_m,
            relative_speed_mps=float(active_lead.relative_speed_mps),
            ttc_s=active_lead.ttc_s,
            target_speed_mps=follow_target_speed,
        )

    def _wait_return(
        self,
        current_lane_rank: int | None,
        blocking_reason: str,
        *,
        ego_speed_mps: float | None = None,
        active_lead: VehicleObservation | None = None,
    ) -> DecisionExplanation:
        target_speed = float(min(self.config.cruise_speed_mps, self.config.return_speed_cap_mps))
        active_target_id = None
        front_gap_m = None
        relative_speed_mps = None
        ttc_s = None
        if active_lead is not None and ego_speed_mps is not None:
            longitudinal_decision = self._longitudinal.decide(
                ego_speed_mps=ego_speed_mps,
                current_lane_rank=current_lane_rank,
                active_lead=active_lead,
            )
            target_speed = float(longitudinal_decision.target_speed_mps)
            active_target_id = int(active_lead.actor_id)
            front_gap_m = float(active_lead.longitudinal_gap_m)
            relative_speed_mps = float(active_lead.relative_speed_mps)
            ttc_s = active_lead.ttc_s
        self.memory.blocking_reason = blocking_reason
        return DecisionExplanation(
            action="WAIT",
            reason="return is not safe yet",
            blocking_reason=blocking_reason,
            active_target_id=active_target_id,
            current_lane_rank=current_lane_rank,
            target_lane_rank=None,
            front_gap_m=front_gap_m,
            rear_gap_m=None,
            relative_speed_mps=relative_speed_mps,
            ttc_s=ttc_s,
            target_speed_mps=target_speed,
        )

    def _advance_or_wait_for_return(
        self,
        current_lane_rank: int | None,
        blocking_reason: str,
        *,
        ego_speed_mps: float | None = None,
        active_lead: VehicleObservation | None = None,
    ) -> DecisionExplanation:
        if self._current_lane_is_free_to_advance(
            ego_speed_mps=ego_speed_mps,
            active_lead=active_lead,
        ):
            self.memory.blocking_reason = blocking_reason
            return DecisionExplanation(
                action="PASS",
                reason="return is not safe yet; current lane is free so continue advancing",
                blocking_reason=blocking_reason,
                active_target_id=None,
                current_lane_rank=current_lane_rank,
                target_lane_rank=current_lane_rank,
                front_gap_m=None,
                rear_gap_m=None,
                relative_speed_mps=None,
                ttc_s=None,
                target_speed_mps=self._pass_target_speed_mps(),
            )
        return self._wait_return(
            current_lane_rank,
            blocking_reason,
            ego_speed_mps=ego_speed_mps,
            active_lead=active_lead,
        )

    def _current_lane_is_free_to_advance(
        self,
        *,
        ego_speed_mps: float | None,
        active_lead: VehicleObservation | None,
    ) -> bool:
        if active_lead is None or active_lead.longitudinal_gap_m is None:
            return True
        lead_gap = float(active_lead.longitudinal_gap_m)
        if lead_gap <= 0.0:
            return True
        if lead_gap > float(self.config.clear_lane_advance_gap_m):
            return True
        if ego_speed_mps is None:
            return False
        return float(active_lead.speed_mps) > float(ego_speed_mps) - float(self.config.overtake_slow_margin_mps)
