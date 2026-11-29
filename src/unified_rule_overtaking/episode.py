"""Episode memory for staged unified overtaking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UnifiedEpisodeMemory:
    original_home_lane_rank: int | None = None
    current_stable_lane_rank: int | None = None
    current_target_actor_id: int | None = None
    completed_target_actor_ids: set[int] = field(default_factory=set)
    highest_lane_rank_reached: int | None = None
    active_path_id: str | None = None
    overtaking_chain_active: bool = False
    pending_return_lane_rank: int | None = None
    current_state: str = "CRUISE"
    blocking_reason: str | None = None
    home_lane_stable_observation_count: int = 0
    target_passed_observation_count: int = 0
    target_lost_during_pass_ticks: int = 0
    post_pass_assessment_ticks: int = 0
    return_safety_stable_observation_count: int = 0
    return_blocked_cooldown_ticks: int = 0

    def observe_lane(self, lane_rank: int | None) -> None:
        if lane_rank is None:
            return
        if self.original_home_lane_rank is None:
            self.original_home_lane_rank = int(lane_rank)
        self.current_stable_lane_rank = int(lane_rank)
        if self.highest_lane_rank_reached is None:
            self.highest_lane_rank_reached = int(lane_rank)
        else:
            self.highest_lane_rank_reached = max(int(self.highest_lane_rank_reached), int(lane_rank))

    def start_overtake(self, *, target_actor_id: int, target_lane_rank: int) -> None:
        self.current_target_actor_id = int(target_actor_id)
        self.overtaking_chain_active = True
        self.current_state = "LANE_CHANGE"
        self.blocking_reason = None
        self.target_passed_observation_count = 0
        self.target_lost_during_pass_ticks = 0
        self.post_pass_assessment_ticks = 0
        self.active_path_id = f"lane_change_to_{int(target_lane_rank)}_target_{int(target_actor_id)}"

    def mark_target_passed(self, actor_id: int | None) -> None:
        if actor_id is None:
            return
        self.completed_target_actor_ids.add(int(actor_id))
        if self.current_target_actor_id == int(actor_id):
            self.current_target_actor_id = None
        self.current_state = "ASSESS_RETURN"
        self.target_passed_observation_count = 0
        self.target_lost_during_pass_ticks = 0
        self.post_pass_assessment_ticks = 0

    def start_return(self, *, target_lane_rank: int) -> None:
        self.pending_return_lane_rank = int(target_lane_rank)
        self.current_state = "RETURN"
        self.post_pass_assessment_ticks = 0
        self.return_safety_stable_observation_count = 0
        self.return_blocked_cooldown_ticks = 0
        self.active_path_id = f"return_to_{int(target_lane_rank)}"

    def abort_return(self, *, cooldown_ticks: int) -> None:
        self.pending_return_lane_rank = None
        self.current_state = "ASSESS_RETURN"
        self.active_path_id = None
        self.return_safety_stable_observation_count = 0
        self.return_blocked_cooldown_ticks = max(0, int(cooldown_ticks))

    def finish_return_step(self, *, lane_rank: int) -> None:
        self.current_stable_lane_rank = int(lane_rank)
        self.pending_return_lane_rank = None
        self.current_state = "ASSESS_RETURN"
        self.active_path_id = None
        self.return_safety_stable_observation_count = 0
        self.return_blocked_cooldown_ticks = 0

    def close_if_home(self, lane_rank: int | None, *, required_observations: int = 1) -> bool:
        if (
            lane_rank is not None
            and self.original_home_lane_rank is not None
            and int(lane_rank) == int(self.original_home_lane_rank)
            and self.current_target_actor_id is None
            and self.overtaking_chain_active
        ):
            self.home_lane_stable_observation_count += 1
            if self.home_lane_stable_observation_count < max(1, int(required_observations)):
                return False
            self.current_state = "COMPLETE"
            self.overtaking_chain_active = False
            self.pending_return_lane_rank = None
            self.active_path_id = None
            self.home_lane_stable_observation_count = 0
            return True
        self.home_lane_stable_observation_count = 0
        return False
