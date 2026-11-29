from __future__ import annotations

import math
import unittest

from unified_rule_overtaking.decision import FollowingConfig, LongitudinalRuleDecision, UnifiedRulePolicy
from unified_rule_overtaking.perception import LaneGaps, RoutePoint, RouteRelativePerception, VehicleSnapshot


def _immediate_return_config(**overrides) -> FollowingConfig:
    params = {"return_safety_stable_observations": 1, **overrides}
    return FollowingConfig(**params)


def _perception() -> RouteRelativePerception:
    route = tuple(RoutePoint(x=float(s), y=0.0, s_m=float(s), yaw_deg=0.0) for s in range(0, 301, 30))
    return RouteRelativePerception(
        route,
        lane_rank_by_physical_lane_id={6: 0, 5: 1, 4: 2, 3: 3},
        detection_range_m=120.0,
        route_tolerance_m=8.0,
    )


class UnifiedRuleOvertakingStage1Tests(unittest.TestCase):
    def test_route_progress_defines_ahead_and_behind_not_actor_order(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=10, x=100.0, y=0.0, speed_mps=12.0, physical_lane_id=6, yaw_deg=0.0)
        vehicles = (
            VehicleSnapshot(actor_id=30, x=72.0, y=0.0, speed_mps=15.0, physical_lane_id=6, yaw_deg=0.0, label="created_after"),
            VehicleSnapshot(actor_id=20, x=138.0, y=0.0, speed_mps=8.0, physical_lane_id=6, yaw_deg=0.0, label="Vehicle A"),
        )

        _ego_projection, observations = perception.observe(ego, vehicles)
        by_id = {item.actor_id: item for item in observations}

        self.assertLess(by_id[30].longitudinal_gap_m, 0.0)
        self.assertGreater(by_id[20].longitudinal_gap_m, 0.0)
        self.assertTrue(by_id[20].ahead)

    def test_active_lead_is_nearest_same_lane_vehicle_ahead(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=50.0, y=0.0, speed_mps=12.0, physical_lane_id=6, yaw_deg=0.0)
        vehicles = (
            VehicleSnapshot(actor_id=5, x=90.0, y=3.6, speed_mps=4.0, physical_lane_id=5, yaw_deg=0.0),
            VehicleSnapshot(actor_id=2, x=95.0, y=0.0, speed_mps=7.0, physical_lane_id=6, yaw_deg=0.0),
            VehicleSnapshot(actor_id=3, x=74.0, y=0.0, speed_mps=0.0, physical_lane_id=6, yaw_deg=0.0),
        )

        _ego_projection, observations = perception.observe(ego, vehicles)
        lead = perception.active_lead(ego, observations)

        self.assertIsNotNone(lead)
        self.assertEqual(lead.actor_id, 3)
        self.assertEqual(lead.speed_mps, 0.0)

    def test_physical_front_lead_fallback_keeps_directly_ahead_vehicle_visible(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=15.0, physical_lane_id=5, lane_rank=1, yaw_deg=0.0)
        vehicles = (
            VehicleSnapshot(actor_id=2, x=118.0, y=2.0, speed_mps=8.0, physical_lane_id=None, lane_rank=None, yaw_deg=0.0),
            VehicleSnapshot(actor_id=3, x=112.0, y=4.2, speed_mps=8.0, physical_lane_id=4, lane_rank=2, yaw_deg=0.0),
        )

        lead = perception.physical_front_lead(ego, vehicles, current_lane_rank=1, lateral_window_m=3.6)

        self.assertIsNotNone(lead)
        self.assertEqual(lead.actor_id, 2)
        self.assertEqual(lead.lane_rank, 1)
        self.assertAlmostEqual(lead.longitudinal_gap_m, 18.0)
        self.assertTrue(lead.valid_route_projection)

    def test_physical_front_lead_fallback_ignores_clear_adjacent_lane_vehicle(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=15.0, physical_lane_id=5, lane_rank=1, yaw_deg=0.0)
        adjacent = VehicleSnapshot(actor_id=2, x=118.0, y=3.3, speed_mps=8.0, physical_lane_id=4, lane_rank=2, yaw_deg=0.0)

        lead = perception.physical_front_lead(ego, (adjacent,), current_lane_rank=1, lateral_window_m=3.6)

        self.assertIsNone(lead)

    def test_adjacent_lane_gaps_include_front_and_rear_ttc(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=12.0, physical_lane_id=6, yaw_deg=0.0)
        vehicles = (
            VehicleSnapshot(actor_id=11, x=145.0, y=3.6, speed_mps=8.0, physical_lane_id=5, yaw_deg=0.0),
            VehicleSnapshot(actor_id=12, x=72.0, y=3.6, speed_mps=15.0, physical_lane_id=5, yaw_deg=0.0),
        )

        _ego_projection, observations = perception.observe(ego, vehicles)
        gaps = perception.lane_gaps(observations, lane_rank=1)

        self.assertEqual(gaps.front_actor_id, 11)
        self.assertEqual(gaps.rear_actor_id, 12)
        self.assertAlmostEqual(gaps.front_gap_m, 45.0)
        self.assertAlmostEqual(gaps.rear_gap_m, 28.0)
        self.assertAlmostEqual(gaps.front_ttc_s, 11.25)
        self.assertAlmostEqual(gaps.rear_ttc_s, 28.0 / 3.0)


class UnifiedRuleOvertakingStage2Tests(unittest.TestCase):
    def test_no_lead_cruises_without_overtaking(self):
        decision = LongitudinalRuleDecision(FollowingConfig(cruise_speed_mps=12.0))
        result = decision.decide(ego_speed_mps=10.0, current_lane_rank=0, active_lead=None)

        self.assertEqual(result.action, "CRUISE")
        self.assertIsNone(result.target_lane_rank)
        self.assertEqual(result.target_speed_mps, 12.0)

    def test_stopped_lead_remains_valid_and_commands_wait(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=9.0, physical_lane_id=6, yaw_deg=0.0)
        stopped = VehicleSnapshot(actor_id=2, x=116.0, y=0.0, speed_mps=0.0, physical_lane_id=6, yaw_deg=0.0)
        _ego_projection, observations = perception.observe(ego, (stopped,))
        lead = perception.active_lead(ego, observations)

        result = LongitudinalRuleDecision().decide(
            ego_speed_mps=ego.speed_mps,
            current_lane_rank=0,
            active_lead=lead,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "STOPPED_FRONT_VEHICLE")
        self.assertEqual(result.active_target_id, 2)
        self.assertIsNone(result.target_lane_rank)

    def test_slow_close_lead_follows(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=12.0, physical_lane_id=6, yaw_deg=0.0)
        lead_vehicle = VehicleSnapshot(actor_id=2, x=118.0, y=0.0, speed_mps=7.0, physical_lane_id=6, yaw_deg=0.0)
        _ego_projection, observations = perception.observe(ego, (lead_vehicle,))
        lead = perception.active_lead(ego, observations)

        result = LongitudinalRuleDecision().decide(
            ego_speed_mps=ego.speed_mps,
            current_lane_rank=0,
            active_lead=lead,
        )

        self.assertIn(result.action, {"FOLLOW", "WAIT"})
        self.assertEqual(result.active_target_id, 2)
        self.assertIsNone(result.target_lane_rank)

    def test_approach_keeps_enough_speed_to_close_on_slower_lead(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=15.0, physical_lane_id=6, yaw_deg=0.0)
        lead_vehicle = VehicleSnapshot(actor_id=2, x=140.0, y=0.0, speed_mps=11.0, physical_lane_id=6, yaw_deg=0.0)
        _ego_projection, observations = perception.observe(ego, (lead_vehicle,))
        lead = perception.active_lead(ego, observations)

        result = LongitudinalRuleDecision(FollowingConfig(cruise_speed_mps=15.0)).decide(
            ego_speed_mps=ego.speed_mps,
            current_lane_rank=0,
            active_lead=lead,
        )

        self.assertEqual(result.action, "APPROACH")
        self.assertGreaterEqual(result.target_speed_mps, 14.0)
        self.assertLessEqual(result.target_speed_mps, 15.0)


class UnifiedRuleOvertakingStage3Tests(unittest.TestCase):
    def test_safe_single_overtake_requests_one_adjacent_lane_change(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=12.0, physical_lane_id=6, yaw_deg=0.0)
        lead_vehicle = VehicleSnapshot(actor_id=2, x=125.0, y=0.0, speed_mps=7.0, physical_lane_id=6, yaw_deg=0.0)
        _ego_projection, observations = perception.observe(ego, (lead_vehicle,))
        lead = perception.active_lead(ego, observations)

        result = UnifiedRulePolicy().decide(
            ego_speed_mps=ego.speed_mps,
            current_lane_rank=0,
            active_lead=lead,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        self.assertEqual(result.action, "LANE_CHANGE")
        self.assertEqual(result.active_target_id, 2)
        self.assertEqual(result.current_lane_rank, 0)
        self.assertEqual(result.target_lane_rank, 1)

    def test_unsafe_rear_gap_blocks_overtake(self):
        perception = _perception()
        ego = VehicleSnapshot(actor_id=1, x=100.0, y=0.0, speed_mps=12.0, physical_lane_id=6, yaw_deg=0.0)
        lead_vehicle = VehicleSnapshot(actor_id=2, x=125.0, y=0.0, speed_mps=7.0, physical_lane_id=6, yaw_deg=0.0)
        _ego_projection, observations = perception.observe(ego, (lead_vehicle,))
        lead = perception.active_lead(ego, observations)

        result = UnifiedRulePolicy().decide(
            ego_speed_mps=ego.speed_mps,
            current_lane_rank=0,
            active_lead=lead,
            left_lane_available=True,
            left_lane_gaps=LaneGaps(
                lane_rank=1,
                front_actor_id=None,
                rear_actor_id=8,
                front_gap_m=math.inf,
                rear_gap_m=8.0,
                front_relative_speed_mps=None,
                rear_relative_speed_mps=-4.0,
                front_ttc_s=None,
                rear_ttc_s=2.0,
            ),
            route_remaining_m=300.0,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "TARGET_REAR_GAP_TOO_SMALL")
        self.assertIsNone(result.target_lane_rank)

    def test_target_is_preserved_until_passed_then_return_is_requested(self):
        policy = UnifiedRulePolicy(_immediate_return_config(post_pass_assessment_ticks=0))
        initial_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        first = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=initial_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        self.assertEqual(first.action, "LANE_CHANGE")

        not_passed = _observation(actor_id=2, lane_rank=0, gap_m=4.0, speed_mps=7.0, ego_speed_mps=12.0)
        second = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=not_passed,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=260.0,
        )
        self.assertEqual(second.action, "PASS")
        self.assertEqual(second.active_target_id, 2)
        self.assertGreater(second.target_speed_mps, 12.0)

        passed = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0)
        third = None
        for _ in range(policy.config.pass_completed_stable_observations):
            third = policy.decide(
                ego_speed_mps=12.0,
                current_lane_rank=1,
                active_lead=None,
                left_lane_available=True,
                left_lane_gaps=_clear_gaps(lane_rank=2),
                current_target_observation=passed,
                home_lane_gaps=_clear_gaps(lane_rank=0),
                route_remaining_m=240.0,
            )
        self.assertIsNotNone(third)
        self.assertEqual(third.action, "RETURN")
        self.assertEqual(third.target_lane_rank, 0)
        self.assertIn(2, policy.memory.completed_target_actor_ids)


class UnifiedRuleOvertakingStage4Tests(unittest.TestCase):
    def test_after_first_pass_next_current_lane_target_continues_outward_one_lane(self):
        policy = UnifiedRulePolicy(FollowingConfig(pass_completed_stable_observations=1))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        first = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        self.assertEqual(first.action, "LANE_CHANGE")

        passed_first = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0)
        second_target = _observation(actor_id=8, lane_rank=1, gap_m=28.0, speed_mps=7.5, ego_speed_mps=12.0)
        second = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=second_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=passed_first,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=250.0,
        )

        self.assertEqual(second.action, "LANE_CHANGE")
        self.assertEqual(second.active_target_id, 8)
        self.assertEqual(second.current_lane_rank, 1)
        self.assertEqual(second.target_lane_rank, 2)
        self.assertIn(2, policy.memory.completed_target_actor_ids)

    def test_nested_target_during_active_pass_continues_outward_before_returning(self):
        policy = UnifiedRulePolicy(FollowingConfig(cruise_speed_mps=15.0, pass_completed_stable_observations=8))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=8.0, ego_speed_mps=15.0)
        first = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        self.assertEqual(first.action, "LANE_CHANGE")

        new_lane_blocker = _observation(actor_id=8, lane_rank=1, gap_m=30.0, speed_mps=9.0, ego_speed_mps=15.0)
        old_target_almost_passed = _observation(actor_id=2, lane_rank=0, gap_m=-11.0, speed_mps=8.0, ego_speed_mps=15.0)
        result = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=new_lane_blocker,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=old_target_almost_passed,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=260.0,
        )

        self.assertEqual(result.action, "LANE_CHANGE")
        self.assertEqual(result.active_target_id, 8)
        self.assertEqual(result.current_lane_rank, 1)
        self.assertEqual(result.target_lane_rank, 2)
        self.assertEqual(policy.memory.current_target_actor_id, 8)

    def test_nested_target_during_active_pass_handles_noisy_speed_constraint(self):
        policy = UnifiedRulePolicy(FollowingConfig(cruise_speed_mps=15.0, pass_completed_stable_observations=8))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=8.0, ego_speed_mps=15.0)
        policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        close_same_lane_vehicle = _observation(actor_id=8, lane_rank=1, gap_m=31.0, speed_mps=15.2, ego_speed_mps=15.0)
        old_target_passed = _observation(actor_id=2, lane_rank=0, gap_m=-13.0, speed_mps=8.0, ego_speed_mps=15.0)
        result = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=close_same_lane_vehicle,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=old_target_passed,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=260.0,
        )

        self.assertEqual(result.action, "LANE_CHANGE")
        self.assertEqual(result.active_target_id, 8)
        self.assertEqual(result.target_lane_rank, 2)

    def test_nested_target_during_active_pass_waits_when_outward_and_home_are_blocked(self):
        policy = UnifiedRulePolicy(FollowingConfig(cruise_speed_mps=15.0, pass_completed_stable_observations=8))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=8.0, ego_speed_mps=15.0)
        policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        new_lane_blocker = _observation(actor_id=8, lane_rank=1, gap_m=22.0, speed_mps=9.0, ego_speed_mps=15.0)
        old_target_almost_passed = _observation(actor_id=2, lane_rank=0, gap_m=-11.0, speed_mps=8.0, ego_speed_mps=15.0)
        result = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=new_lane_blocker,
            left_lane_available=True,
            left_lane_gaps=LaneGaps(
                lane_rank=2,
                front_actor_id=None,
                rear_actor_id=30,
                front_gap_m=math.inf,
                rear_gap_m=10.0,
                front_relative_speed_mps=None,
                rear_relative_speed_mps=-4.0,
                front_ttc_s=None,
                rear_ttc_s=2.5,
            ),
            current_target_observation=old_target_almost_passed,
            home_lane_gaps=LaneGaps(
                lane_rank=0,
                front_actor_id=31,
                rear_actor_id=32,
                front_gap_m=10.0,
                rear_gap_m=10.0,
                front_relative_speed_mps=1.0,
                rear_relative_speed_mps=-3.0,
                front_ttc_s=10.0,
                rear_ttc_s=3.33,
            ),
            route_remaining_m=260.0,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "TARGET_REAR_GAP_TOO_SMALL")
        self.assertIsNone(result.target_lane_rank)
        self.assertEqual(policy.memory.current_target_actor_id, 2)

    def test_blocked_second_target_holds_when_current_lane_blocker_is_close(self):
        policy = UnifiedRulePolicy(FollowingConfig(pass_completed_stable_observations=1))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        passed_first = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0)
        second_target = _observation(actor_id=8, lane_rank=1, gap_m=28.0, speed_mps=7.5, ego_speed_mps=12.0)

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=second_target,
            left_lane_available=True,
            left_lane_gaps=LaneGaps(
                lane_rank=2,
                front_actor_id=30,
                rear_actor_id=None,
                front_gap_m=14.0,
                rear_gap_m=math.inf,
                front_relative_speed_mps=4.0,
                rear_relative_speed_mps=None,
                front_ttc_s=3.5,
                rear_ttc_s=None,
            ),
            current_target_observation=passed_first,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=250.0,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "OUTWARD_BLOCKED_HOLD_CURRENT_LANE")
        self.assertIsNone(result.target_lane_rank)

    def test_blocked_second_target_waits_when_home_side_lane_is_not_safe(self):
        policy = UnifiedRulePolicy(FollowingConfig(pass_completed_stable_observations=1))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        passed_first = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0)
        second_target = _observation(actor_id=8, lane_rank=1, gap_m=18.0, speed_mps=10.0, ego_speed_mps=12.0)

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=second_target,
            left_lane_available=True,
            left_lane_gaps=LaneGaps(
                lane_rank=2,
                front_actor_id=None,
                rear_actor_id=30,
                front_gap_m=math.inf,
                rear_gap_m=12.0,
                front_relative_speed_mps=None,
                rear_relative_speed_mps=-3.0,
                front_ttc_s=None,
                rear_ttc_s=4.0,
            ),
            current_target_observation=passed_first,
            home_lane_gaps=LaneGaps(
                lane_rank=0,
                front_actor_id=None,
                rear_actor_id=40,
                front_gap_m=math.inf,
                rear_gap_m=8.0,
                front_relative_speed_mps=None,
                rear_relative_speed_mps=-3.0,
                front_ttc_s=None,
                rear_ttc_s=2.667,
            ),
            route_remaining_m=250.0,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "TARGET_REAR_GAP_TOO_SMALL")
        self.assertIsNone(result.target_lane_rank)
        self.assertLessEqual(result.target_speed_mps, 10.5)

    def test_low_route_remaining_does_not_force_zero_speed_recover(self):
        policy = UnifiedRulePolicy(FollowingConfig(pass_completed_stable_observations=1))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=_observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0),
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=30.0,
        )

        self.assertNotEqual(result.action, "RECOVER")
        self.assertNotEqual(result.target_speed_mps, 0.0)
        self.assertEqual(result.blocking_reason, "ROUTE_END_HOLD_CURRENT_LANE")

    def test_blocked_return_follows_current_lane_lead_instead_of_cruise(self):
        policy = UnifiedRulePolicy(FollowingConfig(cruise_speed_mps=15.0))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        policy.memory.mark_target_passed(2)
        current_lane_lead = _observation(actor_id=8, lane_rank=1, gap_m=16.0, speed_mps=10.0, ego_speed_mps=12.0)

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=current_lane_lead,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            home_lane_gaps=LaneGaps(
                lane_rank=0,
                front_actor_id=None,
                rear_actor_id=30,
                front_gap_m=math.inf,
                rear_gap_m=12.0,
                front_relative_speed_mps=None,
                rear_relative_speed_mps=-3.0,
                front_ttc_s=None,
                rear_ttc_s=4.0,
            ),
            route_remaining_m=80.0,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "RETURN_REAR_GAP_TOO_SMALL")
        self.assertEqual(result.active_target_id, 8)
        self.assertLess(result.target_speed_mps, 15.0)

    def test_missing_preserved_target_after_pass_does_not_hold_pass_forever(self):
        policy = UnifiedRulePolicy(_immediate_return_config(pass_completed_stable_observations=1, post_pass_assessment_ticks=0))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        result = None
        for _ in range(policy.config.missing_target_pass_hold_ticks):
            result = policy.decide(
                ego_speed_mps=12.0,
                current_lane_rank=1,
                active_lead=None,
                left_lane_available=True,
                left_lane_gaps=_clear_gaps(lane_rank=2),
                current_target_observation=None,
                home_lane_gaps=_clear_gaps(lane_rank=0),
                route_remaining_m=240.0,
            )

        self.assertIsNotNone(result)
        self.assertEqual(result.action, "RETURN")
        self.assertEqual(result.target_lane_rank, 0)
        self.assertIn(2, policy.memory.completed_target_actor_ids)

    def test_return_uses_return_specific_gap_thresholds(self):
        policy = UnifiedRulePolicy(_immediate_return_config(post_pass_assessment_ticks=0))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        policy.memory.mark_target_passed(2)

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            home_lane_gaps=LaneGaps(
                lane_rank=0,
                front_actor_id=20,
                rear_actor_id=30,
                front_gap_m=46.0,
                rear_gap_m=34.0,
                front_relative_speed_mps=0.5,
                rear_relative_speed_mps=-2.0,
                front_ttc_s=44.0,
                rear_ttc_s=9.0,
            ),
            route_remaining_m=200.0,
        )

        self.assertEqual(result.action, "RETURN")
        self.assertEqual(result.target_lane_rank, 0)

    def test_after_pass_holds_passing_lane_when_next_slower_target_is_ahead(self):
        policy = UnifiedRulePolicy(FollowingConfig(cruise_speed_mps=15.0, pass_completed_stable_observations=1))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=8.0, ego_speed_mps=15.0)
        policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        passed_first = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=8.0, ego_speed_mps=15.0)
        next_lane_lead = _observation(actor_id=8, lane_rank=1, gap_m=92.0, speed_mps=10.5, ego_speed_mps=15.0)

        result = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=next_lane_lead,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=passed_first,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=220.0,
        )

        self.assertEqual(result.action, "PASS")
        self.assertEqual(result.blocking_reason, "NEXT_TARGET_AHEAD_HOLD_RETURN")
        self.assertEqual(result.active_target_id, 8)
        self.assertEqual(result.target_lane_rank, 1)

    def test_after_pass_briefly_scans_before_returning_when_no_next_target_visible(self):
        policy = UnifiedRulePolicy(
            FollowingConfig(
                cruise_speed_mps=15.0,
                pass_completed_stable_observations=1,
                post_pass_assessment_ticks=2,
                return_safety_stable_observations=1,
            )
        )
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=8.0, ego_speed_mps=15.0)
        policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        passed_first = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=8.0, ego_speed_mps=15.0)

        first_scan = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=passed_first,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=220.0,
        )
        second_scan = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=None,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=220.0,
        )
        return_after_scan = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=None,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=220.0,
        )
        still_returning = policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=None,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=220.0,
        )

        self.assertEqual(first_scan.action, "PASS")
        self.assertEqual(first_scan.blocking_reason, "POST_PASS_ASSESS_NEXT_TARGET")
        self.assertEqual(second_scan.action, "PASS")
        self.assertEqual(return_after_scan.action, "RETURN")
        self.assertEqual(return_after_scan.target_lane_rank, 0)
        self.assertNotEqual(still_returning.blocking_reason, "POST_PASS_ASSESS_NEXT_TARGET")
        self.assertEqual(still_returning.action, "RETURN")

    def test_inactive_policy_recovers_if_ego_is_detected_off_home_lane(self):
        policy = UnifiedRulePolicy(_immediate_return_config())
        policy.memory.original_home_lane_rank = 0
        policy.memory.current_stable_lane_rank = 0
        policy.memory.current_state = "COMPLETE"
        policy.memory.overtaking_chain_active = False

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=2,
            active_lead=None,
            left_lane_available=False,
            left_lane_gaps=None,
            home_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=200.0,
        )

        self.assertEqual(result.action, "RETURN")
        self.assertEqual(result.target_lane_rank, 1)

    def test_default_return_requires_sustained_safe_gap_before_commit(self):
        policy = UnifiedRulePolicy(FollowingConfig(post_pass_assessment_ticks=0))
        policy.memory.original_home_lane_rank = 0
        policy.memory.overtaking_chain_active = True
        policy.memory.mark_target_passed(2)

        first = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=3,
            active_lead=None,
            left_lane_available=False,
            left_lane_gaps=None,
            home_lane_gaps=_clear_gaps(lane_rank=2),
            route_remaining_m=200.0,
        )
        self.assertEqual(first.action, "PASS")
        self.assertEqual(first.blocking_reason, "RETURN_GAP_STABILIZING")

        result = first
        for _ in range(policy.config.return_safety_stable_observations - 1):
            result = policy.decide(
                ego_speed_mps=12.0,
                current_lane_rank=3,
                active_lead=None,
                left_lane_available=False,
                left_lane_gaps=None,
                home_lane_gaps=_clear_gaps(lane_rank=2),
                route_remaining_m=200.0,
            )

        self.assertEqual(result.action, "RETURN")
        self.assertEqual(result.target_lane_rank, 2)

    def test_committed_return_aborts_if_return_lane_becomes_full(self):
        policy = UnifiedRulePolicy(_immediate_return_config(post_pass_assessment_ticks=0))
        policy.memory.original_home_lane_rank = 0
        policy.memory.overtaking_chain_active = True
        policy.memory.mark_target_passed(2)

        committed = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=3,
            active_lead=None,
            left_lane_available=False,
            left_lane_gaps=None,
            home_lane_gaps=_clear_gaps(lane_rank=2, front_gap_m=80.0, rear_gap_m=80.0),
            route_remaining_m=200.0,
        )
        self.assertEqual(committed.action, "RETURN")

        abort = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=3,
            active_lead=None,
            left_lane_available=False,
            left_lane_gaps=None,
            home_lane_gaps=_clear_gaps(lane_rank=2, front_gap_m=12.0, rear_gap_m=10.0),
            route_remaining_m=200.0,
        )

        self.assertEqual(abort.action, "PASS")
        self.assertEqual(abort.blocking_reason, "RETURN_FRONT_GAP_TOO_SMALL")
        self.assertIsNone(policy.memory.pending_return_lane_rank)

    def test_committed_return_step_closes_when_target_lane_is_reached(self):
        policy = UnifiedRulePolicy(_immediate_return_config(post_pass_assessment_ticks=0))
        policy.memory.original_home_lane_rank = 0
        policy.memory.overtaking_chain_active = True
        policy.memory.mark_target_passed(2)

        committed = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=2,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=3),
            home_lane_gaps=_clear_gaps(lane_rank=1, front_gap_m=80.0, rear_gap_m=80.0),
            route_remaining_m=200.0,
        )
        self.assertEqual(committed.action, "RETURN")
        self.assertEqual(committed.target_lane_rank, 1)

        reached_target_lane = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            home_lane_gaps=LaneGaps(
                lane_rank=0,
                front_actor_id=30,
                rear_actor_id=31,
                front_gap_m=12.0,
                rear_gap_m=12.0,
                front_relative_speed_mps=1.0,
                rear_relative_speed_mps=-2.0,
                front_ttc_s=12.0,
                rear_ttc_s=6.0,
            ),
            route_remaining_m=190.0,
        )

        self.assertEqual(reached_target_lane.action, "PASS")
        self.assertEqual(reached_target_lane.blocking_reason, "RETURN_STEP_COMPLETE_REASSESS")
        self.assertEqual(reached_target_lane.target_lane_rank, 1)
        self.assertIsNone(policy.memory.pending_return_lane_rank)
        self.assertIsNone(policy.memory.active_path_id)

    def test_pass_phase_accelerates_above_cruise_but_stays_capped(self):
        policy = UnifiedRulePolicy(FollowingConfig(cruise_speed_mps=15.0, pass_speed_boost_mps=1.5, pass_speed_cap_mps=16.0))
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=10.0, ego_speed_mps=15.0)
        policy.decide(
            ego_speed_mps=15.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        result = policy.decide(
            ego_speed_mps=14.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=_observation(actor_id=2, lane_rank=0, gap_m=4.0, speed_mps=10.0, ego_speed_mps=14.0),
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=260.0,
        )

        self.assertEqual(result.action, "PASS")
        self.assertEqual(result.target_speed_mps, 16.0)


class UnifiedRuleOvertakingStage5Tests(unittest.TestCase):
    def test_recent_close_lead_lost_holds_brake_instead_of_cruise(self):
        policy = UnifiedRulePolicy()
        close_lead = _observation(actor_id=2, lane_rank=0, gap_m=4.8, speed_mps=7.0, ego_speed_mps=12.0)
        first = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=close_lead,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        self.assertEqual(first.action, "WAIT")

        second = policy.decide(
            ego_speed_mps=8.0,
            current_lane_rank=0,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=295.0,
        )

        self.assertEqual(second.action, "WAIT")
        self.assertEqual(second.blocking_reason, "RECENT_CLOSE_LEAD_LOST")
        self.assertEqual(second.target_speed_mps, 0.0)

    def test_red_light_blocks_otherwise_safe_overtake(self):
        lead = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)

        result = UnifiedRulePolicy().decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=lead,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
            red_or_yellow_light_ahead=True,
            traffic_light_gap_m=16.0,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "RED_OR_YELLOW_LIGHT")
        self.assertIsNone(result.target_lane_rank)
        self.assertEqual(result.target_speed_mps, 0.0)

    def test_stopped_queue_blocks_second_overtake_continuation(self):
        policy = UnifiedRulePolicy()
        first_target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=first_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )
        passed_first = _observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0)
        second_target = _observation(actor_id=8, lane_rank=1, gap_m=28.0, speed_mps=0.0, ego_speed_mps=12.0)

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=second_target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=passed_first,
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=250.0,
            stopped_queue_ahead=True,
        )

        self.assertEqual(result.action, "WAIT")
        self.assertEqual(result.blocking_reason, "STOPPED_QUEUE")
        self.assertIsNone(result.target_lane_rank)


class UnifiedRuleOvertakingStage6Tests(unittest.TestCase):
    def test_fast_rear_vehicle_aborts_active_overtake(self):
        policy = UnifiedRulePolicy()
        target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=_observation(actor_id=2, lane_rank=0, gap_m=5.0, speed_mps=7.0, ego_speed_mps=12.0),
            route_remaining_m=280.0,
            fast_rear_vehicle_approaching=True,
        )

        self.assertEqual(result.action, "RECOVER")
        self.assertEqual(result.blocking_reason, "FAST_REAR_VEHICLE_APPROACHING")
        self.assertEqual(policy.memory.current_state, "RECOVER")

    def test_lateral_instability_aborts_before_forced_return(self):
        policy = UnifiedRulePolicy()
        target = _observation(actor_id=2, lane_rank=0, gap_m=25.0, speed_mps=7.0, ego_speed_mps=12.0)
        policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=0,
            active_lead=target,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=1),
            route_remaining_m=300.0,
        )

        result = policy.decide(
            ego_speed_mps=12.0,
            current_lane_rank=1,
            active_lead=None,
            left_lane_available=True,
            left_lane_gaps=_clear_gaps(lane_rank=2),
            current_target_observation=_observation(actor_id=2, lane_rank=0, gap_m=-12.0, speed_mps=7.0, ego_speed_mps=12.0),
            home_lane_gaps=_clear_gaps(lane_rank=0),
            route_remaining_m=240.0,
            lateral_tracking_unstable=True,
        )

        self.assertEqual(result.action, "RECOVER")
        self.assertEqual(result.blocking_reason, "LATERAL_TRACKING_UNSTABLE")


def _clear_gaps(
    *,
    lane_rank: int,
    front_gap_m: float = math.inf,
    rear_gap_m: float = math.inf,
) -> LaneGaps:
    return LaneGaps(
        lane_rank=lane_rank,
        front_actor_id=None if math.isinf(float(front_gap_m)) else 1000 + int(lane_rank),
        rear_actor_id=None if math.isinf(float(rear_gap_m)) else 2000 + int(lane_rank),
        front_gap_m=float(front_gap_m),
        rear_gap_m=float(rear_gap_m),
        front_relative_speed_mps=None,
        rear_relative_speed_mps=None,
        front_ttc_s=None,
        rear_ttc_s=None,
    )


def _observation(*, actor_id: int, lane_rank: int, gap_m: float, speed_mps: float, ego_speed_mps: float):
    return type(
        "Observation",
        (),
        {
            "actor_id": actor_id,
            "physical_lane_id": None,
            "lane_rank": lane_rank,
            "road_id": None,
            "section_id": None,
            "route_progress_m": None,
            "longitudinal_gap_m": gap_m,
            "euclidean_distance_m": abs(gap_m),
            "speed_mps": speed_mps,
            "relative_speed_mps": ego_speed_mps - speed_mps,
            "same_direction": True,
            "driving_direction_dot": 1.0,
            "ttc_s": math.inf if ego_speed_mps <= speed_mps or gap_m <= 0.0 else gap_m / (ego_speed_mps - speed_mps),
            "time_headway_s": None,
            "valid_route_projection": True,
            "ahead": gap_m > 0.0,
        },
    )()


if __name__ == "__main__":
    unittest.main()
