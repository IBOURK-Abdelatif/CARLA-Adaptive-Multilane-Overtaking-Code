from __future__ import annotations

import unittest

from unified_rule_overtaking.metrics import (
    compute_principal_run_metrics,
    group_collision_episodes,
    summarize_principal_metrics,
)


class UnifiedOvertakingMetricsTest(unittest.TestCase):
    def test_groups_repeated_collision_callbacks_by_actor_and_frame_window(self) -> None:
        events = [
            {"frame": 100, "other_actor_id": 7, "other_actor_type": "vehicle.a"},
            {"frame": 102, "other_actor_id": 7, "other_actor_type": "vehicle.a"},
            {"frame": 140, "other_actor_id": 7, "other_actor_type": "vehicle.a"},
            {"frame": 141, "other_actor_id": 8, "other_actor_type": "vehicle.b"},
        ]

        episodes = group_collision_episodes(events, frame_window=5)

        self.assertEqual(len(episodes), 3)
        self.assertEqual(episodes[0]["callback_count"], 2)
        self.assertEqual(episodes[0]["other_actor_id"], 7)

    def test_filters_non_closing_ttc_and_computes_means(self) -> None:
        rows = [
            _row(1.0, "FOLLOW", 0, 0, ttc_s=8.0, rear_ttc=10.0),
            _row(2.0, "LANE_CHANGE", 0, 1, ttc_s="inf", rear_ttc=7.0),
            _row(3.0, "PASS", 1, 1, ttc_s=5.0, current_rear_ttc=9.0),
            _row(4.0, "RETURN", 1, 0, ttc_s=None, rear_ttc=6.0),
            _row(5.0, "CRUISE", 0, None, ttc_s=None, rear_ttc=None),
        ]

        metrics = compute_principal_run_metrics(
            rows,
            {"lane_sequence": [0, 1, 0], "route_completed": True, "collision_count": 0},
            [],
            desired_cruise_speed_mps=15.0,
            route_length_m=100.0,
        )

        self.assertEqual(metrics["collision_run"], 0)
        self.assertEqual(metrics["mean_front_ttc_s"], 6.5)
        self.assertEqual(metrics["front_ttc_sample_count"], 2)
        self.assertEqual(metrics["mean_rear_ttc_s"], 7.333)
        self.assertEqual(metrics["rear_ttc_sample_count"], 3)

    def test_overtake_safe_unfinished_is_not_counted_as_completed(self) -> None:
        rows = [
            _row(1.0, "FOLLOW", 0, None, progress=10.0),
            _row(2.0, "LANE_CHANGE", 0, 1, progress=20.0),
            _row(3.0, "PASS", 1, 1, progress=35.0),
        ]

        metrics = compute_principal_run_metrics(
            rows,
            {"lane_sequence": [0, 1], "route_completed": False, "collision_count": 0},
            [],
            desired_cruise_speed_mps=15.0,
            route_length_m=100.0,
        )

        self.assertEqual(metrics["overtaking_episode_initiated"], 1)
        self.assertEqual(metrics["overtaking_episode_completed"], 0)
        self.assertEqual(metrics["overtaking_episode_safe_unfinished"], 1)
        self.assertEqual(metrics["route_completed"], 0)
        self.assertEqual(metrics["final_route_progress_pct"], 35.0)

    def test_blocked_time_uses_lead_gap_and_cruise_deficit(self) -> None:
        rows = [
            _row(0.0, "FOLLOW", 0, None, lead_gap=35.0, ego_speed=9.0, lead_speed=8.0),
            _row(1.0, "FOLLOW", 0, None, lead_gap=30.0, ego_speed=9.5, lead_speed=8.0),
            _row(2.0, "CRUISE", 0, None, lead_gap=80.0, ego_speed=15.0, lead_speed=14.0),
        ]

        metrics = compute_principal_run_metrics(
            rows,
            {"lane_sequence": [0], "route_completed": False, "collision_count": 0},
            [],
            desired_cruise_speed_mps=15.0,
            route_length_m=100.0,
        )

        self.assertEqual(metrics["blocked_time_s"], 2.0)
        self.assertEqual(metrics["blocked_sample_count"], 2)

    def test_campaign_summary_rates(self) -> None:
        summary = summarize_principal_metrics(
            [
                {"valid_overtaking_run": True, "collision_run": 0, "overtaking_episode_initiated": 1, "overtaking_episode_completed": 1, "route_completed": 1, "mean_front_ttc_s": 8.0, "blocked_time_s": 4.0, "travel_time_s": 60.0},
                {"valid_overtaking_run": True, "collision_run": 1, "overtaking_episode_initiated": 1, "overtaking_episode_completed": 0, "route_completed": 0, "mean_front_ttc_s": 6.0, "blocked_time_s": 8.0, "travel_time_s": 60.0},
            ]
        )

        self.assertEqual(summary["collision_rate_pct"], 50.0)
        self.assertEqual(summary["overtaking_completion_rate_pct"], 50.0)
        self.assertEqual(summary["route_completion_rate_pct"], 50.0)
        self.assertEqual(summary["mean_front_ttc_s"], 7.0)


def _row(
    t_s: float,
    decision: str,
    lane: int,
    target: int | None,
    *,
    ttc_s=None,
    rear_ttc=None,
    current_rear_ttc=None,
    progress: float = 0.0,
    lead_gap: float | None = 30.0,
    ego_speed: float = 12.0,
    lead_speed: float = 8.0,
) -> dict[str, object]:
    return {
        "t_s": t_s,
        "decision": decision,
        "lane_rank": lane,
        "home_lane_rank": 0,
        "target_lane_rank": target,
        "ttc_s": ttc_s,
        "target_lane_rear_ttc_s": rear_ttc,
        "current_lane_rear_ttc_s": current_rear_ttc,
        "route_progress_m": progress,
        "lead_gap_m": lead_gap,
        "ego_speed_mps": ego_speed,
        "lead_speed_mps": lead_speed,
    }


if __name__ == "__main__":
    unittest.main()
