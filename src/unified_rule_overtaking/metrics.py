"""Principal evaluation metrics for unified overtaking runs.

The functions here are intentionally post-processing only. They consume run
timeseries and collision events, then produce paper-facing metrics without
changing the controller or tactical policy.
"""

from __future__ import annotations

import math
from statistics import mean
from typing import Any


LANE_CHANGE_ACTIONS = {"LANE_CHANGE", "RETURN"}
OVERTAKE_ACTIONS = {"LANE_CHANGE", "PASS", "RETURN"}

PRINCIPAL_METRIC_UNITS = {
    "collision_rate_pct": "%",
    "collision_run": "0/1 run indicator",
    "collision_episode_count": "collision episodes",
    "mean_front_ttc_s": "s",
    "mean_rear_ttc_s": "s",
    "front_ttc_sample_count": "samples",
    "rear_ttc_sample_count": "samples",
    "min_front_ttc_s": "s",
    "min_rear_ttc_s": "s",
    "overtaking_completion_rate_pct": "%",
    "overtaking_episode_initiated": "episodes",
    "overtaking_episode_completed": "episodes",
    "overtaking_episode_safe_unfinished": "episodes",
    "overtaking_episode_aborted_safely": "episodes",
    "overtaking_episode_failed": "episodes",
    "route_completion_rate_pct": "%",
    "route_completed": "0/1 run indicator",
    "final_route_progress_m": "m",
    "final_route_progress_pct": "%",
    "travel_time_s": "s",
    "blocked_time_s": "s",
    "blocked_sample_count": "samples",
}


def compute_principal_run_metrics(
    timeseries: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
    collision_events: list[dict[str, Any]] | None = None,
    *,
    desired_cruise_speed_mps: float,
    route_length_m: float | None = None,
    route_end_buffer_m: float = 8.0,
    collision_episode_frame_window: int = 5,
    blocking_distance_m: float = 55.0,
    blocked_speed_margin_mps: float = 0.5,
) -> dict[str, Any]:
    """Compute the five principal metrics for one physical run."""

    summary = dict(summary or {})
    collision_events = list(collision_events or [])
    collision_episodes = group_collision_episodes(
        collision_events,
        frame_window=int(collision_episode_frame_window),
    )
    collision_count = int(summary.get("collision_count", len(collision_events)) or 0)
    collision_binary = 1 if collision_count > 0 or collision_episodes else 0
    first_collision = _first_collision_context(collision_episodes, timeseries)

    front_ttc_values = _finite_positive_values(timeseries, "ttc_s")
    rear_ttc_values = _rear_ttc_values(timeseries)

    lane_sequence = _lane_sequence(timeseries, summary.get("lane_sequence"))
    home_lane = _last_int(timeseries, "home_lane_rank")
    final_lane = _last_int(timeseries, "lane_rank")
    max_lane = max(lane_sequence, default=home_lane if home_lane is not None else 0)
    initiated = 1 if _has_outward_lane_change(timeseries, home_lane) or max_lane > (home_lane or 0) else 0
    completed = 1 if initiated and collision_binary == 0 and final_lane is not None and home_lane is not None and final_lane == home_lane else 0
    safe_unfinished = 1 if initiated and collision_binary == 0 and not completed else 0
    aborted_safely = 1 if initiated and collision_binary == 0 and _has_action(timeseries, "WAIT") and not completed else 0
    failed = 1 if initiated and collision_binary else 0

    final_progress_m = _last_float(timeseries, "route_progress_m")
    final_progress_pct = _route_progress_pct(final_progress_m, route_length_m)
    route_completed = _route_completed(timeseries, summary, route_length_m, route_end_buffer_m)
    travel_time_s = _last_float(timeseries, "t_s") or 0.0
    blocked_time_s = _blocked_time_s(
        timeseries,
        desired_cruise_speed_mps=float(desired_cruise_speed_mps),
        blocking_distance_m=float(blocking_distance_m),
        blocked_speed_margin_mps=float(blocked_speed_margin_mps),
    )

    return {
        "valid_overtaking_run": bool(summary.get("valid_overtaking_run", True)),
        "collision_run": collision_binary,
        "collision_episode_count": len(collision_episodes),
        "collision_actor_ids": ",".join(str(item["other_actor_id"]) for item in collision_episodes if item.get("other_actor_id") is not None),
        "first_collision_t_s": first_collision.get("t_s"),
        "first_collision_tactical_state": first_collision.get("decision"),
        "first_collision_phase": first_collision.get("phase"),
        "mean_front_ttc_s": _round_or_none(mean(front_ttc_values) if front_ttc_values else None),
        "mean_rear_ttc_s": _round_or_none(mean(rear_ttc_values) if rear_ttc_values else None),
        "front_ttc_sample_count": len(front_ttc_values),
        "rear_ttc_sample_count": len(rear_ttc_values),
        "min_front_ttc_s": _round_or_none(min(front_ttc_values) if front_ttc_values else None),
        "min_rear_ttc_s": _round_or_none(min(rear_ttc_values) if rear_ttc_values else None),
        "overtaking_episode_initiated": initiated,
        "overtaking_episode_completed": completed,
        "overtaking_episode_safe_unfinished": safe_unfinished,
        "overtaking_episode_aborted_safely": aborted_safely,
        "overtaking_episode_failed": failed,
        "route_completed": 1 if route_completed else 0,
        "final_route_progress_m": _round_or_none(final_progress_m),
        "final_route_progress_pct": _round_or_none(final_progress_pct),
        "travel_time_s": _round_or_none(travel_time_s),
        "blocked_time_s": _round_or_none(blocked_time_s),
        "blocked_sample_count": _blocked_sample_count(timeseries, desired_cruise_speed_mps, blocking_distance_m, blocked_speed_margin_mps),
        "metric_units": PRINCIPAL_METRIC_UNITS,
    }


def group_collision_episodes(events: list[dict[str, Any]], *, frame_window: int = 5) -> list[dict[str, Any]]:
    """Group repeated collision callbacks from the same contact episode."""

    episodes: list[dict[str, Any]] = []
    for event in sorted(events, key=lambda item: (_to_float(item.get("frame")) or 0.0, str(item.get("other_actor_id")))):
        actor_id = event.get("other_actor_id")
        frame = _to_float(event.get("frame"))
        merged = False
        for episode in reversed(episodes):
            same_actor = episode.get("other_actor_id") == actor_id
            last_frame = _to_float(episode.get("last_frame"))
            close_frame = frame is None or last_frame is None or abs(frame - last_frame) <= frame_window
            if same_actor and close_frame:
                episode["last_frame"] = frame
                episode["callback_count"] = int(episode.get("callback_count", 1)) + 1
                merged = True
                break
        if not merged:
            episodes.append(
                {
                    "other_actor_id": actor_id,
                    "other_actor_type": event.get("other_actor_type"),
                    "first_frame": frame,
                    "last_frame": frame,
                    "callback_count": 1,
                }
            )
    return episodes


def summarize_principal_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate run-level principal metrics into campaign-level rates."""

    valid = [row for row in rows if _truthy(row.get("valid_overtaking_run"), default=True)]
    valid_count = len(valid)
    initiated = sum(_int(row.get("overtaking_episode_initiated")) for row in valid)
    completed = sum(_int(row.get("overtaking_episode_completed")) for row in valid)
    return {
        "valid_runs": valid_count,
        "collision_rate_pct": _pct(sum(_int(row.get("collision_run")) for row in valid), valid_count),
        "mean_front_ttc_s": _round_or_none(_mean_metric(valid, "mean_front_ttc_s")),
        "mean_rear_ttc_s": _round_or_none(_mean_metric(valid, "mean_rear_ttc_s")),
        "overtaking_completion_rate_pct": _pct(completed, initiated),
        "overtaking_episodes_initiated": initiated,
        "overtaking_episodes_completed": completed,
        "safe_unfinished_overtaking_episodes": sum(_int(row.get("overtaking_episode_safe_unfinished")) for row in valid),
        "route_completion_rate_pct": _pct(sum(_int(row.get("route_completed")) for row in valid), valid_count),
        "mean_blocked_time_s": _round_or_none(_mean_metric(valid, "blocked_time_s")),
        "mean_travel_time_s": _round_or_none(_mean_metric(valid, "travel_time_s")),
        "metric_units": PRINCIPAL_METRIC_UNITS,
    }


def _rear_ttc_values(rows: list[dict[str, Any]]) -> list[float]:
    values: list[float] = []
    for row in rows:
        action = str(row.get("decision") or "")
        if action in LANE_CHANGE_ACTIONS:
            value = _to_float(row.get("target_lane_rear_ttc_s"))
        elif action == "PASS":
            value = _to_float(row.get("current_lane_rear_ttc_s"))
        else:
            value = None
        if value is not None and math.isfinite(value) and value > 0.0:
            values.append(value)
    return values


def _finite_positive_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _to_float(row.get(key))
        if value is not None and math.isfinite(value) and value > 0.0:
            values.append(value)
    return values


def _first_collision_context(episodes: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        return {}
    first_frame = _to_float(episodes[0].get("first_frame"))
    if not rows:
        return {"phase": "unknown"}
    if first_frame is None:
        row = rows[-1]
    else:
        row = min(rows, key=lambda item: abs((_to_float(item.get("frame")) or first_frame) - first_frame))
    action = str(row.get("decision") or "")
    phase = "overtake" if action in OVERTAKE_ACTIONS else "non_overtake"
    return {"t_s": _to_float(row.get("t_s")), "decision": action, "phase": phase}


def _route_completed(rows: list[dict[str, Any]], summary: dict[str, Any], route_length_m: float | None, buffer_m: float) -> bool:
    if "route_completed" in summary:
        return bool(summary["route_completed"])
    remaining = _last_float(rows, "route_remaining_m")
    if remaining is not None and math.isfinite(remaining):
        return remaining <= float(buffer_m)
    progress = _last_float(rows, "route_progress_m")
    if route_length_m is not None and progress is not None:
        return progress >= float(route_length_m) - float(buffer_m)
    return False


def _blocked_time_s(
    rows: list[dict[str, Any]],
    *,
    desired_cruise_speed_mps: float,
    blocking_distance_m: float,
    blocked_speed_margin_mps: float,
) -> float:
    if len(rows) < 2:
        return 0.0
    total = 0.0
    for left, right in zip(rows, rows[1:]):
        if _is_blocked(left, desired_cruise_speed_mps, blocking_distance_m, blocked_speed_margin_mps):
            left_t = _to_float(left.get("t_s"))
            right_t = _to_float(right.get("t_s"))
            if left_t is not None and right_t is not None:
                total += max(0.0, right_t - left_t)
    return total


def _blocked_sample_count(rows: list[dict[str, Any]], desired_speed: float, distance: float, margin: float) -> int:
    return sum(1 for row in rows if _is_blocked(row, desired_speed, distance, margin))


def _is_blocked(row: dict[str, Any], desired_speed: float, distance: float, margin: float) -> bool:
    lead_gap = _to_float(row.get("lead_gap_m"))
    ego_speed = _to_float(row.get("ego_speed_mps"))
    lead_speed = _to_float(row.get("lead_speed_mps"))
    if lead_gap is None or ego_speed is None or lead_gap > float(distance):
        return False
    speed_constrained = ego_speed < max(0.0, float(desired_speed) - float(margin))
    slower_lead = lead_speed is None or lead_speed < ego_speed + float(margin)
    action = str(row.get("decision") or "")
    return speed_constrained and slower_lead and action in {"APPROACH", "FOLLOW", "WAIT", "LANE_CHANGE", "PASS"}


def _has_outward_lane_change(rows: list[dict[str, Any]], home_lane: int | None) -> bool:
    for row in rows:
        action = str(row.get("decision") or "")
        lane = _to_int(row.get("lane_rank"))
        target = _to_int(row.get("target_lane_rank"))
        if action == "LANE_CHANGE" and lane is not None and target is not None and target > lane:
            return True
        if home_lane is not None and lane is not None and lane > home_lane:
            return True
    return False


def _has_action(rows: list[dict[str, Any]], action: str) -> bool:
    return any(str(row.get("decision") or "") == action for row in rows)


def _lane_sequence(rows: list[dict[str, Any]], summary_value: Any) -> list[int]:
    if isinstance(summary_value, list):
        return [_int(value) for value in summary_value if _to_int(value) is not None]
    sequence: list[int] = []
    for row in rows:
        lane = _to_int(row.get("lane_rank"))
        if lane is not None and (not sequence or sequence[-1] != lane):
            sequence.append(lane)
    return sequence


def _route_progress_pct(progress_m: float | None, route_length_m: float | None) -> float | None:
    if progress_m is None or route_length_m is None or float(route_length_m) <= 0.0:
        return None
    return max(0.0, min(100.0, 100.0 * float(progress_m) / float(route_length_m)))


def _mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [_to_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None and math.isfinite(value)]
    return mean(values) if values else None


def _last_float(rows: list[dict[str, Any]], key: str) -> float | None:
    for row in reversed(rows):
        value = _to_float(row.get(key))
        if value is not None:
            return value
    return None


def _last_int(rows: list[dict[str, Any]], key: str) -> int | None:
    value = _last_float(rows, key)
    return None if value is None else int(value)


def _to_float(value: Any) -> float | None:
    if value in (None, "", "None", "nan", "NaN", "inf", "Infinity"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result):
        return None
    return result


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    if number is None or not math.isfinite(number):
        return None
    return int(number)


def _int(value: Any) -> int:
    number = _to_int(value)
    return 0 if number is None else number


def _truthy(value: Any, *, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _pct(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(100.0 * float(numerator) / float(denominator), 3)


def _round_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), 3)
