"""Run a staged live campaign for the unified physical overtaking demo.

The campaign deliberately wraps the existing physical runner instead of
reimplementing CARLA setup, traffic generation, or controller logic.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE_BANK_ROOT = ROOT / "artifacts" / "route_bank" / "town04_reviewed_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "runs" / "unified_physical_campaign"
PHYSICAL_RUNNER = ROOT / "scripts" / "run_unified_physical_overtaking_demo.py"
DEFAULT_ROUTES = ",".join(
    [
        "town04_candidate_003_1000",
        "town04_candidate_005",
        "town04_candidate_006_1000",
        "town04_candidate_012_nojunction",
        "town04_candidate_016",
        "town04_candidate_020",
        "town04_candidate_026",
        "town04_candidate_028",
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run route/profile campaign for the unified physical overtaking model.")
    parser.add_argument("--routes", default=DEFAULT_ROUTES)
    parser.add_argument("--profiles", default="light")
    parser.add_argument("--weathers", default="morning-clear")
    parser.add_argument("--max-runs", type=int, default=3)
    parser.add_argument("--duration-seconds", type=float, default=45.0)
    parser.add_argument("--stop-at-route-end", action="store_true")
    parser.add_argument("--route-end-buffer-m", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ego-speed-mps", type=float, default=15.0)
    parser.add_argument("--ego-route-s-m", type=float, default=-1.0)
    parser.add_argument("--traffic-speed-scale", type=float, default=0.55)
    parser.add_argument("--spectator-mode", default="follow", choices=("chase", "top-free", "top-fixed", "follow", "rear", "front", "hood"))
    parser.add_argument("--print-every-seconds", type=float, default=1.0)
    parser.add_argument("--traffic-scene", default="route-aware", choices=("route-aware", "legacy-nested"))
    parser.add_argument("--legacy-nested-template", default="profile", choices=("classic", "profile"))
    parser.add_argument("--legacy-nested-repeat-count", type=int, default=0)
    parser.add_argument("--legacy-nested-max-auto-repeat-count", type=int, default=4)
    parser.add_argument("--legacy-nested-repeat-spacing-m", type=float, default=100.0)
    parser.add_argument("--maximum-overtake-lane-rank", type=int, default=3)
    parser.add_argument("--opportunity-mode", default="default", choices=("default", "wide_gaps", "dense_safe"))
    parser.add_argument("--route-bank-root", default=str(DEFAULT_ROUTE_BANK_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--stop-on-failure", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = (Path(args.output_root) / time.strftime("campaign_%Y%m%d_%H%M%S")).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    route_bank_root = Path(args.route_bank_root).resolve()
    route_ids = _resolve_routes(str(args.routes), route_bank_root)
    profiles = [item.strip().lower() for item in str(args.profiles).split(",") if item.strip()]
    weathers = [item.strip() for item in str(args.weathers).split(",") if item.strip()]
    matrix = []
    for route_id in route_ids:
        for profile in profiles:
            for weather in weathers:
                matrix.append(
                    {
                        "route_id": route_id,
                        "profile": profile,
                        "weather": weather,
                        "seed": int(args.seed),
                    }
                )
    if args.max_runs > 0:
        matrix = matrix[: int(args.max_runs)]

    results = []
    total_runs = len(matrix)
    for index, item in enumerate(matrix, start=1):
        weather_slug = str(item["weather"]).replace("_", "-")
        run_id = f"{index:03d}_{item['route_id']}_{item['profile']}_{weather_slug}_s{item['seed']}"
        run_root = output_root / run_id
        run_root.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(PHYSICAL_RUNNER),
            "--route-id",
            item["route_id"],
            "--profile",
            item["profile"],
            "--weather",
            item["weather"],
            "--duration-seconds",
            str(float(args.duration_seconds)),
            "--spectator-mode",
            str(args.spectator_mode),
            "--ego-speed-mps",
            str(float(args.ego_speed_mps)),
            "--ego-route-s-m",
            str(float(args.ego_route_s_m)),
            "--traffic-speed-scale",
            str(float(args.traffic_speed_scale)),
            "--traffic-scene",
            str(args.traffic_scene),
            "--maximum-overtake-lane-rank",
            str(int(args.maximum_overtake_lane_rank)),
            "--opportunity-mode",
            str(args.opportunity_mode),
            "--print-every-seconds",
            str(float(args.print_every_seconds)),
            "--seed",
            str(int(item["seed"])),
            "--route-bank-root",
            str(route_bank_root),
            "--output-root",
            str(run_root.resolve()),
        ]
        if str(args.traffic_scene) == "legacy-nested":
            command.extend(
                [
                    "--legacy-nested-template",
                    str(args.legacy_nested_template),
                    "--legacy-nested-repeat-count",
                    str(int(args.legacy_nested_repeat_count)),
                    "--legacy-nested-max-auto-repeat-count",
                    str(int(args.legacy_nested_max_auto_repeat_count)),
                    "--legacy-nested-repeat-spacing-m",
                    str(float(args.legacy_nested_repeat_spacing_m)),
                ]
            )
        if args.stop_at_route_end:
            command.extend(["--stop-at-route-end", "--route-end-buffer-m", str(float(args.route_end_buffer_m))])
        print(
            f"[CAMPAIGN_PROGRESS] starting {index}/{total_runs} "
            f"route={item['route_id']} profile={item['profile']} weather={item['weather']} "
            f"seed={item['seed']} view={args.spectator_mode}"
        )
        stdout_path = run_root / "runner_stdout.txt"
        started = time.perf_counter()
        with stdout_path.open("w", encoding="utf-8", errors="replace") as log:
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
            return_code = process.wait()
        wall_duration_s = time.perf_counter() - started
        result = _summarize_run(
            run_id=run_id,
            route_id=item["route_id"],
            profile=item["profile"],
            weather=item["weather"],
            seed=int(item["seed"]),
            return_code=int(return_code),
            run_root=run_root,
            wall_duration_s=wall_duration_s,
        )
        results.append(result)
        _write_json(run_root / "campaign_run_result.json", result)
        if args.stop_on_failure and result["result"] != "PASS":
            break

    _write_csv(output_root / "campaign_matrix.csv", matrix)
    _write_csv(output_root / "campaign_results.csv", results)
    _write_csv(output_root / "article_main_results.csv", _article_rows(results))
    summary = _campaign_summary(results, output_root)
    _write_json(output_root / "campaign_summary.json", summary)
    (output_root / "campaign_report.md").write_text(_markdown_report(summary, results), encoding="utf-8")
    return 0 if all(row["result"] == "PASS" for row in results) else 2


def _resolve_routes(routes_arg: str, route_bank_root: Path) -> list[str]:
    if routes_arg.strip().lower() != "all":
        return [item.strip() for item in routes_arg.split(",") if item.strip()]
    qualified = route_bank_root / "qualified"
    route_ids = []
    for difficulty in ("easy", "medium", "hard"):
        difficulty_dir = qualified / difficulty
        if not difficulty_dir.exists():
            continue
        route_ids.extend(path.name for path in sorted(difficulty_dir.iterdir()) if path.is_dir())
    return route_ids


def _summarize_run(
    *,
    run_id: str,
    route_id: str,
    profile: str,
    weather: str,
    seed: int,
    return_code: int,
    run_root: Path,
    wall_duration_s: float,
) -> dict[str, object]:
    run_dir = _latest_child_dir(run_root)
    summary_path = None if run_dir is None else run_dir / "unified_physical_summary.json"
    timeseries_path = None if run_dir is None else run_dir / "unified_physical_timeseries.csv"
    summary = _read_json(summary_path) if summary_path is not None and summary_path.exists() else {}
    principal_path = None if run_dir is None else run_dir / "unified_principal_metrics.json"
    principal = summary.get("principal_metrics", {})
    if not principal and principal_path is not None and principal_path.exists():
        principal = _read_json(principal_path)
    rows = _read_csv(timeseries_path) if timeseries_path is not None and timeseries_path.exists() else []
    issues = _classify_issues(profile=profile, return_code=return_code, summary=summary, rows=rows)
    lane_sequence = [int(item) for item in summary.get("lane_sequence", []) or [] if str(item).strip() != ""]
    lane_metrics = _lane_sequence_metrics(lane_sequence)
    summary_initiated = int(summary.get("overtakes_initiated", 0) or 0)
    summary_completed = int(summary.get("overtakes_completed", 0) or 0)
    return {
        "run_id": run_id,
        "route_id": route_id,
        "profile": profile,
        "weather": weather,
        "active_weather": summary.get("active_weather", weather),
        "seed": seed,
        "result": "PASS" if not issues else "FAIL",
        "primary_issue": "NONE" if not issues else issues[0],
        "issues": ";".join(issues),
        "return_code": return_code,
        "collision_count": int(summary.get("collision_count", 0) or 0),
        "route_completed": bool(summary.get("route_completed", False)),
        "termination_reason": summary.get("termination_reason", ""),
        "overtakes_initiated": max(summary_initiated, int(lane_metrics["initiated"])),
        "overtakes_completed": max(summary_completed, int(lane_metrics["closed_loop"])),
        "closed_loop_overtakes": int(lane_metrics["closed_loop"]),
        "lane_loop_note": str(lane_metrics["note"]),
        "mean_front_ttc_s": principal.get("mean_front_ttc_s"),
        "mean_rear_ttc_s": principal.get("mean_rear_ttc_s"),
        "front_ttc_sample_count": principal.get("front_ttc_sample_count"),
        "rear_ttc_sample_count": principal.get("rear_ttc_sample_count"),
        "blocked_time_s": principal.get("blocked_time_s", summary.get("blocked_time_s")),
        "travel_time_s": principal.get("travel_time_s", summary.get("travel_time_s")),
        "final_route_progress_pct": principal.get("final_route_progress_pct", summary.get("final_route_progress_pct")),
        "spawned_traffic": int(summary.get("spawned_traffic", 0) or 0),
        "lane_sequence": ",".join(str(item) for item in lane_sequence),
        "max_lane_rank": _max_numeric(rows, "lane_rank"),
        "final_lane_rank": _last_numeric(rows, "lane_rank"),
        "min_lead_gap_m": _min_numeric(rows, "lead_gap_m"),
        "min_ttc_s": _min_numeric(rows, "ttc_s", ignore_inf=True),
        "mean_realtime_factor": summary.get("realtime_factor"),
        "wall_duration_s": round(float(wall_duration_s), 3),
        "artifact_dir": "" if run_dir is None else str(run_dir),
    }


def _classify_issues(*, profile: str, return_code: int, summary: dict[str, object], rows: list[dict[str, str]]) -> list[str]:
    issues: list[str] = []
    if return_code != 0:
        issues.append("RUNTIME_ERROR")
    collision_count = int(summary.get("collision_count", 0) or 0)
    if collision_count > 0:
        issues.append("COLLISION")
    if not rows:
        issues.append("NO_TIMESERIES")
        return issues
    max_lane_rank = _max_numeric(rows, "lane_rank")
    final_lane_rank = _last_numeric(rows, "lane_rank")
    min_gap = _min_numeric(rows, "lead_gap_m")
    min_ttc = _min_numeric(rows, "ttc_s", ignore_inf=True)
    if min_gap is not None and min_gap < 5.0:
        issues.append("UNSAFE_FRONT_GAP")
    if min_ttc is not None and min_ttc < 1.0:
        issues.append("LOW_TTC")
    if str(profile).lower() == "light" and (max_lane_rank is None or max_lane_rank < 1):
        if any(str(row.get("left_available")) == "True" for row in rows):
            issues.append("NO_LIGHT_TRAFFIC_OVERTAKE")
        else:
            issues.append("NO_PASSING_LANE_AVAILABLE")
    if all(str(row.get("lead_id") or "") in {"", "None"} for row in rows):
        issues.append("NO_LOCAL_LEAD_AHEAD")
    final_decision = str(rows[-1].get("decision") or "")
    if (
        max_lane_rank is not None
        and max_lane_rank > 0
        and final_lane_rank is not None
        and final_lane_rank != 0
        and final_decision not in {"PASS", "LANE_CHANGE"}
    ):
        issues.append("NO_RETURN_TO_HOME")
    if _sustained_blocked_wait(rows, seconds=12.0):
        issues.append("SUSTAINED_BLOCKED_WAIT")
    return issues


def _sustained_blocked_wait(rows: list[dict[str, str]], *, seconds: float) -> bool:
    start_t = None
    for row in rows:
        blocking = str(row.get("blocking_reason") or "")
        decision = str(row.get("decision") or "")
        t_s = _to_float(row.get("t_s"))
        is_blocked = decision == "WAIT" and (blocking.startswith("TARGET_") or blocking.startswith("RETURN_"))
        if is_blocked and start_t is None:
            start_t = t_s
        if not is_blocked:
            start_t = None
        if is_blocked and start_t is not None and t_s is not None and t_s - start_t >= seconds:
            return True
    return False


def _campaign_summary(results: list[dict[str, object]], output_root: Path) -> dict[str, object]:
    issue_counts: dict[str, int] = {}
    for row in results:
        for issue in str(row.get("issues") or "").split(";"):
            if issue:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
    return {
        "output_root": str(output_root),
        "total_runs": len(results),
        "pass_count": sum(1 for row in results if row.get("result") == "PASS"),
        "fail_count": sum(1 for row in results if row.get("result") != "PASS"),
        "collision_runs": sum(1 for row in results if int(row.get("collision_count", 0) or 0) > 0),
        "route_completed_runs": sum(1 for row in results if bool(row.get("route_completed", False))),
        "overtakes_initiated": sum(int(row.get("overtakes_initiated", 0) or 0) for row in results),
        "overtakes_completed": sum(int(row.get("overtakes_completed", 0) or 0) for row in results),
        "closed_loop_overtakes": sum(int(row.get("closed_loop_overtakes", 0) or 0) for row in results),
        "mean_front_ttc_s": _mean(row.get("mean_front_ttc_s") for row in results),
        "mean_rear_ttc_s": _mean(row.get("mean_rear_ttc_s") for row in results),
        "mean_blocked_time_s": _mean(row.get("blocked_time_s") for row in results),
        "mean_travel_time_s": _mean(row.get("travel_time_s") for row in results),
        "issue_counts": issue_counts,
    }


def _article_rows(results: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in results:
        rows.append(
            {
                "route_id": row.get("route_id"),
                "profile": row.get("profile"),
                "weather": row.get("active_weather") or row.get("weather"),
                "seed": row.get("seed"),
                "collision_run_0_1": 1 if int(row.get("collision_count", 0) or 0) > 0 else 0,
                "mean_front_ttc_s": row.get("mean_front_ttc_s"),
                "mean_rear_ttc_s": row.get("mean_rear_ttc_s"),
                "front_ttc_samples": row.get("front_ttc_sample_count"),
                "rear_ttc_samples": row.get("rear_ttc_sample_count"),
                "overtakes_initiated": row.get("overtakes_initiated"),
                "closed_loop_overtakes": row.get("closed_loop_overtakes"),
                "route_completed_0_1": 1 if bool(row.get("route_completed", False)) else 0,
                "final_route_progress_pct": row.get("final_route_progress_pct"),
                "blocked_time_s": row.get("blocked_time_s"),
                "travel_time_s": row.get("travel_time_s"),
                "maximum_lane_reached": row.get("max_lane_rank"),
                "final_lane": row.get("final_lane_rank"),
                "termination_reason": row.get("termination_reason"),
                "result": row.get("result"),
                "primary_issue": row.get("primary_issue"),
                "lane_sequence": row.get("lane_sequence"),
            }
        )
    return rows


def _markdown_report(summary: dict[str, object], results: list[dict[str, object]]) -> str:
    lines = [
        "# Unified Physical Overtaking Campaign Report",
        "",
        "## Summary",
        f"- total_runs: {summary['total_runs']}",
        f"- pass_count: {summary['pass_count']}",
        f"- fail_count: {summary['fail_count']}",
        f"- collision_runs: {summary['collision_runs']}",
        f"- route_completed_runs: {summary['route_completed_runs']}",
        f"- overtakes_initiated: {summary['overtakes_initiated']}",
        f"- overtakes_completed: {summary['overtakes_completed']}",
        f"- closed_loop_overtakes: {summary['closed_loop_overtakes']}",
        f"- mean_front_ttc_s: {summary['mean_front_ttc_s']}",
        f"- mean_rear_ttc_s: {summary['mean_rear_ttc_s']}",
        f"- mean_blocked_time_s: {summary['mean_blocked_time_s']}",
        f"- mean_travel_time_s: {summary['mean_travel_time_s']}",
        f"- issue_counts: `{summary['issue_counts']}`",
        "",
        "## Principal Metrics Summary (Real Units)",
        "",
        "| metric | value | unit | meaning |",
        "| --- | --- | --- | --- |",
        f"| Collision Rate (CR) | {_pct(summary['collision_runs'], summary['total_runs'])} | % of valid runs | Run counted once even if several collision callbacks happen. |",
        f"| Average Front TTC | {summary['mean_front_ttc_s']} | seconds | Mean finite front time-to-collision while vehicles are closing. |",
        f"| Average Rear TTC | {summary['mean_rear_ttc_s']} | seconds | Mean finite rear TTC during lane-change/pass/return phases. |",
        f"| Closed-Loop Overtakes | {summary['closed_loop_overtakes']} | lane-loop episodes | Counted from lane sequence returns such as `1->2->1`. |",
        f"| Route Completion Rate (RCR) | {_pct(summary['route_completed_runs'], summary['total_runs'])} | % of valid runs | Runs reaching route end within the configured buffer. |",
        f"| Mean Blocked Time | {summary['mean_blocked_time_s']} | seconds/run | Time spent constrained by a slower front lead inside the blocking window. |",
        f"| Mean Travel Time | {summary['mean_travel_time_s']} | seconds/run | Simulated time from start until route end, collision, or duration cap. |",
        "",
        "## Per-Run Principal Matrix (Real Units)",
        "",
        "| route | profile | weather | collision_run_0_1 | mean_front_ttc_s | mean_rear_ttc_s | initiated | closed_loop | route_completed_0_1 | route_progress_pct | blocked_time_s | travel_time_s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        lines.append(
            "| {route_id} | {profile} | {active_weather} | {collision_run} | {mean_front_ttc_s} | {mean_rear_ttc_s} | "
            "{overtakes_initiated} | {closed_loop_overtakes} | {route_completed_0_1} | {final_route_progress_pct} | "
            "{blocked_time_s} | {travel_time_s} |".format(
                collision_run=1 if int(row.get("collision_count", 0) or 0) > 0 else 0,
                route_completed_0_1=1 if bool(row.get("route_completed", False)) else 0,
                **row,
            )
        )
    lines.extend(
        [
            "",
            "## Breakdown By Profile",
            "",
            "| profile | runs | route_end | collisions | initiated | closed_loop | avg_spawned | avg_realtime | common_flags |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for profile in sorted({str(row.get("profile")) for row in results}):
        subset = [row for row in results if str(row.get("profile")) == profile]
        flag_counts: dict[str, int] = {}
        for row in subset:
            for issue in str(row.get("issues") or "").split(";"):
                if issue:
                    flag_counts[issue] = flag_counts.get(issue, 0) + 1
        common_flags = ";".join(f"{key}:{value}" for key, value in sorted(flag_counts.items())) or "NONE"
        lines.append(
            f"| {profile} | {len(subset)} | "
            f"{sum(1 for row in subset if bool(row.get('route_completed', False)))} | "
            f"{sum(1 for row in subset if int(row.get('collision_count', 0) or 0) > 0)} | "
            f"{sum(int(row.get('overtakes_initiated', 0) or 0) for row in subset)} | "
            f"{sum(int(row.get('closed_loop_overtakes', 0) or 0) for row in subset)} | "
            f"{_mean(row.get('spawned_traffic') for row in subset)} | "
            f"{_mean(row.get('mean_realtime_factor') for row in subset)} | {common_flags} |"
        )
    lines.extend(
        [
            "",
            "## Counting Rule",
            "- `initiated` = every outward lane-rank increase in the lane sequence.",
            "- `closed_loop_overtakes` = every completed return to a previously departed lane.",
            "- Example: `0,1,2,3,2,1` = `3` initiated and `2` closed loops: `1->2->1` and `2->3->2`.",
            "",
            "## Runs",
            "| run_id | route_id | profile | weather | result | primary_issue | lane_sequence | collisions | initiated | closed_loop | route_completed | blocked_time_s | travel_time_s | min_gap | min_ttc | artifacts |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in results:
        lines.append(
            "| {run_id} | {route_id} | {profile} | {weather} | {result} | {primary_issue} | {lane_sequence} | "
            "{collision_count} | {overtakes_initiated} | {closed_loop_overtakes} | {route_completed} | "
            "{blocked_time_s} | {travel_time_s} | {min_lead_gap_m} | {min_ttc_s} | {artifact_dir} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- `NO_LIGHT_TRAFFIC_OVERTAKE` means light traffic did not create a visible overtake.",
            "- `NO_RETURN_TO_HOME` means the ego left the home lane but did not return before the run ended.",
            "- `SUSTAINED_BLOCKED_WAIT` means target-lane or return safety stayed blocked for more than 12 seconds.",
            "- Dense runs are allowed to wait/follow when no safe passing gap exists.",
        ]
    )
    return "\n".join(lines) + "\n"


def _lane_sequence_metrics(sequence: list[int]) -> dict[str, object]:
    """Derive overtaking counts from lane history when episode counters are absent."""
    if len(sequence) < 2:
        return {"initiated": 0, "closed_loop": 0, "note": "no_lane_change"}
    initiated = 0
    closed_loop = 0
    open_origins: list[int] = []
    previous = sequence[0]
    for lane in sequence[1:]:
        if lane == previous:
            continue
        if lane > previous:
            for origin in range(previous, lane):
                initiated += 1
                open_origins.append(origin)
        else:
            for arrived_lane in range(previous - 1, lane - 1, -1):
                if arrived_lane in open_origins:
                    index = len(open_origins) - 1 - open_origins[::-1].index(arrived_lane)
                    del open_origins[index]
                    closed_loop += 1
        previous = lane
    note = f"open_origins={open_origins}" if open_origins else "all_closed"
    return {"initiated": initiated, "closed_loop": closed_loop, "note": note}


def _latest_child_dir(path: Path) -> Path | None:
    children = [item for item in path.iterdir() if item.is_dir()]
    if not children:
        return None
    return max(children, key=lambda item: item.stat().st_mtime)


def _read_json(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _to_float(value: object) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _mean(values: object) -> float | None:
    parsed = []
    for value in values:
        number = _to_float(value)
        if number is not None:
            parsed.append(number)
    return None if not parsed else round(sum(parsed) / len(parsed), 3)


def _pct(numerator: object, denominator: object) -> float | None:
    top = _to_float(numerator)
    bottom = _to_float(denominator)
    if top is None or bottom in (None, 0):
        return None
    return round(100.0 * top / bottom, 3)


def _min_numeric(rows: list[dict[str, str]], key: str, *, ignore_inf: bool = False) -> float | None:
    values = []
    for row in rows:
        value = _to_float(row.get(key))
        if value is None:
            continue
        if ignore_inf and value == float("inf"):
            continue
        values.append(value)
    return None if not values else round(min(values), 3)


def _max_numeric(rows: list[dict[str, str]], key: str) -> float | None:
    values = [_to_float(row.get(key)) for row in rows]
    values = [value for value in values if value is not None]
    return None if not values else round(max(values), 3)


def _last_numeric(rows: list[dict[str, str]], key: str) -> float | None:
    for row in reversed(rows):
        value = _to_float(row.get(key))
        if value is not None:
            return round(value, 3)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
