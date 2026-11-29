"""Traffic-only validation campaign for reviewed Town04 routes.

This runner intentionally does not execute the overtaking policy. It gates
route/profile/weather traffic realizations before they are used by the ego
overtaking campaign.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenarios.config import load_reviewed_route_bank  # noqa: E402


DEFAULT_ROUTE_BANK_ROOT = ROOT / "artifacts" / "route_bank" / "town04_reviewed_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "runs" / "route_traffic_validation_campaign"
WEATHERS = ("morning-clear", "morning-foggy", "morning-rainy", "night-clear")
PROFILES = ("light", "medium", "dense")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run traffic-only validation across reviewed Town04 routes.")
    parser.add_argument("--map", default="/Game/Carla/Maps/Town04_Opt")
    parser.add_argument("--route-bank-root", default=str(DEFAULT_ROUTE_BANK_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--routes", default="all", help="all or comma-separated route IDs.")
    parser.add_argument("--profiles", default="light,medium,dense")
    parser.add_argument("--weathers", default="morning-clear,morning-foggy,morning-rainy,night-clear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--ego-route-s-m", type=float, default=120.0)
    parser.add_argument("--spectator-mode", default="top-free")
    parser.add_argument("--dry-run", action="store_true", help="Write campaign matrix only; do not launch CARLA runs.")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--spawn-ratio-threshold", type=float, default=0.85)
    parser.add_argument("--moving-ratio-threshold", type=float, default=0.70)
    parser.add_argument("--warmup-ignore-seconds", type=float, default=5.0)
    parser.add_argument("--front-observed-ratio-threshold", type=float, default=0.20)
    parser.add_argument("--realtime-factor-threshold", type=float, default=0.75)
    parser.add_argument("--max-collisions", type=int, default=0)
    parser.add_argument("--max-final-stuck-ratio", type=float, default=0.45)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    routes = _selected_routes(args)
    profiles = _parse_csv_arg(args.profiles)
    weathers = _parse_csv_arg(args.weathers)
    matrix = _build_matrix(routes, profiles, weathers, int(args.seed))
    if args.max_runs is not None:
        matrix = matrix[: max(0, int(args.max_runs))]
    _write_csv(output_root / "campaign_matrix.csv", matrix)
    if args.dry_run:
        _write_report(output_root / "traffic_validation_report.md", [], matrix, dry_run=True)
        print(f"[DRY-RUN] wrote matrix={output_root / 'campaign_matrix.csv'} runs={len(matrix)}")
        return

    rows = []
    for index, item in enumerate(matrix, start=1):
        run_dir = output_root / _safe_run_id(item)
        print(
            f"[CAMPAIGN] {index}/{len(matrix)} route={item['route_id']} "
            f"profile={item['profile']} weather={item['weather']} seed={item['seed']}"
        )
        command = _traffic_demo_command(args, item, run_dir)
        start_wall = time.perf_counter()
        result = subprocess.run(command, cwd=str(ROOT), text=True)
        wall_s = time.perf_counter() - start_wall
        row = dict(item)
        row["run_dir"] = str(run_dir)
        row["command"] = " ".join(command)
        row["process_returncode"] = int(result.returncode)
        row["campaign_wall_s"] = round(float(wall_s), 3)
        row.update(_evaluate_run(run_dir, args, process_returncode=int(result.returncode)))
        rows.append(row)
        _write_csv(output_root / "traffic_validation_matrix.csv", rows)
        _write_report(output_root / "traffic_validation_report.md", rows, matrix, dry_run=False)
    print(f"[DONE] report={output_root / 'traffic_validation_report.md'}")


def _selected_routes(args: argparse.Namespace) -> list[str]:
    route_bank = load_reviewed_route_bank(Path(args.route_bank_root))
    accepted = [route.route_definition.route_id for route in route_bank.routes]
    if str(args.routes).strip().lower() == "all":
        return accepted
    requested = _parse_csv_arg(args.routes)
    missing = [route_id for route_id in requested if route_id not in set(accepted)]
    if missing:
        raise RuntimeError(f"Unknown reviewed route(s): {', '.join(missing)}")
    return requested


def _parse_csv_arg(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _build_matrix(routes: list[str], profiles: list[str], weathers: list[str], seed: int) -> list[dict[str, object]]:
    rows = []
    for route_id in routes:
        for weather in weathers:
            for profile in profiles:
                rows.append({"route_id": route_id, "weather": weather, "profile": profile, "seed": int(seed)})
    return rows


def _traffic_demo_command(args: argparse.Namespace, item: dict[str, object], run_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "run_controlled_traffic_demo.py"),
        "--map",
        str(args.map),
        "--route",
        str(item["route_id"]),
        "--profile",
        str(item["profile"]),
        "--weather",
        str(item["weather"]),
        "--seed",
        str(item["seed"]),
        "--duration",
        str(float(args.duration)),
        "--ego-route-s-m",
        str(float(args.ego_route_s_m)),
        "--spectator-mode",
        str(args.spectator_mode),
        "--output-root",
        str(run_dir),
    ]


def _safe_run_id(item: dict[str, object]) -> str:
    return f"{item['route_id']}__{item['profile']}__{item['weather']}__s{item['seed']}".replace("/", "_")


def _evaluate_run(run_dir: Path, args: argparse.Namespace, *, process_returncode: int) -> dict[str, object]:
    summary_path = _find_first(run_dir, "controlled_traffic_summary.json")
    metrics_path = _find_first(run_dir, "traffic_runtime_metrics.csv")
    if summary_path is None:
        return {
            "traffic_validation_passed": False,
            "failure_reasons": "missing_summary",
            "summary_path": None,
            "metrics_path": None,
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = _read_csv(metrics_path) if metrics_path is not None else []
    requested = int(summary.get("requested_count") or 0)
    spawned = int(summary.get("spawned_count") or 0)
    spawn_ratio = 1.0 if requested <= 0 else spawned / max(1, requested)
    moving_ratios = []
    front_seen = 0
    final_stuck_ratio = 0.0
    unknown_lane_samples = 0
    for row in metrics:
        if _to_float(row.get("t_s"), 0.0) < float(args.warmup_ignore_seconds):
            continue
        moving = _to_float(row.get("moving_actor_count"), 0.0)
        stuck = _to_float(row.get("stuck_actor_count"), 0.0)
        total = moving + stuck
        if total > 0:
            moving_ratios.append(moving / total)
            final_stuck_ratio = stuck / total
        if str(row.get("nearest_front_actor_id") or "").strip() not in {"", "None"}:
            front_seen += 1
        lane_counts = _loads_json(row.get("actual_vehicle_count_by_lane"))
        unknown_lane_samples += int(lane_counts.get("unknown", 0) or 0)
    mean_moving_ratio = sum(moving_ratios) / len(moving_ratios) if moving_ratios else 0.0
    front_observed_ratio = front_seen / max(1, len(metrics))
    collision_count = int(summary.get("collision_count") or 0)
    realtime_factor = float(summary.get("realtime_factor") or 0.0)
    reasons = []
    if process_returncode != 0 and summary_path is None:
        reasons.append("process_failed")
    if spawn_ratio < float(args.spawn_ratio_threshold):
        reasons.append("low_spawn_ratio")
    if mean_moving_ratio < float(args.moving_ratio_threshold):
        reasons.append("low_moving_ratio")
    if final_stuck_ratio > float(args.max_final_stuck_ratio):
        reasons.append("traffic_pileup")
    if collision_count > int(args.max_collisions):
        reasons.append("collision_burst")
    if unknown_lane_samples > 0:
        reasons.append("lane_alignment_unknown")
    if front_observed_ratio < float(args.front_observed_ratio_threshold):
        reasons.append("route_not_populated_near_ego")
    if realtime_factor < float(args.realtime_factor_threshold):
        reasons.append("runtime_degraded")
    return {
        "traffic_validation_passed": not reasons,
        "failure_reasons": ";".join(reasons),
        "requested_count": requested,
        "spawned_count": spawned,
        "spawn_ratio": round(spawn_ratio, 3),
        "mean_moving_ratio": round(mean_moving_ratio, 3),
        "final_stuck_ratio": round(final_stuck_ratio, 3),
        "front_observed_ratio": round(front_observed_ratio, 3),
        "collision_count": collision_count,
        "realtime_factor": realtime_factor,
        "process_returncode_warning": int(process_returncode),
        "lane_change_count": int(summary.get("lane_change_count") or 0),
        "estimated_overtaking_opportunities": int(summary.get("estimated_overtaking_opportunities") or 0),
        "summary_path": str(summary_path),
        "metrics_path": None if metrics_path is None else str(metrics_path),
    }


def _find_first(root: Path, filename: str) -> Path | None:
    matches = list(root.rglob(filename))
    return matches[0] if matches else None


def _read_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _loads_json(value) -> dict[str, object]:
    try:
        parsed = json.loads(str(value or "{}"))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _to_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, rows: list[dict[str, object]], matrix: list[dict[str, object]], *, dry_run: bool) -> None:
    total = len(rows) if rows else len(matrix)
    passed = sum(1 for row in rows if bool(row.get("traffic_validation_passed")))
    failed = len(rows) - passed
    lines = [
        "# Route Traffic Validation Report",
        "",
        f"- planned_runs: {len(matrix)}",
        f"- executed_runs: {len(rows)}",
        f"- passed: {passed}",
        f"- failed: {failed}",
        f"- dry_run: {dry_run}",
        "",
        "## Gate Meaning",
        "Only rows with `traffic_validation_passed=True` should enter the overtaking campaign.",
        "",
    ]
    if rows:
        lines.extend(["## Failure Reasons", ""])
        reason_counts: dict[str, int] = {}
        for row in rows:
            for reason in str(row.get("failure_reasons") or "").split(";"):
                if reason:
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if reason_counts:
            for reason, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])):
                lines.append(f"- {reason}: {count}")
        else:
            lines.append("- none")
        lines.extend(["", "## Result Table", ""])
        lines.append("| route | weather | profile | passed | reasons | spawned | moving_ratio | front_seen | collisions | rtf |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in rows:
            lines.append(
                "| {route_id} | {weather} | {profile} | {traffic_validation_passed} | {failure_reasons} | "
                "{spawned_count}/{requested_count} | {mean_moving_ratio} | {front_observed_ratio} | "
                "{collision_count} | {realtime_factor} |".format(
                    route_id=row.get("route_id", ""),
                    weather=row.get("weather", ""),
                    profile=row.get("profile", ""),
                    traffic_validation_passed=row.get("traffic_validation_passed", False),
                    failure_reasons=row.get("failure_reasons", ""),
                    spawned_count=row.get("spawned_count", "NA"),
                    requested_count=row.get("requested_count", "NA"),
                    mean_moving_ratio=row.get("mean_moving_ratio", "NA"),
                    front_observed_ratio=row.get("front_observed_ratio", "NA"),
                    collision_count=row.get("collision_count", "NA"),
                    realtime_factor=row.get("realtime_factor", "NA"),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
