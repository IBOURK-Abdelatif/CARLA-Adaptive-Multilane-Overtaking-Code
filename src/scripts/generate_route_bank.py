"""Phase 3 Town04 route-bank generation with explicit accounting and checkpointing."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import (
    RoutePrimaryFailure,
    RouteReproducibilityStatus,
    RouteUsageCategory,
    RouteValidationConfig,
    RouteValidationStatus,
)
from environment.reports import make_run_id, to_serializable, write_json
from routing import (
    RoadNetworkRoutePlanner,
    assign_route_usage_categories,
    build_split_similarity_report,
    classify_route_difficulty,
    deduplicate_routes,
    determine_route_status,
    generate_candidate_route_definitions,
    load_route_artifact,
    map_names_match,
    qualify_route_plan,
    rejection_categories_for_route,
    summarize_rejection_reasons,
    write_route_artifacts,
)
from routing.route_bank import _failed_route

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a Town04-only Phase 3 route bank with clean qualification accounting."
    )
    parser.add_argument("--host", default="127.0.0.1", help="CARLA host")
    parser.add_argument("--port", type=int, default=2000, help="CARLA RPC port")
    parser.add_argument(
        "--maps",
        nargs="*",
        default=("Town04",),
        help="Maps to include. Phase 3 completion is restricted to Town04.",
    )
    parser.add_argument("--seed", type=int, default=304, help="Deterministic seed for candidate ordering.")
    parser.add_argument("--candidate-count-per-map", type=int, default=120, help="Candidate route pairs to examine.")
    parser.add_argument("--timeout-seconds", type=float, default=60.0, help="CARLA connection timeout in seconds.")
    parser.add_argument("--sampling-resolution-m", type=float, default=5.0, help="Road-graph planning resolution.")
    parser.add_argument("--sampling-interval-m", type=float, default=2.5, help="Dense route-edge sampling interval.")
    parser.add_argument("--min-route-length-m", type=float, default=120.0, help="Minimum accepted route length.")
    parser.add_argument("--min-overtaking-corridor-m", type=float, default=80.0, help="Minimum accepted overtaking corridor length.")
    parser.add_argument("--route-similarity-threshold", type=float, default=0.88, help="Similarity threshold for accepted-route deduplication.")
    parser.add_argument(
        "--artifact-root",
        default=str(ROOT / "artifacts" / "runs"),
        help="Directory where Phase 3 route-bank artifacts will be written.",
    )
    parser.add_argument(
        "--previous-bank-root",
        default=None,
        help="Optional previous Town04 route-bank root used for the reclassification audit.",
    )
    parser.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume from candidate checkpoints when possible.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Disable checkpoint resume.")
    return parser


def main(argv: list[str] | None = None) -> int:
    if carla is None:
        raise RuntimeError("CARLA Python API is not available in this Python environment.")

    args = build_parser().parse_args(argv)
    requested_maps = tuple(args.maps or ())
    if requested_maps != ("Town04",):
        raise RuntimeError("Phase 3 Town04 completion is restricted to --maps Town04 only.")

    config = RouteValidationConfig(
        sampling_resolution_m=float(args.sampling_resolution_m),
        edge_sampling_interval_m=float(args.sampling_interval_m),
        min_route_length_m=float(args.min_route_length_m),
        min_overtaking_corridor_m=float(args.min_overtaking_corridor_m),
        route_similarity_threshold=float(args.route_similarity_threshold),
        split_seed=int(args.seed),
    )
    client = carla.Client(args.host, int(args.port))
    client.set_timeout(float(args.timeout_seconds))

    run_root = Path(args.artifact_root) / make_run_id("phase3_town04_route_bank")
    route_bank_root = run_root / "route_bank"
    _prepare_route_bank_layout(route_bank_root)
    write_json(route_bank_root / "validator_config.json", config)
    write_json(
        route_bank_root / "generation_config.json",
        {
            "maps": requested_maps,
            "seed": int(args.seed),
            "candidate_count_per_map": int(args.candidate_count_per_map),
            "timeout_seconds": float(args.timeout_seconds),
            "sampling_resolution_m": float(args.sampling_resolution_m),
            "sampling_interval_m": float(args.sampling_interval_m),
            "resume": bool(args.resume),
        },
    )

    world = _ensure_map_loaded(client, "Town04", timeout_seconds=float(args.timeout_seconds))
    world_map = world.get_map()
    planner = RoadNetworkRoutePlanner(world_map, config=config)
    candidates = generate_candidate_route_definitions(
        world_map,
        map_name="Town04",
        seed=int(args.seed),
        candidate_count=int(args.candidate_count_per_map),
        config=config,
    )
    checkpoint_root = route_bank_root / "_checkpoints" / "candidate_results"
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_routes = []
    for index, route_definition in enumerate(candidates, start=1):
        route = _load_or_process_candidate(
            checkpoint_root=checkpoint_root,
            route_definition=route_definition,
            planner=planner,
            world_map=world_map,
            config=config,
            resume=bool(args.resume),
        )
        all_routes.append(route)
        if index % int(config.checkpoint_flush_interval) == 0:
            _write_progress(
                route_bank_root / "progress.json",
                total_candidates=len(candidates),
                processed_count=index,
                route_ids=[item.route_definition.route_id for item in all_routes],
            )

    accepted_candidates = [route for route in all_routes if route.status == RouteValidationStatus.ACCEPTED]
    provisional_candidates = [route for route in all_routes if route.status == RouteValidationStatus.PROVISIONAL]
    rejected_candidates = [route for route in all_routes if route.status == RouteValidationStatus.REJECTED]
    validator_error_candidates = [route for route in all_routes if route.status == RouteValidationStatus.VALIDATOR_ERROR]
    retained_routes, duplicate_groups, removed_duplicates = deduplicate_routes(accepted_candidates, config=config)
    categorized_routes = assign_route_usage_categories(
        retained_routes,
        split_seed=int(args.seed),
        minimum_holdout_routes=config.minimum_holdout_routes,
        config=config,
    )
    split_similarity_report = build_split_similarity_report(categorized_routes, config=config)
    rejected_records = tuple(provisional_candidates + rejected_candidates + validator_error_candidates)
    rejection_summary = summarize_rejection_reasons(
        rejected_records,
        config=config,
        duplicate_routes=removed_duplicates,
    )

    _write_duplicate_groups(route_bank_root / "duplicate_groups", duplicate_groups)
    _write_duplicate_summary_csv(route_bank_root / "duplicate_summary.csv", duplicate_groups)
    _write_rejection_summary_csv(route_bank_root / "rejection_summary.csv", rejection_summary)
    write_json(route_bank_root / "duplicate_groups.json", duplicate_groups)
    write_json(route_bank_root / "rejection_summary.json", rejection_summary)
    write_json(route_bank_root / "split_similarity_report.json", split_similarity_report)
    _write_split_files(route_bank_root / "splits", categorized_routes)
    accepted_artifact_paths = _write_qualified_route_directories(route_bank_root / "qualified", categorized_routes)
    rejected_artifact_paths = _write_rejected_route_directories(route_bank_root / "rejected", rejected_records)
    all_artifact_paths = {**accepted_artifact_paths, **rejected_artifact_paths}
    _write_summary_csv(route_bank_root / "summary.csv", categorized_routes, artifact_paths=accepted_artifact_paths)
    candidate_rows = _build_candidate_diagnostic_rows(all_routes, artifact_paths=all_artifact_paths)
    _write_candidate_diagnostic_csv(route_bank_root / "candidate_diagnostic.csv", candidate_rows)
    write_json(route_bank_root / "candidate_diagnostic.json", candidate_rows)
    failure_audit_rows = _build_route_failure_audit_rows(all_routes, config=config)
    _write_route_failure_audit_csv(route_bank_root / "route_failure_audit.csv", failure_audit_rows)
    write_json(route_bank_root / "route_failure_audit.json", failure_audit_rows)

    previous_bank_root = _resolve_previous_bank_root(args.previous_bank_root)
    if previous_bank_root is not None and previous_bank_root.exists():
        _write_reclassification_audit(
            route_bank_root / "route_reclassification_audit.csv",
            previous_bank_root=previous_bank_root,
            config=config,
        )

    manifest = _build_manifest(
        args=args,
        config=config,
        all_routes=all_routes,
        retained_routes=categorized_routes,
        duplicate_groups=duplicate_groups,
        removed_duplicates=removed_duplicates,
        split_similarity_report=split_similarity_report,
        started_at_s=t0,
    )
    write_json(route_bank_root / "manifest.json", manifest)
    _write_progress(
        route_bank_root / "progress.json",
        total_candidates=len(candidates),
        processed_count=len(candidates),
        route_ids=[item.route_definition.route_id for item in all_routes],
        complete=True,
    )

    print(f"Artifacts: {route_bank_root}")
    print(f"Command seed: {int(args.seed)}")
    print(f"Total candidates: {manifest['total_candidates']}")
    print(f"Accepted before deduplication: {manifest['accepted_before_deduplication']}")
    print(f"Duplicates removed: {manifest['accepted_duplicates_removed']}")
    print(f"Final qualified distinct routes: {manifest['final_qualified_distinct_routes']}")
    print(f"Rejected candidates: {manifest['rejected_candidates']}")
    print(f"Validator-error candidates: {manifest['validator_error_candidates']}")
    return 0


def _prepare_route_bank_layout(route_bank_root: Path) -> None:
    for relative in (
        "splits",
        "qualified/easy",
        "qualified/medium",
        "qualified/hard",
        "rejected",
        "duplicate_groups",
        "visual_validation",
        "_checkpoints/candidate_results",
    ):
        (route_bank_root / relative).mkdir(parents=True, exist_ok=True)


def _load_or_process_candidate(*, checkpoint_root: Path, route_definition, planner, world_map, config, resume: bool):
    route_root = checkpoint_root / route_definition.route_id
    validation_path = route_root / "route_validation.json"
    if resume and validation_path.exists():
        return load_route_artifact(validation_path)
    try:
        route_plan = planner.plan_route(route_definition)
        route = qualify_route_plan(
            world_map,
            route_plan,
            config=config,
            reproduced_plan=planner.plan_route(route_definition),
        )
    except Exception as exc:
        route = _failed_route(route_definition, str(exc).strip() or type(exc).__name__)
    write_route_artifacts(route, route_root)
    return route


def _write_summary_csv(path: Path, routes, *, artifact_paths: dict[str, str]) -> None:
    fieldnames = (
        "route_id",
        "map",
        "status",
        "difficulty",
        "usage",
        "total_length_m",
        "sample_count",
        "maximum_sample_spacing_m",
        "rightmost_start",
        "left_lane_available",
        "corridor_count",
        "longest_corridor_m",
        "junction_count",
        "traffic_light_count",
        "merge_count",
        "split_count",
        "lane_reduction_count",
        "mean_curvature",
        "maximum_curvature",
        "spawn_quality_score",
        "reproducibility_status",
        "overall_score",
        "warning_count",
        "artifact_path",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for route in routes:
            reproducibility_status = (
                RouteReproducibilityStatus.REPRODUCIBLE.value
                if route.metrics.reproducible
                else RouteReproducibilityStatus.STRUCTURAL_MISMATCH.value
            )
            writer.writerow(
                {
                    "route_id": route.route_definition.route_id,
                    "map": route.route_definition.map_name,
                    "status": route.status.value,
                    "difficulty": route.difficulty.value if route.difficulty is not None else "",
                    "usage": route.usage_category.value if route.usage_category is not None else "",
                    "total_length_m": route.metrics.route_length_m,
                    "sample_count": route.metrics.sampled_waypoint_count,
                    "maximum_sample_spacing_m": route.metrics.maximum_sample_spacing_m,
                    "rightmost_start": route.metrics.rightmost_lane_start,
                    "left_lane_available": route.metrics.left_lane_available,
                    "corridor_count": route.metrics.overtaking_corridor_count,
                    "longest_corridor_m": route.metrics.longest_overtaking_corridor_m,
                    "junction_count": route.metrics.junction_count,
                    "traffic_light_count": route.metrics.traffic_light_count,
                    "merge_count": route.metrics.merge_count,
                    "split_count": route.metrics.split_count,
                    "lane_reduction_count": route.metrics.lane_reduction_count,
                    "mean_curvature": route.metrics.curvature_mean,
                    "maximum_curvature": route.metrics.curvature_smoothed_max,
                    "spawn_quality_score": route.metrics.spawn_quality_score,
                    "reproducibility_status": reproducibility_status,
                    "overall_score": route.score,
                    "warning_count": len([issue for issue in route.issues if issue.severity != "error"]),
                    "artifact_path": artifact_paths.get(route.route_definition.route_id, ""),
                }
            )


def _write_split_files(path: Path, routes) -> None:
    by_category = {}
    for route in routes:
        if route.usage_category is None:
            continue
        by_category.setdefault(route.usage_category.value.lower(), []).append(route)
    for category in ("reference", "development", "regression", "tuning", "evaluation", "holdout"):
        write_json(path / f"{category}.json", tuple(by_category.get(category, ())))


def _write_qualified_route_directories(root: Path, routes) -> dict[str, str]:
    artifact_paths = {}
    difficulty_folder = {
        "EASY": "easy",
        "MEDIUM": "medium",
        "HARD": "hard",
    }
    for route in routes:
        route_dir = root / difficulty_folder[route.difficulty.value] / route.route_definition.route_id
        write_route_artifacts(route, route_dir)
        artifact_paths[route.route_definition.route_id] = str(route_dir)
    return artifact_paths


def _write_rejected_route_directories(root: Path, routes) -> dict[str, str]:
    artifact_paths = {}
    for route in routes:
        status_dir = root / route.status.value.lower() / route.route_definition.route_id
        write_route_artifacts(route, status_dir)
        artifact_paths[route.route_definition.route_id] = str(status_dir)
    return artifact_paths


def _build_candidate_diagnostic_rows(routes, *, artifact_paths: dict[str, str]) -> list[dict]:
    rows = []
    for route in routes:
        rows.append(_candidate_diagnostic_row(route, artifact_path=artifact_paths.get(route.route_definition.route_id, "")))
    return rows


def _candidate_diagnostic_row(route, *, artifact_path: str) -> dict:
    issue_codes = [issue.code for issue in route.issues]
    rejection_flags = rejection_categories_for_route(route, config=RouteValidationConfig())
    return {
        "route_id": route.route_definition.route_id,
        "map_name": route.route_definition.map_name,
        "status": route.status.value,
        "difficulty": route.difficulty.value if route.difficulty is not None else "",
        "usage_category": route.usage_category.value if route.usage_category is not None else "",
        "score": route.score,
        "primary_failure": route.primary_failure.value if route.primary_failure is not None else "",
        "secondary_flags": list(route.secondary_flags),
        "rejection_flags": list(rejection_flags),
        "route_length_m": route.metrics.route_length_m,
        "overtaking_corridor_count": route.metrics.overtaking_corridor_count,
        "longest_overtaking_corridor_m": route.metrics.longest_overtaking_corridor_m,
        "junction_count": route.metrics.junction_count,
        "traffic_light_count": route.metrics.traffic_light_count,
        "lane_disappearance_count": route.metrics.lane_disappearance_count,
        "lane_reduction_count": route.metrics.lane_reduction_count,
        "merge_count": route.metrics.merge_count,
        "split_count": route.metrics.split_count,
        "curvature_mean": route.metrics.curvature_mean,
        "curvature_smoothed_max": route.metrics.curvature_smoothed_max,
        "sampling_quality_status": route.metrics.sampling_quality_status.value,
        "route_reachable": route.metrics.route_reachable,
        "destination_valid": route.metrics.destination_valid,
        "reproducible": route.metrics.reproducible,
        "affected_sample_index": route.affected_sample_index,
        "affected_route_distance_m": route.affected_route_distance_m,
        "affected_road_id": route.affected_road_id,
        "affected_section_id": route.affected_section_id,
        "affected_lane_id": route.affected_lane_id,
        "expected_continuation": route.expected_continuation or "",
        "selected_continuation": route.selected_continuation or "",
        "issue_codes": issue_codes,
        "sampling_event_codes": [event.code for event in route.sampling_events],
        "topology_event_count": len(route.topology_events),
        "junction_region_count": len(route.junction_regions),
        "traffic_light_region_count": len(route.traffic_light_regions),
        "curve_region_count": len(route.curve_regions),
        "lane_ending_region_count": len(route.lane_ending_regions),
        "merge_split_region_count": len(route.merge_split_regions),
        "artifact_path": artifact_path,
    }


def _write_candidate_diagnostic_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = (
        "route_id",
        "map_name",
        "status",
        "difficulty",
        "usage_category",
        "score",
        "primary_failure",
        "secondary_flags",
        "rejection_flags",
        "route_length_m",
        "overtaking_corridor_count",
        "longest_overtaking_corridor_m",
        "junction_count",
        "traffic_light_count",
        "lane_disappearance_count",
        "lane_reduction_count",
        "merge_count",
        "split_count",
        "curvature_mean",
        "curvature_smoothed_max",
        "sampling_quality_status",
        "route_reachable",
        "destination_valid",
        "reproducible",
        "affected_sample_index",
        "affected_route_distance_m",
        "affected_road_id",
        "affected_section_id",
        "affected_lane_id",
        "expected_continuation",
        "selected_continuation",
        "issue_codes",
        "sampling_event_codes",
        "topology_event_count",
        "junction_region_count",
        "traffic_light_region_count",
        "curve_region_count",
        "lane_ending_region_count",
        "merge_split_region_count",
        "artifact_path",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["secondary_flags"] = ";".join(csv_row["secondary_flags"])
            csv_row["rejection_flags"] = ";".join(csv_row["rejection_flags"])
            csv_row["issue_codes"] = ";".join(csv_row["issue_codes"])
            csv_row["sampling_event_codes"] = ";".join(csv_row["sampling_event_codes"])
            writer.writerow(csv_row)


def _build_route_failure_audit_rows(routes, *, config: RouteValidationConfig) -> list[dict]:
    audit_rows = []
    seen_pairs = set()
    categories = (
        ("SAMPLING_FAILURE", lambda route: "SAMPLING_FAILURE" in rejection_categories_for_route(route, config=config)),
        ("TOPOLOGY_UNSTABLE", lambda route: route.status != RouteValidationStatus.ACCEPTED and len(route.topology_events) > 0),
        ("LANE_DISAPPEARANCE", lambda route: route.metrics.lane_disappearance_count > 0 or _has_topology_event(route, "LEFT_LANE_DISAPPEARS")),
        ("CURVATURE_TOO_HIGH", lambda route: route.metrics.curvature_smoothed_max >= float(config.local_curve_exclusion_threshold_deg_per_m) or len(route.curve_regions) > 0),
    )
    for category, predicate in categories:
        matched = [route for route in routes if predicate(route)]
        for route in matched[:5]:
            key = (category, route.route_definition.route_id)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            audit_rows.append(_route_failure_audit_row(route, audit_category=category))
    suspicious_ids = {"town04_candidate_072", "town04_candidate_001"}
    for route in routes:
        if route.route_definition.route_id not in suspicious_ids:
            continue
        key = ("KNOWN_SUSPICIOUS", route.route_definition.route_id)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        audit_rows.append(_route_failure_audit_row(route, audit_category="KNOWN_SUSPICIOUS"))
    accepted_controls = [route for route in routes if route.status == RouteValidationStatus.ACCEPTED][:3]
    for route in accepted_controls:
        key = ("ACCEPTED_CONTROL", route.route_definition.route_id)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        audit_rows.append(_route_failure_audit_row(route, audit_category="ACCEPTED_CONTROL"))
    return audit_rows


def _write_route_failure_audit_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = (
        "audit_category",
        "route_id",
        "status",
        "difficulty",
        "total_length_m",
        "junction_count",
        "road_sequence",
        "section_sequence",
        "lane_sequence",
        "failing_sample_index",
        "route_relative_distance_m",
        "expected_next_waypoint",
        "selected_next_waypoint",
        "heading_difference_deg",
        "lane_direction_comparison",
        "primary_cause",
        "secondary_flags",
        "rejection_flags",
        "real_route_limitation",
        "implementation_defect",
        "corrected_outcome",
        "topology_event_count",
        "issue_codes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["secondary_flags"] = ";".join(csv_row["secondary_flags"])
            csv_row["rejection_flags"] = ";".join(csv_row["rejection_flags"])
            csv_row["issue_codes"] = ";".join(csv_row["issue_codes"])
            writer.writerow(csv_row)


def _route_failure_audit_row(route, *, audit_category: str) -> dict:
    rejection_flags = rejection_categories_for_route(route, config=RouteValidationConfig())
    primary_failure = route.primary_failure
    primary_failure_value = primary_failure.value if primary_failure is not None else ""
    event = _failure_event(route)
    return {
        "audit_category": audit_category,
        "route_id": route.route_definition.route_id,
        "status": route.status.value,
        "difficulty": route.difficulty.value if route.difficulty is not None else "",
        "total_length_m": route.metrics.route_length_m,
        "junction_count": route.metrics.junction_count,
        "road_sequence": _sample_sequence(route, "road_id"),
        "section_sequence": _sample_sequence(route, "section_id"),
        "lane_sequence": _sample_sequence(route, "lane_id"),
        "failing_sample_index": route.affected_sample_index if route.affected_sample_index is not None else getattr(event, "sample_index", None),
        "route_relative_distance_m": route.affected_route_distance_m if route.affected_route_distance_m is not None else getattr(event, "distance_m", None),
        "expected_next_waypoint": route.expected_continuation or getattr(event, "expected_continuation", "") or "",
        "selected_next_waypoint": route.selected_continuation or getattr(event, "selected_continuation", "") or "",
        "heading_difference_deg": getattr(event, "heading_delta_deg", None),
        "lane_direction_comparison": "consistent" if route.metrics.lane_direction_consistent else "inconsistent",
        "primary_cause": primary_failure_value,
        "secondary_flags": list(route.secondary_flags),
        "rejection_flags": list(rejection_flags),
        "real_route_limitation": "YES" if primary_failure == RoutePrimaryFailure.REAL_ROUTE_LIMITATION else "NO",
        "implementation_defect": "YES" if primary_failure in {
            RoutePrimaryFailure.PLANNER_BRANCH_ERROR,
            RoutePrimaryFailure.DENSIFICATION_ERROR,
            RoutePrimaryFailure.ENDPOINT_MATCH_ERROR,
            RoutePrimaryFailure.DIRECTION_CLASSIFICATION_ERROR,
            RoutePrimaryFailure.LANE_RANK_ERROR,
            RoutePrimaryFailure.CURVATURE_MEASUREMENT_ERROR,
            RoutePrimaryFailure.REPRODUCIBILITY_ERROR,
            RoutePrimaryFailure.CANDIDATE_TOO_BROAD,
        } else "NO",
        "corrected_outcome": "ACCEPTED" if route.status == RouteValidationStatus.ACCEPTED else "REJECTED",
        "topology_event_count": len(route.topology_events),
        "issue_codes": [issue.code for issue in route.issues],
    }


def _failure_event(route):
    for event in route.sampling_events:
        if event.severity == "error":
            return event
    return route.sampling_events[0] if route.sampling_events else None


def _sample_sequence(route, attribute: str) -> str:
    values = []
    previous = object()
    for sample in route.sampled_waypoints:
        value = getattr(sample, attribute, None)
        if value == previous:
            continue
        previous = value
        values.append("None" if value is None else str(value))
    return " -> ".join(values)


def _has_topology_event(route, event_type: str) -> bool:
    return any(str(event.event_type) == str(event_type) for event in route.topology_events)


def _write_duplicate_groups(root: Path, duplicate_groups) -> None:
    for item in duplicate_groups:
        write_json(root / f"{item['duplicate_group_id']}.json", item)


def _write_duplicate_summary_csv(path: Path, duplicate_groups) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("duplicate_group_id", "retained_route_id", "removed_route_ids", "retained_reason"),
        )
        writer.writeheader()
        for item in duplicate_groups:
            writer.writerow(
                {
                    "duplicate_group_id": item["duplicate_group_id"],
                    "retained_route_id": item["retained_route_id"],
                    "removed_route_ids": ";".join(item["removed_route_ids"]),
                    "retained_reason": item["retained_reason"],
                }
            )


def _write_rejection_summary_csv(path: Path, rejection_summary: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("rejection_reason", "count"))
        writer.writeheader()
        for reason, count in rejection_summary.items():
            writer.writerow({"rejection_reason": reason, "count": count})


def _write_reclassification_audit(path: Path, *, previous_bank_root: Path, config: RouteValidationConfig) -> None:
    previous_summary = previous_bank_root / "summary.csv"
    route_rows = []
    if previous_summary.exists():
        route_rows = list(csv.DictReader(previous_summary.open("r", encoding="utf-8", newline="")))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "route_id",
                "previous_status",
                "previous_difficulty",
                "mandatory_passes",
                "mandatory_failures",
                "warnings",
                "new_status",
                "new_difficulty",
                "final_usable",
            ),
        )
        writer.writeheader()
        for row in route_rows:
            route_id = row["route_id"]
            route_path = _find_previous_route_validation(previous_bank_root, route_id)
            if route_path is None:
                continue
            previous_route = load_route_artifact(route_path)
            new_status = determine_route_status(previous_route.metrics, config=config, issues=previous_route.issues)
            new_difficulty = classify_route_difficulty(previous_route.metrics, status=new_status, config=config)
            reclassified = type(previous_route)(
                route_definition=previous_route.route_definition,
                status=new_status,
                difficulty=new_difficulty,
                usage_category=previous_route.usage_category,
                score=previous_route.score,
                metrics=previous_route.metrics,
                issues=previous_route.issues,
                sampled_waypoints=previous_route.sampled_waypoints,
                overtaking_corridors=previous_route.overtaking_corridors,
                notes=previous_route.notes,
                sampling_events=previous_route.sampling_events,
                duplicate_group_id=previous_route.duplicate_group_id,
                similarity_score=previous_route.similarity_score,
                retained_route_id=previous_route.retained_route_id,
            )
            mandatory_failures = rejection_categories_for_route(reclassified, config=config)
            mandatory_passes = _mandatory_pass_checks(previous_route)
            warnings = tuple(issue.code for issue in previous_route.issues if issue.severity != "error")
            writer.writerow(
                {
                    "route_id": route_id,
                    "previous_status": row.get("status", ""),
                    "previous_difficulty": row.get("difficulty", ""),
                    "mandatory_passes": ";".join(mandatory_passes),
                    "mandatory_failures": ";".join(mandatory_failures),
                    "warnings": ";".join(warnings),
                    "new_status": new_status.value,
                    "new_difficulty": "" if new_difficulty is None else new_difficulty.value,
                    "final_usable": bool(new_status == RouteValidationStatus.ACCEPTED and new_difficulty is not None),
                }
            )


def _build_manifest(*, args, config, all_routes, retained_routes, duplicate_groups, removed_duplicates, split_similarity_report, started_at_s: float):
    accepted_before = [route for route in all_routes if route.status == RouteValidationStatus.ACCEPTED]
    provisional = [route for route in all_routes if route.status == RouteValidationStatus.PROVISIONAL]
    rejected = [route for route in all_routes if route.status == RouteValidationStatus.REJECTED]
    validator_error = [route for route in all_routes if route.status == RouteValidationStatus.VALIDATOR_ERROR]
    difficulty_distribution = _difficulty_distribution(accepted_before)
    final_distribution = _difficulty_distribution(retained_routes)
    leakage_violations = [
        row for row in split_similarity_report if row["leakage_threshold_violated"]
    ]
    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "maps": ("Town04",),
        "seed": int(args.seed),
        "candidate_count_per_map": int(args.candidate_count_per_map),
        "total_candidates": len(all_routes),
        "reachable_candidates": len([route for route in all_routes if route.metrics.route_reachable]),
        "accepted_before_deduplication": len(accepted_before),
        "provisional_candidates": len(provisional),
        "rejected_candidates": len(rejected),
        "validator_error_candidates": len(validator_error),
        "accepted_duplicates_removed": len(removed_duplicates),
        "duplicates_removed": len(removed_duplicates),
        "final_qualified_distinct_routes": len(retained_routes),
        "retained_rejection_records": len(provisional) + len(rejected) + len(validator_error),
        "accounting_verified": bool(len(accepted_before) - len(removed_duplicates) == len(retained_routes)),
        "elapsed_s": round(time.perf_counter() - started_at_s, 3),
        "status_counts": _status_counts(all_routes),
        "primary_failure_counts": _primary_failure_counts(all_routes),
        "sampling_interval_m": float(config.edge_sampling_interval_m),
        "route_similarity_threshold": float(config.route_similarity_threshold),
        "natural_difficulty_distribution": difficulty_distribution,
        "final_selected_difficulty_distribution": final_distribution,
        "holdout_warning_similarity_threshold": float(config.holdout_warning_similarity_threshold),
        "holdout_leakage_similarity_threshold": float(config.holdout_leakage_similarity_threshold),
        "holdout_leakage_violations": len(leakage_violations),
        "duplicate_group_count": len(duplicate_groups),
    }


def _difficulty_distribution(routes) -> dict:
    counts = {"EASY": 0, "MEDIUM": 0, "HARD": 0}
    for route in routes:
        if route.difficulty is not None:
            counts[route.difficulty.value] += 1
    return counts


def _status_counts(routes) -> dict:
    counts = {status.value: 0 for status in RouteValidationStatus}
    for route in routes:
        counts[route.status.value] += 1
    return counts


def _primary_failure_counts(routes) -> dict:
    counts = {}
    for route in routes:
        key = route.primary_failure.value if route.primary_failure is not None else "NONE"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _write_progress(path: Path, *, total_candidates: int, processed_count: int, route_ids, complete: bool = False) -> None:
    payload = {
        "total_candidates": int(total_candidates),
        "processed_count": int(processed_count),
        "complete": bool(complete),
        "route_ids": list(route_ids),
    }
    write_json(path, payload)


def _resolve_previous_bank_root(previous_bank_root_arg: str | None) -> Path | None:
    if previous_bank_root_arg:
        return Path(previous_bank_root_arg)
    base = ROOT / "artifacts" / "runs" / "phase3_town04_early_bank_rerun"
    if not base.exists():
        return None
    route_bank_roots = sorted(base.glob("*/route_bank"))
    return route_bank_roots[-1] if route_bank_roots else None


def _find_previous_route_validation(previous_bank_root: Path, route_id: str) -> Path | None:
    matches = list(previous_bank_root.glob(f"**/{route_id}/route_validation.json"))
    return matches[0] if matches else None


def _mandatory_pass_checks(route) -> tuple[str, ...]:
    checks = []
    metrics = route.metrics
    if metrics.route_reachable:
        checks.append("ROUTE_REACHABLE")
    if metrics.destination_valid:
        checks.append("DESTINATION_VALID")
    if metrics.rightmost_lane_start:
        checks.append("RIGHTMOST_START")
    if metrics.left_lane_available:
        checks.append("LEFT_LANE_AVAILABLE")
    if metrics.reproducible:
        checks.append("REPRODUCIBLE")
    if metrics.overtaking_corridor_count > 0:
        checks.append("VALID_OVERTAKING_CORRIDOR")
    if metrics.scenario_spawn_quality_score >= 60.0:
        checks.append("SPAWN_QUALITY_OK")
    return tuple(checks)


def _ensure_map_loaded(client, map_name: str, *, timeout_seconds: float):
    deadline = time.perf_counter() + max(float(timeout_seconds) * 2.0, 90.0)
    last_error = None
    while time.perf_counter() < deadline:
        try:
            world = client.get_world()
            current_name = world.get_map().name
            if map_names_match(current_name, map_name):
                return world
        except RuntimeError as exc:
            last_error = exc
        try:
            world = client.load_world(map_name)
            current_name = world.get_map().name
            if map_names_match(current_name, map_name):
                return world
        except RuntimeError as exc:
            last_error = exc
        time.sleep(3.0)
    if last_error is not None:
        raise RuntimeError(f"failed to load {map_name} within the retry window: {last_error}")
    raise RuntimeError(f"failed to load {map_name} within the retry window")


if __name__ == "__main__":
    raise SystemExit(main())
