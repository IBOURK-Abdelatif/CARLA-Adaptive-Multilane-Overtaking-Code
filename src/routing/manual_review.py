"""Phase 3 human-in-the-loop Town04 route review helpers."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import shutil

from environment.reports import write_json

from contracts import (
    OvertakingCorridorSegment,
    QualifiedRoute,
    RouteDifficulty,
    RouteUsageCategory,
    RouteValidationStatus,
)

from .artifacts import load_route_artifact
from .route_bank import assign_route_usage_categories, route_similarity

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REVIEW_VERSION = "phase3-town04-manual-v1"
AUTO_VALID = "AUTO_VALID"
AUTO_INVALID = "AUTO_INVALID"
MANUAL_ACCEPT = "ACCEPT"
MANUAL_REJECT = "REJECT"
MANUAL_NEEDS_SECOND_REVIEW = "NEEDS_SECOND_REVIEW"
MANUAL_UNREVIEWED = "UNREVIEWED"
DUPLICATE_KEEP_BOTH = "KEEP_BOTH"
DUPLICATE_PREFER_THIS = "PREFER_THIS_ROUTE"
DUPLICATE_DROP = "DROP_IN_FINALIZATION"
DUPLICATE_UNSPECIFIED = "UNSPECIFIED"
DEFAULT_REVIEWER = "Abdelatif"
DEFAULT_THEME = "light-green"
SIMILARITY_WARNING_THRESHOLD = 0.75

PRIMARY_CHALLENGES = (
    "Long route",
    "Short overtaking window",
    "Junctions",
    "Traffic lights",
    "Curvature",
    "Lane disappearance",
    "Lane reduction",
    "Merge",
    "Split",
    "Limited spawn placement",
    "Multiple no-overtake regions",
    "Other",
)

LAYER_STYLES = {
    "route": {"color": "#1f77ff", "label": "Drivable route", "width": 2.8},
    "corridors": {"color": "#1e9d48", "label": "Valid overtaking corridor", "width": 4.0},
    "no_overtake": {"color": "#d62728", "label": "No-overtake region", "width": 3.6},
    "junction": {"color": "#ff8c00", "label": "Junction zone", "width": 3.0},
    "traffic_light": {"color": "#ff8c00", "label": "Traffic-light zone", "width": 3.0},
    "curve": {"color": "#ffb347", "label": "Curve zone", "width": 3.0},
    "lane_ending": {"color": "#7d3cb5", "label": "Lane-ending zone", "width": 3.0},
    "merge_split": {"color": "#7d3cb5", "label": "Merge / split zone", "width": 3.0},
}


def build_route_review_site(
    route_bank_root: str | Path,
    output_root: str | Path,
    *,
    warning_threshold: float = SIMILARITY_WARNING_THRESHOLD,
) -> dict:
    route_bank_root = Path(route_bank_root).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    routes_root = output_root / "routes"
    routes_root.mkdir(parents=True, exist_ok=True)
    (output_root / "exports").mkdir(parents=True, exist_ok=True)

    manifest_payload = _load_json(route_bank_root / "manifest.json")
    split_similarity_rows = _load_optional_json(route_bank_root / "split_similarity_report.json", default=[])
    duplicate_groups = _load_optional_json(route_bank_root / "duplicate_groups.json", default=[])

    similarity_lookup = _build_similarity_lookup(route_bank_root, split_similarity_rows, warning_threshold=warning_threshold)
    duplicate_lookup = _build_duplicate_lookup(duplicate_groups)

    route_entries = []
    auto_valid_count = 0
    auto_invalid_count = 0
    for validation_path in _discover_validation_paths(route_bank_root):
        route = load_route_artifact(validation_path)
        route_artifact_dir = validation_path.parent
        duplicate_info = duplicate_lookup.get(route.route_definition.route_id, {})
        similarity_info = _resolve_similarity_info(
            route.route_definition.route_id,
            similarity_lookup.get(route.route_definition.route_id, {}),
            duplicate_info=duplicate_info,
        )
        route_output_dir = routes_root / route.route_definition.route_id
        route_output_dir.mkdir(parents=True, exist_ok=True)
        review_data = build_route_review_data(
            route,
            route_artifact_dir=route_artifact_dir,
            review_output_dir=route_output_dir,
            duplicate_info=duplicate_info,
            similarity_info=similarity_info,
            warning_threshold=warning_threshold,
        )
        _write_route_review_files(review_data, route_output_dir)
        route_entry = _manifest_route_entry(review_data, output_root=output_root)
        route_entries.append(route_entry)
        if route_entry["automatic_status"] == AUTO_VALID:
            auto_valid_count += 1
        else:
            auto_invalid_count += 1

    route_entries.sort(key=lambda item: item["route_id"])
    review_manifest = {
        "review_version": REVIEW_VERSION,
        "generated_at_utc": _utc_now(),
        "theme": DEFAULT_THEME,
        "route_bank_root": str(route_bank_root),
        "source_manifest_path": str(route_bank_root / "manifest.json"),
        "total_candidates": int(manifest_payload.get("total_candidates", len(route_entries))),
        "total_routes": len(route_entries),
        "auto_valid_count": auto_valid_count,
        "auto_invalid_count": auto_invalid_count,
        "warning_threshold": float(warning_threshold),
        "manual_status_default": MANUAL_UNREVIEWED,
        "routes": route_entries,
    }
    write_json(output_root / "review_manifest.json", review_manifest)
    write_json(output_root / "manual_route_reviews.json", empty_review_bundle(review_manifest))
    _write_manual_reviews_csv(output_root / "manual_route_reviews.csv", empty_review_bundle(review_manifest))
    write_json(output_root / "manual_review_summary.json", summarize_manual_reviews(review_manifest, empty_review_bundle(review_manifest)))
    _write_dashboard_assets(output_root)
    return review_manifest


def build_route_review_data(
    route: QualifiedRoute,
    *,
    route_artifact_dir: Path,
    review_output_dir: Path,
    duplicate_info: dict,
    similarity_info: dict,
    warning_threshold: float,
) -> dict:
    route_points = _route_points(route)
    normalization = _normalize_points(route_points)
    corridor_points = [
        _distance_segment_points(route, float(segment.start_distance_m), float(segment.end_distance_m))
        for segment in route.overtaking_corridors
    ]
    no_overtake_points = [_region_segment_points(route, segment) for segment in route.no_overtake_segments]
    junction_points = [_region_segment_points(route, segment) for segment in route.junction_regions]
    traffic_light_points = [_region_segment_points(route, segment) for segment in route.traffic_light_regions]
    curve_points = [_region_segment_points(route, segment) for segment in route.curve_regions]
    lane_ending_points = [_region_segment_points(route, segment) for segment in route.lane_ending_regions]
    merge_split_points = [_region_segment_points(route, segment) for segment in route.merge_split_regions]

    automatic_status = AUTO_VALID if route.status in {RouteValidationStatus.ACCEPTED, RouteValidationStatus.PROVISIONAL} else AUTO_INVALID
    automatic_failure_reasons = _automatic_failure_reasons(route, automatic_status=automatic_status)
    automatic_warnings = _automatic_warnings(route, automatic_status=automatic_status)
    duplicate_warning = bool(similarity_info.get("warning_threshold_violated")) or bool(duplicate_info.get("removed_route_ids"))
    lead_spawn = _candidate_lead_spawn(route)
    ego_spawn = {
        "x": float(route.route_definition.start_transform.x),
        "y": float(route.route_definition.start_transform.y),
        "label": "Candidate ego spawn",
    }
    distance_markers = _distance_markers(route)
    route_map_svg_path = review_output_dir / "route_map.svg"
    route_map_png_path = review_output_dir / "route_map.png"
    review_data = {
        "review_version": REVIEW_VERSION,
        "generated_at_utc": _utc_now(),
        "route_id": route.route_definition.route_id,
        "map_name": route.route_definition.map_name,
        "automatic_status": automatic_status,
        "automatic_failure_reasons": automatic_failure_reasons,
        "automatic_warnings": automatic_warnings,
        "route_artifact_path": str(route_artifact_dir.resolve()),
        "route_definition_path": str((route_artifact_dir / "route_definition.json").resolve()),
        "route_validation_path": str((route_artifact_dir / "route_validation.json").resolve()),
        "duplicate_group_id": duplicate_info.get("duplicate_group_id", ""),
        "duplicate_warning": duplicate_warning,
        "nearest_similar_route_id": similarity_info.get("nearest_route_id", ""),
        "nearest_similar_category": similarity_info.get("nearest_category", ""),
        "similarity_score": float(similarity_info.get("similarity_score", 0.0)),
        "warning_threshold": float(similarity_info.get("warning_threshold", warning_threshold)),
        "warning_threshold_violated": bool(similarity_info.get("warning_threshold_violated", False)),
        "duplicate_removed_route_ids": list(duplicate_info.get("removed_route_ids", ())),
        "duplicate_similarity_scores": dict(duplicate_info.get("similarity_scores", {})),
        "metrics": _metrics_payload(route),
        "topology_events": [
            {
                "event_type": str(event.event_type),
                "start_distance_m": float(event.start_distance_m),
                "end_distance_m": float(event.end_distance_m),
                "start_index": int(event.start_index),
                "end_index": int(event.end_index),
                "road_id": event.road_id,
                "section_id": event.section_id,
                "lane_id": event.lane_id,
                "note": str(event.note),
            }
            for event in route.topology_events
        ],
        "svg_geometry": {
            "view_width": normalization["view_width"],
            "view_height": normalization["view_height"],
            "padding": normalization["padding"],
            "scale_m_per_px": normalization["scale_m_per_px"],
            "world_bounds": normalization["world_bounds"],
            "route": _normalize_polyline(route_points, normalization),
            "corridors": _build_segment_layer(route.overtaking_corridors, corridor_points, normalization, prefix="C"),
            "no_overtake": _build_region_layer(route.no_overtake_segments, no_overtake_points, normalization),
            "junction": _build_region_layer(route.junction_regions, junction_points, normalization),
            "traffic_light": _build_region_layer(route.traffic_light_regions, traffic_light_points, normalization),
            "curve": _build_region_layer(route.curve_regions, curve_points, normalization),
            "lane_ending": _build_region_layer(route.lane_ending_regions, lane_ending_points, normalization),
            "merge_split": _build_region_layer(route.merge_split_regions, merge_split_points, normalization),
            "distance_markers": [_normalize_marker(marker, normalization) for marker in distance_markers],
            "start_marker": _normalize_marker(
                {
                    "x": float(route.route_definition.start_transform.x),
                    "y": float(route.route_definition.start_transform.y),
                    "label": "Start",
                },
                normalization,
            ),
            "destination_marker": _normalize_marker(
                {
                    "x": float(route.route_definition.destination_transform.x),
                    "y": float(route.route_definition.destination_transform.y),
                    "label": "Destination",
                },
                normalization,
            ),
            "ego_spawn_marker": _normalize_marker(ego_spawn, normalization),
            "lead_spawn_marker": None if lead_spawn is None else _normalize_marker(lead_spawn, normalization),
        },
        "distance_markers": distance_markers,
        "candidate_ego_spawn": ego_spawn,
        "candidate_lead_spawn": lead_spawn,
        "carla_validation_command": _carla_validation_command(route_artifact_dir),
        "route_map_svg_path": str(route_map_svg_path.resolve()),
        "route_map_png_path": str(route_map_png_path.resolve()),
    }
    return review_data


def empty_review_bundle(review_manifest: dict) -> dict:
    return {
        "review_version": REVIEW_VERSION,
        "generated_at_utc": _utc_now(),
        "route_bank_root": review_manifest["route_bank_root"],
        "review_manifest_path": "",
        "routes": [
            {
                "route_id": item["route_id"],
                "map": item["map_name"],
                "automatic_status": item["automatic_status"],
                "automatic_failure_reasons": list(item["automatic_failure_reasons"]),
                "automatic_warnings": list(item["automatic_warnings"]),
                "route_map_path": item["route_map_svg_path"],
                "route_artifact_path": item["route_artifact_path"],
                "route_definition_path": item["route_definition_path"],
                "duplicate_warning": bool(item["duplicate_warning"]),
                "duplicate_group_id": item["duplicate_group_id"],
                "nearest_similar_route_id": item["nearest_similar_route_id"],
                "similarity_score": float(item["similarity_score"]),
                "warning_threshold": float(item["warning_threshold"]),
                "reviews": [],
            }
            for item in review_manifest["routes"]
        ],
    }


def load_manual_review_bundle(path: str | Path) -> dict:
    bundle = _load_json(Path(path))
    bundle.setdefault("review_version", REVIEW_VERSION)
    bundle.setdefault("routes", [])
    return bundle


def summarize_manual_reviews(review_manifest: dict, review_bundle: dict) -> dict:
    records = review_record_lookup(review_bundle)
    accepted = 0
    rejected = 0
    second_review = 0
    reviewed = 0
    difficulty_counts = {"EASY": 0, "MEDIUM": 0, "HARD": 0}
    for item in review_manifest["routes"]:
        record = records.get(item["route_id"])
        latest = None if record is None else latest_review(record)
        if latest is None:
            continue
        reviewed += 1
        decision = latest.get("decision", "")
        difficulty = latest.get("difficulty", "")
        if decision == MANUAL_ACCEPT:
            accepted += 1
            if difficulty in difficulty_counts:
                difficulty_counts[difficulty] += 1
        elif decision == MANUAL_REJECT:
            rejected += 1
        elif decision == MANUAL_NEEDS_SECOND_REVIEW:
            second_review += 1
    return {
        "review_version": REVIEW_VERSION,
        "generated_at_utc": _utc_now(),
        "total_routes": len(review_manifest["routes"]),
        "reviewed_routes": reviewed,
        "accepted_routes": accepted,
        "rejected_routes": rejected,
        "needs_second_review_routes": second_review,
        "remaining_routes": len(review_manifest["routes"]) - reviewed,
        "easy_count": difficulty_counts["EASY"],
        "medium_count": difficulty_counts["MEDIUM"],
        "hard_count": difficulty_counts["HARD"],
        "auto_valid_count": review_manifest.get("auto_valid_count", 0),
        "auto_invalid_count": review_manifest.get("auto_invalid_count", 0),
    }


def latest_review(record: dict) -> dict | None:
    reviews = list(record.get("reviews", ()))
    return reviews[-1] if reviews else None


def review_record_lookup(review_bundle: dict) -> dict[str, dict]:
    return {record["route_id"]: record for record in review_bundle.get("routes", ())}


def manual_review_rows(review_bundle: dict) -> list[dict]:
    rows = []
    for record in review_bundle.get("routes", ()):
        latest = latest_review(record)
        rows.append(
            {
                "route_id": record["route_id"],
                "map": record.get("map", ""),
                "automatic_status": record.get("automatic_status", ""),
                "automatic_failure_reasons": ";".join(record.get("automatic_failure_reasons", ())),
                "automatic_warnings": ";".join(record.get("automatic_warnings", ())),
                "manual_status": "" if latest is None else latest.get("decision", ""),
                "manual_difficulty": "" if latest is None else latest.get("difficulty", ""),
                "primary_challenges": "" if latest is None else ";".join(latest.get("primary_challenges", ())),
                "duplicate_decision": "" if latest is None else latest.get("duplicate_decision", ""),
                "review_comment": "" if latest is None else latest.get("comment", ""),
                "reviewer": "" if latest is None else latest.get("reviewer", ""),
                "review_confidence": "" if latest is None else latest.get("confidence", ""),
                "review_timestamp": "" if latest is None else latest.get("timestamp", ""),
                "review_version": REVIEW_VERSION,
                "route_map_path": record.get("route_map_path", ""),
                "route_artifact_path": record.get("route_artifact_path", ""),
                "duplicate_warning": record.get("duplicate_warning", False),
                "nearest_similar_route_id": record.get("nearest_similar_route_id", ""),
                "similarity_score": record.get("similarity_score", 0.0),
            }
        )
    return rows


def finalize_reviewed_route_bank(
    route_bank_root: str | Path,
    reviews_path: str | Path,
    output_root: str | Path,
    *,
    minimum_holdout_routes: int = 3,
) -> dict:
    route_bank_root = Path(route_bank_root).resolve()
    output_root = Path(output_root).resolve()
    review_bundle = load_manual_review_bundle(reviews_path)
    review_manifest_path = Path(reviews_path).with_name("review_manifest.json")
    if not review_manifest_path.exists():
        raise RuntimeError(f"review_manifest.json not found next to reviews file: {review_manifest_path}")
    review_manifest = _load_json(review_manifest_path)
    record_lookup = review_record_lookup(review_bundle)
    auto_valid_routes = [item for item in review_manifest["routes"] if item["automatic_status"] == AUTO_VALID]
    accepted_routes = []
    manual_rejections = []
    unresolved_routes = []
    duplicate_decisions = []

    for item in auto_valid_routes:
        record = record_lookup.get(item["route_id"])
        if record is None or not record.get("reviews"):
            unresolved_routes.append({"route_id": item["route_id"], "reason": "unreviewed"})
            continue
        latest = latest_review(record)
        if latest is None:
            unresolved_routes.append({"route_id": item["route_id"], "reason": "unreviewed"})
            continue
        decision = str(latest.get("decision", "")).strip()
        if decision == MANUAL_NEEDS_SECOND_REVIEW:
            unresolved_routes.append({"route_id": item["route_id"], "reason": MANUAL_NEEDS_SECOND_REVIEW})
            continue
        if decision == MANUAL_REJECT:
            manual_rejections.append(_manual_rejection_payload(item, record, latest))
            continue
        if decision != MANUAL_ACCEPT:
            unresolved_routes.append({"route_id": item["route_id"], "reason": f"invalid decision: {decision}"})
            continue
        difficulty_value = str(latest.get("difficulty", "")).strip().upper()
        if difficulty_value not in {"EASY", "MEDIUM", "HARD"}:
            raise RuntimeError(f"accepted route {item['route_id']} is missing a valid difficulty")
        primary_challenges = tuple(str(value) for value in latest.get("primary_challenges", ()) if str(value).strip())
        comment = str(latest.get("comment", "")).strip()
        if not primary_challenges and not comment:
            raise RuntimeError(f"accepted route {item['route_id']} requires a comment or challenge justification")
        duplicate_decision = str(latest.get("duplicate_decision", DUPLICATE_UNSPECIFIED)).strip() or DUPLICATE_UNSPECIFIED
        if item.get("duplicate_warning") and duplicate_decision == DUPLICATE_UNSPECIFIED:
            raise RuntimeError(f"accepted route {item['route_id']} requires a duplicate decision")
        duplicate_decisions.append(
            {
                "route_id": item["route_id"],
                "duplicate_group_id": item.get("duplicate_group_id", ""),
                "nearest_similar_route_id": item.get("nearest_similar_route_id", ""),
                "similarity_score": item.get("similarity_score", 0.0),
                "duplicate_warning": bool(item.get("duplicate_warning", False)),
                "duplicate_decision": duplicate_decision,
                "review_comment": comment,
            }
        )
        if duplicate_decision == DUPLICATE_DROP:
            manual_rejections.append(_manual_rejection_payload(item, record, latest, reason_override=DUPLICATE_DROP))
            continue
        validation_path = Path(record["route_artifact_path"]) / "route_validation.json"
        route = load_route_artifact(validation_path)
        accepted_routes.append(
            replace(
                route,
                difficulty=RouteDifficulty(difficulty_value),
            )
        )

    if unresolved_routes:
        raise RuntimeError(f"unresolved manual reviews block finalization: {unresolved_routes}")

    reviewed_routes = assign_route_usage_categories(
        accepted_routes,
        reference_route_id=_reference_route_id(accepted_routes),
        minimum_holdout_routes=int(minimum_holdout_routes),
    )

    output_root.mkdir(parents=True, exist_ok=True)
    for relative in (
        "qualified/easy",
        "qualified/medium",
        "qualified/hard",
        "visualizations",
        "splits",
    ):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    artifact_paths = {}
    for route in reviewed_routes:
        source_record = record_lookup[route.route_definition.route_id]
        source_dir = Path(source_record["route_artifact_path"])
        target_dir = output_root / "qualified" / route.difficulty.value.lower() / route.route_definition.route_id
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
        write_json(target_dir / "route_validation.json", route)
        artifact_paths[route.route_definition.route_id] = str(target_dir)
        vis_dir = output_root / "visualizations" / route.route_definition.route_id
        vis_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("route_map.svg", "route_map.png", "route_review_data.json"):
            source_file = Path(source_record["route_map_path"]).parent / filename
            if source_file.exists():
                shutil.copy2(source_file, vis_dir / filename)

    _write_reviewed_split_files(output_root / "splits", reviewed_routes)
    write_json(output_root / "technical_rejections.json", [item for item in review_manifest["routes"] if item["automatic_status"] == AUTO_INVALID])
    write_json(output_root / "manual_rejections.json", manual_rejections)
    write_json(output_root / "duplicate_decisions.json", duplicate_decisions)
    write_json(output_root / "manual_route_reviews.json", review_bundle)
    _write_manual_reviews_csv(output_root / "manual_route_reviews.csv", review_bundle)
    review_summary = summarize_manual_reviews(review_manifest, review_bundle)
    write_json(output_root / "review_summary.json", review_summary)
    _write_reviewed_summary_csv(output_root / "summary.csv", reviewed_routes, artifact_paths=artifact_paths, review_lookup=record_lookup)
    manifest = {
        "review_version": REVIEW_VERSION,
        "generated_at_utc": _utc_now(),
        "route_bank_root": str(route_bank_root),
        "source_review_manifest": str(review_manifest_path),
        "reviewed_route_count": len(reviewed_routes),
        "accepted_route_ids": [route.route_definition.route_id for route in reviewed_routes],
        "manual_rejection_count": len(manual_rejections),
        "technical_rejection_count": len([item for item in review_manifest["routes"] if item["automatic_status"] == AUTO_INVALID]),
        "difficulty_counts": _difficulty_counts(reviewed_routes),
    }
    write_json(output_root / "manifest.json", manifest)
    return manifest


def _automatic_failure_reasons(route: QualifiedRoute, *, automatic_status: str) -> list[str]:
    if automatic_status == AUTO_VALID:
        return []
    reasons = []
    if route.primary_failure is not None:
        reasons.append(route.primary_failure.value)
    for issue in route.issues:
        if str(issue.severity).lower() == "error":
            reasons.append(str(issue.code).upper())
    if not reasons:
        reasons.append(route.status.value)
    return _unique(reasons)


def _automatic_warnings(route: QualifiedRoute, *, automatic_status: str) -> list[str]:
    warnings = [str(issue.code).upper() for issue in route.issues if str(issue.severity).lower() != "error"]
    if automatic_status == AUTO_VALID and route.status == RouteValidationStatus.PROVISIONAL:
        warnings.append("PROVISIONAL_TECHNICAL_WARNING")
    if route.metrics.lane_disappearance_count > 0:
        warnings.append("LANE_DISAPPEARANCE_PRESENT")
    if route.metrics.traffic_light_count > 0:
        warnings.append("TRAFFIC_LIGHT_PRESENT")
    if route.metrics.junction_count > 0:
        warnings.append("JUNCTION_PRESENT")
    if route.metrics.merge_count > 0 or route.metrics.split_count > 0:
        warnings.append("MERGE_SPLIT_PRESENT")
    return _unique(warnings)


def _metrics_payload(route: QualifiedRoute) -> dict:
    metrics = route.metrics
    total_overtake_pct = 0.0
    if float(metrics.route_length_m) > 0.0:
        total_overtake_pct = 100.0 * float(metrics.total_overtaking_corridor_m) / float(metrics.route_length_m)
    return {
        "route_length_m": float(metrics.route_length_m),
        "dense_sample_count": int(metrics.densified_route_point_count),
        "original_sample_count": int(metrics.original_route_point_count),
        "maximum_sample_spacing_m": float(metrics.maximum_sample_spacing_m),
        "minimum_sample_spacing_m": float(metrics.minimum_sample_spacing_m),
        "average_sample_spacing_m": float(metrics.average_sample_spacing_m),
        "start_coordinates": {
            "x": float(route.route_definition.start_transform.x),
            "y": float(route.route_definition.start_transform.y),
            "z": float(route.route_definition.start_transform.z),
        },
        "destination_coordinates": {
            "x": float(route.route_definition.destination_transform.x),
            "y": float(route.route_definition.destination_transform.y),
            "z": float(route.route_definition.destination_transform.z),
        },
        "rightmost_lane_start": bool(metrics.rightmost_lane_start),
        "overtaking_corridor_count": int(metrics.overtaking_corridor_count),
        "longest_overtaking_corridor_m": float(metrics.longest_overtaking_corridor_m),
        "total_valid_overtaking_distance_m": float(metrics.total_overtaking_corridor_m),
        "overtaking_distance_percentage": round(total_overtake_pct, 3),
        "junction_count": int(metrics.junction_count),
        "traffic_light_count": int(metrics.traffic_light_count),
        "curve_region_count": len(route.curve_regions),
        "lane_ending_count": len(route.lane_ending_regions),
        "merge_count": int(metrics.merge_count),
        "split_count": int(metrics.split_count),
        "lane_reduction_count": int(metrics.lane_reduction_count),
        "spawn_quality_score": float(metrics.spawn_quality_score),
        "reproducibility_result": "REPRODUCIBLE" if metrics.reproducible else "NOT_REPRODUCIBLE",
        "expected_tactical_difficulty": float(metrics.expected_tactical_difficulty),
        "curvature_smoothed_max": float(metrics.curvature_smoothed_max),
        "curvature_mean": float(metrics.curvature_mean),
        "topology_event_count": len(route.topology_events),
        "sampling_quality_status": metrics.sampling_quality_status.value,
    }


def _write_route_review_files(review_data: dict, route_output_dir: Path) -> None:
    write_json(route_output_dir / "route_review_data.json", review_data)
    (route_output_dir / "route_map.svg").write_text(_build_route_map_svg(review_data), encoding="utf-8")
    _write_route_map_png(route_output_dir / "route_map.png", review_data)


def _discover_validation_paths(route_bank_root: Path):
    discovered = {}
    for validation_path in sorted(route_bank_root.glob("_checkpoints/candidate_results/*/route_validation.json")):
        route_id = validation_path.parent.name
        discovered[route_id] = validation_path
    for validation_path in sorted(route_bank_root.glob("qualified/*/*/route_validation.json")):
        route_id = validation_path.parent.name
        discovered[route_id] = validation_path
    for validation_path in sorted(route_bank_root.glob("rejected/*/*/route_validation.json")):
        route_id = validation_path.parent.name
        discovered[route_id] = validation_path
    return tuple(path for _, path in sorted(discovered.items()))


def _build_similarity_lookup(route_bank_root: Path, split_similarity_rows: list[dict], *, warning_threshold: float) -> dict:
    similarity_lookup = {}
    route_paths = _discover_validation_paths(route_bank_root)
    routes = [load_route_artifact(path) for path in route_paths]
    route_by_id = {
        route.route_definition.route_id: route
        for route in routes
        if route.status in {RouteValidationStatus.ACCEPTED, RouteValidationStatus.PROVISIONAL}
    }
    for row in split_similarity_rows:
        similarity_lookup[str(row["route_id"])] = {
            "nearest_route_id": row.get("nearest_cross_split_route_id", ""),
            "nearest_category": row.get("nearest_cross_split_category", ""),
            "similarity_score": float(row.get("similarity_score", 0.0)),
            "warning_threshold": float(row.get("warning_threshold", warning_threshold)),
            "warning_threshold_violated": bool(row.get("warning_threshold_violated", False)),
        }
    route_ids = sorted(route_by_id)
    for route_id in route_ids:
        if route_id in similarity_lookup:
            continue
        route = route_by_id[route_id]
        nearest = None
        best_score = -1.0
        for other_id in route_ids:
            if other_id == route_id:
                continue
            score = route_similarity(route, route_by_id[other_id])
            if score > best_score:
                best_score = score
                nearest = route_by_id[other_id]
        similarity_lookup[route_id] = {
            "nearest_route_id": "" if nearest is None else nearest.route_definition.route_id,
            "nearest_category": "" if nearest is None or nearest.usage_category is None else nearest.usage_category.value,
            "similarity_score": max(0.0, float(best_score)),
            "warning_threshold": float(warning_threshold),
            "warning_threshold_violated": bool(best_score >= float(warning_threshold)),
        }
    return similarity_lookup


def _resolve_similarity_info(route_id: str, similarity_info: dict, *, duplicate_info: dict) -> dict:
    if similarity_info:
        return similarity_info
    retained_route_id = str(duplicate_info.get("retained_route_id", ""))
    similarity_scores = dict(duplicate_info.get("similarity_scores", {}))
    removed_route_ids = list(duplicate_info.get("removed_route_ids", ()))
    if route_id in similarity_scores and retained_route_id:
        return {
            "nearest_route_id": retained_route_id,
            "nearest_category": "",
            "similarity_score": float(similarity_scores.get(route_id, 0.0)),
            "warning_threshold": float(SIMILARITY_WARNING_THRESHOLD),
            "warning_threshold_violated": bool(float(similarity_scores.get(route_id, 0.0)) >= float(SIMILARITY_WARNING_THRESHOLD)),
        }
    if route_id == retained_route_id and removed_route_ids:
        best_removed_route_id = max(removed_route_ids, key=lambda item: float(similarity_scores.get(item, 0.0)))
        best_score = float(similarity_scores.get(best_removed_route_id, 0.0))
        return {
            "nearest_route_id": best_removed_route_id,
            "nearest_category": "",
            "similarity_score": best_score,
            "warning_threshold": float(SIMILARITY_WARNING_THRESHOLD),
            "warning_threshold_violated": bool(best_score >= float(SIMILARITY_WARNING_THRESHOLD)),
        }
    return {}


def _build_duplicate_lookup(duplicate_groups: list[dict]) -> dict:
    lookup = {}
    for group in duplicate_groups:
        retained_route_id = str(group.get("retained_route_id", ""))
        removed_route_ids = list(group.get("removed_route_ids", ()))
        similarity_scores = dict(group.get("similarity_scores", {}))
        group_payload = {
            "duplicate_group_id": str(group.get("duplicate_group_id", "")),
            "removed_route_ids": removed_route_ids,
            "similarity_scores": similarity_scores,
            "retained_route_id": retained_route_id,
        }
        if retained_route_id:
            lookup[retained_route_id] = group_payload
        for route_id in removed_route_ids:
            lookup[route_id] = group_payload
    return lookup


def _normalize_points(points: list[dict], *, view_width: int = 1000, view_height: int = 720, padding: int = 60) -> dict:
    xs = [float(point["x"]) for point in points]
    ys = [float(point["y"]) for point in points]
    min_x = min(xs) if xs else 0.0
    max_x = max(xs) if xs else 1.0
    min_y = min(ys) if ys else 0.0
    max_y = max(ys) if ys else 1.0
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    scale = min((view_width - 2.0 * padding) / span_x, (view_height - 2.0 * padding) / span_y)
    return {
        "view_width": int(view_width),
        "view_height": int(view_height),
        "padding": int(padding),
        "scale": float(scale),
        "scale_m_per_px": round(1.0 / float(scale), 6),
        "world_bounds": {
            "min_x": float(min_x),
            "max_x": float(max_x),
            "min_y": float(min_y),
            "max_y": float(max_y),
            "span_x": float(span_x),
            "span_y": float(span_y),
        },
    }


def _normalize_polyline(points: list[dict], normalization: dict) -> list[dict]:
    return [_normalize_marker(point, normalization) for point in points]


def _normalize_marker(marker: dict, normalization: dict) -> dict:
    min_x = normalization["world_bounds"]["min_x"]
    min_y = normalization["world_bounds"]["min_y"]
    scale = normalization["scale"]
    padding = normalization["padding"]
    view_height = normalization["view_height"]
    x = padding + (float(marker["x"]) - float(min_x)) * float(scale)
    y = view_height - padding - (float(marker["y"]) - float(min_y)) * float(scale)
    return {
        **marker,
        "svg_x": round(float(x), 3),
        "svg_y": round(float(y), 3),
    }


def _route_points(route: QualifiedRoute) -> list[dict]:
    return [
        {
            "x": float(sample.transform.x),
            "y": float(sample.transform.y),
            "distance_m": float(sample.distance_m),
            "label": f"d={sample.distance_m:.1f} m",
        }
        for sample in route.sampled_waypoints
    ]


def _distance_segment_points(route: QualifiedRoute, start_distance_m: float, end_distance_m: float) -> list[dict]:
    points = []
    for sample in route.sampled_waypoints:
        distance_m = float(sample.distance_m)
        if float(start_distance_m) <= distance_m <= float(end_distance_m):
            points.append(
                {
                    "x": float(sample.transform.x),
                    "y": float(sample.transform.y),
                    "distance_m": distance_m,
                }
            )
    if len(points) >= 2:
        return points
    return _region_segment_points(
        route,
        type(
            "_DistanceRegion",
            (),
            {
                "start_index": _nearest_sample_index(route, start_distance_m),
                "end_index": _nearest_sample_index(route, end_distance_m),
                "start_distance_m": start_distance_m,
                "end_distance_m": end_distance_m,
                "length_m": max(0.0, end_distance_m - start_distance_m),
                "note": "",
                "segment_type": "DISTANCE_REGION",
            },
        )(),
    )


def _region_segment_points(route: QualifiedRoute, segment) -> list[dict]:
    if not route.sampled_waypoints:
        return []
    start_index = max(0, min(len(route.sampled_waypoints) - 1, int(segment.start_index)))
    end_index = max(start_index, min(len(route.sampled_waypoints) - 1, int(segment.end_index)))
    return [
        {
            "x": float(sample.transform.x),
            "y": float(sample.transform.y),
            "distance_m": float(sample.distance_m),
        }
        for sample in route.sampled_waypoints[start_index : end_index + 1]
    ]


def _build_segment_layer(segments, segment_points, normalization: dict, *, prefix: str) -> list[dict]:
    rows = []
    for index, (segment, points) in enumerate(zip(segments, segment_points), start=1):
        if len(points) < 2:
            continue
        rows.append(
            {
                "id": f"{prefix}{index}",
                "start_distance_m": float(segment.start_distance_m),
                "end_distance_m": float(segment.end_distance_m),
                "length_m": float(segment.length_m),
                "tooltip": f"{prefix}{index}: {segment.start_distance_m:.1f}-{segment.end_distance_m:.1f} m",
                "points": _normalize_polyline(points, normalization),
            }
        )
    return rows


def _build_region_layer(segments, segment_points, normalization: dict) -> list[dict]:
    rows = []
    for index, (segment, points) in enumerate(zip(segments, segment_points), start=1):
        if len(points) < 2:
            continue
        rows.append(
            {
                "id": f"{segment.segment_type}_{index}",
                "segment_type": str(segment.segment_type),
                "start_distance_m": float(segment.start_distance_m),
                "end_distance_m": float(segment.end_distance_m),
                "length_m": float(segment.length_m),
                "note": str(segment.note),
                "tooltip": f"{segment.segment_type}: {segment.note or 'local exclusion'}",
                "points": _normalize_polyline(points, normalization),
            }
        )
    return rows


def _distance_markers(route: QualifiedRoute) -> list[dict]:
    if not route.sampled_waypoints:
        return []
    route_length = float(route.metrics.route_length_m)
    if route_length <= 150.0:
        step = 50.0
    elif route_length <= 600.0:
        step = 100.0
    else:
        step = 200.0
    markers = []
    current = 0.0
    while current <= route_length + 1e-6:
        sample = _nearest_sample(route, current)
        if sample is None:
            break
        markers.append(
            {
                "x": float(sample.transform.x),
                "y": float(sample.transform.y),
                "distance_m": float(current),
                "label": f"{int(round(current))} m",
            }
        )
        current += step
    return markers


def _nearest_sample(route: QualifiedRoute, distance_m: float):
    best = None
    best_delta = None
    for sample in route.sampled_waypoints:
        delta = abs(float(sample.distance_m) - float(distance_m))
        if best_delta is None or delta < best_delta:
            best = sample
            best_delta = delta
    return best


def _nearest_sample_index(route: QualifiedRoute, distance_m: float) -> int:
    best = _nearest_sample(route, distance_m)
    return 0 if best is None else int(best.index)


def _candidate_lead_spawn(route: QualifiedRoute) -> dict | None:
    if not route.overtaking_corridors:
        return None
    segment = max(route.overtaking_corridors, key=lambda item: float(item.length_m))
    spawn_distance = min(
        float(segment.end_distance_m),
        float(segment.start_distance_m) + max(12.0, min(30.0, float(segment.length_m) * 0.25)),
    )
    sample = _nearest_sample(route, spawn_distance)
    if sample is None:
        return None
    return {
        "x": float(sample.transform.x),
        "y": float(sample.transform.y),
        "label": f"Candidate lead spawn ({spawn_distance:.1f} m)",
        "distance_m": round(float(spawn_distance), 3),
    }


def _carla_validation_command(route_artifact_dir: Path) -> str:
    route_file = str((route_artifact_dir / "route_definition.json").resolve())
    return (
        "python scripts\\validate_reference_route.py "
        f'--map Town04 --route-file "{route_file}" '
        "--artifact-root artifacts\\runs\\phase3_manual_live_review "
        "--spectator-mode topdown --draw-route --draw-corridors"
    )


def _manifest_route_entry(review_data: dict, *, output_root: Path) -> dict:
    metrics = review_data["metrics"]
    route_dir = Path(review_data["route_map_svg_path"]).parent
    return {
        "route_id": review_data["route_id"],
        "map_name": review_data["map_name"],
        "automatic_status": review_data["automatic_status"],
        "automatic_failure_reasons": review_data["automatic_failure_reasons"],
        "automatic_warnings": review_data["automatic_warnings"],
        "technical_status": review_data["automatic_status"],
        "manual_status": MANUAL_UNREVIEWED,
        "manual_difficulty": "",
        "duplicate_warning": bool(review_data["duplicate_warning"]),
        "duplicate_group_id": review_data["duplicate_group_id"],
        "nearest_similar_route_id": review_data["nearest_similar_route_id"],
        "similarity_score": float(review_data["similarity_score"]),
        "warning_threshold": float(review_data["warning_threshold"]),
        "route_length_m": float(metrics["route_length_m"]),
        "dense_sample_count": int(metrics["dense_sample_count"]),
        "maximum_sample_spacing_m": float(metrics["maximum_sample_spacing_m"]),
        "rightmost_lane_start": bool(metrics["rightmost_lane_start"]),
        "overtaking_corridor_count": int(metrics["overtaking_corridor_count"]),
        "longest_overtaking_corridor_m": float(metrics["longest_overtaking_corridor_m"]),
        "overtaking_distance_percentage": float(metrics["overtaking_distance_percentage"]),
        "junction_count": int(metrics["junction_count"]),
        "traffic_light_count": int(metrics["traffic_light_count"]),
        "curvature_smoothed_max": float(metrics["curvature_smoothed_max"]),
        "topology_event_count": int(metrics["topology_event_count"]),
        "route_review_data_path": str((route_dir / "route_review_data.json").relative_to(output_root)).replace("\\", "/"),
        "route_map_svg_path": str((route_dir / "route_map.svg").resolve()),
        "route_map_png_path": str((route_dir / "route_map.png").resolve()),
        "route_artifact_path": review_data["route_artifact_path"],
        "route_definition_path": review_data["route_definition_path"],
        "carla_validation_command": review_data["carla_validation_command"],
    }


def _build_route_map_svg(review_data: dict) -> str:
    geometry = review_data["svg_geometry"]
    route_points = geometry["route"]
    width = geometry["view_width"]
    height = geometry["view_height"]
    legend_y = 24
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'preserveAspectRatio="xMidYMid meet" role="img">',
        f'<title>{review_data["route_id"]} review map</title>',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        _svg_polyline(route_points, LAYER_STYLES["route"], "Full drivable route"),
    ]
    for layer_name in ("corridors", "no_overtake", "junction", "traffic_light", "curve", "lane_ending", "merge_split"):
        svg.append(f'<g id="layer-{layer_name}">')
        if layer_name == "corridors":
            for segment in geometry[layer_name]:
                svg.append(_svg_polyline(segment["points"], LAYER_STYLES[layer_name], segment["tooltip"], label=segment["id"]))
        else:
            for segment in geometry[layer_name]:
                label = segment.get("note", "") or segment.get("segment_type", layer_name)
                svg.append(_svg_polyline(segment["points"], LAYER_STYLES[layer_name], segment["tooltip"], label=label))
        svg.append("</g>")
    svg.append(_svg_marker(geometry["start_marker"], kind="start"))
    svg.append(_svg_destination_flag(geometry["destination_marker"]))
    svg.append(_svg_marker(geometry["ego_spawn_marker"], kind="ego"))
    if geometry["lead_spawn_marker"] is not None:
        svg.append(_svg_marker(geometry["lead_spawn_marker"], kind="lead"))
    for marker in geometry["distance_markers"]:
        svg.append(
            f'<g class="distance-marker"><circle cx="{marker["svg_x"]}" cy="{marker["svg_y"]}" r="2.2" fill="#666666"/>'
            f'<text x="{marker["svg_x"] + 5}" y="{marker["svg_y"] - 5}" font-size="12" fill="#444444">{marker["label"]}</text></g>'
        )
    svg.append(_north_arrow(width - 70, 70))
    svg.append(_scale_bar(40, height - 40, geometry["scale_m_per_px"]))
    svg.append(f'<text x="18" y="24" font-size="18" fill="#1f1f1f">{review_data["route_id"]}</text>')
    svg.append(f'<text x="18" y="{legend_y + 24}" font-size="12" fill="#444444">Start and destination shown with candidate spawns</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def _svg_polyline(points: list[dict], style: dict, tooltip: str, *, label: str | None = None) -> str:
    point_string = " ".join(f'{point["svg_x"]},{point["svg_y"]}' for point in points)
    title = tooltip if not label else f"{label}: {tooltip}"
    return (
        f'<polyline points="{point_string}" fill="none" stroke="{style["color"]}" '
        f'stroke-width="{style["width"]}" stroke-linecap="round" stroke-linejoin="round">'
        f"<title>{title}</title></polyline>"
    )


def _svg_marker(marker: dict, *, kind: str) -> str:
    color = "#000000"
    radius = 5
    label = marker["label"]
    if kind == "lead":
        color = "#6a0dad"
        radius = 5.5
    elif kind == "ego":
        color = "#444444"
        radius = 4.5
    return (
        f'<g class="marker marker-{kind}"><circle cx="{marker["svg_x"]}" cy="{marker["svg_y"]}" r="{radius}" fill="{color}">'
        f"<title>{label}</title></circle>"
        f'<text x="{marker["svg_x"] + 8}" y="{marker["svg_y"] - 8}" font-size="12" fill="#222222">{label}</text></g>'
    )


def _svg_destination_flag(marker: dict) -> str:
    x = marker["svg_x"]
    y = marker["svg_y"]
    return (
        f'<g class="marker marker-destination"><line x1="{x}" y1="{y}" x2="{x}" y2="{y - 24}" stroke="#222222" stroke-width="2"/>'
        f'<polygon points="{x},{y - 24} {x + 18},{y - 18} {x},{y - 12}" fill="#d62728">'
        f"<title>{marker['label']}</title></polygon>"
        f'<text x="{x + 8}" y="{y - 28}" font-size="12" fill="#222222">{marker["label"]}</text></g>'
    )


def _north_arrow(x: float, y: float) -> str:
    return (
        f'<g class="north-arrow"><line x1="{x}" y1="{y + 20}" x2="{x}" y2="{y - 20}" stroke="#111111" stroke-width="2"/>'
        f'<polygon points="{x},{y - 28} {x - 6},{y - 16} {x + 6},{y - 16}" fill="#111111"/>'
        f'<text x="{x - 6}" y="{y + 36}" font-size="14" fill="#111111">N</text></g>'
    )


def _scale_bar(x: float, y: float, scale_m_per_px: float) -> str:
    target_m = 50.0
    if scale_m_per_px > 0.35:
        target_m = 100.0
    if scale_m_per_px > 0.8:
        target_m = 200.0
    length_px = target_m / max(scale_m_per_px, 1e-6)
    return (
        f'<g class="scale-bar"><line x1="{x}" y1="{y}" x2="{x + length_px}" y2="{y}" stroke="#111111" stroke-width="3"/>'
        f'<line x1="{x}" y1="{y - 5}" x2="{x}" y2="{y + 5}" stroke="#111111" stroke-width="2"/>'
        f'<line x1="{x + length_px}" y1="{y - 5}" x2="{x + length_px}" y2="{y + 5}" stroke="#111111" stroke-width="2"/>'
        f'<text x="{x}" y="{y - 10}" font-size="12" fill="#111111">{int(target_m)} m</text></g>'
    )


def _write_route_map_png(path: Path, review_data: dict) -> None:
    geometry = review_data["svg_geometry"]
    world_route = geometry["route"]
    fig, ax = plt.subplots(figsize=(9, 7))
    _plot_world_polyline(ax, world_route, LAYER_STYLES["route"], "Drivable route")
    for layer_name in ("corridors", "no_overtake", "junction", "traffic_light", "curve", "lane_ending", "merge_split"):
        labelled = False
        for segment in geometry[layer_name]:
            _plot_world_polyline(ax, segment["points"], LAYER_STYLES[layer_name], None if labelled else LAYER_STYLES[layer_name]["label"])
            labelled = True
    _plot_marker(ax, geometry["start_marker"], color="#000000", shape="o", label="Start")
    _plot_marker(ax, geometry["destination_marker"], color="#d62728", shape="^", label="Destination")
    _plot_marker(ax, geometry["ego_spawn_marker"], color="#444444", shape="s", label="Ego spawn")
    if geometry["lead_spawn_marker"] is not None:
        _plot_marker(ax, geometry["lead_spawn_marker"], color="#6a0dad", shape="D", label="Lead spawn")
    for marker in geometry["distance_markers"]:
        ax.text(float(marker["x"]) + 2.0, float(marker["y"]) + 2.0, marker["label"], fontsize=8, color="#555555")
    ax.set_title(f'{review_data["route_id"]} route review map')
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_world_polyline(ax, points: list[dict], style: dict, label: str | None) -> None:
    xs = [float(point["x"]) for point in points]
    ys = [float(point["y"]) for point in points]
    ax.plot(xs, ys, color=style["color"], linewidth=style["width"] / 1.4, label=label)


def _plot_marker(ax, point: dict, *, color: str, shape: str, label: str) -> None:
    ax.scatter([float(point["x"])], [float(point["y"])], color=color, marker=shape, s=50, label=label)


def _reference_route_id(routes: list[QualifiedRoute]) -> str | None:
    for route in routes:
        if route.usage_category == RouteUsageCategory.REFERENCE:
            return route.route_definition.route_id
    easy_routes = [route for route in routes if route.difficulty == RouteDifficulty.EASY]
    if easy_routes:
        easy_routes.sort(key=lambda item: (float(item.metrics.route_length_m), -float(item.metrics.longest_overtaking_corridor_m)))
        return easy_routes[0].route_definition.route_id
    return routes[0].route_definition.route_id if routes else None


def _manual_rejection_payload(item: dict, record: dict, latest: dict, *, reason_override: str | None = None) -> dict:
    return {
        "route_id": item["route_id"],
        "automatic_status": item["automatic_status"],
        "manual_status": latest.get("decision", ""),
        "duplicate_warning": item.get("duplicate_warning", False),
        "duplicate_group_id": item.get("duplicate_group_id", ""),
        "reason": reason_override or latest.get("comment", "") or latest.get("decision", ""),
        "reviewer": latest.get("reviewer", ""),
        "timestamp": latest.get("timestamp", ""),
        "route_artifact_path": record.get("route_artifact_path", ""),
    }


def _write_reviewed_split_files(path: Path, routes: tuple[QualifiedRoute, ...]) -> None:
    payloads = {
        category.value.lower(): []
        for category in RouteUsageCategory
    }
    for route in routes:
        if route.usage_category is None:
            continue
        payloads[route.usage_category.value.lower()].append(route)
    for category in ("reference", "development", "regression", "tuning", "evaluation", "holdout"):
        write_json(path / f"{category}.json", payloads.get(category, []))


def _write_reviewed_summary_csv(path: Path, routes: tuple[QualifiedRoute, ...], *, artifact_paths: dict[str, str], review_lookup: dict[str, dict]) -> None:
    fieldnames = (
        "route_id",
        "map_name",
        "difficulty",
        "usage_category",
        "route_length_m",
        "longest_overtaking_corridor_m",
        "junction_count",
        "traffic_light_count",
        "curve_region_count",
        "lane_ending_count",
        "merge_count",
        "split_count",
        "reviewer",
        "review_comment",
        "primary_challenges",
        "duplicate_decision",
        "artifact_path",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for route in routes:
            latest = latest_review(review_lookup[route.route_definition.route_id]) or {}
            writer.writerow(
                {
                    "route_id": route.route_definition.route_id,
                    "map_name": route.route_definition.map_name,
                    "difficulty": route.difficulty.value if route.difficulty is not None else "",
                    "usage_category": route.usage_category.value if route.usage_category is not None else "",
                    "route_length_m": route.metrics.route_length_m,
                    "longest_overtaking_corridor_m": route.metrics.longest_overtaking_corridor_m,
                    "junction_count": route.metrics.junction_count,
                    "traffic_light_count": route.metrics.traffic_light_count,
                    "curve_region_count": len(route.curve_regions),
                    "lane_ending_count": len(route.lane_ending_regions),
                    "merge_count": route.metrics.merge_count,
                    "split_count": route.metrics.split_count,
                    "reviewer": latest.get("reviewer", ""),
                    "review_comment": latest.get("comment", ""),
                    "primary_challenges": ";".join(latest.get("primary_challenges", ())),
                    "duplicate_decision": latest.get("duplicate_decision", ""),
                    "artifact_path": artifact_paths.get(route.route_definition.route_id, ""),
                }
            )


def _write_manual_reviews_csv(path: Path, review_bundle: dict) -> None:
    fieldnames = (
        "route_id",
        "map",
        "automatic_status",
        "automatic_failure_reasons",
        "automatic_warnings",
        "manual_status",
        "manual_difficulty",
        "primary_challenges",
        "duplicate_decision",
        "review_comment",
        "reviewer",
        "review_confidence",
        "review_timestamp",
        "review_version",
        "route_map_path",
        "route_artifact_path",
        "duplicate_warning",
        "nearest_similar_route_id",
        "similarity_score",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in manual_review_rows(review_bundle):
            writer.writerow(row)


def _difficulty_counts(routes: tuple[QualifiedRoute, ...]) -> dict:
    counts = {"EASY": 0, "MEDIUM": 0, "HARD": 0}
    for route in routes:
        if route.difficulty is not None:
            counts[route.difficulty.value] += 1
    return counts


def _write_dashboard_assets(output_root: Path) -> None:
    asset_root = Path(__file__).resolve().parents[1] / "visualization" / "route_review_dashboard"
    for name in ("index.html", "app.js", "styles.css"):
        shutil.copy2(asset_root / name, output_root / name)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional_json(path: Path, *, default):
    if not path.exists():
        return default
    return _load_json(path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _unique(values) -> list[str]:
    seen = []
    for value in values:
        value = str(value).strip()
        if not value or value in seen:
            continue
        seen.append(value)
    return seen
