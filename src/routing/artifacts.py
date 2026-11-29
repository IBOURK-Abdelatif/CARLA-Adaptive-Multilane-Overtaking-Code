"""Route artifact writers and simple paper-ready plots for Phase 3."""
from __future__ import annotations

import csv
from pathlib import Path
import json

from environment.reports import write_json

from contracts import (
    OvertakingCorridorSegment,
    QualifiedRoute,
    RouteDefinition,
    RouteDifficulty,
    RoutePrimaryFailure,
    RouteRegionSegment,
    RouteSamplingEvent,
    RouteSamplingQualityStatus,
    RouteTopologyEvent,
    RouteUsageCategory,
    RouteValidationIssue,
    RouteValidationMetrics,
    RouteValidationStatus,
    RouteWaypointSample,
    TransformSpec,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_route_artifacts(route: QualifiedRoute, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "route_definition_json": str(output_dir / "route_definition.json"),
        "route_validation_json": str(output_dir / "route_validation.json"),
        "route_samples_csv": str(output_dir / "route_samples.csv"),
        "route_events_csv": str(output_dir / "route_events.csv"),
        "route_corridors_csv": str(output_dir / "route_corridors.csv"),
        "route_regions_csv": str(output_dir / "route_regions.csv"),
        "route_topology_events_csv": str(output_dir / "route_topology_events.csv"),
        "route_overview_png": str(output_dir / "route_overview.png"),
        "route_curvature_png": str(output_dir / "route_curvature.png"),
        "route_lane_rank_png": str(output_dir / "route_lane_rank.png"),
    }
    write_json(output_dir / "route_definition.json", route.route_definition)
    write_json(output_dir / "route_validation.json", route)
    _write_samples_csv(output_dir / "route_samples.csv", route.sampled_waypoints)
    _write_events_csv(output_dir / "route_events.csv", route.sampling_events)
    _write_corridors_csv(output_dir / "route_corridors.csv", route.overtaking_corridors)
    _write_regions_csv(output_dir / "route_regions.csv", route)
    _write_topology_events_csv(output_dir / "route_topology_events.csv", route.topology_events)
    _plot_route_overview(output_dir / "route_overview.png", route)
    _plot_route_curvature(output_dir / "route_curvature.png", route)
    _plot_lane_rank(output_dir / "route_lane_rank.png", route)
    return paths


def load_route_artifact(path: str | Path) -> QualifiedRoute:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return QualifiedRoute(
        route_definition=_parse_route_definition(payload["route_definition"]),
        status=RouteValidationStatus(payload["status"]),
        difficulty=_parse_optional_difficulty(payload.get("difficulty")),
        usage_category=_parse_optional_usage(payload.get("usage_category")),
        score=float(payload["score"]),
        metrics=_parse_metrics(payload["metrics"]),
        primary_failure=_parse_optional_primary_failure(payload.get("primary_failure")),
        secondary_flags=tuple(payload.get("secondary_flags", ())),
        affected_sample_index=None if payload.get("affected_sample_index") is None else int(payload["affected_sample_index"]),
        affected_route_distance_m=None if payload.get("affected_route_distance_m") is None else float(payload["affected_route_distance_m"]),
        affected_road_id=None if payload.get("affected_road_id") is None else int(payload["affected_road_id"]),
        affected_section_id=None if payload.get("affected_section_id") is None else int(payload["affected_section_id"]),
        affected_lane_id=None if payload.get("affected_lane_id") is None else int(payload["affected_lane_id"]),
        expected_continuation=payload.get("expected_continuation"),
        selected_continuation=payload.get("selected_continuation"),
        issues=tuple(_parse_issue(item) for item in payload.get("issues", ())),
        sampled_waypoints=tuple(_parse_sample(item) for item in payload.get("sampled_waypoints", ())),
        topology_events=tuple(_parse_topology_event(item) for item in payload.get("topology_events", ())),
        overtaking_corridors=tuple(_parse_corridor(item) for item in payload.get("overtaking_corridors", ())),
        no_overtake_segments=tuple(_parse_region(item) for item in payload.get("no_overtake_segments", ())),
        junction_regions=tuple(_parse_region(item) for item in payload.get("junction_regions", ())),
        traffic_light_regions=tuple(_parse_region(item) for item in payload.get("traffic_light_regions", ())),
        curve_regions=tuple(_parse_region(item) for item in payload.get("curve_regions", ())),
        lane_ending_regions=tuple(_parse_region(item) for item in payload.get("lane_ending_regions", ())),
        merge_split_regions=tuple(_parse_region(item) for item in payload.get("merge_split_regions", ())),
        notes=tuple(payload.get("notes", ())),
        sampling_events=tuple(_parse_sampling_event(item) for item in payload.get("sampling_events", ())),
        duplicate_group_id=payload.get("duplicate_group_id"),
        similarity_score=None if payload.get("similarity_score") is None else float(payload["similarity_score"]),
        retained_route_id=payload.get("retained_route_id"),
    )


def build_heading_change_diagnostics(route: QualifiedRoute):
    rows = []
    samples = route.sampled_waypoints
    for left, right in zip(samples[:-1], samples[1:]):
        rows.append(
            {
                "sample_a": left.index,
                "sample_b": right.index,
                "distance_m": round(float(right.distance_m) - float(left.distance_m), 3),
                "heading_change_deg": round(float(right.curvature_step_deg), 3),
                "raw_curvature": round(float(right.raw_curvature), 6),
                "smoothed_curvature": round(float(right.smoothed_curvature), 6),
                "road_id": right.road_id,
                "section_id": right.section_id,
                "lane_id": right.lane_id,
            }
        )
    rows.sort(key=lambda row: (-float(row["heading_change_deg"]), -float(row["distance_m"]), row["sample_a"]))
    return tuple(rows)


def _write_samples_csv(path: Path, samples) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "index",
                "distance_m",
                "x",
                "y",
                "z",
                "yaw_deg",
                "sample_spacing_m",
                "road_id",
                "section_id",
                "lane_id",
                "lane_rank",
                "same_direction_lane_count",
                "left_same_direction_lane_count",
                "right_same_direction_lane_count",
                "is_junction",
                "has_traffic_light",
                "curvature_step_deg",
                "raw_curvature",
                "smoothed_curvature",
            ),
        )
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "index": sample.index,
                    "distance_m": sample.distance_m,
                    "x": sample.transform.x,
                    "y": sample.transform.y,
                    "z": sample.transform.z,
                    "yaw_deg": sample.yaw_deg,
                    "sample_spacing_m": sample.sample_spacing_m,
                    "road_id": sample.road_id,
                    "section_id": sample.section_id,
                    "lane_id": sample.lane_id,
                    "lane_rank": sample.lane_rank,
                    "same_direction_lane_count": sample.same_direction_lane_count,
                    "left_same_direction_lane_count": sample.left_same_direction_lane_count,
                    "right_same_direction_lane_count": sample.right_same_direction_lane_count,
                    "is_junction": sample.is_junction,
                    "has_traffic_light": sample.has_traffic_light,
                    "curvature_step_deg": sample.curvature_step_deg,
                    "raw_curvature": sample.raw_curvature,
                    "smoothed_curvature": sample.smoothed_curvature,
                }
            )


def _write_events_csv(path: Path, events) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("code", "severity", "message", "distance_m", "road_id", "section_id", "lane_id"),
        )
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "code": event.code,
                    "severity": event.severity,
                    "message": event.message,
                    "distance_m": event.distance_m,
                    "road_id": event.road_id,
                    "section_id": event.section_id,
                    "lane_id": event.lane_id,
                }
            )


def _write_corridors_csv(path: Path, corridors) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "start_distance_m",
                "end_distance_m",
                "length_m",
                "minimum_lane_count",
                "traffic_light_free",
                "junction_free",
            ),
        )
        writer.writeheader()
        for corridor in corridors:
            writer.writerow(
                {
                    "start_distance_m": corridor.start_distance_m,
                    "end_distance_m": corridor.end_distance_m,
                    "length_m": corridor.length_m,
                    "minimum_lane_count": corridor.minimum_lane_count,
                    "traffic_light_free": corridor.traffic_light_free,
                    "junction_free": corridor.junction_free,
                }
            )


def _write_regions_csv(path: Path, route: QualifiedRoute) -> None:
    rows = []
    for collection_name, regions in (
        ("no_overtake", route.no_overtake_segments),
        ("junction", route.junction_regions),
        ("traffic_light", route.traffic_light_regions),
        ("curve", route.curve_regions),
        ("lane_ending", route.lane_ending_regions),
        ("merge_split", route.merge_split_regions),
    ):
        for region in regions:
            rows.append(
                {
                    "collection": collection_name,
                    "segment_type": region.segment_type,
                    "start_distance_m": region.start_distance_m,
                    "end_distance_m": region.end_distance_m,
                    "length_m": region.length_m,
                    "start_index": region.start_index,
                    "end_index": region.end_index,
                    "note": region.note,
                }
            )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("collection", "segment_type", "start_distance_m", "end_distance_m", "length_m", "start_index", "end_index", "note"),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_topology_events_csv(path: Path, topology_events) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("event_type", "start_distance_m", "end_distance_m", "start_index", "end_index", "road_id", "section_id", "lane_id", "note"),
        )
        writer.writeheader()
        for event in topology_events:
            writer.writerow(
                {
                    "event_type": event.event_type,
                    "start_distance_m": event.start_distance_m,
                    "end_distance_m": event.end_distance_m,
                    "start_index": event.start_index,
                    "end_index": event.end_index,
                    "road_id": event.road_id,
                    "section_id": event.section_id,
                    "lane_id": event.lane_id,
                    "note": event.note,
                }
            )


def _plot_route_overview(path: Path, route: QualifiedRoute) -> None:
    xs = [float(sample.transform.x) for sample in route.sampled_waypoints]
    ys = [float(sample.transform.y) for sample in route.sampled_waypoints]
    if not xs or not ys:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(xs, ys, color="#c8c8c8", linewidth=2.2, label="Planned route")
    _plot_region_collection(ax, route, route.overtaking_corridors, color="#1f77b4", linewidth=3.4, label="Valid corridor")
    _plot_region_collection(ax, route, route.no_overtake_segments, color="#ff7f0e", linewidth=3.0, label="No-overtake")
    _plot_region_collection(ax, route, route.junction_regions, color="#8c564b", linewidth=2.6, label="Junction zone")
    _plot_region_collection(ax, route, route.traffic_light_regions, color="#d62728", linewidth=2.6, label="Traffic-light zone")
    _plot_region_collection(ax, route, route.curve_regions, color="#17becf", linewidth=2.6, label="Curve zone")
    _plot_region_collection(ax, route, route.lane_ending_regions, color="#bcbd22", linewidth=2.6, label="Lane-ending zone")
    _plot_region_collection(ax, route, route.merge_split_regions, color="#9467bd", linewidth=2.6, label="Merge/split zone")
    ax.scatter(xs[0], ys[0], color="green", s=60, label="Start")
    ax.scatter(xs[-1], ys[-1], color="red", s=60, label="Destination")
    ax.set_title(f"{route.route_definition.route_id} ({route.status.value})")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_region_collection(ax, route: QualifiedRoute, segments, *, color: str, linewidth: float, label: str) -> None:
    labelled = False
    for segment in segments:
        if hasattr(segment, "start_index") and hasattr(segment, "end_index"):
            points = _segment_xy_points(route, int(segment.start_index), int(segment.end_index))
        else:
            points = _distance_segment_xy_points(
                route,
                float(getattr(segment, "start_distance_m", 0.0)),
                float(getattr(segment, "end_distance_m", 0.0)),
            )
        if len(points) < 2:
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        ax.plot(xs, ys, color=color, linewidth=linewidth, label=(label if not labelled else None))
        labelled = True


def _segment_xy_points(route: QualifiedRoute, start_index: int, end_index: int):
    start_index = max(0, int(start_index))
    end_index = min(len(route.sampled_waypoints) - 1, int(end_index))
    if start_index > end_index or not route.sampled_waypoints:
        return ()
    return tuple(
        (
            float(sample.transform.x),
            float(sample.transform.y),
        )
        for sample in route.sampled_waypoints[start_index : end_index + 1]
    )


def _distance_segment_xy_points(route: QualifiedRoute, start_distance_m: float, end_distance_m: float):
    points = [
        (
            float(sample.transform.x),
            float(sample.transform.y),
        )
        for sample in route.sampled_waypoints
        if float(start_distance_m) <= float(sample.distance_m) <= float(end_distance_m)
    ]
    if len(points) >= 2:
        return tuple(points)
    boundary_points = []
    for distance_m in (start_distance_m, end_distance_m):
        best = min(
            route.sampled_waypoints,
            key=lambda sample: abs(float(sample.distance_m) - float(distance_m)),
            default=None,
        )
        if best is None:
            continue
        boundary_points.append((float(best.transform.x), float(best.transform.y)))
    return tuple(boundary_points)


def _plot_route_curvature(path: Path, route: QualifiedRoute) -> None:
    distances = [float(sample.distance_m) for sample in route.sampled_waypoints]
    raw_values = [float(sample.raw_curvature) for sample in route.sampled_waypoints]
    smooth_values = [float(sample.smoothed_curvature) for sample in route.sampled_waypoints]
    if not distances:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(distances, raw_values, color="#999999", linewidth=1.2, label="Raw curvature")
    ax.plot(distances, smooth_values, color="#d62728", linewidth=2.0, label="Smoothed curvature")
    ax.set_title(f"Curvature profile: {route.route_definition.route_id}")
    ax.set_xlabel("Distance along route [m]")
    ax.set_ylabel("Curvature [deg/m]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_lane_rank(path: Path, route: QualifiedRoute) -> None:
    distances = [float(sample.distance_m) for sample in route.sampled_waypoints]
    lane_ranks = [float(sample.lane_rank if sample.lane_rank is not None else -1) for sample in route.sampled_waypoints]
    lane_counts = [float(sample.same_direction_lane_count) for sample in route.sampled_waypoints]
    if not distances:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(distances, lane_ranks, where="post", color="#2ca02c", linewidth=2.0, label="Lane rank")
    ax.plot(distances, lane_counts, color="#9467bd", linewidth=1.4, label="Same-direction lane count")
    ax.set_title(f"Lane topology: {route.route_definition.route_id}")
    ax.set_xlabel("Distance along route [m]")
    ax.set_ylabel("Lane metric")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _parse_route_definition(payload) -> RouteDefinition:
    return RouteDefinition(
        route_id=str(payload["route_id"]),
        map_name=str(payload["map_name"]),
        start_transform=_parse_transform(payload["start_transform"]),
        destination_transform=_parse_transform(payload["destination_transform"]),
    )


def _parse_transform(payload) -> TransformSpec:
    return TransformSpec(
        x=float(payload["x"]),
        y=float(payload["y"]),
        z=float(payload["z"]),
        pitch=float(payload.get("pitch", 0.0)),
        yaw=float(payload.get("yaw", 0.0)),
        roll=float(payload.get("roll", 0.0)),
    )


def _parse_issue(payload) -> RouteValidationIssue:
    return RouteValidationIssue(
        code=str(payload["code"]),
        severity=str(payload["severity"]),
        message=str(payload["message"]),
        distance_m=None if payload.get("distance_m") is None else float(payload["distance_m"]),
    )


def _parse_metrics(payload) -> RouteValidationMetrics:
    return RouteValidationMetrics(
        route_length_m=float(payload["route_length_m"]),
        sampled_waypoint_count=int(payload["sampled_waypoint_count"]),
        route_reachable=bool(payload["route_reachable"]),
        destination_valid=bool(payload["destination_valid"]),
        reproducible=bool(payload["reproducible"]),
        road_type=str(payload["road_type"]),
        start_lane_rank=None if payload.get("start_lane_rank") is None else int(payload["start_lane_rank"]),
        rightmost_lane_start=bool(payload["rightmost_lane_start"]),
        left_lane_available=bool(payload["left_lane_available"]),
        left_same_direction_lanes_at_start=int(payload["left_same_direction_lanes_at_start"]),
        lane_direction_consistent=bool(payload["lane_direction_consistent"]),
        lane_rank_continuous=bool(payload["lane_rank_continuous"]),
        lane_disappearance_count=int(payload["lane_disappearance_count"]),
        lane_reduction_count=int(payload["lane_reduction_count"]),
        merge_count=int(payload["merge_count"]),
        split_count=int(payload["split_count"]),
        first_junction_distance_m=None if payload.get("first_junction_distance_m") is None else float(payload["first_junction_distance_m"]),
        junction_count=int(payload["junction_count"]),
        first_traffic_light_distance_m=None if payload.get("first_traffic_light_distance_m") is None else float(payload["first_traffic_light_distance_m"]),
        traffic_light_count=int(payload["traffic_light_count"]),
        tail_after_last_corridor_m=float(payload.get("tail_after_last_corridor_m", 0.0)),
        overtaking_corridor_count=int(payload["overtaking_corridor_count"]),
        longest_overtaking_corridor_m=float(payload["longest_overtaking_corridor_m"]),
        total_overtaking_corridor_m=float(payload["total_overtaking_corridor_m"]),
        curvature_total_abs_deg=float(payload["curvature_total_abs_deg"]),
        curvature_max_step_deg=float(payload["curvature_max_step_deg"]),
        spawn_quality_score=float(payload["spawn_quality_score"]),
        scenario_spawn_quality_score=float(payload["scenario_spawn_quality_score"]),
        traffic_spawn_quality_score=float(payload["traffic_spawn_quality_score"]),
        expected_tactical_difficulty=float(payload["expected_tactical_difficulty"]),
        original_route_point_count=int(payload["original_route_point_count"]),
        densified_route_point_count=int(payload["densified_route_point_count"]),
        average_sample_spacing_m=float(payload["average_sample_spacing_m"]),
        maximum_sample_spacing_m=float(payload["maximum_sample_spacing_m"]),
        minimum_sample_spacing_m=float(payload["minimum_sample_spacing_m"]),
        long_edge_count=int(payload["long_edge_count"]),
        densification_failures=int(payload["densification_failures"]),
        sampling_quality_status=RouteSamplingQualityStatus(payload["sampling_quality_status"]),
        curvature_raw_max=float(payload["curvature_raw_max"]),
        curvature_smoothed_max=float(payload["curvature_smoothed_max"]),
        curvature_mean=float(payload["curvature_mean"]),
        curvature_p95=float(payload["curvature_p95"]),
        straight_route_percentage=float(payload["straight_route_percentage"]),
        gentle_route_percentage=float(payload["gentle_route_percentage"]),
        moderate_route_percentage=float(payload["moderate_route_percentage"]),
        sharp_route_percentage=float(payload["sharp_route_percentage"]),
    )


def _parse_sample(payload) -> RouteWaypointSample:
    return RouteWaypointSample(
        index=int(payload["index"]),
        distance_m=float(payload["distance_m"]),
        transform=_parse_transform(payload["transform"]),
        road_id=None if payload.get("road_id") is None else int(payload["road_id"]),
        section_id=None if payload.get("section_id") is None else int(payload["section_id"]),
        lane_id=None if payload.get("lane_id") is None else int(payload["lane_id"]),
        lane_rank=None if payload.get("lane_rank") is None else int(payload["lane_rank"]),
        same_direction_lane_count=int(payload["same_direction_lane_count"]),
        left_same_direction_lane_count=int(payload["left_same_direction_lane_count"]),
        right_same_direction_lane_count=int(payload["right_same_direction_lane_count"]),
        is_junction=bool(payload["is_junction"]),
        has_traffic_light=bool(payload["has_traffic_light"]),
        yaw_deg=float(payload.get("yaw_deg", 0.0)),
        sample_spacing_m=float(payload.get("sample_spacing_m", 0.0)),
        curvature_step_deg=float(payload.get("curvature_step_deg", 0.0)),
        raw_curvature=float(payload.get("raw_curvature", 0.0)),
        smoothed_curvature=float(payload.get("smoothed_curvature", 0.0)),
    )


def _parse_corridor(payload) -> OvertakingCorridorSegment:
    return OvertakingCorridorSegment(
        start_distance_m=float(payload["start_distance_m"]),
        end_distance_m=float(payload["end_distance_m"]),
        length_m=float(payload["length_m"]),
        minimum_lane_count=int(payload["minimum_lane_count"]),
        traffic_light_free=bool(payload["traffic_light_free"]),
        junction_free=bool(payload["junction_free"]),
    )


def _parse_sampling_event(payload) -> RouteSamplingEvent:
    return RouteSamplingEvent(
        code=str(payload["code"]),
        severity=str(payload["severity"]),
        message=str(payload["message"]),
        distance_m=None if payload.get("distance_m") is None else float(payload["distance_m"]),
        road_id=None if payload.get("road_id") is None else int(payload["road_id"]),
        section_id=None if payload.get("section_id") is None else int(payload["section_id"]),
        lane_id=None if payload.get("lane_id") is None else int(payload["lane_id"]),
        sample_index=None if payload.get("sample_index") is None else int(payload["sample_index"]),
        expected_continuation=payload.get("expected_continuation"),
        selected_continuation=payload.get("selected_continuation"),
        heading_delta_deg=None if payload.get("heading_delta_deg") is None else float(payload["heading_delta_deg"]),
    )


def _parse_optional_difficulty(value):
    if value in {None, ""}:
        return None
    try:
        return RouteDifficulty(value)
    except ValueError:
        return None


def _parse_optional_usage(value):
    if value in {None, ""}:
        return None
    try:
        return RouteUsageCategory(value)
    except ValueError:
        return None


def _parse_optional_primary_failure(value):
    if value in {None, ""}:
        return None
    try:
        return RoutePrimaryFailure(value)
    except ValueError:
        return None


def _parse_region(payload) -> RouteRegionSegment:
    return RouteRegionSegment(
        segment_type=str(payload["segment_type"]),
        start_distance_m=float(payload["start_distance_m"]),
        end_distance_m=float(payload["end_distance_m"]),
        length_m=float(payload["length_m"]),
        start_index=int(payload["start_index"]),
        end_index=int(payload["end_index"]),
        note=str(payload.get("note", "")),
    )


def _parse_topology_event(payload) -> RouteTopologyEvent:
    return RouteTopologyEvent(
        event_type=str(payload["event_type"]),
        start_distance_m=float(payload["start_distance_m"]),
        end_distance_m=float(payload["end_distance_m"]),
        start_index=int(payload["start_index"]),
        end_index=int(payload["end_index"]),
        road_id=None if payload.get("road_id") is None else int(payload["road_id"]),
        section_id=None if payload.get("section_id") is None else int(payload["section_id"]),
        lane_id=None if payload.get("lane_id") is None else int(payload["lane_id"]),
        note=str(payload.get("note", "")),
    )
