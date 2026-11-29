"""Create longer route variants without modifying the reviewed route bank.

The tool extends each selected route by moving the destination farther forward
from the existing destination waypoint, then revalidates the new route with the
standard Phase 3 validator. Outputs are written to a separate route-bank root so
the canonical reviewed bank remains untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import RouteDefinition, RouteUsageCategory, RouteValidationConfig, TransformSpec  # noqa: E402
from environment.settings import map_names_match  # noqa: E402
from routing import validate_reference_route, write_route_artifacts  # noqa: E402
from scenarios.config import load_reviewed_route_bank, route_lookup  # noqa: E402

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


DEFAULT_SOURCE_BANK = ROOT / "artifacts" / "route_bank" / "town04_reviewed_v1"
DEFAULT_OUTPUT_BANK = ROOT / "artifacts" / "route_bank" / "town04_extended_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create route variants with farther same-road destinations.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--map", default="Town04")
    parser.add_argument("--source-bank-root", default=str(DEFAULT_SOURCE_BANK))
    parser.add_argument("--output-bank-root", default=str(DEFAULT_OUTPUT_BANK))
    parser.add_argument("--route-ids", default="town04_candidate_006")
    parser.add_argument("--suffix", default="_long")
    parser.add_argument("--extra-distance-m", type=float, default=350.0)
    parser.add_argument("--step-m", type=float, default=2.5)
    parser.add_argument("--sampling-resolution-m", type=float, default=5.0)
    parser.add_argument("--sampling-interval-m", type=float, default=2.5)
    parser.add_argument("--min-route-length-m", type=float, default=120.0)
    parser.add_argument("--min-overtaking-corridor-m", type=float, default=80.0)
    parser.add_argument(
        "--preserve-road-id",
        action="store_true",
        help="Stop extension before the destination waypoint leaves the original road id.",
    )
    return parser.parse_args()


def main() -> int:
    if carla is None:
        raise RuntimeError("CARLA Python API is required.")
    args = parse_args()

    route_ids = tuple(item.strip() for item in str(args.route_ids).split(",") if item.strip())
    if not route_ids:
        raise RuntimeError("No route IDs supplied.")

    client = carla.Client(args.host, int(args.port))
    client.set_timeout(float(args.timeout_seconds))
    world = client.get_world()
    if args.map and not map_names_match(world.get_map().name, args.map):
        world = client.load_world(args.map)
    world_map = world.get_map()

    source_bank = load_reviewed_route_bank(Path(args.source_bank_root))
    routes_by_id = route_lookup(source_bank)
    output_root = Path(args.output_bank_root)
    output_root.mkdir(parents=True, exist_ok=True)

    config = RouteValidationConfig(
        sampling_resolution_m=float(args.sampling_resolution_m),
        edge_sampling_interval_m=float(args.sampling_interval_m),
        min_route_length_m=float(args.min_route_length_m),
        min_overtaking_corridor_m=float(args.min_overtaking_corridor_m),
    )

    rows: list[dict[str, object]] = []
    accepted_count = 0
    for route_id in route_ids:
        if route_id not in routes_by_id:
            rows.append({"source_route_id": route_id, "status": "SOURCE_ROUTE_NOT_FOUND"})
            continue
        source = routes_by_id[route_id]
        new_route_id = f"{route_id}{args.suffix}"
        extended_destination, extension_m, extension_note = _extend_destination(
            world_map,
            source.route_definition.destination_transform,
            extra_distance_m=float(args.extra_distance_m),
            step_m=float(args.step_m),
            preserve_road_id=bool(args.preserve_road_id),
        )
        route_definition = RouteDefinition(
            route_id=new_route_id,
            map_name=source.route_definition.map_name,
            start_transform=source.route_definition.start_transform,
            destination_transform=extended_destination,
        )
        result = validate_reference_route(
            world_map,
            route_definition,
            config=config,
            usage_category=source.usage_category or RouteUsageCategory.DEVELOPMENT,
        )
        difficulty = (
            result.difficulty.value.lower()
            if result.difficulty is not None
            else "unassigned"
        )
        route_dir = output_root / "qualified" / difficulty / new_route_id
        write_route_artifacts(result, route_dir)
        if result.status.value == "ACCEPTED":
            accepted_count += 1
        rows.append(
            {
                "source_route_id": route_id,
                "new_route_id": new_route_id,
                "source_length_m": round(float(source.metrics.route_length_m), 3),
                "requested_extra_m": round(float(args.extra_distance_m), 3),
                "actual_destination_extension_m": round(float(extension_m), 3),
                "new_length_m": round(float(result.metrics.route_length_m), 3),
                "status": result.status.value,
                "difficulty": result.difficulty.value if result.difficulty is not None else "",
                "road_type": result.metrics.road_type,
                "start_road_id": result.sampled_waypoints[0].road_id if result.sampled_waypoints else "",
                "end_road_id": result.sampled_waypoints[-1].road_id if result.sampled_waypoints else "",
                "same_direction_lane_count_start": (
                    result.sampled_waypoints[0].same_direction_lane_count if result.sampled_waypoints else ""
                ),
                "longest_overtaking_corridor_m": round(float(result.metrics.longest_overtaking_corridor_m), 3),
                "extension_note": extension_note,
                "artifact_dir": str(route_dir),
            }
        )

    _write_manifest(output_root, source_bank, rows, accepted_count=accepted_count)
    _write_csv(output_root / "extended_route_variants.csv", rows)
    print(f"[DONE] wrote extended bank: {output_root}")
    print(f"[DONE] report: {output_root / 'extended_route_variants.csv'}")
    for row in rows:
        print(
            "[ROUTE] "
            f"{row.get('source_route_id')} -> {row.get('new_route_id')} "
            f"status={row.get('status')} "
            f"length={row.get('source_length_m')}m->{row.get('new_length_m')}m "
            f"artifact={row.get('artifact_dir')}"
        )
    return 0 if rows and all(row.get("status") == "ACCEPTED" for row in rows) else 1


def _extend_destination(
    world_map,
    destination: TransformSpec,
    *,
    extra_distance_m: float,
    step_m: float,
    preserve_road_id: bool,
) -> tuple[TransformSpec, float, str]:
    start_location = carla.Location(x=float(destination.x), y=float(destination.y), z=float(destination.z))
    waypoint = world_map.get_waypoint(
        start_location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if waypoint is None:
        return destination, 0.0, "destination_waypoint_not_found"

    original_road_id = int(getattr(waypoint, "road_id", 0))
    original_lane_id = int(getattr(waypoint, "lane_id", 0))
    current = waypoint
    travelled = 0.0
    note = "requested_extension_reached"
    step_m = max(float(step_m), 0.5)
    while travelled + 1e-6 < float(extra_distance_m):
        candidates = list(current.next(step_m))
        if not candidates:
            note = "no_forward_waypoint"
            break
        same_lane = [
            candidate
            for candidate in candidates
            if int(getattr(candidate, "lane_id", 0)) == original_lane_id
        ]
        same_road = [
            candidate
            for candidate in same_lane
            if int(getattr(candidate, "road_id", 0)) == original_road_id
        ]
        if preserve_road_id and not same_road:
            note = "left_original_road_id"
            break
        selected = (same_road or same_lane or candidates)[0]
        current = selected
        travelled += step_m
    return _transform_to_spec(current.transform), travelled, note


def _transform_to_spec(transform) -> TransformSpec:
    location = transform.location
    rotation = transform.rotation
    return TransformSpec(
        x=float(location.x),
        y=float(location.y),
        z=float(location.z),
        pitch=float(rotation.pitch),
        yaw=float(rotation.yaw),
        roll=float(rotation.roll),
    )


def _write_manifest(output_root: Path, source_bank, rows: list[dict[str, object]], *, accepted_count: int) -> None:
    manifest = {
        "review_version": "town04-extended-v1",
        "source_bank": source_bank.route_bank_path,
        "source_review_version": source_bank.review_version,
        "accepted_route_count": int(accepted_count),
        "generated_route_count": len(rows),
        "route_ids": [row.get("new_route_id") for row in rows if row.get("new_route_id")],
        "notes": [
            "Extended variants are generated artifacts for experiments.",
            "Canonical reviewed route bank is not modified.",
        ],
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
