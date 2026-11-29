"""Create shortened local route-bank variants from existing route artifacts.

This intentionally edits/copies the existing JSON/CSV artifacts directly so it
does not require optional plotting dependencies during quick CARLA workflow work.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


REGION_KEYS = (
    "no_overtake_segments",
    "junction_regions",
    "traffic_light_regions",
    "curve_regions",
    "lane_ending_regions",
    "merge_split_regions",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shorten selected route artifacts to a target length.")
    parser.add_argument("--route-bank-root", required=True)
    parser.add_argument("--target-length-m", type=float, default=1000.0)
    parser.add_argument(
        "--route",
        action="append",
        default=[],
        help="Route mapping as source_id:new_id. If new_id is omitted, source_id is overwritten.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.route_bank_root)
    updates = []
    for mapping in args.route:
        source_id, new_id = _parse_mapping(mapping)
        source_dir = _find_route_dir(root, source_id)
        payload = _read_json(source_dir / "route_validation.json")
        samples = list(payload.get("sampled_waypoints") or [])
        if not samples:
            raise RuntimeError(f"Route {source_id!r} has no sampled_waypoints in route_validation.json.")
        target_index = min(
            range(len(samples)),
            key=lambda index: abs(float(samples[index]["distance_m"]) - float(args.target_length_m)),
        )
        kept_samples = samples[: target_index + 1]
        for index, sample in enumerate(kept_samples):
            sample["index"] = index
        final_sample = kept_samples[-1]
        final_length = float(final_sample["distance_m"])
        difficulty = str(payload.get("difficulty") or "MEDIUM").lower()
        output_dir = root / "qualified" / difficulty / new_id
        copy_source_dir = source_dir
        temporary_source_dir = None
        if source_dir.resolve() == output_dir.resolve():
            temporary_source_dir = output_dir.with_name(f"{output_dir.name}__shorten_tmp")
            if temporary_source_dir.exists():
                shutil.rmtree(temporary_source_dir)
            shutil.copytree(source_dir, temporary_source_dir)
            copy_source_dir = temporary_source_dir
        if output_dir.exists():
            shutil.rmtree(output_dir)
        shutil.copytree(copy_source_dir, output_dir)
        if temporary_source_dir is not None and temporary_source_dir.exists():
            shutil.rmtree(temporary_source_dir)
        _rewrite_route_definition(output_dir / "route_definition.json", new_id, final_sample["transform"])
        _rewrite_route_validation(output_dir / "route_validation.json", new_id, kept_samples, final_length)
        _rewrite_samples_csv(output_dir / "route_samples.csv", final_length)
        _rewrite_distance_csv(output_dir / "route_events.csv", final_length)
        _rewrite_distance_csv(output_dir / "route_corridors.csv", final_length)
        _rewrite_distance_csv(output_dir / "route_regions.csv", final_length)
        _rewrite_distance_csv(output_dir / "route_topology_events.csv", final_length)
        update = {
            "route_id": new_id,
            "difficulty": difficulty.upper(),
            "length_m": round(final_length, 3),
            "source_bank": root.name,
            "length_note": (
                f"Shortened local variant of {source_id} ending at nearest sampled "
                f"{final_length:.3f} m waypoint."
            ),
        }
        updates.append(update)
        print(f"[ROUTE_SHORTENED] {source_id} -> {new_id} length={final_length:.3f}m dir={output_dir}")
    _update_bank_indexes(root, updates)
    return 0


def _parse_mapping(value: str) -> tuple[str, str]:
    parts = [item.strip() for item in str(value).split(":", 1)]
    if not parts[0]:
        raise ValueError("Route source id must not be empty.")
    if len(parts) == 1 or not parts[1]:
        return parts[0], parts[0]
    return parts[0], parts[1]


def _find_route_dir(root: Path, route_id: str) -> Path:
    matches = sorted(root.glob(f"qualified/*/{route_id}"))
    if not matches:
        raise FileNotFoundError(f"Route {route_id!r} not found in {root}")
    return matches[0]


def _rewrite_route_definition(path: Path, route_id: str, destination_transform: dict[str, object]) -> None:
    payload = _read_json(path)
    payload["route_id"] = route_id
    payload["destination_transform"] = _compact_transform(destination_transform)
    _write_json(path, payload)


def _rewrite_route_validation(path: Path, route_id: str, samples: list[dict[str, object]], final_length: float) -> None:
    payload = _read_json(path)
    payload["sampled_waypoints"] = samples
    payload.setdefault("route_definition", {})["route_id"] = route_id
    payload["route_definition"]["destination_transform"] = _compact_transform(samples[-1]["transform"])
    metrics = payload.setdefault("metrics", {})
    metrics["route_length_m"] = round(final_length, 3)
    metrics["sampled_waypoint_count"] = len(samples)
    metrics["first_junction_distance_m"] = _first_region_start(payload.get("junction_regions") or [], final_length)
    metrics["junction_count"] = len(_clip_regions(payload.get("junction_regions") or [], final_length))
    metrics["first_traffic_light_distance_m"] = _first_region_start(payload.get("traffic_light_regions") or [], final_length)
    metrics["traffic_light_count"] = len(_clip_regions(payload.get("traffic_light_regions") or [], final_length))
    metrics["overtaking_corridor_count"] = len(_clip_regions(payload.get("overtaking_corridors") or [], final_length))
    metrics["longest_overtaking_corridor_m"] = max(
        (float(item.get("length_m", 0.0) or 0.0) for item in _clip_regions(payload.get("overtaking_corridors") or [], final_length)),
        default=0.0,
    )
    metrics["total_overtaking_corridor_m"] = round(
        sum(float(item.get("length_m", 0.0) or 0.0) for item in _clip_regions(payload.get("overtaking_corridors") or [], final_length)),
        3,
    )
    for key in REGION_KEYS + ("overtaking_corridors",):
        payload[key] = _clip_regions(payload.get(key) or [], final_length)
    payload["topology_events"] = _clip_events(payload.get("topology_events") or [], final_length)
    payload["sampling_events"] = [
        item for item in payload.get("sampling_events") or [] if item.get("distance_m") is None or float(item["distance_m"]) <= final_length
    ]
    notes = list(payload.get("notes") or [])
    notes.append(f"Shortened local artifact to {final_length:.3f} m for manual campaign speed.")
    payload["notes"] = notes
    _write_json(path, payload)


def _rewrite_samples_csv(path: Path, final_length: float) -> None:
    rows = _read_csv(path)
    kept = [row for row in rows if _distance(row) <= final_length]
    for index, row in enumerate(kept):
        row["index"] = str(index)
    _write_csv(path, kept)


def _rewrite_distance_csv(path: Path, final_length: float) -> None:
    if not path.exists():
        return
    rows = _read_csv(path)
    kept = []
    for row in rows:
        start = _field_float(row, "start_distance_m", default=_field_float(row, "distance_m", default=0.0))
        if start > final_length:
            continue
        if "end_distance_m" in row and row["end_distance_m"] not in ("", None):
            end = min(_field_float(row, "end_distance_m", default=start), final_length)
            row["end_distance_m"] = f"{end:.3f}"
            if "length_m" in row:
                row["length_m"] = f"{max(0.0, end - start):.3f}"
        kept.append(row)
    _write_csv(path, kept)


def _compact_transform(value: dict[str, object]) -> dict[str, float]:
    return {
        "x": float(value.get("x", 0.0)),
        "y": float(value.get("y", 0.0)),
        "z": float(value.get("z", 0.0)),
        "pitch": float(value.get("pitch", 0.0)),
        "yaw": float(value.get("yaw", value.get("yaw_deg", 0.0))),
        "roll": float(value.get("roll", 0.0)),
    }


def _clip_regions(regions: list[dict[str, object]], final_length: float) -> list[dict[str, object]]:
    clipped = []
    for region in regions:
        start = float(region.get("start_distance_m", 0.0) or 0.0)
        if start > final_length:
            continue
        copied = dict(region)
        end = min(float(copied.get("end_distance_m", start) or start), final_length)
        copied["end_distance_m"] = round(end, 3)
        copied["length_m"] = round(max(0.0, end - start), 3)
        clipped.append(copied)
    return clipped


def _clip_events(events: list[dict[str, object]], final_length: float) -> list[dict[str, object]]:
    return [event for event in events if float(event.get("start_distance_m", event.get("distance_m", 0.0)) or 0.0) <= final_length]


def _first_region_start(regions: list[dict[str, object]], final_length: float):
    starts = [float(region.get("start_distance_m", 0.0) or 0.0) for region in regions if float(region.get("start_distance_m", 0.0) or 0.0) <= final_length]
    return None if not starts else min(starts)


def _update_bank_indexes(root: Path, updates: list[dict[str, object]]) -> None:
    if not updates:
        return
    manifest_path = root / "manifest.json"
    manifest = _read_json(manifest_path)
    route_ids = {str(route_id): {"route_id": str(route_id)} for route_id in manifest.get("accepted_route_ids", [])}
    route_ids.update({str(update["route_id"]): {"route_id": str(update["route_id"])} for update in updates})
    manifest["accepted_route_ids"] = sorted(route_ids)
    manifest["routes"] = _merge_by_id(manifest.get("routes", []), updates)
    manifest["route_count"] = len(manifest["accepted_route_ids"])
    _write_json(manifest_path, manifest)

    json_path = root / "selected_routes_over1000.json"
    if json_path.exists():
        _write_json(json_path, _merge_by_id(_read_json(json_path), updates))

    csv_path = root / "selected_routes_over1000.csv"
    if csv_path.exists():
        _write_csv(csv_path, _merge_by_id(_read_csv(csv_path), updates))


def _merge_by_id(existing: list[dict[str, object]], updates: list[dict[str, object]]) -> list[dict[str, object]]:
    merged = {str(item["route_id"]): dict(item) for item in existing}
    for item in updates:
        merged[str(item["route_id"])] = dict(item)
    return [merged[key] for key in sorted(merged)]


def _distance(row: dict[str, object]) -> float:
    return _field_float(row, "distance_m", default=0.0)


def _field_float(row: dict[str, object], key: str, *, default: float) -> float:
    value = row.get(key)
    if value in ("", None):
        return default
    return float(value)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
