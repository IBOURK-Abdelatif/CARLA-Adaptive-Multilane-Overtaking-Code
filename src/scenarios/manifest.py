"""Manifest, artifact, and visualization helpers for Phase 4 scenarios."""
from __future__ import annotations

import csv
from pathlib import Path

from environment.reports import to_serializable, utc_timestamp, write_json

from contracts import (
    QualifiedRoute,
    ScenarioActorSpec,
    ScenarioConfig,
    ScenarioDefinition,
    ScenarioManifest,
    ScenarioResultState,
    ScenarioRunSummary,
    ScenarioValidationResult,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_background_payload(
    *,
    profile_name: str,
    requested_vehicle_count: int,
    spawned_vehicle_count: int = 0,
    moving_vehicle_count: int = 0,
    stopped_vehicle_count: int = 0,
    wrong_direction_count: int = 0,
    stuck_vehicle_count: int = 0,
    actor_ids: tuple[int, ...] = (),
    notes: tuple[str, ...] = (),
) -> dict[str, object]:
    return {
        "profile_name": str(profile_name).upper(),
        "requested_vehicle_count": int(requested_vehicle_count),
        "spawned_vehicle_count": int(spawned_vehicle_count),
        "moving_vehicle_count": int(moving_vehicle_count),
        "stopped_vehicle_count": int(stopped_vehicle_count),
        "wrong_direction_count": int(wrong_direction_count),
        "stuck_vehicle_count": int(stuck_vehicle_count),
        "actor_ids": tuple(int(actor_id) for actor_id in actor_ids),
        "notes": tuple(notes),
    }


def build_scenario_manifest(
    definition: ScenarioDefinition,
    *,
    route_bank_version: str,
    scenario_status: ScenarioResultState,
    validation_result: ScenarioValidationResult,
    background_payload: dict[str, object],
    retry_count: int,
    invalid_reasons: tuple[str, ...] = (),
    created_at_utc: str | None = None,
    carla_client_version: str | None = None,
    carla_server_version: str | None = None,
) -> ScenarioManifest:
    initial_gaps = {
        "ego_to_lead_m": round(
            float(definition.lead_actor.spawn_spec.route_distance_m)
            - float(definition.ego_actor.spawn_spec.route_distance_m),
            3,
        ),
        "passing_lane_front_gap_m": _optional_gap(definition, label="PASSING_LANE_FRONT"),
        "passing_lane_rear_gap_m": _optional_gap(definition, label="PASSING_LANE_REAR", ego_reference=True),
    }
    target_speeds = {
        actor.role.value: actor.desired_speed_kmh
        for actor in definition.controlled_actors
    }
    behavior_profiles = {
        actor.role.value: actor.motion_profile.value
        for actor in definition.controlled_actors
    }
    return ScenarioManifest(
        scenario_id=definition.scenario_id,
        scenario_level=definition.scenario_level,
        scenario_status=scenario_status,
        map_name=definition.map_name,
        route_bank_version=str(route_bank_version),
        route_id=definition.route_id,
        manual_route_difficulty=definition.manual_route_difficulty,
        corridor_id=definition.corridor_id,
        master_seed=definition.master_seed,
        sub_seeds=definition.sub_seeds,
        weather={
            "category": definition.weather_category,
            "parameters": dict(definition.weather_parameters),
        },
        ego_actor=definition.ego_actor,
        lead_actor=definition.lead_actor,
        controlled_actors=definition.controlled_actors,
        background_traffic=background_payload,
        initial_gaps=initial_gaps,
        target_speeds=target_speeds,
        behavior_profiles=behavior_profiles,
        validation_results=validation_result,
        invalid_reasons=tuple(invalid_reasons),
        retry_count=int(retry_count),
        created_at_utc=created_at_utc or utc_timestamp(),
        carla_client_version=carla_client_version,
        carla_server_version=carla_server_version,
    )


def write_scenario_artifacts(
    *,
    output_dir: str | Path,
    scenario_config: ScenarioConfig,
    route: QualifiedRoute,
    definition: ScenarioDefinition,
    manifest: ScenarioManifest,
    validation_result: ScenarioValidationResult,
    scenario_summary: ScenarioRunSummary | dict[str, object],
    attempt_records: tuple[dict, ...] = (),
    actor_inventory_rows: tuple[dict, ...] = (),
    controlled_actor_state_rows: tuple[dict, ...] = (),
    background_health_rows: tuple[dict, ...] = (),
    spawn_geometry_rows: tuple[dict, ...] = (),
    scenario_event_rows: tuple[dict, ...] = (),
    background_payload: dict[str, object] | None = None,
    log_lines: tuple[str, ...] = (),
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_paths = {
        "scenario_manifest_json": str(output_dir / "scenario_manifest.json"),
        "scenario_config_json": str(output_dir / "scenario_config.json"),
        "scenario_validation_json": str(output_dir / "scenario_validation.json"),
        "actor_inventory_csv": str(output_dir / "actor_inventory.csv"),
        "controlled_actor_states_csv": str(output_dir / "controlled_actor_states.csv"),
        "background_traffic_health_csv": str(output_dir / "background_traffic_health.csv"),
        "spawn_geometry_csv": str(output_dir / "spawn_geometry.csv"),
        "scenario_events_csv": str(output_dir / "scenario_events.csv"),
        "scenario_summary_json": str(output_dir / "scenario_summary.json"),
        "scenario_overview_png": str(output_dir / "scenario_overview.png"),
        "logs_txt": str(output_dir / "logs.txt"),
    }

    write_json(output_dir / "scenario_manifest.json", manifest)
    write_json(output_dir / "scenario_config.json", scenario_config)
    write_json(output_dir / "scenario_validation.json", validation_result)
    write_json(
        output_dir / "scenario_summary.json",
        {
            **to_serializable(scenario_summary),
            "background_payload": to_serializable(background_payload or {}),
        },
    )
    write_json(output_dir / "attempt_records.json", attempt_records)

    _write_csv(
        output_dir / "actor_inventory.csv",
        actor_inventory_rows or planned_actor_inventory_rows(definition),
    )
    _write_csv(
        output_dir / "controlled_actor_states.csv",
        controlled_actor_state_rows or planned_actor_state_rows(definition),
    )
    _write_csv(
        output_dir / "background_traffic_health.csv",
        background_health_rows,
        headers=(
            "t_s",
            "requested_vehicle_count",
            "spawned_vehicle_count",
            "moving_vehicle_count",
            "stopped_vehicle_count",
            "wrong_direction_count",
            "stuck_vehicle_count",
            "cleanup_succeeded",
            "notes",
        ),
    )
    _write_csv(
        output_dir / "spawn_geometry.csv",
        spawn_geometry_rows or planned_spawn_geometry_rows(definition),
    )
    _write_csv(
        output_dir / "scenario_events.csv",
        scenario_event_rows,
        headers=(
            "t_s",
            "event_type",
            "actor_role",
            "actor_id",
            "value",
            "detail",
        ),
    )
    _write_logs(output_dir / "logs.txt", log_lines)
    _plot_scenario_overview(output_dir / "scenario_overview.png", route, definition, manifest)
    _write_invalid_attempts(output_dir, attempt_records)
    return artifact_paths


def planned_actor_inventory_rows(definition: ScenarioDefinition) -> tuple[dict, ...]:
    rows = []
    for actor in definition.controlled_actors:
        rows.append(
            {
                "actor_category": actor.actor_category.value,
                "actor_role": actor.role.value,
                "actor_label": actor.actor_label,
                "blueprint_id": actor.blueprint_id,
                "lane_id": actor.spawn_spec.lane_id,
                "lane_rank": actor.spawn_spec.target_lane_rank,
                "road_id": actor.spawn_spec.road_id,
                "section_id": actor.spawn_spec.section_id,
                "route_distance_m": round(float(actor.spawn_spec.route_distance_m), 3),
                "initial_speed_kmh": round(float(actor.initial_speed_kmh), 3),
                "desired_speed_kmh": None if actor.desired_speed_kmh is None else round(float(actor.desired_speed_kmh), 3),
                "motion_profile": actor.motion_profile.value,
            }
        )
    return tuple(rows)


def planned_actor_state_rows(definition: ScenarioDefinition) -> tuple[dict, ...]:
    rows = []
    for actor in definition.controlled_actors:
        rows.append(
            {
                "t_s": 0.0,
                "actor_role": actor.role.value,
                "actor_label": actor.actor_label,
                "planned": True,
                "route_distance_m": round(float(actor.spawn_spec.route_distance_m), 3),
                "lane_id": actor.spawn_spec.lane_id,
                "lane_rank": actor.spawn_spec.target_lane_rank,
                "x": round(float(actor.spawn_spec.transform.x), 3),
                "y": round(float(actor.spawn_spec.transform.y), 3),
                "z": round(float(actor.spawn_spec.transform.z), 3),
                "speed_kmh": round(float(actor.initial_speed_kmh), 3),
                "motion_profile": actor.motion_profile.value,
            }
        )
    return tuple(rows)


def planned_spawn_geometry_rows(definition: ScenarioDefinition) -> tuple[dict, ...]:
    rows = []
    ego_distance = float(definition.ego_actor.spawn_spec.route_distance_m)
    for actor in definition.controlled_actors:
        rows.append(
            {
                "actor_role": actor.role.value,
                "actor_label": actor.actor_label,
                "route_distance_m": round(float(actor.spawn_spec.route_distance_m), 3),
                "distance_from_ego_m": round(float(actor.spawn_spec.route_distance_m) - ego_distance, 3),
                "road_id": actor.spawn_spec.road_id,
                "section_id": actor.spawn_spec.section_id,
                "lane_id": actor.spawn_spec.lane_id,
                "base_lane_rank": actor.spawn_spec.base_lane_rank,
                "target_lane_rank": actor.spawn_spec.target_lane_rank,
                "x": round(float(actor.spawn_spec.transform.x), 3),
                "y": round(float(actor.spawn_spec.transform.y), 3),
                "z": round(float(actor.spawn_spec.transform.z), 3),
            }
        )
    return tuple(rows)


def _write_csv(path: Path, rows: tuple[dict, ...], headers: tuple[str, ...] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if headers is None:
        first_row = rows[0] if rows else {}
        headers = tuple(first_row.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(headers))
        writer.writeheader()
        for row in rows:
            writer.writerow({header: _csv_scalar(row.get(header)) for header in headers})


def _write_logs(path: Path, log_lines: tuple[str, ...]) -> None:
    path.write_text("\n".join(str(line) for line in log_lines), encoding="utf-8")


def _write_invalid_attempts(output_dir: Path, attempt_records: tuple[dict, ...]) -> None:
    invalid_records = [record for record in attempt_records if record.get("status") != ScenarioResultState.SCENARIO_VALID.value]
    if not invalid_records:
        return
    invalid_root = output_dir / "invalid_attempts"
    invalid_root.mkdir(parents=True, exist_ok=True)
    for record in invalid_records:
        attempt_dir = invalid_root / f"attempt_{int(record['attempt_index']) + 1:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        write_json(attempt_dir / "invalid_attempt_manifest.json", record)
        write_json(
            attempt_dir / "invalid_reason.json",
            {
                "primary_invalid_reason": record.get("invalid_reason"),
                "error": record.get("error"),
            },
        )


def _plot_scenario_overview(path: Path, route: QualifiedRoute, definition: ScenarioDefinition, manifest: ScenarioManifest) -> None:
    samples = tuple(route.sampled_waypoints)
    if not samples:
        return
    xs = [float(sample.transform.x) for sample in samples]
    ys = [float(sample.transform.y) for sample in samples]
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(xs, ys, color="#c8c8c8", linewidth=2.0, label="Route centerline")
    _plot_route_regions(axis, route, color="#1f77b4", line_width=3.4, start_m=definition.corridor_start_distance_m, end_m=definition.corridor_end_distance_m, label="Selected corridor")
    _plot_named_regions(axis, route.junction_regions, route, color="#8c564b", line_width=2.5, label="Junction region")
    _plot_named_regions(axis, route.traffic_light_regions, route, color="#d62728", line_width=2.2, label="Traffic-light region")
    _plot_named_regions(axis, route.no_overtake_segments, route, color="#ff7f0e", line_width=2.2, label="No-overtake region")

    label_to_style = {
        "EGO": ("orange", 90),
        "LEAD": ("purple", 90),
        "PASSING_LANE_FRONT": ("#1f77b4", 65),
        "PASSING_LANE_REAR": ("#17becf", 65),
        "TARGET_LANE_FRONT": ("#2ca02c", 65),
        "TARGET_LANE_REAR": ("#bcbd22", 65),
    }
    labelled = set()
    for actor in definition.controlled_actors:
        color, size = label_to_style.get(actor.role.value, ("black", 50))
        label = actor.role.value if actor.role.value not in labelled else None
        labelled.add(actor.role.value)
        axis.scatter(
            float(actor.spawn_spec.transform.x),
            float(actor.spawn_spec.transform.y),
            color=color,
            s=size,
            label=label,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
        )
        axis.text(
            float(actor.spawn_spec.transform.x),
            float(actor.spawn_spec.transform.y) + 1.2,
            actor.actor_label or actor.role.value,
            fontsize=8,
            ha="center",
        )

    axis.scatter(xs[0], ys[0], color="green", s=55, label="Route start")
    axis.scatter(xs[-1], ys[-1], color="red", s=55, label="Route end")
    axis.set_title(
        f"{definition.scenario_id}\n{definition.route_id} | {manifest.scenario_level.value} | {manifest.scenario_status.value}"
    )
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_route_regions(axis, route: QualifiedRoute, *, color: str, line_width: float, start_m: float, end_m: float, label: str) -> None:
    points = [
        sample
        for sample in route.sampled_waypoints
        if float(start_m) <= float(sample.distance_m) <= float(end_m)
    ]
    if len(points) < 2:
        return
    axis.plot(
        [float(sample.transform.x) for sample in points],
        [float(sample.transform.y) for sample in points],
        color=color,
        linewidth=line_width,
        label=label,
    )


def _plot_named_regions(axis, segments, route: QualifiedRoute, *, color: str, line_width: float, label: str) -> None:
    labelled = False
    for segment in segments:
        points = [
            sample
            for sample in route.sampled_waypoints
            if float(segment.start_distance_m) <= float(sample.distance_m) <= float(segment.end_distance_m)
        ]
        if len(points) < 2:
            continue
        axis.plot(
            [float(sample.transform.x) for sample in points],
            [float(sample.transform.y) for sample in points],
            color=color,
            linewidth=line_width,
            label=(label if not labelled else None),
        )
        labelled = True


def _optional_gap(definition: ScenarioDefinition, *, label: str, ego_reference: bool = False) -> float | None:
    matching = [actor for actor in definition.controlled_actors if actor.role.value == label]
    if not matching:
        return None
    actor = matching[0]
    if ego_reference:
        return round(
            float(definition.ego_actor.spawn_spec.route_distance_m)
            - float(actor.spawn_spec.route_distance_m),
            3,
        )
    return round(
        float(actor.spawn_spec.route_distance_m)
        - float(definition.lead_actor.spawn_spec.route_distance_m),
        3,
    )


def _csv_scalar(value):
    if isinstance(value, (tuple, list)):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return str(to_serializable(value))
    return value
