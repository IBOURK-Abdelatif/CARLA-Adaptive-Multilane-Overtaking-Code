"""Phase 2 orchestration for healthy background-traffic validation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import subprocess
import time
import traceback

from contracts import (
    ActorInventoryEntry,
    ActorRole,
    BackgroundTrafficRunSummary,
    BackgroundTrafficSweepSummary,
    CleanupAction,
    CleanupReport,
    ConnectionReport,
    EnvironmentConfig,
    MapLoadReport,
    ObservationRegionSpec,
    ProtectedRegionSpec,
    ReferenceRouteDefinition,
    RouteCenteredConfig,
    RouteCenteredTrafficSummary,
    TrafficActorState,
    TrafficHealthSummary,
    TrafficManagerConfig,
    TrafficProfile,
    TrafficRunStatus,
    TransformSpec,
)
from .actor_registry import ProjectActorRegistry, build_project_role_name, parse_project_role_name
from .reports import make_run_id, safe_slug, to_serializable, utc_timestamp, write_json
from .route_centered import (
    build_route_corridor_candidates,
    draw_route_corridor_debug,
    ensure_route_matches_map,
    load_reference_route,
    set_spectator_route_view,
    summarize_route_centered_traffic,
    write_route_centered_artifacts,
)
from .settings import (
    apply_session_settings,
    capture_world_settings,
    map_names_match,
    normalize_map_name,
    resolve_requested_map_name,
    restore_world_settings,
    world_settings_match,
)
from .traffic_clusters import StationaryClusterMonitor
from .traffic_config import resolve_traffic_profile
from .traffic_health import build_performance_summary, summarize_traffic_health
from .traffic_manager import TrafficManagerController
from .traffic_monitor import MovementThresholds, TrafficMonitor
from .vehicle_blueprints import filter_vehicle_blueprints
from .vehicle_spawner import BackgroundVehicleSpawner

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


DEFAULT_PHASE2_MULTI_MAPS = ("Town01", "Town03", "Town04", "Town05", "Town10HD_Opt")

_STATUS_ORDER = {
    TrafficRunStatus.SUCCESS: 0,
    TrafficRunStatus.PARTIAL: 1,
    TrafficRunStatus.ENVIRONMENT_INVALID: 2,
    TrafficRunStatus.FAILED: 3,
    TrafficRunStatus.BLOCKED: 4,
}


class TrafficConnectionFailedError(RuntimeError):
    """Raised when the existing manually opened CARLA server is unavailable."""

    def __init__(self, report: ConnectionReport):
        super().__init__(report.error or "CARLA connection failed.")
        self.report = report


@dataclass(frozen=True)
class TrafficValidationPlan:
    map_names: tuple[str, ...]
    profile_names: tuple[str, ...]
    seeds: tuple[int, ...]
    repeat_count: int = 1
    requested_vehicle_count: int | None = None
    warmup_seconds: float | None = None
    observation_seconds: float | None = None
    protected_transforms: tuple[TransformSpec, ...] = ()
    protected_radius_m: float | None = None
    observation_transforms: tuple[TransformSpec, ...] = ()
    observation_radius_m: float | None = None
    artifact_root: str = "artifacts/runs"
    sampling_interval_s: float = 1.0
    route_centered_config: RouteCenteredConfig | None = None

    def __post_init__(self) -> None:
        if not self.map_names:
            raise ValueError("map_names must not be empty.")
        if not self.profile_names:
            raise ValueError("profile_names must not be empty.")
        if not self.seeds:
            raise ValueError("seeds must not be empty.")
        if self.repeat_count <= 0:
            raise ValueError("repeat_count must be positive.")
        if self.sampling_interval_s <= 0.0:
            raise ValueError("sampling_interval_s must be positive.")


class BackgroundTrafficValidationService:
    """Run Phase 2 traffic validation against the existing CARLA session."""

    def __init__(self, monotonic=None, wall_clock=None, sleep=None) -> None:
        self._monotonic = monotonic or time.perf_counter
        self._wall_clock = wall_clock or time.time
        self._sleep = sleep or time.sleep

    def run(self, base_config: EnvironmentConfig, plan: TrafficValidationPlan) -> BackgroundTrafficSweepSummary:
        artifact_root = Path(plan.artifact_root)
        sweep_id = make_run_id(
            "phase2",
            base_config.map_name if len(plan.map_names) == 1 else "background_traffic",
        )
        sweep_dir = artifact_root / sweep_id
        sweep_dir.mkdir(parents=True, exist_ok=True)

        run_summaries = []
        total_combinations = (
            len(plan.map_names)
            * len(plan.profile_names)
            * len(plan.seeds)
            * int(plan.repeat_count)
        )
        completed_runs = 0
        for map_name in plan.map_names:
            for profile_name in plan.profile_names:
                for seed in plan.seeds:
                    for repeat_index in range(plan.repeat_count):
                        run_dir = sweep_dir / self._build_run_dir_name(
                            map_name=map_name,
                            profile_name=profile_name,
                            seed=seed,
                            repeat_index=repeat_index,
                        )
                        summary = self.run_single(
                            config=replace(base_config, map_name=map_name, seed=int(seed)),
                            profile_name=profile_name,
                            seed=int(seed),
                            artifact_dir=run_dir,
                            requested_vehicle_count=plan.requested_vehicle_count,
                            warmup_seconds=plan.warmup_seconds,
                            observation_seconds=plan.observation_seconds,
                            protected_transforms=plan.protected_transforms,
                            protected_radius_m=plan.protected_radius_m,
                            observation_transforms=plan.observation_transforms,
                            observation_radius_m=plan.observation_radius_m,
                            sampling_interval_s=plan.sampling_interval_s,
                            route_centered_config=plan.route_centered_config,
                        )
                        run_summaries.append(summary)
                        completed_runs += 1
                        write_json(
                            sweep_dir / "sweep_progress.json",
                            {
                                "sweep_id": sweep_id,
                                "completed_runs": completed_runs,
                                "total_runs": total_combinations,
                                "latest_run_id": summary.run_id,
                                "latest_status": summary.status,
                                "run_summaries": tuple(run_summaries),
                            },
                        )
                        if completed_runs < total_combinations:
                            self._sleep(1.0)

        overall_status = self._aggregate_status(tuple(summary.status for summary in run_summaries))
        sweep_summary = BackgroundTrafficSweepSummary(
            sweep_id=sweep_id,
            status=overall_status,
            artifact_root=str(sweep_dir),
            run_summaries=tuple(run_summaries),
            notes=tuple(
                note
                for summary in run_summaries
                for note in summary.notes
            ),
        )
        write_json(sweep_dir / "sweep_summary.json", sweep_summary)
        return sweep_summary

    def run_single(
        self,
        *,
        config: EnvironmentConfig,
        profile_name: str,
        seed: int,
        artifact_dir: Path | str,
        requested_vehicle_count: int | None = None,
        warmup_seconds: float | None = None,
        observation_seconds: float | None = None,
        protected_transforms: tuple[TransformSpec, ...] = (),
        protected_radius_m: float | None = None,
        observation_transforms: tuple[TransformSpec, ...] = (),
        observation_radius_m: float | None = None,
        sampling_interval_s: float = 1.0,
        route_centered_config: RouteCenteredConfig | None = None,
    ) -> BackgroundTrafficRunSummary:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        git_branch, git_commit = self._git_metadata()
        run_id = artifact_dir.name or make_run_id(f"phase2_{profile_name}", config.map_name)
        manifest_payload = {
            "run_id": run_id,
            "phase": "phase2",
            "profile_name": profile_name,
            "requested_vehicle_count_override": requested_vehicle_count,
            "warmup_seconds_override": warmup_seconds,
            "observation_seconds_override": observation_seconds,
            "sampling_interval_s": sampling_interval_s,
            "seed": int(seed),
            "created_at_utc": utc_timestamp(),
            "environment_config": config,
            "protected_transforms": protected_transforms,
            "protected_radius_m_override": protected_radius_m,
            "observation_transforms": observation_transforms,
            "observation_radius_m_override": observation_radius_m,
            "git_branch": git_branch,
            "git_commit": git_commit,
            "route_centered_config": route_centered_config,
        }
        configuration_hash = hashlib.sha256(
            json.dumps(to_serializable(manifest_payload), sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        manifest_payload["configuration_hash"] = configuration_hash

        artifact_paths = []
        artifact_paths.append(write_json(artifact_dir / "run_manifest.json", manifest_payload))

        registry = ProjectActorRegistry()
        cleanup_actions: list[CleanupAction] = []
        notes: list[str] = []
        connection_report = None
        map_load_report = None
        world_settings_before = None
        world_settings_applied = None
        world_settings_after = None
        cleanup_report = None
        actor_inventory_before: tuple[ActorInventoryEntry, ...] = ()
        actor_inventory_after_cleanup: tuple[ActorInventoryEntry, ...] = ()
        run_status = TrafficRunStatus.FAILED
        final_map_name = None
        initial_map_name = None
        client_version = None
        server_version = None
        traffic_profile = None
        traffic_manager_config = None
        spawn_report = None
        traffic_health_summary = None
        performance_summary = None
        route_definition = None
        route_centered_summary = None

        client = None
        world = None
        original_settings = None
        tm_controller = None
        protected_regions = ()
        observation_regions = ()
        tick_wall_samples: list[float] = []
        timeline_rows: list[dict] = []
        latest_sample_rows: tuple[dict, ...] = ()
        spawned_actors = ()
        warmup_snapshot_rows = None
        route_corridor_candidates = ()
        route_selection_records = ()
        route_sampled_points = ()
        route_artifact_paths = ()

        try:
            if carla is None:
                raise RuntimeError("CARLA Python API is not available in this environment.")

            client, world, connection_report = self._connect(config)
            client_version = connection_report.client_version
            server_version = connection_report.server_version
            initial_map_name = connection_report.current_map_name
            artifact_paths.append(write_json(artifact_dir / "connection_report.json", connection_report))

            available_maps = self._get_available_maps(client)
            resolved_map_name = (
                resolve_requested_map_name(config.map_name, available_maps)
                if available_maps
                else config.map_name
            )
            if available_maps and resolved_map_name is None:
                raise RuntimeError(
                    f"Requested map {config.map_name} is not available on the connected CARLA server."
                )

            world, map_load_report = self._load_map_if_needed(
                client=client,
                world=world,
                requested_map_name=config.map_name,
                resolved_map_name=resolved_map_name or config.map_name,
                available_maps=available_maps,
                timeout_seconds=config.timeout_seconds,
            )
            artifact_paths.append(write_json(artifact_dir / "map_load_report.json", map_load_report))
            final_map_name = normalize_map_name(world.get_map().name)

            actor_inventory_before = self._inventory_world(world, config.project_role_prefix)
            artifact_paths.append(
                write_json(artifact_dir / "actor_inventory_before.json", actor_inventory_before)
            )

            cleanup_actions.extend(
                self._destroy_stale_project_actors(
                    world=world,
                    role_prefix=config.project_role_prefix,
                    phase="pre_run_cleanup",
                )
            )

            original_settings = world.get_settings()
            world_settings_before = capture_world_settings(original_settings)
            artifact_paths.append(
                write_json(artifact_dir / "world_settings_before.json", world_settings_before)
            )
            world_settings_applied = apply_session_settings(world, config)
            artifact_paths.append(
                write_json(artifact_dir / "world_settings_applied.json", world_settings_applied)
            )

            effective_route_config = route_centered_config if route_centered_config and route_centered_config.enabled else None
            effective_requested_vehicle_count = requested_vehicle_count
            protected_transform_inputs = protected_transforms
            observation_transform_inputs = observation_transforms
            if effective_route_config is not None:
                route_definition = load_reference_route(effective_route_config.route_file)
                ensure_route_matches_map(route_definition, final_map_name)
                protected_transform_inputs = tuple(
                    dict.fromkeys((*protected_transforms, route_definition.start_transform))
                )
                if not observation_transform_inputs:
                    observation_transform_inputs = (route_definition.start_transform,)
                protected_regions = self._build_protected_regions(
                    protected_transforms=protected_transform_inputs,
                    default_radius_m=float(
                        protected_radius_m
                        if protected_radius_m is not None
                        else effective_route_config.protected_ego_radius_m
                    ),
                )
                route_corridor_candidates, route_selection_records, route_sampled_points = build_route_corridor_candidates(
                    world.get_map(),
                    route_definition=route_definition,
                    route_config=effective_route_config,
                    protected_regions=protected_regions,
                )
                available_spawn_points = len(route_corridor_candidates)
                if effective_requested_vehicle_count is None and effective_route_config.route_density_fraction is not None:
                    effective_requested_vehicle_count = int(
                        round(
                            float(effective_route_config.route_density_fraction)
                            * float(available_spawn_points)
                        )
                    )
                if effective_route_config.target_route_vehicle_count is not None:
                    effective_requested_vehicle_count = int(effective_route_config.target_route_vehicle_count)
            else:
                available_spawn_points = len(world.get_map().get_spawn_points())

            traffic_profile = resolve_traffic_profile(
                profile_name,
                available_spawn_points=available_spawn_points,
                tm_seed=int(seed),
                map_name=final_map_name,
                requested_vehicle_count=effective_requested_vehicle_count,
                warmup_seconds=warmup_seconds,
                observation_seconds=observation_seconds,
                protected_radius_m=(
                    protected_radius_m
                    if protected_radius_m is not None
                    else (
                        effective_route_config.protected_ego_radius_m
                        if effective_route_config is not None
                        else None
                    )
                ),
            )
            if effective_route_config is not None:
                if effective_route_config.minimum_longitudinal_spacing_m is not None:
                    traffic_profile = replace(
                        traffic_profile,
                        minimum_spawn_spacing_m=float(effective_route_config.minimum_longitudinal_spacing_m),
                    )
                if effective_route_config.maximum_spawn_attempts is not None:
                    traffic_profile = replace(
                        traffic_profile,
                        max_spawn_attempts=int(effective_route_config.maximum_spawn_attempts),
                    )
            if not protected_regions:
                protected_regions = self._build_protected_regions(
                    protected_transforms=protected_transform_inputs,
                    default_radius_m=traffic_profile.protected_radius_m,
                )
            observation_regions = self._build_observation_regions(
                observation_transforms=observation_transform_inputs,
                protected_transforms=protected_transform_inputs,
                default_radius_m=(
                    float(observation_radius_m)
                    if observation_radius_m is not None
                    else max(traffic_profile.protected_radius_m * 2.0, 45.0)
                ),
            )
            artifact_paths.append(
                write_json(
                    artifact_dir / "traffic_profile.json",
                    {
                        "profile": traffic_profile,
                        "protected_regions": protected_regions,
                        "observation_regions": observation_regions,
                        "route_definition": route_definition,
                        "route_centered_config": effective_route_config,
                    },
                )
            )

            traffic_manager_config = TrafficManagerConfig(
                port=config.traffic_manager_port,
                synchronous_mode=bool(config.synchronous_mode),
                seed=int(seed),
                hybrid_physics_enabled=bool(traffic_profile.hybrid_physics_enabled),
                hybrid_physics_radius_m=float(config.hybrid_physics_radius_m),
                automatic_lane_change=bool(traffic_profile.automatic_lane_change),
                global_speed_difference_percentage_min=float(
                    traffic_profile.speed_difference_percentage_min
                ),
                global_speed_difference_percentage_max=float(
                    traffic_profile.speed_difference_percentage_max
                ),
                follow_distance_m=float(traffic_profile.follow_distance_m),
                ignore_lights_percentage=float(traffic_profile.ignore_lights_percentage),
                ignore_signs_percentage=float(traffic_profile.ignore_signs_percentage),
            )
            tm_controller = TrafficManagerController(
                client,
                traffic_manager_config,
                rng=random.Random(int(seed)),
            )
            tm_controller.configure_global()
            artifact_paths.append(
                write_json(artifact_dir / "traffic_manager_config.json", traffic_manager_config)
            )

            allowed_blueprints = filter_vehicle_blueprints(
                world.get_blueprint_library(),
                traffic_profile.blueprint_filter,
            )
            artifact_paths.append(
                write_json(
                    artifact_dir / "blueprint_filter_report.json",
                    {
                        "filter": traffic_profile.blueprint_filter,
                        "selected_blueprint_ids": tuple(
                            str(getattr(bp, "id", getattr(bp, "type_id", "unknown")))
                            for bp in allowed_blueprints
                        ),
                    },
                )
            )

            if route_definition is not None and effective_route_config is not None:
                spectator_applied = set_spectator_route_view(
                    world,
                    route_definition=route_definition,
                    spectator_mode=effective_route_config.spectator_mode,
                )
                if spectator_applied:
                    notes.append(f"spectator_mode={effective_route_config.spectator_mode}")
                if effective_route_config.draw_route_corridor:
                    draw_count = draw_route_corridor_debug(
                        world,
                        route_definition=route_definition,
                        corridor_candidates=route_corridor_candidates,
                        life_time_s=max(traffic_profile.warmup_seconds + traffic_profile.observation_seconds, 20.0),
                    )
                    notes.append(f"route_corridor_markers_drawn={draw_count}")

            spawned_actors, spawn_report = BackgroundVehicleSpawner(
                world=world,
                registry=registry,
                role_prefix=config.project_role_prefix,
                rng=random.Random(int(seed) + 101),
                traffic_manager_controller=tm_controller,
                traffic_profile=traffic_profile,
            ).spawn(
                allowed_blueprints=allowed_blueprints,
                protected_regions=protected_regions,
                map_name=final_map_name,
                created_timestamp_s=self._wall_clock(),
                route_corridor_candidates=route_corridor_candidates or None,
                route_selection_records=route_selection_records or None,
            )
            artifact_paths.append(write_json(artifact_dir / "spawn_report.json", spawn_report))
            artifact_paths.append(
                write_json(artifact_dir / "actor_registry.json", registry.all_records())
            )

            monitor = TrafficMonitor(
                world_map=world.get_map(),
                warmup_seconds=traffic_profile.warmup_seconds,
                thresholds=MovementThresholds(sampling_interval_s=sampling_interval_s),
                protected_regions=protected_regions,
                observation_regions=observation_regions,
            )
            cluster_monitor = StationaryClusterMonitor()
            world.tick()
            start_snapshot = world.get_snapshot()
            run_start_sim_time = float(start_snapshot.timestamp.elapsed_seconds)
            for actor in spawned_actors:
                monitor.register_actor(actor, 0.0)

            sample_headers = None
            sample_rows = []
            timeline_headers = None
            events = list(self._spawn_events_from_report(spawn_report))

            total_run_seconds = float(traffic_profile.warmup_seconds + traffic_profile.observation_seconds)
            total_ticks_requested = int(math.ceil(total_run_seconds / float(config.fixed_delta_seconds)))
            next_sample_t_s = 0.0
            actor_count_peak = len(world.get_actors())
            ticks_completed = 0

            while ticks_completed < total_ticks_requested:
                tick_start = self._monotonic()
                world.tick()
                tick_wall_samples.append(self._monotonic() - tick_start)
                ticks_completed += 1

                snapshot = world.get_snapshot()
                elapsed_sim_s = max(0.0, float(snapshot.timestamp.elapsed_seconds) - run_start_sim_time)
                actor_count_peak = max(actor_count_peak, len(world.get_actors()))

                if elapsed_sim_s + 1e-9 < next_sample_t_s:
                    continue

                live_actors = tuple(
                    actor
                    for actor in spawned_actors
                    if getattr(actor, "is_alive", False)
                )
                current_rows, current_events = monitor.sample(live_actors, elapsed_sim_s)
                latest_sample_rows = current_rows
                if warmup_snapshot_rows is None and elapsed_sim_s >= traffic_profile.warmup_seconds:
                    warmup_snapshot_rows = current_rows

                for row in current_rows:
                    sample_row = self._serializable_sample_row(row)
                    if sample_headers is None:
                        sample_headers = tuple(sample_row.keys())
                    sample_rows.append(sample_row)

                cluster_records = cluster_monitor.update(elapsed_sim_s, current_rows)
                timeline_row = self._build_timeline_row(
                    elapsed_sim_s=elapsed_sim_s,
                    sample_rows=current_rows,
                    cluster_records=cluster_records,
                )
                if timeline_headers is None:
                    timeline_headers = tuple(timeline_row.keys())
                timeline_rows.append(timeline_row)

                next_sample_t_s += float(sampling_interval_s)

            sample_headers = sample_headers or (
                "t_s",
                "actor_id",
                "blueprint_id",
                "road_id",
                "section_id",
                "lane_id",
                "x",
                "y",
                "z",
                "speed_mps",
                "acceleration_mps2",
                "distance_travelled_m",
                "time_since_last_meaningful_movement_s",
                "traffic_light_state",
                "at_traffic_light",
                "at_junction",
                "front_vehicle_distance_m",
                "health_state",
                "in_protected_region",
                "in_observation_region",
            )
            timeline_headers = timeline_headers or (
                "t_s",
                "actor_count",
                "moving",
                "slow_moving",
                "traffic_light_stop",
                "junction_queue",
                "blocked_by_vehicle",
                "possibly_stuck",
                "confirmed_stuck",
                "destroyed",
                "protected_region_actor_count",
                "protected_region_moving_count",
                "observation_region_actor_count",
                "observation_region_moving_count",
                "unexplained_cluster_count",
            )
            artifact_paths.append(
                self._write_csv(artifact_dir / "traffic_samples.csv", sample_headers, sample_rows)
            )
            artifact_paths.append(
                self._write_csv(artifact_dir / "traffic_timeline.csv", timeline_headers, timeline_rows)
            )
            events.extend(monitor.events)
            artifact_paths.append(
                self._write_jsonl(artifact_dir / "traffic_events.jsonl", events)
            )

            actor_summaries = monitor.build_actor_summaries()
            artifact_paths.append(
                write_json(artifact_dir / "vehicle_health_summary.json", actor_summaries)
            )

            cluster_records = cluster_monitor.finalize()
            artifact_paths.append(
                write_json(artifact_dir / "stationary_clusters.json", cluster_records)
            )

            candidate_exhaustion = (
                traffic_profile.requested_vehicle_count > 0
                and spawn_report.selected_spawn_points < traffic_profile.requested_vehicle_count
            )
            cleanup_success_placeholder = True
            traffic_health_summary = summarize_traffic_health(
                map_name=final_map_name,
                profile_name=traffic_profile.name,
                requested_vehicle_count=traffic_profile.requested_vehicle_count,
                spawned_vehicle_count=spawn_report.successful_spawns,
                actor_summaries=actor_summaries,
                cluster_records=cluster_records,
                cleanup_success=cleanup_success_placeholder,
                candidate_exhaustion=candidate_exhaustion,
            )
            performance_summary = build_performance_summary(
                ticks_requested=total_ticks_requested,
                ticks_completed=ticks_completed,
                fixed_delta_seconds=config.fixed_delta_seconds,
                wall_clock_samples_s=tick_wall_samples,
                actor_count_peak=actor_count_peak,
                map_name=final_map_name,
                profile_name=traffic_profile.name,
                rendering_mode="no_rendering" if config.no_rendering_mode else "onscreen",
            )

            regional_summary = self._build_regional_summary(
                latest_sample_rows=latest_sample_rows,
                protected_regions=protected_regions,
                observation_regions=observation_regions,
            )
            artifact_paths.append(
                write_json(artifact_dir / "regional_traffic_summary.json", regional_summary)
            )
            artifact_paths.append(
                write_json(
                    artifact_dir / "warmup_summary.json",
                    self._build_warmup_summary(
                        warmup_snapshot_rows=warmup_snapshot_rows or (),
                        actor_summaries=actor_summaries,
                    ),
                )
            )

            run_status = traffic_health_summary.status
            if route_definition is not None and effective_route_config is not None:
                route_centered_summary, route_assignments = summarize_route_centered_traffic(
                    latest_sample_rows=latest_sample_rows,
                    route_definition=route_definition,
                    route_config=effective_route_config,
                    corridor_candidates=route_corridor_candidates,
                    sampled_route_points=route_sampled_points or route_definition.sampled_route_waypoints,
                    profile_name=traffic_profile.name,
                )
                route_artifact_paths = write_route_centered_artifacts(
                    artifact_dir=artifact_dir,
                    route_definition=route_definition,
                    route_config=effective_route_config,
                    sampled_route_points=route_sampled_points or route_definition.sampled_route_waypoints,
                    corridor_candidates=route_corridor_candidates,
                    route_summary=route_centered_summary,
                    assignments=route_assignments,
                )
                artifact_paths.extend(route_artifact_paths)
                notes.append(
                    f"route_relevant_density_result={route_centered_summary.route_relevant_density_result.value}"
                )
                run_status = self._max_status(run_status, route_centered_summary.status)
        except TrafficConnectionFailedError as exc:
            connection_report = exc.report
            artifact_paths.append(
                write_json(artifact_dir / "connection_report.json", connection_report)
            )
            notes.append(connection_report.error or "CARLA connection failed.")
            run_status = TrafficRunStatus.BLOCKED
        except Exception as exc:  # pragma: no cover - exercised in live validation.
            notes.append(str(exc))
            notes.append("exception_during_phase2_validation")
            artifact_paths.append(
                write_json(
                    artifact_dir / "exception_report.json",
                    {
                        "exception_type": type(exc).__name__,
                        "message": str(exc),
                        "traceback_text": "".join(
                            traceback.format_exception(type(exc), exc, exc.__traceback__)
                        ),
                    },
                )
            )
            if connection_report is None:
                run_status = TrafficRunStatus.BLOCKED
            else:
                run_status = TrafficRunStatus.FAILED
        finally:
            cleanup_report, world_settings_after, actor_inventory_after_cleanup = self._cleanup_and_restore(
                world=world,
                original_settings=original_settings,
                registry=registry,
                role_prefix=config.project_role_prefix,
                cleanup_actions=cleanup_actions,
                traffic_manager_controller=tm_controller,
            )
            if cleanup_report is not None:
                artifact_paths.append(write_json(artifact_dir / "cleanup_report.json", cleanup_report))
            if world_settings_after is not None:
                artifact_paths.append(
                    write_json(artifact_dir / "world_settings_after.json", world_settings_after)
                )
            artifact_paths.append(
                write_json(
                    artifact_dir / "actor_inventory_after_cleanup.json",
                    actor_inventory_after_cleanup,
                )
            )

        if world_settings_before is not None and world_settings_after is not None:
            if not world_settings_match(world_settings_before, world_settings_after):
                notes.append("world_settings_not_fully_restored")
                run_status = self._max_status(run_status, TrafficRunStatus.FAILED)

        if cleanup_report is not None and not cleanup_report.all_project_actors_destroyed:
            notes.append("project_actors_remaining_after_cleanup")
            run_status = self._max_status(run_status, TrafficRunStatus.FAILED)

        if traffic_profile is None:
            traffic_profile = TrafficProfile(
                name=str(profile_name),
                requested_vehicle_count=int(requested_vehicle_count or 0),
                max_spawn_attempts=int(requested_vehicle_count or 0),
                minimum_spawn_spacing_m=0.0,
                protected_radius_m=float(protected_radius_m or 1.0),
                warmup_seconds=float(warmup_seconds or 0.0),
                observation_seconds=float(observation_seconds or 0.0),
                tm_seed=int(seed),
                speed_difference_percentage_min=0.0,
                speed_difference_percentage_max=0.0,
                follow_distance_m=8.0,
                hybrid_physics_enabled=False,
                automatic_lane_change=False,
                ignore_lights_percentage=0.0,
                ignore_signs_percentage=0.0,
                blueprint_filter=resolve_traffic_profile(
                    "light",
                    available_spawn_points=0,
                    tm_seed=int(seed),
                    map_name=config.map_name,
                    requested_vehicle_count=0,
                ).blueprint_filter,
                available_spawn_points=0,
                map_name=config.map_name,
            )
        if traffic_manager_config is None:
            traffic_manager_config = TrafficManagerConfig(
                port=config.traffic_manager_port,
                synchronous_mode=bool(config.synchronous_mode),
                seed=int(seed),
                hybrid_physics_enabled=False,
                hybrid_physics_radius_m=float(config.hybrid_physics_radius_m),
                automatic_lane_change=False,
                global_speed_difference_percentage_min=0.0,
                global_speed_difference_percentage_max=0.0,
                follow_distance_m=8.0,
                ignore_lights_percentage=0.0,
                ignore_signs_percentage=0.0,
            )
        if spawn_report is None:
            spawn_report = self._empty_spawn_report(requested_vehicle_count or 0)
        if traffic_health_summary is None:
            traffic_health_summary = TrafficHealthSummary(
                status=run_status,
                map_name=str(final_map_name or config.map_name),
                profile_name=str(profile_name),
                requested_vehicle_count=int(traffic_profile.requested_vehicle_count),
                spawned_vehicle_count=int(spawn_report.successful_spawns),
                moving_vehicle_count=0,
                slow_moving_vehicle_count=0,
                traffic_light_stop_count=0,
                junction_queue_count=0,
                blocked_by_vehicle_count=0,
                possibly_stuck_count=0,
                confirmed_stuck_count=0,
                destroyed_count=0,
                invalid_count=0,
                unexplained_stationary_cluster_count=0,
                candidate_exhaustion=False,
                movement_ratio=0.0,
                exempt_stop_count=0,
                cleanup_success=bool(cleanup_report and cleanup_report.all_project_actors_destroyed),
                notes=tuple(notes),
            )
        else:
            traffic_health_summary = replace(
                traffic_health_summary,
                cleanup_success=bool(cleanup_report and cleanup_report.all_project_actors_destroyed),
                status=self._max_status(run_status, traffic_health_summary.status),
                notes=tuple(dict.fromkeys((*traffic_health_summary.notes, *notes))),
            )
            run_status = traffic_health_summary.status

        if performance_summary is None:
            performance_summary = build_performance_summary(
                ticks_requested=0,
                ticks_completed=0,
                fixed_delta_seconds=config.fixed_delta_seconds,
                wall_clock_samples_s=[],
                actor_count_peak=len(actor_inventory_before),
                map_name=str(final_map_name or config.map_name),
                profile_name=str(profile_name),
                rendering_mode="no_rendering" if config.no_rendering_mode else "onscreen",
            )

        summary = BackgroundTrafficRunSummary(
            run_id=run_id,
            status=run_status,
            map_name=str(config.map_name),
            profile_name=str(profile_name),
            seed=int(seed),
            requested_vehicle_count=int(traffic_profile.requested_vehicle_count),
            spawned_vehicle_count=int(spawn_report.successful_spawns),
            warmup_seconds=float(traffic_profile.warmup_seconds),
            observation_seconds=float(traffic_profile.observation_seconds),
            client_version=client_version,
            server_version=server_version,
            initial_map_name=initial_map_name,
            final_map_name=final_map_name,
            traffic_manager_config=traffic_manager_config,
            spawn_report=spawn_report,
            traffic_health_summary=traffic_health_summary,
            performance_summary=performance_summary,
            cleanup_report_path=str(artifact_dir / "cleanup_report.json"),
            artifact_paths=tuple(dict.fromkeys(artifact_paths)),
            route_centered_config=route_centered_config,
            route_centered_summary=route_centered_summary,
            notes=tuple(notes),
        )
        write_json(artifact_dir / "traffic_health_summary.json", traffic_health_summary)
        write_json(artifact_dir / "performance_summary.json", performance_summary)
        write_json(artifact_dir / "run_summary.json", summary)
        return summary

    def _connect(self, config: EnvironmentConfig):
        start_time = self._monotonic()
        try:
            client = carla.Client(config.normalized_host, config.port)
            client.set_timeout(config.timeout_seconds)
            world = client.get_world()
            report = ConnectionReport(
                reachable=True,
                requested_map_name=config.map_name,
                current_map_name=normalize_map_name(world.get_map().name),
                client_version=self._safe_call(client, "get_client_version"),
                server_version=self._safe_call(client, "get_server_version"),
                connection_duration_s=self._monotonic() - start_time,
            )
            return client, world, report
        except Exception as exc:  # pragma: no cover - depends on live CARLA.
            report = ConnectionReport(
                reachable=False,
                requested_map_name=config.map_name,
                current_map_name=None,
                client_version=None,
                server_version=None,
                connection_duration_s=self._monotonic() - start_time,
                error=str(exc),
            )
            raise TrafficConnectionFailedError(report) from exc

    def _get_available_maps(self, client) -> tuple[str, ...]:
        try:
            return tuple(client.get_available_maps())
        except Exception:
            return ()

    def _load_map_if_needed(
        self,
        *,
        client,
        world,
        requested_map_name: str,
        resolved_map_name: str,
        available_maps: tuple[str, ...],
        timeout_seconds: float,
    ):
        original_map_name = normalize_map_name(world.get_map().name)
        load_performed = not map_names_match(original_map_name, resolved_map_name)
        start_time = self._monotonic()
        if load_performed:
            client.load_world(resolved_map_name)
            deadline = self._monotonic() + max(timeout_seconds, 30.0)
            while self._monotonic() < deadline:
                world = client.get_world()
                current_map_name = normalize_map_name(world.get_map().name)
                if map_names_match(current_map_name, resolved_map_name):
                    break
                self._sleep(0.25)
            else:
                raise RuntimeError(f"Timed out while loading map {resolved_map_name}.")
        else:
            world = client.get_world()

        final_map_name = normalize_map_name(world.get_map().name)
        return world, MapLoadReport(
            requested_map_name=requested_map_name,
            resolved_map_name=resolved_map_name,
            original_map_name=original_map_name,
            final_map_name=final_map_name,
            load_performed=load_performed,
            load_duration_s=self._monotonic() - start_time,
            available_maps=available_maps,
        )

    def _inventory_world(self, world, role_prefix: str) -> tuple[ActorInventoryEntry, ...]:
        if world is None:
            return ()
        map_name = normalize_map_name(world.get_map().name)
        entries = []
        for actor in world.get_actors():
            role_name = self._role_name_from_actor(actor)
            project_role = parse_project_role_name(role_name, role_prefix)
            entries.append(
                ActorInventoryEntry(
                    actor_id=int(getattr(actor, "id", -1)),
                    actor_type=str(getattr(actor, "type_id", "unknown")),
                    role_name=role_name,
                    project_role=project_role.value if project_role is not None else None,
                    alive=bool(getattr(actor, "is_alive", True)),
                    map_name=map_name,
                )
            )
        return tuple(sorted(entries, key=lambda item: item.actor_id))

    def _destroy_stale_project_actors(self, *, world, role_prefix: str, phase: str) -> list[CleanupAction]:
        actions = []
        if world is None:
            return actions
        for actor in world.get_actors():
            role_name = self._role_name_from_actor(actor)
            if parse_project_role_name(role_name, role_prefix) is None:
                continue
            actions.append(self._destroy_actor(actor, phase=phase))
        return actions

    def _cleanup_and_restore(
        self,
        *,
        world,
        original_settings,
        registry: ProjectActorRegistry,
        role_prefix: str,
        cleanup_actions: list[CleanupAction],
        traffic_manager_controller: TrafficManagerController | None,
    ):
        if world is None:
            return None, None, ()

        for record in registry.active_records():
            actor = world.get_actor(record.actor_id)
            action = self._destroy_actor(actor, phase="final_cleanup")
            cleanup_actions.append(action)
            registry.mark_destroyed(record.actor_id, action.success, action.message)

        if traffic_manager_controller is not None:
            traffic_manager_controller.restore_defaults()

        restoration_attempted = original_settings is not None
        restoration_succeeded = False
        error_message = None
        world_settings_after = None
        if restoration_attempted:
            try:
                world_settings_after = restore_world_settings(world, original_settings)
                restoration_succeeded = True
            except Exception as exc:  # pragma: no cover - depends on live CARLA.
                error_message = str(exc)

        actor_inventory_after_cleanup = ()
        remaining_ids = ()
        try:
            actor_inventory_after_cleanup = self._inventory_world(world, role_prefix)
            remaining_ids = tuple(
                entry.actor_id
                for entry in actor_inventory_after_cleanup
                if entry.project_role is not None and entry.alive
            )
        except Exception as exc:  # pragma: no cover - depends on live CARLA.
            if error_message:
                error_message = f"{error_message}; post_cleanup_inventory_failed: {exc}"
            else:
                error_message = f"post_cleanup_inventory_failed: {exc}"
        cleanup_report = CleanupReport(
            pre_cleanup_stale_actor_count=sum(
                1 for action in cleanup_actions if action.phase == "pre_run_cleanup"
            ),
            registered_actor_count=len(registry.all_records()),
            actions=tuple(cleanup_actions),
            all_project_actors_destroyed=not remaining_ids,
            restoration_attempted=restoration_attempted,
            restoration_succeeded=restoration_succeeded if restoration_attempted else True,
            remaining_project_actor_ids=remaining_ids,
            error=error_message,
        )
        return cleanup_report, world_settings_after, actor_inventory_after_cleanup

    def _destroy_actor(self, actor, *, phase: str) -> CleanupAction:
        actor_id = int(getattr(actor, "id", -1)) if actor is not None else -1
        actor_type = str(getattr(actor, "type_id", "unknown")) if actor is not None else "unknown"
        role_name = self._role_name_from_actor(actor) if actor is not None else None
        if actor is None or not getattr(actor, "is_alive", True):
            return CleanupAction(
                actor_id=actor_id,
                actor_type=actor_type,
                role_name=role_name,
                phase=phase,
                success=True,
                message="Actor was already destroyed.",
            )

        try:
            if actor_type.startswith("controller.ai.walker") and hasattr(actor, "stop"):
                actor.stop()
            result = actor.destroy()
            success = True if result is None else bool(result)
            return CleanupAction(
                actor_id=actor_id,
                actor_type=actor_type,
                role_name=role_name,
                phase=phase,
                success=success,
                message="Destroyed successfully." if success else "Actor destroy returned False.",
            )
        except Exception as exc:  # pragma: no cover - depends on live CARLA.
            return CleanupAction(
                actor_id=actor_id,
                actor_type=actor_type,
                role_name=role_name,
                phase=phase,
                success=False,
                message=str(exc),
            )

    def _spawn_events_from_report(self, spawn_report) -> tuple[dict, ...]:
        events = []
        for attempt in spawn_report.attempt_records:
            events.append(
                {
                    "t_s": 0.0,
                    "event_type": "spawn_attempt",
                    "actor_id": attempt.actor_id,
                    "blueprint_id": attempt.blueprint_id,
                    "role_name": attempt.role_name,
                    "success": attempt.success,
                    "failure_reason": attempt.failure_reason,
                }
            )
        return tuple(events)

    def _build_timeline_row(self, *, elapsed_sim_s: float, sample_rows: tuple[dict, ...], cluster_records: tuple) -> dict:
        counts = Counter(row["health_state"] for row in sample_rows)
        protected_rows = [row for row in sample_rows if row.get("in_protected_region")]
        observation_rows = [row for row in sample_rows if row.get("in_observation_region")]
        return {
            "t_s": round(float(elapsed_sim_s), 3),
            "actor_count": len(sample_rows),
            "moving": counts.get(TrafficActorState.MOVING, 0),
            "slow_moving": counts.get(TrafficActorState.SLOW_MOVING, 0),
            "traffic_light_stop": counts.get(TrafficActorState.TRAFFIC_LIGHT_STOP, 0),
            "junction_queue": counts.get(TrafficActorState.JUNCTION_QUEUE, 0),
            "blocked_by_vehicle": counts.get(TrafficActorState.BLOCKED_BY_VEHICLE, 0),
            "possibly_stuck": counts.get(TrafficActorState.POSSIBLY_STUCK, 0),
            "confirmed_stuck": counts.get(TrafficActorState.CONFIRMED_STUCK, 0),
            "destroyed": counts.get(TrafficActorState.DESTROYED, 0),
            "protected_region_actor_count": len(protected_rows),
            "protected_region_moving_count": sum(
                1
                for row in protected_rows
                if row["health_state"] in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
            ),
            "observation_region_actor_count": len(observation_rows),
            "observation_region_moving_count": sum(
                1
                for row in observation_rows
                if row["health_state"] in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
            ),
            "unexplained_cluster_count": sum(
                1
                for cluster in cluster_records
                if cluster.classification.value == "UNEXPLAINED_STATIONARY_CLUSTER"
            ),
        }

    def _build_warmup_summary(self, *, warmup_snapshot_rows: tuple[dict, ...], actor_summaries: tuple) -> dict:
        counts = Counter(row["health_state"] for row in warmup_snapshot_rows)
        moved_after_warmup = sum(
            1
            for summary in actor_summaries
            if summary.first_meaningful_motion_delay_s is not None
            and summary.first_meaningful_motion_delay_s <= max(
                row["t_s"] for row in warmup_snapshot_rows
            )
        ) if warmup_snapshot_rows else 0
        return {
            "sample_time_s": max((row["t_s"] for row in warmup_snapshot_rows), default=0.0),
            "actor_count": len(warmup_snapshot_rows),
            "moved_after_warmup_count": moved_after_warmup,
            "health_counts": {
                state.value if hasattr(state, "value") else str(state): count
                for state, count in counts.items()
            },
        }

    def _build_regional_summary(
        self,
        *,
        latest_sample_rows: tuple[dict, ...],
        protected_regions: tuple[ProtectedRegionSpec, ...],
        observation_regions: tuple[ObservationRegionSpec, ...],
    ) -> dict:
        protected_rows = [row for row in latest_sample_rows if row.get("in_protected_region")]
        observation_rows = [row for row in latest_sample_rows if row.get("in_observation_region")]
        return {
            "protected_regions": protected_regions,
            "observation_regions": observation_regions,
            "global_actor_count": len(latest_sample_rows),
            "global_moving_count": sum(
                1
                for row in latest_sample_rows
                if row["health_state"] in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
            ),
            "protected_actor_count": len(protected_rows),
            "protected_moving_count": sum(
                1
                for row in protected_rows
                if row["health_state"] in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
            ),
            "observation_actor_count": len(observation_rows),
            "observation_moving_count": sum(
                1
                for row in observation_rows
                if row["health_state"] in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
            ),
        }

    def _build_protected_regions(
        self,
        *,
        protected_transforms: tuple[TransformSpec, ...],
        default_radius_m: float,
    ) -> tuple[ProtectedRegionSpec, ...]:
        regions = []
        for index, transform in enumerate(protected_transforms, start=1):
            regions.append(
                ProtectedRegionSpec(
                    label=f"protected_{index:02d}",
                    center=transform,
                    radius_m=float(default_radius_m),
                )
            )
        return tuple(regions)

    def _build_observation_regions(
        self,
        *,
        observation_transforms: tuple[TransformSpec, ...],
        protected_transforms: tuple[TransformSpec, ...],
        default_radius_m: float,
    ) -> tuple[ObservationRegionSpec, ...]:
        source_transforms = observation_transforms or protected_transforms
        regions = []
        for index, transform in enumerate(source_transforms, start=1):
            regions.append(
                ObservationRegionSpec(
                    label=f"observation_{index:02d}",
                    center=transform,
                    radius_m=float(default_radius_m),
                )
            )
        return tuple(regions)

    def _serializable_sample_row(self, row: dict) -> dict:
        serializable = {}
        for key, value in row.items():
            if hasattr(value, "value"):
                serializable[key] = value.value
            else:
                serializable[key] = value
        return serializable

    def _write_csv(self, path: Path, headers: tuple[str, ...], rows: list[dict]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(headers))
            writer.writeheader()
            for row in rows:
                writer.writerow({header: row.get(header) for header in headers})
        return str(path)

    def _write_jsonl(self, path: Path, rows: list[dict]) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(to_serializable(row), sort_keys=True))
                handle.write("\n")
        return str(path)

    def _empty_spawn_report(self, requested_vehicle_count: int):
        from contracts import SpawnReport

        return SpawnReport(
            requested_vehicle_count=int(requested_vehicle_count),
            available_spawn_points=0,
            candidate_spawn_points=0,
            selected_spawn_points=0,
            successful_spawns=0,
            failed_spawns=0,
            max_spawn_attempts=0,
            failed_spawn_reasons={},
            selected_blueprints=(),
            selection_records=(),
            attempt_records=(),
        )

    def _build_run_dir_name(self, *, map_name: str, profile_name: str, seed: int, repeat_index: int) -> str:
        return (
            f"{safe_slug(map_name)}__{safe_slug(profile_name)}__"
            f"s{int(seed):03d}__r{int(repeat_index) + 1:02d}"
        )

    def _aggregate_status(self, statuses: tuple[TrafficRunStatus, ...]) -> TrafficRunStatus:
        if not statuses:
            return TrafficRunStatus.FAILED
        worst = TrafficRunStatus.SUCCESS
        for status in statuses:
            worst = self._max_status(worst, status)
        return worst

    def _max_status(self, left: TrafficRunStatus, right: TrafficRunStatus) -> TrafficRunStatus:
        return left if _STATUS_ORDER[left] >= _STATUS_ORDER[right] else right

    def _role_name_from_actor(self, actor) -> str | None:
        attributes = getattr(actor, "attributes", None)
        if attributes is None:
            return None
        try:
            return attributes.get("role_name")
        except AttributeError:
            return None

    def _safe_call(self, instance, method_name: str):
        method = getattr(instance, method_name, None)
        if method is None:
            return None
        try:
            return method()
        except Exception:
            return None

    def _git_metadata(self) -> tuple[str | None, str | None]:
        repo_root = Path(__file__).resolve().parents[1]
        branch = self._git_command(repo_root, ["git", "branch", "--show-current"])
        commit = self._git_command(repo_root, ["git", "rev-parse", "HEAD"])
        return branch, commit

    def _git_command(self, cwd: Path, args: list[str]) -> str | None:
        try:
            completed = subprocess.run(
                args,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception:
            return None
        return completed.stdout.strip() or None
