"""CARLA session-management layer for Phase 1 lifecycle validation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import traceback
import time

from contracts import (
    ActorInventoryEntry,
    ActorRole,
    CleanupAction,
    CleanupReport,
    ConnectionReport,
    EnvironmentConfig,
    ExceptionReport,
    MapLoadReport,
    MapValidationStatus,
    SessionSummary,
    TrafficManagerReport,
)
from .actor_registry import ProjectActorRegistry, build_project_role_name, parse_project_role_name
from .reports import make_run_id, utc_timestamp, write_json
from .settings import (
    apply_session_settings,
    capture_world_settings,
    map_names_match,
    normalize_map_name,
    resolve_requested_map_name,
    restore_world_settings,
    world_settings_match,
)

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


class IntentionalValidationError(RuntimeError):
    """Raised only to confirm cleanup behavior during Phase 1."""


class ConnectionFailedError(RuntimeError):
    """Raised when the CARLA server cannot be reached during setup."""

    def __init__(self, report: ConnectionReport):
        super().__init__(report.error or "CARLA connection failed.")
        self.report = report


class SessionScope:
    """Minimal context manager used to prove cleanup always runs."""

    def __init__(self, finalizer):
        self._finalizer = finalizer

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._finalizer(exc)
        return False


class CarlaSessionManager:
    """Own the lifecycle of one CARLA validation attempt."""

    def __init__(
        self,
        client_factory=None,
        monotonic=None,
        wall_clock=None,
        sleep=None,
    ) -> None:
        self._client_factory = client_factory
        self._monotonic = monotonic or time.perf_counter
        self._wall_clock = wall_clock or time.time
        self._sleep = sleep or time.sleep

    def run_validation(
        self,
        config: EnvironmentConfig,
        artifact_dir: Path | str,
        tick_count: int | None = None,
        create_validation_actor: bool = True,
        induce_exception: bool = False,
        attempt_kind: str = "normal",
    ) -> SessionSummary:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        run_id = artifact_dir.name or make_run_id("phase1", config.map_name)
        requested_tick_count = int(tick_count or config.validation_tick_count)
        manifest = {
            "run_id": run_id,
            "phase": "phase1",
            "attempt_kind": attempt_kind,
            "expected_exception_test": bool(induce_exception),
            "tick_count_requested": requested_tick_count,
            "created_at_utc": utc_timestamp(),
            "config": config,
        }

        artifact_paths = []
        artifact_paths.append(write_json(artifact_dir / "run_manifest.json", manifest))

        registry = ProjectActorRegistry()
        owned_actors: dict[int, object] = {}
        cleanup_actions: list[CleanupAction] = []
        notes: list[str] = []
        status = MapValidationStatus.FAILED
        final_map_name = None
        tick_count_completed = 0

        connection_report = None
        map_load_report = None
        traffic_manager_report = None
        world_settings_before = None
        world_settings_applied = None
        world_settings_after = None
        cleanup_report = None
        actor_inventory_before: tuple[ActorInventoryEntry, ...] = ()
        actor_inventory_after_setup: tuple[ActorInventoryEntry, ...] = ()
        actor_inventory_after_cleanup: tuple[ActorInventoryEntry, ...] = ()
        exception_report = ExceptionReport(False, None, None, None)

        client = None
        world = None
        traffic_manager = None
        original_settings = None

        try:
            with SessionScope(lambda exc: None):
                client, world, connection_report = self._connect(config)
                artifact_paths.append(
                    write_json(artifact_dir / "connection_report.json", connection_report)
                )

                available_maps = self._get_available_maps(client)
                current_map_name = normalize_map_name(world.get_map().name)
                resolved_map_name = (
                    resolve_requested_map_name(config.map_name, available_maps)
                    if available_maps
                    else config.map_name
                )

                if available_maps and resolved_map_name is None:
                    status = MapValidationStatus.SKIPPED_NOT_AVAILABLE
                    map_load_report = MapLoadReport(
                        requested_map_name=config.map_name,
                        resolved_map_name=None,
                        original_map_name=current_map_name,
                        final_map_name=current_map_name,
                        load_performed=False,
                        load_duration_s=0.0,
                        available_maps=available_maps,
                        error="Requested map is not available on this CARLA server.",
                    )
                    final_map_name = current_map_name
                    notes.append("Requested map was skipped because it is not available.")
                    return self._finalize_summary(
                        artifact_dir=artifact_dir,
                        artifact_paths=artifact_paths,
                        run_id=run_id,
                        status=status,
                        requested_map_name=config.map_name,
                        final_map_name=final_map_name,
                        attempt_kind=attempt_kind,
                        expected_exception_test=induce_exception,
                        tick_count_requested=requested_tick_count,
                        tick_count_completed=tick_count_completed,
                        connection_report=connection_report,
                        map_load_report=map_load_report,
                        traffic_manager_report=traffic_manager_report,
                        world_settings_before=world_settings_before,
                        world_settings_applied=world_settings_applied,
                        world_settings_after=world_settings_after,
                        cleanup_report=cleanup_report,
                        exception_report=exception_report,
                        actor_inventory_before=actor_inventory_before,
                        actor_inventory_after_setup=actor_inventory_after_setup,
                        actor_inventory_after_cleanup=actor_inventory_after_cleanup,
                        notes=notes,
                    )

                world, map_load_report = self._load_map_if_needed(
                    client=client,
                    world=world,
                    requested_map_name=config.map_name,
                    resolved_map_name=resolved_map_name or config.map_name,
                    available_maps=available_maps,
                    timeout_seconds=config.timeout_seconds,
                )
                artifact_paths.append(
                    write_json(artifact_dir / "map_load_report.json", map_load_report)
                )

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

                traffic_manager, traffic_manager_report = self._configure_traffic_manager(client, config)
                artifact_paths.append(
                    write_json(artifact_dir / "traffic_manager_report.json", traffic_manager_report)
                )
                if not traffic_manager_report.configuration_succeeded:
                    raise RuntimeError(
                        traffic_manager_report.error or "Traffic Manager configuration failed."
                    )

                if create_validation_actor:
                    actor = self._spawn_validation_actor(world, config)
                    registry.register(
                        actor=actor,
                        project_role=ActorRole.VALIDATION_ACTOR,
                        map_name=final_map_name,
                        created_timestamp_s=self._wall_clock(),
                    )
                    owned_actors[int(actor.id)] = actor

                actor_inventory_after_setup = self._inventory_world(world, config.project_role_prefix)
                artifact_paths.append(
                    write_json(
                        artifact_dir / "actor_inventory_after_setup.json",
                        actor_inventory_after_setup,
                    )
                )

                world.tick()
                for _ in range(requested_tick_count):
                    world.tick()
                    tick_count_completed += 1
                    if induce_exception and tick_count_completed >= max(1, requested_tick_count // 2):
                        raise IntentionalValidationError(
                            "Intentional Phase 1 exception to validate cleanup."
                        )
                status = MapValidationStatus.SUCCESS
        except ConnectionFailedError as exc:
            connection_report = exc.report
            notes.append(exc.report.error or "CARLA connection failed.")
            status = MapValidationStatus.FAILED
        except IntentionalValidationError as exc:
            exception_report = ExceptionReport(
                raised=True,
                exception_type=type(exc).__name__,
                message=str(exc),
                traceback_text="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            )
            notes.append("Intentional exception was raised and cleanup verification continued.")
            status = MapValidationStatus.SUCCESS
        except Exception as exc:  # pragma: no cover - exercised in live validation.
            exception_report = ExceptionReport(
                raised=True,
                exception_type=type(exc).__name__,
                message=str(exc),
                traceback_text="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            )
            notes.append(str(exc))
            if status != MapValidationStatus.SKIPPED_NOT_AVAILABLE:
                status = MapValidationStatus.FAILED
        finally:
            cleanup_report, world_settings_after, actor_inventory_after_cleanup = self._cleanup_and_restore(
                client=client,
                world=world,
                traffic_manager=traffic_manager,
                original_settings=original_settings,
                registry=registry,
                owned_actors=owned_actors,
                role_prefix=config.project_role_prefix,
                cleanup_actions=cleanup_actions,
            )

            if world_settings_before is not None and world_settings_after is not None:
                if not world_settings_match(world_settings_before, world_settings_after):
                    notes.append("World settings were not fully restored to their original values.")
                    status = MapValidationStatus.FAILED

            if cleanup_report is not None:
                if not cleanup_report.all_project_actors_destroyed:
                    notes.append("Project-owned actors remained after cleanup.")
                    status = MapValidationStatus.FAILED
                if cleanup_report.restoration_attempted and not cleanup_report.restoration_succeeded:
                    notes.append("World settings restoration failed during cleanup.")
                    status = MapValidationStatus.FAILED

        return self._finalize_summary(
            artifact_dir=artifact_dir,
            artifact_paths=artifact_paths,
            run_id=run_id,
            status=status,
            requested_map_name=config.map_name,
            final_map_name=final_map_name,
            attempt_kind=attempt_kind,
            expected_exception_test=induce_exception,
            tick_count_requested=requested_tick_count,
            tick_count_completed=tick_count_completed,
            connection_report=connection_report,
            map_load_report=map_load_report,
            traffic_manager_report=traffic_manager_report,
            world_settings_before=world_settings_before,
            world_settings_applied=world_settings_applied,
            world_settings_after=world_settings_after,
            cleanup_report=cleanup_report,
            exception_report=exception_report,
            actor_inventory_before=actor_inventory_before,
            actor_inventory_after_setup=actor_inventory_after_setup,
            actor_inventory_after_cleanup=actor_inventory_after_cleanup,
            notes=notes,
        )

    def _connect(self, config: EnvironmentConfig):
        if self._client_factory is None:
            if carla is None:
                raise RuntimeError("CARLA Python API is not available in this environment.")
            client_factory = carla.Client
        else:
            client_factory = self._client_factory

        start_time = self._monotonic()
        try:
            client = client_factory(config.normalized_host, config.port)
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
        except Exception as exc:  # pragma: no cover - exercised in live validation.
            report = ConnectionReport(
                reachable=False,
                requested_map_name=config.map_name,
                current_map_name=None,
                client_version=None,
                server_version=None,
                connection_duration_s=self._monotonic() - start_time,
                error=str(exc),
            )
            raise ConnectionFailedError(report) from exc

    def _get_available_maps(self, client) -> tuple[str, ...]:
        try:
            maps = tuple(client.get_available_maps())
        except Exception:
            return ()
        return maps

    def _load_map_if_needed(
        self,
        client,
        world,
        requested_map_name: str,
        resolved_map_name: str,
        available_maps: tuple[str, ...],
        timeout_seconds: float,
    ):
        original_map_name = normalize_map_name(world.get_map().name)
        start_time = self._monotonic()
        load_performed = not map_names_match(original_map_name, resolved_map_name)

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
                raise RuntimeError(
                    f"Timed out while loading map {resolved_map_name}."
                )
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

    def _configure_traffic_manager(self, client, config: EnvironmentConfig):
        traffic_manager = client.get_trafficmanager(config.traffic_manager_port)
        try:
            traffic_manager.set_synchronous_mode(bool(config.synchronous_mode))
            traffic_manager.set_random_device_seed(int(config.seed))
            traffic_manager.set_hybrid_physics_mode(bool(config.hybrid_physics_enabled))
            if config.hybrid_physics_enabled and hasattr(traffic_manager, "set_hybrid_physics_radius"):
                traffic_manager.set_hybrid_physics_radius(float(config.hybrid_physics_radius_m))
            report = TrafficManagerReport(
                port=config.traffic_manager_port,
                synchronous_mode=bool(config.synchronous_mode),
                seed=int(config.seed),
                hybrid_physics_enabled=bool(config.hybrid_physics_enabled),
                hybrid_physics_radius_m=float(config.hybrid_physics_radius_m),
                configuration_succeeded=True,
            )
        except Exception as exc:  # pragma: no cover - exercised in live validation.
            report = TrafficManagerReport(
                port=config.traffic_manager_port,
                synchronous_mode=bool(config.synchronous_mode),
                seed=int(config.seed),
                hybrid_physics_enabled=bool(config.hybrid_physics_enabled),
                hybrid_physics_radius_m=float(config.hybrid_physics_radius_m),
                configuration_succeeded=False,
                error=str(exc),
            )
        return traffic_manager, report

    def _spawn_validation_actor(self, world, config: EnvironmentConfig):
        blueprint_library = world.get_blueprint_library()
        vehicle_blueprints = [
            blueprint
            for blueprint in blueprint_library.filter("vehicle.*")
            if not blueprint.has_attribute("number_of_wheels")
            or int(blueprint.get_attribute("number_of_wheels").as_int()) == 4
        ]
        if not vehicle_blueprints:
            raise RuntimeError("No suitable validation vehicle blueprints were found.")

        spawn_points = list(world.get_map().get_spawn_points())
        if not spawn_points:
            raise RuntimeError("The map does not provide any vehicle spawn points.")

        blueprint = vehicle_blueprints[0]
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute(
                "role_name",
                build_project_role_name(config.project_role_prefix, ActorRole.VALIDATION_ACTOR),
            )

        for spawn_point in spawn_points:
            actor = world.try_spawn_actor(blueprint, spawn_point)
            if actor is not None:
                return actor
        raise RuntimeError("Failed to spawn a validation actor on any available spawn point.")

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

    def _destroy_stale_project_actors(self, world, role_prefix: str, phase: str) -> list[CleanupAction]:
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
        client,
        world,
        traffic_manager,
        original_settings,
        registry: ProjectActorRegistry,
        owned_actors: dict[int, object],
        role_prefix: str,
        cleanup_actions: list[CleanupAction],
    ):
        restoration_succeeded = False
        restoration_attempted = original_settings is not None and world is not None
        error_message = None

        for actor_id, actor in self._ordered_cleanup_targets(owned_actors).items():
            action = self._destroy_actor(actor, phase="final_cleanup")
            cleanup_actions.append(action)
            registry.mark_destroyed(actor_id, action.success, action.message)

        if traffic_manager is not None:
            try:
                traffic_manager.set_synchronous_mode(False)
            except Exception as exc:  # pragma: no cover - exercised in live validation.
                error_message = str(exc)

        world_settings_after = None
        if restoration_attempted:
            try:
                world_settings_after = restore_world_settings(world, original_settings)
                restoration_succeeded = True
            except Exception as exc:  # pragma: no cover - exercised in live validation.
                restoration_succeeded = False
                error_message = str(exc)

        actor_inventory_after_cleanup = self._inventory_world(world, role_prefix)
        remaining_ids = tuple(
            entry.actor_id
            for entry in actor_inventory_after_cleanup
            if entry.project_role is not None and entry.alive
        )
        cleanup_report = CleanupReport(
            pre_cleanup_stale_actor_count=sum(1 for action in cleanup_actions if action.phase == "pre_run_cleanup"),
            registered_actor_count=len(registry.all_records()),
            actions=tuple(cleanup_actions),
            all_project_actors_destroyed=not remaining_ids,
            restoration_attempted=restoration_attempted,
            restoration_succeeded=restoration_succeeded if restoration_attempted else True,
            remaining_project_actor_ids=remaining_ids,
            error=error_message,
        )
        return cleanup_report, world_settings_after, actor_inventory_after_cleanup

    def _ordered_cleanup_targets(self, owned_actors: dict[int, object]) -> dict[int, object]:
        def sort_key(item):
            actor = item[1]
            actor_type = str(getattr(actor, "type_id", ""))
            if actor_type.startswith("sensor."):
                return (0, item[0])
            if actor_type.startswith("controller.ai.walker"):
                return (1, item[0])
            if actor_type.startswith("walker."):
                return (2, item[0])
            return (3, item[0])

        return dict(sorted(owned_actors.items(), key=sort_key))

    def _destroy_actor(self, actor, phase: str) -> CleanupAction:
        actor_id = int(getattr(actor, "id", -1))
        actor_type = str(getattr(actor, "type_id", "unknown"))
        role_name = self._role_name_from_actor(actor)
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
        except Exception as exc:  # pragma: no cover - exercised in live validation.
            return CleanupAction(
                actor_id=actor_id,
                actor_type=actor_type,
                role_name=role_name,
                phase=phase,
                success=False,
                message=str(exc),
            )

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

    def _finalize_summary(
        self,
        artifact_dir: Path,
        artifact_paths: list[str],
        run_id: str,
        status: MapValidationStatus,
        requested_map_name: str,
        final_map_name: str | None,
        attempt_kind: str,
        expected_exception_test: bool,
        tick_count_requested: int,
        tick_count_completed: int,
        connection_report,
        map_load_report,
        traffic_manager_report,
        world_settings_before,
        world_settings_applied,
        world_settings_after,
        cleanup_report,
        exception_report,
        actor_inventory_before,
        actor_inventory_after_setup,
        actor_inventory_after_cleanup,
        notes,
    ) -> SessionSummary:
        artifact_paths.append(write_json(artifact_dir / "exception_report.json", exception_report))
        if connection_report is not None:
            artifact_paths.append(write_json(artifact_dir / "connection_report.json", connection_report))
        if map_load_report is not None:
            artifact_paths.append(write_json(artifact_dir / "map_load_report.json", map_load_report))
        if traffic_manager_report is not None:
            artifact_paths.append(write_json(artifact_dir / "traffic_manager_report.json", traffic_manager_report))
        if world_settings_before is not None:
            artifact_paths.append(write_json(artifact_dir / "world_settings_before.json", world_settings_before))
        if world_settings_applied is not None:
            artifact_paths.append(write_json(artifact_dir / "world_settings_applied.json", world_settings_applied))
        if cleanup_report is not None:
            artifact_paths.append(write_json(artifact_dir / "cleanup_report.json", cleanup_report))
        if world_settings_after is not None:
            artifact_paths.append(write_json(artifact_dir / "world_settings_after.json", world_settings_after))
        artifact_paths.append(
            write_json(
                artifact_dir / "actor_inventory_after_cleanup.json",
                actor_inventory_after_cleanup,
            )
        )

        summary = SessionSummary(
            run_id=run_id,
            status=status,
            requested_map_name=requested_map_name,
            final_map_name=final_map_name,
            attempt_kind=attempt_kind,
            expected_exception_test=bool(expected_exception_test),
            tick_count_requested=tick_count_requested,
            tick_count_completed=tick_count_completed,
            connection_report=connection_report,
            map_load_report=map_load_report,
            traffic_manager_report=traffic_manager_report,
            world_settings_before=world_settings_before,
            world_settings_applied=world_settings_applied,
            world_settings_after=world_settings_after,
            cleanup_report=cleanup_report,
            exception_report=exception_report,
            actor_inventory_before_count=len(actor_inventory_before),
            actor_inventory_after_setup_count=len(actor_inventory_after_setup),
            actor_inventory_after_cleanup_count=len(actor_inventory_after_cleanup),
            artifact_paths=tuple(dict.fromkeys(artifact_paths)),
            notes=tuple(notes),
        )
        write_json(artifact_dir / "session_summary.json", summary)
        return summary
