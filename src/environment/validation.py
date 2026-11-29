"""Phase 1 reference-map and multi-map lifecycle validation orchestration."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from contracts import EnvironmentConfig, MapLifecycleSummary, MapValidationStatus, SweepSummary

from .reports import make_run_id, write_json
from .session import CarlaSessionManager
from .settings import normalize_map_name


DEFAULT_MULTI_MAPS = ("Town01", "Town03", "Town04", "Town05", "Town10HD_Opt")


@dataclass(frozen=True)
class ValidationPlan:
    map_names: tuple[str, ...]
    mode: str
    repeat_count: int = 2
    tick_count: int = 5
    include_exception_check: bool = True
    create_validation_actor: bool = True
    artifact_root: str = "artifacts/runs"


class SessionValidationService:
    """Run the Phase 1 reference-map sequence and full lifecycle sweep."""

    def __init__(self, session_manager: CarlaSessionManager | None = None) -> None:
        self._session_manager = session_manager or CarlaSessionManager()

    def run(self, base_config: EnvironmentConfig, plan: ValidationPlan) -> SweepSummary:
        artifact_root = Path(plan.artifact_root)
        sweep_id = make_run_id(
            "phase1a" if plan.mode == "reference" else "phase1b",
            base_config.map_name if len(plan.map_names) == 1 else plan.mode,
        )
        sweep_dir = artifact_root / sweep_id
        sweep_dir.mkdir(parents=True, exist_ok=True)

        map_summaries = []
        for map_name in plan.map_names:
            map_dir = sweep_dir / normalize_map_name(map_name)
            map_dir.mkdir(parents=True, exist_ok=True)
            attempt_summaries = []

            attempt_config = replace(base_config, map_name=map_name)
            for attempt_index in range(plan.repeat_count):
                attempt_dir = map_dir / f"attempt_{attempt_index + 1:02d}"
                attempt_dir.mkdir(parents=True, exist_ok=True)
                attempt_summaries.append(
                    self._session_manager.run_validation(
                        config=attempt_config,
                        artifact_dir=attempt_dir,
                        tick_count=plan.tick_count,
                        create_validation_actor=plan.create_validation_actor,
                        induce_exception=False,
                        attempt_kind="reference_run",
                    )
                )

            if plan.include_exception_check:
                exception_dir = map_dir / "exception_cleanup"
                exception_dir.mkdir(parents=True, exist_ok=True)
                attempt_summaries.append(
                    self._session_manager.run_validation(
                        config=attempt_config,
                        artifact_dir=exception_dir,
                        tick_count=plan.tick_count,
                        create_validation_actor=plan.create_validation_actor,
                        induce_exception=True,
                        attempt_kind="exception_cleanup",
                    )
                )

            map_summary = self._summarize_map(map_name, attempt_summaries)
            write_json(map_dir / "map_summary.json", map_summary)
            map_summaries.append(map_summary)

        status = self._aggregate_status(tuple(summary.status for summary in map_summaries))
        sweep_summary = SweepSummary(
            sweep_id=sweep_id,
            mode=plan.mode,
            status=status,
            map_summaries=tuple(map_summaries),
            artifact_root=str(sweep_dir),
            notes=tuple(
                note
                for summary in map_summaries
                for note in summary.notes
            ),
        )
        write_json(sweep_dir / "sweep_summary.json", sweep_summary)
        return sweep_summary

    def _summarize_map(self, map_name: str, attempt_summaries) -> MapLifecycleSummary:
        statuses = tuple(summary.status for summary in attempt_summaries)
        status = self._aggregate_status(statuses)
        exception_cleanup_verified = any(
            summary.expected_exception_test
            and summary.status == MapValidationStatus.SUCCESS
            and not summary.cleanup_report.remaining_project_actor_ids
            for summary in attempt_summaries
            if summary.cleanup_report is not None
        )
        if any(summary.expected_exception_test for summary in attempt_summaries) and not exception_cleanup_verified:
            status = MapValidationStatus.FAILED

        return MapLifecycleSummary(
            map_name=map_name,
            status=status,
            attempt_run_ids=tuple(summary.run_id for summary in attempt_summaries),
            normal_attempts=sum(1 for summary in attempt_summaries if not summary.expected_exception_test),
            successful_attempts=sum(1 for summary in attempt_summaries if summary.status == MapValidationStatus.SUCCESS),
            failed_attempts=sum(1 for summary in attempt_summaries if summary.status == MapValidationStatus.FAILED),
            skipped_attempts=sum(1 for summary in attempt_summaries if summary.status == MapValidationStatus.SKIPPED_NOT_AVAILABLE),
            exception_cleanup_verified=exception_cleanup_verified,
            artifact_paths=tuple(
                path
                for summary in attempt_summaries
                for path in summary.artifact_paths
            ),
            notes=tuple(
                note
                for summary in attempt_summaries
                for note in summary.notes
            ),
        )

    def _aggregate_status(self, statuses: tuple[MapValidationStatus, ...]) -> MapValidationStatus:
        if not statuses:
            return MapValidationStatus.FAILED
        if any(status == MapValidationStatus.FAILED for status in statuses):
            return MapValidationStatus.FAILED
        if any(status == MapValidationStatus.PARTIAL for status in statuses):
            return MapValidationStatus.PARTIAL
        if all(status == MapValidationStatus.SKIPPED_NOT_AVAILABLE for status in statuses):
            return MapValidationStatus.SKIPPED_NOT_AVAILABLE
        return MapValidationStatus.SUCCESS

