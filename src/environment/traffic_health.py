"""Traffic-health aggregation and run classification for Phase 2."""
from __future__ import annotations

from collections import Counter

from contracts import TrafficActorState
from contracts.traffic_types import (
    StationaryClusterClassification,
    TrafficHealthSummary,
    TrafficPerformanceSummary,
    TrafficRunStatus,
)


EXEMPT_STOP_STATES = {
    TrafficActorState.TEMPORARILY_STOPPED,
    TrafficActorState.TRAFFIC_LIGHT_STOP,
    TrafficActorState.JUNCTION_QUEUE,
    TrafficActorState.BLOCKED_BY_VEHICLE,
}

NON_ACTIVE_FINAL_STATES = {
    TrafficActorState.DESTROYED,
}


def summarize_traffic_health(
    *,
    map_name: str,
    profile_name: str,
    requested_vehicle_count: int,
    spawned_vehicle_count: int,
    actor_summaries: tuple,
    cluster_records: tuple,
    cleanup_success: bool,
    candidate_exhaustion: bool,
    movement_ratio_threshold: float = 0.80,
) -> TrafficHealthSummary:
    counts = Counter(summary.final_state for summary in actor_summaries)
    exempt_stop_count = sum(counts[state] for state in EXEMPT_STOP_STATES)
    eligible_denominator = sum(
        1
        for summary in actor_summaries
        if summary.final_state not in EXEMPT_STOP_STATES
        and summary.final_state not in NON_ACTIVE_FINAL_STATES
    )
    moving_numerator = (
        counts[TrafficActorState.MOVING]
        + counts[TrafficActorState.SLOW_MOVING]
    )
    movement_ratio = (
        1.0
        if requested_vehicle_count == 0
        else (moving_numerator / max(1, eligible_denominator))
    )
    unexplained_cluster_count = sum(
        1
        for cluster in cluster_records
        if (
            cluster.classification == StationaryClusterClassification.UNEXPLAINED_STATIONARY_CLUSTER
            and len(cluster.actor_ids) >= 2
            and not cluster.moved_later
        )
    )

    notes = []
    status = TrafficRunStatus.SUCCESS
    if requested_vehicle_count == 0 and spawned_vehicle_count == 0:
        status = TrafficRunStatus.SUCCESS
        notes.append("zero_traffic_control")
    elif not cleanup_success:
        status = TrafficRunStatus.FAILED
        notes.append("cleanup_failed")
    elif requested_vehicle_count > 0 and spawned_vehicle_count == 0:
        status = TrafficRunStatus.FAILED
        notes.append("no_traffic_spawned")
    elif requested_vehicle_count > 0 and spawned_vehicle_count < max(1, int(round(requested_vehicle_count * 0.90))):
        status = TrafficRunStatus.ENVIRONMENT_INVALID
        notes.append("spawn_success_below_90pct")
    elif movement_ratio < movement_ratio_threshold:
        status = TrafficRunStatus.ENVIRONMENT_INVALID
        notes.append("movement_ratio_below_threshold")
    elif counts[TrafficActorState.CONFIRMED_STUCK] > 0:
        status = TrafficRunStatus.ENVIRONMENT_INVALID
        notes.append("confirmed_stuck_detected")
    elif unexplained_cluster_count > 0:
        status = TrafficRunStatus.ENVIRONMENT_INVALID
        notes.append("unexplained_stationary_cluster_detected")
    elif counts[TrafficActorState.POSSIBLY_STUCK] > 0 or candidate_exhaustion:
        status = TrafficRunStatus.PARTIAL
        if counts[TrafficActorState.POSSIBLY_STUCK] > 0:
            notes.append("possible_stuck_detected")
        if candidate_exhaustion:
            notes.append("spawn_candidate_exhaustion")

    return TrafficHealthSummary(
        status=status,
        map_name=str(map_name),
        profile_name=str(profile_name),
        requested_vehicle_count=int(requested_vehicle_count),
        spawned_vehicle_count=int(spawned_vehicle_count),
        moving_vehicle_count=int(counts[TrafficActorState.MOVING]),
        slow_moving_vehicle_count=int(counts[TrafficActorState.SLOW_MOVING]),
        traffic_light_stop_count=int(counts[TrafficActorState.TRAFFIC_LIGHT_STOP]),
        junction_queue_count=int(counts[TrafficActorState.JUNCTION_QUEUE]),
        blocked_by_vehicle_count=int(counts[TrafficActorState.BLOCKED_BY_VEHICLE]),
        possibly_stuck_count=int(counts[TrafficActorState.POSSIBLY_STUCK]),
        confirmed_stuck_count=int(counts[TrafficActorState.CONFIRMED_STUCK]),
        destroyed_count=int(counts[TrafficActorState.DESTROYED]),
        invalid_count=int(counts[TrafficActorState.INVALID] + counts[TrafficActorState.UNKNOWN]),
        unexplained_stationary_cluster_count=int(unexplained_cluster_count),
        candidate_exhaustion=bool(candidate_exhaustion),
        movement_ratio=float(movement_ratio),
        exempt_stop_count=int(exempt_stop_count),
        cleanup_success=bool(cleanup_success),
        notes=tuple(notes),
    )


def build_performance_summary(
    *,
    ticks_requested: int,
    ticks_completed: int,
    fixed_delta_seconds: float,
    wall_clock_samples_s: list[float],
    actor_count_peak: int,
    map_name: str,
    profile_name: str,
    rendering_mode: str | None = None,
) -> TrafficPerformanceSummary:
    wall_time = float(sum(wall_clock_samples_s))
    simulation_time = float(ticks_completed) * float(fixed_delta_seconds)
    average_tick = wall_time / max(1, len(wall_clock_samples_s))
    max_tick = max(wall_clock_samples_s) if wall_clock_samples_s else 0.0
    return TrafficPerformanceSummary(
        ticks_requested=int(ticks_requested),
        ticks_completed=int(ticks_completed),
        simulation_time_seconds=simulation_time,
        wall_clock_time_seconds=wall_time,
        real_time_factor=simulation_time / wall_time if wall_time > 0.0 else 0.0,
        average_wall_clock_per_tick_s=average_tick,
        max_wall_clock_per_tick_s=max_tick,
        actor_count_peak=int(actor_count_peak),
        map_name=str(map_name),
        profile_name=str(profile_name),
        rendering_mode=rendering_mode,
    )
