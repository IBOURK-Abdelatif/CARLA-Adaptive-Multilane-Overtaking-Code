"""Stationary-cluster detection and classification for Phase 2 traffic health."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from contracts import TrafficActorState
from contracts.traffic_types import StationaryClusterClassification, TrafficClusterRecord


STATIONARY_STATES = {
    TrafficActorState.TEMPORARILY_STOPPED,
    TrafficActorState.TRAFFIC_LIGHT_STOP,
    TrafficActorState.JUNCTION_QUEUE,
    TrafficActorState.BLOCKED_BY_VEHICLE,
    TrafficActorState.POSSIBLY_STUCK,
    TrafficActorState.CONFIRMED_STUCK,
}


@dataclass
class _ClusterTracker:
    actor_ids: tuple[int, ...]
    start_time_s: float
    last_seen_time_s: float
    classification: StationaryClusterClassification
    center_x: float
    center_y: float
    road_id: int | None
    lane_id: int | None
    nearby_traffic_light_state: str | None
    nearby_junction: bool
    moved_later: bool = False


class StationaryClusterMonitor:
    """Track persistent stationary clusters across traffic-health samples."""

    def __init__(self, cluster_radius_m: float = 12.0, spawn_cluster_window_s: float = 6.0) -> None:
        self.cluster_radius_m = max(float(cluster_radius_m), 1.0)
        self.spawn_cluster_window_s = max(float(spawn_cluster_window_s), 0.0)
        self._active: dict[tuple[int, ...], _ClusterTracker] = {}
        self._finalized: list[TrafficClusterRecord] = []

    def update(self, timestamp_s: float, actor_samples: tuple[dict, ...]) -> tuple[TrafficClusterRecord, ...]:
        stationary = [sample for sample in actor_samples if sample.get("health_state") in STATIONARY_STATES]
        clusters = _group_stationary_samples(stationary, self.cluster_radius_m)
        active_keys = set()

        moving_actor_ids = {
            int(sample["actor_id"])
            for sample in actor_samples
            if sample.get("health_state") in {TrafficActorState.MOVING, TrafficActorState.SLOW_MOVING}
        }
        for tracker in self._active.values():
            if moving_actor_ids.intersection(tracker.actor_ids):
                tracker.moved_later = True

        current_records = []
        for cluster_index, cluster_samples in enumerate(clusters, start=1):
            key = tuple(sorted(int(sample["actor_id"]) for sample in cluster_samples))
            active_keys.add(key)
            classification = classify_stationary_cluster(
                cluster_samples,
                timestamp_s=timestamp_s,
                spawn_cluster_window_s=self.spawn_cluster_window_s,
            )
            center_x = sum(float(sample["x"]) for sample in cluster_samples) / len(cluster_samples)
            center_y = sum(float(sample["y"]) for sample in cluster_samples) / len(cluster_samples)
            road_id = cluster_samples[0].get("road_id")
            lane_id = cluster_samples[0].get("lane_id")
            light_states = [sample.get("traffic_light_state") for sample in cluster_samples if sample.get("traffic_light_state")]
            nearby_traffic_light_state = light_states[0] if light_states else None
            nearby_junction = any(bool(sample.get("at_junction")) for sample in cluster_samples)

            tracker = self._active.get(key)
            if tracker is None:
                tracker = _ClusterTracker(
                    actor_ids=key,
                    start_time_s=float(timestamp_s),
                    last_seen_time_s=float(timestamp_s),
                    classification=classification,
                    center_x=center_x,
                    center_y=center_y,
                    road_id=road_id,
                    lane_id=lane_id,
                    nearby_traffic_light_state=nearby_traffic_light_state,
                    nearby_junction=nearby_junction,
                )
                self._active[key] = tracker
            else:
                tracker.last_seen_time_s = float(timestamp_s)
                tracker.classification = classification
                tracker.center_x = center_x
                tracker.center_y = center_y
                tracker.road_id = road_id
                tracker.lane_id = lane_id
                tracker.nearby_traffic_light_state = nearby_traffic_light_state
                tracker.nearby_junction = nearby_junction

            current_records.append(
                TrafficClusterRecord(
                    cluster_id=f"cluster_{cluster_index:03d}",
                    actor_ids=tracker.actor_ids,
                    classification=tracker.classification,
                    center_x=tracker.center_x,
                    center_y=tracker.center_y,
                    road_id=tracker.road_id,
                    lane_id=tracker.lane_id,
                    duration_s=tracker.last_seen_time_s - tracker.start_time_s,
                    nearby_traffic_light_state=tracker.nearby_traffic_light_state,
                    nearby_junction=tracker.nearby_junction,
                    moved_later=tracker.moved_later,
                )
            )

        for key in tuple(self._active):
            if key in active_keys:
                continue
            tracker = self._active.pop(key)
            self._finalized.append(
                TrafficClusterRecord(
                    cluster_id=f"cluster_{len(self._finalized) + 1:03d}",
                    actor_ids=tracker.actor_ids,
                    classification=tracker.classification,
                    center_x=tracker.center_x,
                    center_y=tracker.center_y,
                    road_id=tracker.road_id,
                    lane_id=tracker.lane_id,
                    duration_s=tracker.last_seen_time_s - tracker.start_time_s,
                    nearby_traffic_light_state=tracker.nearby_traffic_light_state,
                    nearby_junction=tracker.nearby_junction,
                    moved_later=tracker.moved_later,
                )
            )

        return tuple(current_records)

    def finalize(self) -> tuple[TrafficClusterRecord, ...]:
        for key in tuple(self._active):
            tracker = self._active.pop(key)
            self._finalized.append(
                TrafficClusterRecord(
                    cluster_id=f"cluster_{len(self._finalized) + 1:03d}",
                    actor_ids=tracker.actor_ids,
                    classification=tracker.classification,
                    center_x=tracker.center_x,
                    center_y=tracker.center_y,
                    road_id=tracker.road_id,
                    lane_id=tracker.lane_id,
                    duration_s=tracker.last_seen_time_s - tracker.start_time_s,
                    nearby_traffic_light_state=tracker.nearby_traffic_light_state,
                    nearby_junction=tracker.nearby_junction,
                    moved_later=tracker.moved_later,
                )
            )
        return tuple(self._finalized)


def classify_stationary_cluster(
    cluster_samples: list[dict],
    *,
    timestamp_s: float,
    spawn_cluster_window_s: float,
) -> StationaryClusterClassification:
    if any(sample.get("health_state") == TrafficActorState.TRAFFIC_LIGHT_STOP for sample in cluster_samples):
        return StationaryClusterClassification.VALID_TRAFFIC_LIGHT_QUEUE
    if any(bool(sample.get("at_junction")) for sample in cluster_samples):
        return StationaryClusterClassification.VALID_JUNCTION_QUEUE
    if any(sample.get("health_state") == TrafficActorState.BLOCKED_BY_VEHICLE for sample in cluster_samples):
        return StationaryClusterClassification.TEMPORARY_CONGESTION
    if timestamp_s <= spawn_cluster_window_s:
        return StationaryClusterClassification.POSSIBLE_SPAWN_CLUSTER
    return StationaryClusterClassification.UNEXPLAINED_STATIONARY_CLUSTER


def _group_stationary_samples(samples: list[dict], radius_m: float) -> list[list[dict]]:
    groups = []
    remaining = list(samples)
    while remaining:
        seed = remaining.pop(0)
        group = [seed]
        changed = True
        while changed:
            changed = False
            next_remaining = []
            for sample in remaining:
                if any(_distance_xy(sample, member) <= radius_m for member in group):
                    group.append(sample)
                    changed = True
                else:
                    next_remaining.append(sample)
            remaining = next_remaining
        if len(group) >= 2:
            groups.append(group)
    return groups


def _distance_xy(left: dict, right: dict) -> float:
    return math.hypot(float(left["x"]) - float(right["x"]), float(left["y"]) - float(right["y"]))
