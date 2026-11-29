"""Runtime traffic monitoring for Phase 2 background-traffic validation."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from contracts import TrafficActorState
from contracts.traffic_types import ObservationRegionSpec, ProtectedRegionSpec, TrafficActorSummary
from .settings import transform_to_spec


try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


@dataclass
class MovementThresholds:
    moving_speed_threshold_mps: float = 0.75
    slow_speed_threshold_mps: float = 2.0
    meaningful_displacement_window_s: float = 4.0
    meaningful_displacement_threshold_m: float = 1.5
    stationary_warning_s: float = 6.0
    stationary_confirm_s: float = 12.0
    blocked_front_gap_m: float = 10.0
    sampling_interval_s: float = 1.0


@dataclass
class _ActorRuntimeState:
    blueprint_id: str
    spawn_transform_spec: object
    spawn_location_xyz: tuple[float, float, float]
    spawn_time_s: float
    position_history: deque = field(default_factory=deque)
    last_timestamp_s: float | None = None
    last_position_xyz: tuple[float, float, float] | None = None
    total_distance_travelled_m: float = 0.0
    first_meaningful_motion_delay_s: float | None = None
    last_meaningful_motion_time_s: float | None = None
    current_state: TrafficActorState = TrafficActorState.SPAWNED
    current_stopped_duration_s: float = 0.0
    max_stopped_duration_s: float = 0.0
    at_traffic_light_samples: int = 0
    at_junction_samples: int = 0
    destroyed: bool = False
    last_road_id: int | None = None
    last_section_id: int | None = None
    last_lane_id: int | None = None


class TrafficMonitor:
    """Sample and classify background-traffic behavior over time."""

    def __init__(
        self,
        *,
        world_map,
        warmup_seconds: float,
        thresholds: MovementThresholds | None = None,
        protected_regions: tuple[ProtectedRegionSpec, ...] = (),
        observation_regions: tuple[ObservationRegionSpec, ...] = (),
    ) -> None:
        self.world_map = world_map
        self.warmup_seconds = max(float(warmup_seconds), 0.0)
        self.thresholds = thresholds or MovementThresholds()
        self.protected_regions = tuple(protected_regions)
        self.observation_regions = tuple(observation_regions)
        self._actors: dict[int, _ActorRuntimeState] = {}
        self._events: list[dict] = []

    def register_actor(self, actor, timestamp_s: float) -> None:
        transform_spec = transform_to_spec(getattr(actor, "get_transform", lambda: None)())
        location = getattr(getattr(actor, "get_transform", lambda: None)(), "location", None)
        if location is None:
            xyz = (0.0, 0.0, 0.0)
        else:
            xyz = (float(location.x), float(location.y), float(location.z))
        self._actors[int(actor.id)] = _ActorRuntimeState(
            blueprint_id=str(getattr(actor, "type_id", "unknown")),
            spawn_transform_spec=transform_spec,
            spawn_location_xyz=xyz,
            spawn_time_s=float(timestamp_s),
            last_timestamp_s=float(timestamp_s),
            last_position_xyz=xyz,
            last_meaningful_motion_time_s=float(timestamp_s),
        )

    def note_destroyed(self, actor_id: int, timestamp_s: float, reason: str) -> None:
        state = self._actors.get(int(actor_id))
        if state is None:
            return
        state.destroyed = True
        previous = state.current_state
        state.current_state = TrafficActorState.DESTROYED
        if previous != state.current_state:
            self._events.append(
                {
                    "t_s": float(timestamp_s),
                    "event_type": "state_transition",
                    "actor_id": int(actor_id),
                    "from_state": previous.value,
                    "to_state": state.current_state.value,
                    "reason": str(reason),
                }
            )

    def sample(self, actors: tuple, timestamp_s: float) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
        current_rows = []
        current_events = []
        actor_lookup = {int(actor.id): actor for actor in actors if getattr(actor, "is_alive", True)}

        precomputed_waypoints = {}
        for actor_id, actor in actor_lookup.items():
            precomputed_waypoints[actor_id] = self._waypoint_for_actor(actor)

        for actor_id, runtime in self._actors.items():
            actor = actor_lookup.get(actor_id)
            if actor is None:
                if not runtime.destroyed:
                    self.note_destroyed(actor_id, timestamp_s, "actor_missing_from_world")
                row = self._destroyed_row(actor_id, runtime, timestamp_s)
                current_rows.append(row)
                continue

            row = self._build_row(
                actor=actor,
                runtime=runtime,
                timestamp_s=timestamp_s,
                actor_lookup=actor_lookup,
                precomputed_waypoints=precomputed_waypoints,
            )
            current_rows.append(row)
            if row["health_state"] != runtime.current_state:
                current_events.append(
                    {
                        "t_s": float(timestamp_s),
                        "event_type": "state_transition",
                        "actor_id": actor_id,
                        "from_state": runtime.current_state.value,
                        "to_state": row["health_state"].value,
                    }
                )
                runtime.current_state = row["health_state"]

        self._events.extend(current_events)
        return tuple(current_rows), tuple(current_events)

    def build_actor_summaries(self) -> tuple[TrafficActorSummary, ...]:
        summaries = []
        for actor_id, runtime in sorted(self._actors.items()):
            summaries.append(
                TrafficActorSummary(
                    actor_id=actor_id,
                    blueprint_id=runtime.blueprint_id,
                    spawn_transform=runtime.spawn_transform_spec,
                    final_state=runtime.current_state,
                    road_id=runtime.last_road_id,
                    lane_id=runtime.last_lane_id,
                    distance_travelled_m=float(runtime.total_distance_travelled_m),
                    first_meaningful_motion_delay_s=runtime.first_meaningful_motion_delay_s,
                    time_since_last_meaningful_movement_s=float(runtime.current_stopped_duration_s),
                    max_stopped_duration_s=float(runtime.max_stopped_duration_s),
                    at_traffic_light_samples=int(runtime.at_traffic_light_samples),
                    at_junction_samples=int(runtime.at_junction_samples),
                    destroyed=bool(runtime.destroyed),
                )
            )
        return tuple(summaries)

    @property
    def events(self) -> tuple[dict, ...]:
        return tuple(self._events)

    def _build_row(
        self,
        *,
        actor,
        runtime: _ActorRuntimeState,
        timestamp_s: float,
        actor_lookup: dict[int, object],
        precomputed_waypoints: dict[int, object],
    ) -> dict:
        location = actor.get_location()
        velocity = actor.get_velocity()
        acceleration = actor.get_acceleration()
        waypoint = precomputed_waypoints.get(int(actor.id))

        xyz = (float(location.x), float(location.y), float(location.z))
        speed_mps = math.sqrt(float(velocity.x) ** 2 + float(velocity.y) ** 2 + float(velocity.z) ** 2)
        if runtime.last_position_xyz is not None:
            runtime.total_distance_travelled_m += _distance_xyz(xyz, runtime.last_position_xyz)
        runtime.last_position_xyz = xyz
        runtime.last_timestamp_s = float(timestamp_s)
        runtime.position_history.append((float(timestamp_s), xyz, speed_mps))
        while runtime.position_history and timestamp_s - runtime.position_history[0][0] > self.thresholds.meaningful_displacement_window_s:
            runtime.position_history.popleft()

        displacement = _distance_xyz(xyz, runtime.position_history[0][1]) if runtime.position_history else 0.0
        mean_speed = (
            sum(item[2] for item in runtime.position_history) / len(runtime.position_history)
            if runtime.position_history
            else 0.0
        )
        meaningful_movement = (
            displacement >= self.thresholds.meaningful_displacement_threshold_m
            or mean_speed >= self.thresholds.moving_speed_threshold_mps
        )
        if meaningful_movement:
            if runtime.first_meaningful_motion_delay_s is None:
                runtime.first_meaningful_motion_delay_s = max(0.0, timestamp_s - runtime.spawn_time_s)
            runtime.last_meaningful_motion_time_s = float(timestamp_s)

        stopped_duration_s = 0.0
        if runtime.last_meaningful_motion_time_s is not None:
            stopped_duration_s = max(0.0, timestamp_s - runtime.last_meaningful_motion_time_s)
        runtime.current_stopped_duration_s = stopped_duration_s
        runtime.max_stopped_duration_s = max(runtime.max_stopped_duration_s, stopped_duration_s)

        at_traffic_light = False
        traffic_light_state = None
        if hasattr(actor, "is_at_traffic_light"):
            try:
                at_traffic_light = bool(actor.is_at_traffic_light())
            except Exception:
                at_traffic_light = False
        if at_traffic_light and hasattr(actor, "get_traffic_light_state"):
            try:
                traffic_light_state = str(actor.get_traffic_light_state())
            except Exception:
                traffic_light_state = None

        at_junction = bool(getattr(waypoint, "is_junction", False)) if waypoint is not None else False
        if at_traffic_light:
            runtime.at_traffic_light_samples += 1
        if at_junction:
            runtime.at_junction_samples += 1

        road_id = getattr(waypoint, "road_id", None) if waypoint is not None else None
        section_id = getattr(waypoint, "section_id", None) if waypoint is not None else None
        lane_id = getattr(waypoint, "lane_id", None) if waypoint is not None else None
        runtime.last_road_id = road_id
        runtime.last_section_id = section_id
        runtime.last_lane_id = lane_id

        front_gap_m = self._nearest_front_vehicle_gap(
            actor=actor,
            actor_lookup=actor_lookup,
            precomputed_waypoints=precomputed_waypoints,
        )

        health_state = classify_actor_health_state(
            timestamp_s=timestamp_s,
            warmup_seconds=self.warmup_seconds,
            speed_mps=speed_mps,
            meaningful_movement=meaningful_movement,
            stopped_duration_s=stopped_duration_s,
            at_traffic_light=at_traffic_light,
            traffic_light_state=traffic_light_state,
            at_junction=at_junction,
            front_vehicle_distance_m=front_gap_m,
            thresholds=self.thresholds,
        )

        return {
            "t_s": float(timestamp_s),
            "actor_id": int(actor.id),
            "blueprint_id": runtime.blueprint_id,
            "road_id": road_id,
            "section_id": section_id,
            "lane_id": lane_id,
            "x": xyz[0],
            "y": xyz[1],
            "z": xyz[2],
            "speed_mps": speed_mps,
            "acceleration_mps2": math.sqrt(float(acceleration.x) ** 2 + float(acceleration.y) ** 2 + float(acceleration.z) ** 2),
            "distance_travelled_m": runtime.total_distance_travelled_m,
            "time_since_last_meaningful_movement_s": stopped_duration_s,
            "traffic_light_state": traffic_light_state,
            "at_traffic_light": at_traffic_light,
            "at_junction": at_junction,
            "front_vehicle_distance_m": front_gap_m,
            "health_state": health_state,
            "in_protected_region": _inside_any_region(xyz, self.protected_regions),
            "in_observation_region": _inside_any_region(xyz, self.observation_regions),
        }

    def _destroyed_row(self, actor_id: int, runtime: _ActorRuntimeState, timestamp_s: float) -> dict:
        return {
            "t_s": float(timestamp_s),
            "actor_id": int(actor_id),
            "blueprint_id": runtime.blueprint_id,
            "road_id": runtime.last_road_id,
            "section_id": runtime.last_section_id,
            "lane_id": runtime.last_lane_id,
            "x": runtime.last_position_xyz[0] if runtime.last_position_xyz else None,
            "y": runtime.last_position_xyz[1] if runtime.last_position_xyz else None,
            "z": runtime.last_position_xyz[2] if runtime.last_position_xyz else None,
            "speed_mps": 0.0,
            "acceleration_mps2": 0.0,
            "distance_travelled_m": runtime.total_distance_travelled_m,
            "time_since_last_meaningful_movement_s": runtime.current_stopped_duration_s,
            "traffic_light_state": None,
            "at_traffic_light": False,
            "at_junction": False,
            "front_vehicle_distance_m": None,
            "health_state": TrafficActorState.DESTROYED,
            "in_protected_region": False,
            "in_observation_region": False,
        }

    def _waypoint_for_actor(self, actor):
        if self.world_map is None:
            return None
        try:
            location = actor.get_location()
            lane_type = carla.LaneType.Driving if carla is not None else None
            if lane_type is None:
                return self.world_map.get_waypoint(location, project_to_road=True)
            return self.world_map.get_waypoint(location, project_to_road=True, lane_type=lane_type)
        except Exception:
            return None

    def _nearest_front_vehicle_gap(self, *, actor, actor_lookup: dict[int, object], precomputed_waypoints: dict[int, object]) -> float | None:
        ego_waypoint = precomputed_waypoints.get(int(actor.id))
        if ego_waypoint is None:
            return None
        try:
            ego_transform = actor.get_transform()
            forward = ego_transform.get_forward_vector()
        except Exception:
            return None

        best = None
        ego_location = actor.get_location()
        ego_lane_id = getattr(ego_waypoint, "lane_id", None)
        ego_road_id = getattr(ego_waypoint, "road_id", None)
        for other_id, other_actor in actor_lookup.items():
            if other_id == int(actor.id):
                continue
            other_waypoint = precomputed_waypoints.get(other_id)
            if other_waypoint is None:
                continue
            if getattr(other_waypoint, "road_id", None) != ego_road_id:
                continue
            if getattr(other_waypoint, "lane_id", None) != ego_lane_id:
                continue
            try:
                other_location = other_actor.get_location()
            except Exception:
                continue
            delta_x = float(other_location.x) - float(ego_location.x)
            delta_y = float(other_location.y) - float(ego_location.y)
            longitudinal = delta_x * float(forward.x) + delta_y * float(forward.y)
            if longitudinal <= 0.0:
                continue
            distance_m = math.hypot(delta_x, delta_y)
            if best is None or distance_m < best:
                best = distance_m
        return best


def classify_actor_health_state(
    *,
    timestamp_s: float,
    warmup_seconds: float,
    speed_mps: float,
    meaningful_movement: bool,
    stopped_duration_s: float,
    at_traffic_light: bool,
    traffic_light_state: str | None,
    at_junction: bool,
    front_vehicle_distance_m: float | None,
    thresholds: MovementThresholds,
) -> TrafficActorState:
    if timestamp_s < warmup_seconds:
        return TrafficActorState.INITIALIZING
    if meaningful_movement:
        if speed_mps >= thresholds.slow_speed_threshold_mps:
            return TrafficActorState.MOVING
        return TrafficActorState.SLOW_MOVING
    if at_traffic_light and traffic_light_state is not None and ("Red" in traffic_light_state or "Yellow" in traffic_light_state):
        return TrafficActorState.TRAFFIC_LIGHT_STOP
    if front_vehicle_distance_m is not None and front_vehicle_distance_m <= thresholds.blocked_front_gap_m:
        if at_junction:
            return TrafficActorState.JUNCTION_QUEUE
        return TrafficActorState.BLOCKED_BY_VEHICLE
    if at_junction:
        return TrafficActorState.JUNCTION_QUEUE
    if stopped_duration_s >= thresholds.stationary_confirm_s:
        return TrafficActorState.CONFIRMED_STUCK
    if stopped_duration_s >= thresholds.stationary_warning_s:
        return TrafficActorState.POSSIBLY_STUCK
    if speed_mps > 0.0:
        return TrafficActorState.SLOW_MOVING
    return TrafficActorState.TEMPORARILY_STOPPED


def _inside_any_region(xyz: tuple[float, float, float], regions: tuple) -> bool:
    for region in regions:
        center = region.center
        if math.hypot(float(xyz[0]) - float(center.x), float(xyz[1]) - float(center.y)) <= float(region.radius_m):
            return True
    return False


def _distance_xyz(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(
        (float(left[0]) - float(right[0])) ** 2
        + (float(left[1]) - float(right[1])) ** 2
        + (float(left[2]) - float(right[2])) ** 2
    )
