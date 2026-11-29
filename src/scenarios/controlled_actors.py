"""Controlled scenario-actor spawning and motion handling for Phase 4."""
from __future__ import annotations

from dataclasses import dataclass
import random

from contracts import ActorRole, ControlledActorRole, ScenarioActorSpec
from environment.actor_registry import build_project_role_name
from environment.traffic_config import DEFAULT_BLUEPRINT_FILTER
from environment.traffic_manager import TrafficSpeedAssignmentRecord
from environment.vehicle_blueprints import choose_vehicle_blueprint, filter_vehicle_blueprints, resolve_standard_passenger_blueprint
from .profiles import speed_for_motion_profile


try:
    import carla
except ImportError:  # pragma: no cover - live CARLA only
    carla = None


@dataclass
class ControlledActorHandle:
    role: ControlledActorRole
    actor: object
    spec: ScenarioActorSpec
    blueprint_id: str
    color: str | None
    role_name: str
    current_target_speed_kmh: float


def spawn_controlled_actors(
    *,
    world,
    registry,
    role_prefix: str,
    actor_specs: tuple[ScenarioActorSpec, ...],
    map_name: str,
    created_timestamp_s: float,
    seed: int,
) -> tuple[ControlledActorHandle, ...]:
    blueprint_library = world.get_blueprint_library()
    blueprints = filter_vehicle_blueprints(blueprint_library, _default_blueprint_filter())
    rng = random.Random(int(seed))
    world_map = world.get_map()
    handles = []
    selected_blueprint_ids: list[str] = []
    for spec in actor_specs:
        role_name = build_project_role_name(role_prefix, _environment_actor_role(spec.role))
        color = spec.color
        if spec.role in {ControlledActorRole.EGO, ControlledActorRole.LEAD}:
            blueprint, color = resolve_standard_passenger_blueprint(
                blueprint_library,
                config=DEFAULT_BLUEPRINT_FILTER,
                rng=rng,
                role_name=role_name,
                requested_blueprint_id=spec.blueprint_id,
                requested_color=spec.color,
                avoid_blueprint_ids=tuple(selected_blueprint_ids) if spec.role == ControlledActorRole.LEAD else (),
            )
        else:
            blueprint = choose_vehicle_blueprint(blueprints, rng, role_name)
        transform = _resolve_spawn_transform(world_map, spec)
        actor = world.try_spawn_actor(blueprint, transform)
        if actor is None:
            raise RuntimeError(f"Failed to spawn controlled actor for role {spec.role.value}")
        registry.register(
            actor=actor,
            project_role=_environment_actor_role(spec.role),
            map_name=map_name,
            created_timestamp_s=float(created_timestamp_s),
        )
        blueprint_id = str(getattr(blueprint, "id", getattr(blueprint, "type_id", "unknown")))
        selected_blueprint_ids.append(blueprint_id)
        handles.append(
            ControlledActorHandle(
                role=spec.role,
                actor=actor,
                spec=spec,
                blueprint_id=blueprint_id,
                color=None if color is None else str(color),
                role_name=role_name,
                current_target_speed_kmh=float(spec.initial_speed_kmh),
            )
        )
    return tuple(handles)


def apply_initial_motion_profiles(handles: tuple[ControlledActorHandle, ...], *, tm_controller) -> tuple[dict, ...]:
    events = []
    for handle in handles:
        if handle.role == ControlledActorRole.EGO or handle.spec.motion_profile.value == "STATIONARY":
            _apply_stationary_hold(handle.actor)
            events.append(
                {
                    "t_s": 0.0,
                    "event_type": "controlled_actor_stationary",
                    "actor_role": handle.role.value,
                    "actor_id": int(handle.actor.id),
                    "value": 0.0,
                    "detail": "held stationary for Phase 4 validation",
                }
            )
            continue
        tm_controller.enable_actor_autopilot(handle.actor)
        desired_speed = speed_for_motion_profile(handle.spec.motion_profile, handle.spec.profile_parameters, 0.0)
        handle.current_target_speed_kmh = float(desired_speed)
        _apply_tm_speed_target(tm_controller, handle.actor, float(desired_speed))
        events.append(
            {
                "t_s": 0.0,
                "event_type": "controlled_actor_profile_start",
                "actor_role": handle.role.value,
                "actor_id": int(handle.actor.id),
                "value": round(float(desired_speed), 3),
                "detail": handle.spec.motion_profile.value,
            }
        )
    return tuple(events)


def update_motion_profiles(
    handles: tuple[ControlledActorHandle, ...],
    *,
    tm_controller,
    elapsed_s: float,
    tolerance_kmh: float = 0.35,
) -> tuple[dict, ...]:
    events = []
    for handle in handles:
        if handle.role == ControlledActorRole.EGO or handle.spec.motion_profile.value == "STATIONARY":
            continue
        desired_speed = float(
            speed_for_motion_profile(
                handle.spec.motion_profile,
                handle.spec.profile_parameters,
                elapsed_s,
            )
        )
        if abs(desired_speed - float(handle.current_target_speed_kmh)) < float(tolerance_kmh):
            continue
        handle.current_target_speed_kmh = desired_speed
        _apply_tm_speed_target(tm_controller, handle.actor, desired_speed)
        events.append(
            {
                "t_s": round(float(elapsed_s), 3),
                "event_type": "controlled_actor_speed_update",
                "actor_role": handle.role.value,
                "actor_id": int(handle.actor.id),
                "value": round(float(desired_speed), 3),
                "detail": handle.spec.motion_profile.value,
            }
        )
    return tuple(events)


def controlled_actor_inventory_rows(handles: tuple[ControlledActorHandle, ...]) -> tuple[dict, ...]:
    rows = []
    for handle in handles:
        rows.append(
            {
                "actor_category": handle.spec.actor_category.value,
                "actor_role": handle.role.value,
                "actor_label": handle.spec.actor_label,
                "actor_id": int(handle.actor.id),
                "blueprint_id": handle.blueprint_id,
                "color": handle.color,
                "lane_id": handle.spec.spawn_spec.lane_id,
                "lane_rank": handle.spec.spawn_spec.target_lane_rank,
                "road_id": handle.spec.spawn_spec.road_id,
                "section_id": handle.spec.spawn_spec.section_id,
                "route_distance_m": round(float(handle.spec.spawn_spec.route_distance_m), 3),
                "initial_speed_kmh": round(float(handle.spec.initial_speed_kmh), 3),
                "desired_speed_kmh": round(float(handle.current_target_speed_kmh), 3),
                "motion_profile": handle.spec.motion_profile.value,
            }
        )
    return tuple(rows)


def controlled_actor_state_rows(
    handles: tuple[ControlledActorHandle, ...],
    *,
    timestamp_s: float,
    world_map=None,
) -> tuple[dict, ...]:
    rows = []
    for handle in handles:
        actor = handle.actor
        transform = actor.get_transform()
        velocity = actor.get_velocity()
        speed_mps = (float(velocity.x) ** 2 + float(velocity.y) ** 2 + float(velocity.z) ** 2) ** 0.5
        waypoint = None
        if world_map is not None:
            try:
                lane_type = carla.LaneType.Driving if carla is not None else None
                if lane_type is not None:
                    waypoint = world_map.get_waypoint(actor.get_location(), project_to_road=True, lane_type=lane_type)
                else:
                    waypoint = world_map.get_waypoint(actor.get_location(), project_to_road=True)
            except Exception:
                waypoint = None
        rows.append(
            {
                "t_s": round(float(timestamp_s), 3),
                "actor_role": handle.role.value,
                "actor_label": handle.spec.actor_label,
                "planned": False,
                "actor_id": int(actor.id),
                "route_distance_m": round(float(handle.spec.spawn_spec.route_distance_m), 3),
                "lane_id": getattr(waypoint, "lane_id", None),
                "lane_rank": handle.spec.spawn_spec.target_lane_rank,
                "x": round(float(transform.location.x), 3),
                "y": round(float(transform.location.y), 3),
                "z": round(float(transform.location.z), 3),
                "speed_kmh": round(float(speed_mps) * 3.6, 3),
                "motion_profile": handle.spec.motion_profile.value,
            }
        )
    return tuple(rows)


def validate_controlled_actor_motion(
    handles: tuple[ControlledActorHandle, ...],
    *,
    minimum_speed_mps: float,
    required_roles: tuple[str, ...] | None = None,
) -> dict[str, object]:
    moving_roles = []
    non_moving_roles = []
    required_role_tokens = None if required_roles is None else {str(role) for role in required_roles}
    for handle in handles:
        if handle.role == ControlledActorRole.EGO or handle.spec.motion_profile.value == "STATIONARY":
            continue
        if required_role_tokens is not None and handle.role.value not in required_role_tokens:
            continue
        velocity = handle.actor.get_velocity()
        speed_mps = (float(velocity.x) ** 2 + float(velocity.y) ** 2 + float(velocity.z) ** 2) ** 0.5
        if speed_mps >= float(minimum_speed_mps):
            moving_roles.append(handle.role.value)
        else:
            non_moving_roles.append(handle.role.value)
    return {
        "moving_roles": tuple(moving_roles),
        "non_moving_roles": tuple(non_moving_roles),
        "all_expected_roles_moving": not non_moving_roles,
        "required_roles": tuple(sorted(required_role_tokens)) if required_role_tokens is not None else None,
    }


def _apply_stationary_hold(actor) -> None:
    try:
        actor.set_autopilot(False)
    except Exception:
        pass
    if carla is not None and hasattr(actor, "apply_control"):
        try:
            actor.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0, hand_brake=True))
        except Exception:
            pass


def _apply_tm_speed_target(
    tm_controller,
    actor,
    desired_speed_kmh: float,
    *,
    scenario_reference_speed_limit_kph: float | None = 30.0,
) -> TrafficSpeedAssignmentRecord:
    if hasattr(tm_controller.tm, "auto_lane_change"):
        tm_controller.tm.auto_lane_change(actor, False)
    assignment = tm_controller.assign_actor_desired_speed(
        actor,
        requested_speed_kph=float(desired_speed_kmh),
        scenario_reference_speed_limit_kph=scenario_reference_speed_limit_kph,
    )
    if assignment.assignment_method == "ASSIGNMENT_REJECTED":
        raise RuntimeError(
            f"Traffic Manager desired-speed assignment rejected for actor {assignment.actor_id}: "
            f"{assignment.fallback_reason}"
        )
    return assignment


def _environment_actor_role(role: ControlledActorRole) -> ActorRole:
    mapping = {
        ControlledActorRole.EGO: ActorRole.EGO_VEHICLE,
        ControlledActorRole.LEAD: ActorRole.LEAD_VEHICLE,
        ControlledActorRole.PASSING_LANE_FRONT: ActorRole.PASSING_LANE_FRONT,
        ControlledActorRole.PASSING_LANE_REAR: ActorRole.PASSING_LANE_REAR,
        ControlledActorRole.TARGET_LANE_FRONT: ActorRole.TARGET_LANE_FRONT,
        ControlledActorRole.TARGET_LANE_REAR: ActorRole.TARGET_LANE_REAR,
    }
    return mapping[role]


def _to_carla_transform(transform):
    if carla is None:
        raise RuntimeError("CARLA Python API is required to spawn controlled actors.")
    return carla.Transform(
        carla.Location(x=float(transform.x), y=float(transform.y), z=float(transform.z) + 0.35),
        carla.Rotation(pitch=float(transform.pitch), yaw=float(transform.yaw), roll=float(transform.roll)),
    )


def _resolve_spawn_transform(world_map, spec: ScenarioActorSpec):
    transform = _to_carla_transform(spec.spawn_spec.transform)
    if carla is None or world_map is None:
        return transform
    try:
        waypoint = world_map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
    except Exception:
        return transform
    if waypoint is None:
        return transform
    base_rank = spec.spawn_spec.base_lane_rank
    target_rank = spec.spawn_spec.target_lane_rank
    lane_delta = 0
    if base_rank is not None and target_rank is not None:
        lane_delta = int(target_rank) - int(base_rank)
    if lane_delta != 0:
        lane_step = waypoint.get_left_lane if lane_delta > 0 else waypoint.get_right_lane
        candidate = waypoint
        for _ in range(abs(int(lane_delta))):
            next_lane = lane_step()
            if next_lane is None or getattr(next_lane, "lane_type", None) != carla.LaneType.Driving:
                return transform
            candidate = next_lane
            lane_step = candidate.get_left_lane if lane_delta > 0 else candidate.get_right_lane
        waypoint = candidate
    resolved = waypoint.transform
    resolved.location.z += 0.35
    return resolved


def _default_blueprint_filter():
    from environment.traffic_config import DEFAULT_BLUEPRINT_FILTER

    return DEFAULT_BLUEPRINT_FILTER
