"""Structured state extraction for the minimal overtaking prototype."""

from __future__ import annotations

import math
from dataclasses import dataclass

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


@dataclass
class StructuredOvertakeState:
    """Compact structured state for one ego-lead overtaking snapshot."""

    ego_speed_mps: float
    ego_lane_id: int | None
    ego_lane_offset_m: float | None
    distance_to_lead_m: float | None
    longitudinal_gap_m: float | None
    lateral_gap_m: float | None
    lead_is_ahead: bool
    relative_speed_to_lead_mps: float | None
    left_lane_available: bool
    right_lane_available: bool
    left_lane_front_gap_m: float | None
    left_lane_rear_gap_m: float | None
    left_lane_clear: bool | None
    right_lane_front_gap_m: float | None
    right_lane_rear_gap_m: float | None
    right_lane_clear: bool | None
    original_lane_front_gap_m: float | None
    original_lane_rear_gap_m: float | None
    original_lane_clear: bool | None
    time_to_collision_s: float | None
    close_gap: bool
    risk_level: str


@dataclass
class MinimalOvertakingState:
    """Small explicit state view for the modular overtaking rebuild."""

    ego_speed_mps: float
    current_lane_id: int | None
    home_lane_id: int | None
    current_lane_rank: int | None
    home_lane_rank: int | None
    lead_vehicle_distance_m: float | None
    lead_vehicle_speed_mps: float | None
    relative_speed_mps: float | None
    left_lane_available: bool
    right_lane_available: bool
    target_lane_side: str | None
    target_lane_front_gap_m: float | None
    target_lane_rear_gap_m: float | None
    time_to_collision_s: float | None
    risk_level: str


def speed_mps(vehicle):
    """Return the scalar speed of a CARLA-like vehicle."""

    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)


def relative_speed_mps(ego_vehicle, lead_vehicle):
    """Return positive speed when the ego is closing on the lead vehicle."""

    return speed_mps(ego_vehicle) - speed_mps(lead_vehicle)


def distance_m(a, b):
    """Return Euclidean distance between two CARLA-like actors."""

    return a.get_location().distance(b.get_location())


def relative_position_metrics(ego_vehicle, lead_vehicle):
    """Return signed longitudinal and lateral lead position in the ego frame."""

    ego_transform = ego_vehicle.get_transform()
    ego_location = ego_transform.location
    lead_location = lead_vehicle.get_location()

    forward_vector = ego_transform.get_forward_vector()
    right_vector = ego_transform.get_right_vector()

    rel_x = lead_location.x - ego_location.x
    rel_y = lead_location.y - ego_location.y
    rel_z = lead_location.z - ego_location.z

    longitudinal_gap = (
        rel_x * forward_vector.x + rel_y * forward_vector.y + rel_z * forward_vector.z
    )
    lateral_gap = rel_x * right_vector.x + rel_y * right_vector.y + rel_z * right_vector.z
    return longitudinal_gap, lateral_gap


def lane_offset_m(vehicle_location, waypoint):
    """Return the lateral distance from the vehicle to the waypoint center."""

    if waypoint is None:
        return None

    waypoint_location = waypoint.transform.location
    dx = vehicle_location.x - waypoint_location.x
    dy = vehicle_location.y - waypoint_location.y
    dz = vehicle_location.z - waypoint_location.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def compute_time_to_collision(distance_to_lead, closing_speed):
    """Return TTC when the ego is closing, otherwise None."""

    if distance_to_lead is None or closing_speed is None:
        return None
    if closing_speed <= 0.0:
        return None
    return distance_to_lead / closing_speed


def risk_level(distance_to_lead, time_to_collision_s):
    """Map simple gap indicators into a coarse reusable risk label."""

    if distance_to_lead is not None and distance_to_lead < 8.0:
        return "high"
    if time_to_collision_s is not None and time_to_collision_s < 3.0:
        return "high"
    if distance_to_lead is not None and distance_to_lead < 15.0:
        return "medium"
    if time_to_collision_s is not None and time_to_collision_s < 6.0:
        return "medium"
    return "low"


def _lane_type_name(waypoint):
    """Extract a robust lane type name from a CARLA-like waypoint."""

    lane_type = getattr(waypoint, "lane_type", None)
    if lane_type is None:
        return None
    if hasattr(lane_type, "name"):
        return lane_type.name
    return str(lane_type).split(".")[-1]


def _is_adjacent_driving_lane(neighbor, current_lane_id):
    """Return True when the adjacent lane is a valid driving lane."""

    if neighbor is None:
        return False
    if _lane_type_name(neighbor) != "Driving":
        return False

    neighbor_lane_id = getattr(neighbor, "lane_id", None)
    if neighbor_lane_id is None or current_lane_id is None:
        return True

    return neighbor_lane_id * current_lane_id > 0


def lane_rank_from_rightmost(waypoint):
    """Return the same-direction lane rank, counting from the rightmost lane."""

    if waypoint is None or _lane_type_name(waypoint) != "Driving":
        return None

    rank = 0
    cursor = waypoint
    for _ in range(8):
        right_neighbor = cursor.get_right_lane()
        current_lane_id = getattr(cursor, "lane_id", None)
        if not _is_adjacent_driving_lane(right_neighbor, current_lane_id):
            break
        cursor = right_neighbor
        rank += 1
    return rank


class StructuredStateBuilder:
    """Extract a small structured state from CARLA actors and map context."""

    def __init__(
        self,
        world_map,
        world=None,
        overtake_front_clear_m=18.0,
        overtake_rear_clear_m=12.0,
        return_front_clear_m=4.0,
        return_rear_clear_m=4.0,
        fallback_dt=0.05,
    ):
        """Store the world map used to query waypoints and lane structure."""

        self.world_map = world_map
        self.world = world
        self.overtake_front_clear_m = overtake_front_clear_m
        self.overtake_rear_clear_m = overtake_rear_clear_m
        self.return_front_clear_m = return_front_clear_m
        self.return_rear_clear_m = return_rear_clear_m
        self.fallback_dt = fallback_dt
        self._last_locations = {}

    def _speed_with_motion_fallback(self, vehicle):
        """Return raw speed, falling back to position delta when needed."""

        raw_speed = speed_mps(vehicle)
        actor_id = getattr(vehicle, "id", id(vehicle))
        location = vehicle.get_location()
        last_location = self._last_locations.get(actor_id)
        self._last_locations[actor_id] = (
            float(location.x),
            float(location.y),
            float(location.z),
        )

        if last_location is None or self.fallback_dt <= 0.0:
            return raw_speed
        if raw_speed > 0.1:
            return raw_speed

        dx = float(location.x) - last_location[0]
        dy = float(location.y) - last_location[1]
        dz = float(location.z) - last_location[2]
        estimated_speed = math.sqrt(dx * dx + dy * dy + dz * dz) / self.fallback_dt
        return max(raw_speed, estimated_speed)

    def build(self, ego_vehicle, lead_vehicle=None, original_lane_id=None):
        """Build a reusable structured state for overtaking decisions."""

        ego_location = ego_vehicle.get_location()
        ego_waypoint = self.world_map.get_waypoint(
            ego_location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving if carla is not None else None,
        )

        ego_speed = self._speed_with_motion_fallback(ego_vehicle)
        ego_lane_id = getattr(ego_waypoint, "lane_id", None) if ego_waypoint else None
        ego_offset = lane_offset_m(ego_location, ego_waypoint)
        left_lane_available = _is_adjacent_driving_lane(
            ego_waypoint.get_left_lane() if ego_waypoint else None,
            ego_lane_id,
        )
        right_lane_available = _is_adjacent_driving_lane(
            ego_waypoint.get_right_lane() if ego_waypoint else None,
            ego_lane_id,
        )

        lead_distance = None
        closing_speed = None
        ttc = None
        longitudinal_gap = None
        lateral_gap = None
        lead_is_ahead = False
        left_lane_front_gap = None
        left_lane_rear_gap = None
        left_lane_clear = None
        right_lane_front_gap = None
        right_lane_rear_gap = None
        right_lane_clear = None
        original_lane_front_gap = None
        original_lane_rear_gap = None
        original_lane_clear = None
        if lead_vehicle is not None:
            lead_distance = distance_m(ego_vehicle, lead_vehicle)
            longitudinal_gap, lateral_gap = relative_position_metrics(ego_vehicle, lead_vehicle)
            lead_is_ahead = longitudinal_gap > 0.0
            lead_speed = self._speed_with_motion_fallback(lead_vehicle)
            closing_speed = ego_speed - lead_speed
            ttc = compute_time_to_collision(lead_distance, closing_speed)
        if ego_waypoint is not None:
            left_lane_waypoint = ego_waypoint.get_left_lane()
            right_lane_waypoint = ego_waypoint.get_right_lane()
            if _is_adjacent_driving_lane(left_lane_waypoint, ego_lane_id):
                (
                    left_lane_front_gap,
                    left_lane_rear_gap,
                    left_lane_clear,
                ) = self._reference_lane_gaps(
                    ego_vehicle,
                    ego_waypoint,
                    getattr(left_lane_waypoint, "lane_id", None),
                    front_clear_m=self.overtake_front_clear_m,
                    rear_clear_m=self.overtake_rear_clear_m,
                )
            if _is_adjacent_driving_lane(right_lane_waypoint, ego_lane_id):
                (
                    right_lane_front_gap,
                    right_lane_rear_gap,
                    right_lane_clear,
                ) = self._reference_lane_gaps(
                    ego_vehicle,
                    ego_waypoint,
                    getattr(right_lane_waypoint, "lane_id", None),
                    front_clear_m=self.overtake_front_clear_m,
                    rear_clear_m=self.overtake_rear_clear_m,
                )
        if original_lane_id is not None:
            (
                original_lane_front_gap,
                original_lane_rear_gap,
                original_lane_clear,
            ) = self._reference_lane_gaps(
                ego_vehicle,
                ego_waypoint,
                original_lane_id,
                front_clear_m=self.return_front_clear_m,
                rear_clear_m=self.return_rear_clear_m,
            )

        return StructuredOvertakeState(
            ego_speed_mps=ego_speed,
            ego_lane_id=ego_lane_id,
            ego_lane_offset_m=ego_offset,
            distance_to_lead_m=lead_distance,
            longitudinal_gap_m=longitudinal_gap,
            lateral_gap_m=lateral_gap,
            lead_is_ahead=lead_is_ahead,
            relative_speed_to_lead_mps=closing_speed,
            left_lane_available=left_lane_available,
            right_lane_available=right_lane_available,
            left_lane_front_gap_m=left_lane_front_gap,
            left_lane_rear_gap_m=left_lane_rear_gap,
            left_lane_clear=left_lane_clear,
            right_lane_front_gap_m=right_lane_front_gap,
            right_lane_rear_gap_m=right_lane_rear_gap,
            right_lane_clear=right_lane_clear,
            original_lane_front_gap_m=original_lane_front_gap,
            original_lane_rear_gap_m=original_lane_rear_gap,
            original_lane_clear=original_lane_clear,
            time_to_collision_s=ttc,
            close_gap=lead_distance is not None and lead_distance < 15.0,
            risk_level=risk_level(lead_distance, ttc),
        )

    def build_minimal(
        self,
        ego_vehicle,
        lead_vehicle=None,
        home_lane_id=None,
        home_lane_rank=None,
        target_lane_side=None,
    ):
        """Return the stable minimal state used by the rebuild phases."""

        base_state = self.build(
            ego_vehicle,
            lead_vehicle=lead_vehicle,
            original_lane_id=home_lane_id,
        )

        lead_speed = None
        if lead_vehicle is not None:
            lead_speed = self._speed_with_motion_fallback(lead_vehicle)

        lead_distance = base_state.distance_to_lead_m
        relative_speed = base_state.relative_speed_to_lead_mps
        ttc = base_state.time_to_collision_s
        risk = base_state.risk_level
        if not base_state.lead_is_ahead:
            # In the minimal overtaking state, "lead" should mean a vehicle that
            # still constrains the ego ahead. Once the tracked target is behind,
            # the tactical and safety layers should not treat it as a front risk.
            lead_distance = None
            lead_speed = None
            relative_speed = None
            ttc = None
            risk = "low"

        resolved_target_side = target_lane_side
        if resolved_target_side not in {"left", "right"}:
            if base_state.left_lane_available:
                resolved_target_side = "left"
            else:
                resolved_target_side = None

        target_front_gap = None
        target_rear_gap = None
        if resolved_target_side == "left":
            target_front_gap = base_state.left_lane_front_gap_m
            target_rear_gap = base_state.left_lane_rear_gap_m
        elif resolved_target_side == "right":
            target_front_gap = base_state.right_lane_front_gap_m
            target_rear_gap = base_state.right_lane_rear_gap_m

        resolved_home_lane_id = home_lane_id
        if resolved_home_lane_id is None:
            resolved_home_lane_id = base_state.ego_lane_id
        current_lane_rank = lane_rank_from_rightmost(
            self.world_map.get_waypoint(
                ego_vehicle.get_location(),
                project_to_road=True,
                lane_type=carla.LaneType.Driving if carla is not None else None,
            )
        )
        resolved_home_lane_rank = home_lane_rank
        if resolved_home_lane_rank is None:
            if resolved_home_lane_id is None or resolved_home_lane_id == base_state.ego_lane_id:
                resolved_home_lane_rank = current_lane_rank
            else:
                # The modular Town04 baseline always starts from the rightmost
                # same-direction lane. When CARLA renumbers lane ids across
                # downstream sections, keep the home-lane ownership anchored to
                # that stable relative rank instead of the original raw lane id.
                resolved_home_lane_rank = 0

        return MinimalOvertakingState(
            ego_speed_mps=base_state.ego_speed_mps,
            current_lane_id=base_state.ego_lane_id,
            home_lane_id=resolved_home_lane_id,
            current_lane_rank=current_lane_rank,
            home_lane_rank=resolved_home_lane_rank,
            lead_vehicle_distance_m=lead_distance,
            lead_vehicle_speed_mps=lead_speed,
            relative_speed_mps=relative_speed,
            left_lane_available=base_state.left_lane_available,
            right_lane_available=base_state.right_lane_available,
            target_lane_side=resolved_target_side,
            target_lane_front_gap_m=target_front_gap,
            target_lane_rear_gap_m=target_rear_gap,
            time_to_collision_s=ttc,
            risk_level=risk,
        )

    def _reference_lane_gaps(self, ego_vehicle, ego_waypoint, reference_lane_id, front_clear_m, rear_clear_m):
        """Return front/rear gaps and a simple clear flag for one target lane."""

        if self.world is None or ego_waypoint is None:
            return None, None, True

        front_gap = None
        rear_gap = None
        ego_transform = ego_vehicle.get_transform()
        ego_location = ego_transform.location
        forward_vector = ego_transform.get_forward_vector()
        right_vector = ego_transform.get_right_vector()

        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.id == ego_vehicle.id:
                continue

            actor_waypoint = self.world_map.get_waypoint(
                actor.get_location(),
                project_to_road=True,
                lane_type=carla.LaneType.Driving if carla is not None else None,
            )
            if actor_waypoint is None:
                continue
            if getattr(actor_waypoint, "lane_id", None) != reference_lane_id:
                continue

            actor_location = actor.get_transform().location
            rel_x = actor_location.x - ego_location.x
            rel_y = actor_location.y - ego_location.y
            rel_z = actor_location.z - ego_location.z
            longitudinal_gap = (
                rel_x * forward_vector.x + rel_y * forward_vector.y + rel_z * forward_vector.z
            )
            lateral_gap = (
                rel_x * right_vector.x + rel_y * right_vector.y + rel_z * right_vector.z
            )
            if abs(lateral_gap) > 6.0:
                continue

            if longitudinal_gap >= 0.0:
                if front_gap is None or longitudinal_gap < front_gap:
                    front_gap = longitudinal_gap
            else:
                rear_distance = abs(longitudinal_gap)
                if rear_gap is None or rear_distance < rear_gap:
                    rear_gap = rear_distance

        lane_clear = (
            (front_gap is None or front_gap >= front_clear_m)
            and (rear_gap is None or rear_gap >= rear_clear_m)
        )
        if front_gap is None:
            front_gap = math.inf
        if rear_gap is None:
            rear_gap = math.inf
        return front_gap, rear_gap, lane_clear
