"""Stage 1 route-relative perception for the unified overtaking model."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable


@dataclass(frozen=True)
class RoutePoint:
    x: float
    y: float
    s_m: float
    yaw_deg: float | None = None


@dataclass(frozen=True)
class VehicleSnapshot:
    actor_id: int
    x: float
    y: float
    speed_mps: float
    physical_lane_id: int | None
    lane_rank: int | None = None
    road_id: int | None = None
    section_id: int | None = None
    yaw_deg: float | None = None
    label: str | None = None


@dataclass(frozen=True)
class RouteProjection:
    progress_m: float | None
    lateral_error_m: float | None
    distance_to_route_m: float | None
    tangent_xy: tuple[float, float]
    valid: bool


@dataclass(frozen=True)
class VehicleObservation:
    actor_id: int
    physical_lane_id: int | None
    lane_rank: int | None
    road_id: int | None
    section_id: int | None
    route_progress_m: float | None
    longitudinal_gap_m: float | None
    euclidean_distance_m: float
    speed_mps: float
    relative_speed_mps: float
    same_direction: bool
    driving_direction_dot: float | None
    ttc_s: float | None
    time_headway_s: float | None
    valid_route_projection: bool
    ahead: bool


@dataclass(frozen=True)
class LaneGaps:
    lane_rank: int
    front_actor_id: int | None
    rear_actor_id: int | None
    front_gap_m: float
    rear_gap_m: float
    front_relative_speed_mps: float | None
    rear_relative_speed_mps: float | None
    front_ttc_s: float | None
    rear_ttc_s: float | None


class RouteRelativePerception:
    """Detect useful vehicles using route progress, lane rank, and speed."""

    def __init__(
        self,
        route_points: Iterable[RoutePoint],
        *,
        lane_rank_by_physical_lane_id: dict[int, int],
        detection_range_m: float = 100.0,
        route_tolerance_m: float = 8.0,
        same_direction_dot_threshold: float = 0.2,
    ) -> None:
        self.route_points = tuple(route_points)
        self.lane_rank_by_physical_lane_id = {
            int(lane_id): int(rank)
            for lane_id, rank in lane_rank_by_physical_lane_id.items()
        }
        self.detection_range_m = max(1.0, float(detection_range_m))
        self.route_tolerance_m = max(0.1, float(route_tolerance_m))
        self.same_direction_dot_threshold = float(same_direction_dot_threshold)
        if len(self.route_points) < 2:
            raise ValueError("At least two route points are required.")

    def observe(self, ego: VehicleSnapshot, vehicles: Iterable[VehicleSnapshot]) -> tuple[RouteProjection, tuple[VehicleObservation, ...]]:
        ego_projection = self.project_xy(float(ego.x), float(ego.y))
        observations: list[VehicleObservation] = []
        if not ego_projection.valid:
            return ego_projection, ()
        for vehicle in vehicles:
            if int(vehicle.actor_id) == int(ego.actor_id):
                continue
            observation = self.observe_vehicle(ego, ego_projection, vehicle)
            if observation.euclidean_distance_m <= self.detection_range_m + 25.0:
                observations.append(observation)
        observations.sort(
            key=lambda item: (
                math.inf if item.longitudinal_gap_m is None else abs(float(item.longitudinal_gap_m)),
                item.actor_id,
            )
        )
        return ego_projection, tuple(observations)

    def observe_vehicle(
        self,
        ego: VehicleSnapshot,
        ego_projection: RouteProjection,
        vehicle: VehicleSnapshot,
    ) -> VehicleObservation:
        vehicle_projection = self.project_xy(float(vehicle.x), float(vehicle.y))
        longitudinal_gap = None
        if ego_projection.valid and vehicle_projection.valid:
            longitudinal_gap = float(vehicle_projection.progress_m) - float(ego_projection.progress_m)
        relative_speed = float(ego.speed_mps) - float(vehicle.speed_mps)
        ttc = _time_to_collision(longitudinal_gap, relative_speed)
        time_headway = (
            float(longitudinal_gap) / max(float(ego.speed_mps), 0.1)
            if longitudinal_gap is not None and longitudinal_gap > 0.0
            else None
        )
        direction_dot = _direction_dot(vehicle.yaw_deg, vehicle_projection.tangent_xy)
        same_direction = direction_dot is None or direction_dot >= self.same_direction_dot_threshold
        euclidean = math.hypot(float(vehicle.x) - float(ego.x), float(vehicle.y) - float(ego.y))
        return VehicleObservation(
            actor_id=int(vehicle.actor_id),
            physical_lane_id=vehicle.physical_lane_id,
            lane_rank=vehicle.lane_rank if vehicle.lane_rank is not None else self.lane_rank(vehicle.physical_lane_id),
            road_id=vehicle.road_id,
            section_id=vehicle.section_id,
            route_progress_m=vehicle_projection.progress_m if vehicle_projection.valid else None,
            longitudinal_gap_m=longitudinal_gap,
            euclidean_distance_m=float(euclidean),
            speed_mps=float(vehicle.speed_mps),
            relative_speed_mps=float(relative_speed),
            same_direction=bool(same_direction),
            driving_direction_dot=direction_dot,
            ttc_s=ttc,
            time_headway_s=time_headway,
            valid_route_projection=bool(vehicle_projection.valid),
            ahead=longitudinal_gap is not None and longitudinal_gap > 0.0,
        )

    def active_lead(
        self,
        ego: VehicleSnapshot,
        observations: Iterable[VehicleObservation],
        *,
        current_lane_rank: int | None = None,
    ) -> VehicleObservation | None:
        ego_lane_rank = self.lane_rank(ego.physical_lane_id) if current_lane_rank is None else current_lane_rank
        candidates = [
            observation for observation in observations
            if observation.valid_route_projection
            and observation.same_direction
            and observation.lane_rank == ego_lane_rank
            and observation.longitudinal_gap_m is not None
            and 0.0 < float(observation.longitudinal_gap_m) <= self.detection_range_m
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda item: (float(item.longitudinal_gap_m), item.actor_id))

    def physical_front_lead(
        self,
        ego: VehicleSnapshot,
        vehicles: Iterable[VehicleSnapshot],
        *,
        current_lane_rank: int | None = None,
        forward_range_m: float | None = None,
        lateral_window_m: float = 2.8,
    ) -> VehicleObservation | None:
        """Fallback front-lead detector based on ego-relative geometry.

        Route projection can be noisy near lane transitions, junction metadata,
        or dense traffic. This fallback protects the physical controller from
        driving into a car that is directly ahead of the ego even when the
        route-relative lane projection temporarily drops that actor.
        """
        ego_yaw = ego.yaw_deg
        if ego_yaw is None:
            ego_projection = self.project_xy(float(ego.x), float(ego.y))
            tangent_x, tangent_y = ego_projection.tangent_xy
        else:
            yaw_rad = math.radians(float(ego_yaw))
            tangent_x, tangent_y = math.cos(yaw_rad), math.sin(yaw_rad)
        range_m = self.detection_range_m if forward_range_m is None else max(1.0, float(forward_range_m))
        lateral_limit = max(0.5, float(lateral_window_m))
        ego_projection = self.project_xy(float(ego.x), float(ego.y))
        candidates: list[tuple[float, VehicleObservation]] = []
        for vehicle in vehicles:
            if int(vehicle.actor_id) == int(ego.actor_id):
                continue
            dx = float(vehicle.x) - float(ego.x)
            dy = float(vehicle.y) - float(ego.y)
            forward_m = (dx * tangent_x) + (dy * tangent_y)
            lateral_m = abs((dx * -tangent_y) + (dy * tangent_x))
            if forward_m <= 0.0 or forward_m > range_m or lateral_m > lateral_limit:
                continue
            vehicle_lane_rank = vehicle.lane_rank if vehicle.lane_rank is not None else self.lane_rank(vehicle.physical_lane_id)
            if (
                current_lane_rank is not None
                and vehicle_lane_rank is not None
                and int(vehicle_lane_rank) != int(current_lane_rank)
                and lateral_m > 1.8
            ):
                continue
            direction_dot = _direction_dot(vehicle.yaw_deg, (tangent_x, tangent_y))
            if direction_dot is not None and direction_dot < self.same_direction_dot_threshold:
                continue
            observation = self.observe_vehicle(ego, ego_projection, vehicle)
            closing_speed = max(0.0, float(ego.speed_mps) - float(vehicle.speed_mps))
            ttc = math.inf if closing_speed <= 0.05 else float(forward_m) / closing_speed
            time_headway = float(forward_m) / max(float(ego.speed_mps), 0.1)
            candidates.append(
                (
                    float(forward_m),
                    replace(
                        observation,
                        lane_rank=current_lane_rank if current_lane_rank is not None else observation.lane_rank,
                        route_progress_m=(
                            None
                            if not ego_projection.valid or ego_projection.progress_m is None
                            else float(ego_projection.progress_m) + float(forward_m)
                        ),
                        longitudinal_gap_m=float(forward_m),
                        relative_speed_mps=float(closing_speed),
                        same_direction=True,
                        driving_direction_dot=direction_dot,
                        ttc_s=ttc,
                        time_headway_s=time_headway,
                        valid_route_projection=True,
                        ahead=True,
                    ),
                )
            )
        if not candidates:
            return None
        return min(candidates, key=lambda item: (item[0], item[1].actor_id))[1]

    def lane_gaps(self, observations: Iterable[VehicleObservation], *, lane_rank: int) -> LaneGaps:
        front = [
            item for item in observations
            if item.valid_route_projection
            and item.same_direction
            and item.lane_rank == lane_rank
            and item.longitudinal_gap_m is not None
            and item.longitudinal_gap_m > 0.0
        ]
        rear = [
            item for item in observations
            if item.valid_route_projection
            and item.same_direction
            and item.lane_rank == lane_rank
            and item.longitudinal_gap_m is not None
            and item.longitudinal_gap_m < 0.0
        ]
        nearest_front = min(front, key=lambda item: (float(item.longitudinal_gap_m), item.actor_id), default=None)
        nearest_rear = min(rear, key=lambda item: (abs(float(item.longitudinal_gap_m)), item.actor_id), default=None)
        return LaneGaps(
            lane_rank=int(lane_rank),
            front_actor_id=None if nearest_front is None else nearest_front.actor_id,
            rear_actor_id=None if nearest_rear is None else nearest_rear.actor_id,
            front_gap_m=math.inf if nearest_front is None else float(nearest_front.longitudinal_gap_m),
            rear_gap_m=math.inf if nearest_rear is None else abs(float(nearest_rear.longitudinal_gap_m)),
            front_relative_speed_mps=None if nearest_front is None else float(nearest_front.relative_speed_mps),
            rear_relative_speed_mps=None if nearest_rear is None else float(nearest_rear.relative_speed_mps),
            front_ttc_s=None if nearest_front is None else nearest_front.ttc_s,
            rear_ttc_s=None if nearest_rear is None else nearest_rear.ttc_s,
        )

    def lane_rank(self, physical_lane_id: int | None) -> int | None:
        if physical_lane_id is None:
            return None
        return self.lane_rank_by_physical_lane_id.get(int(physical_lane_id))

    def project_xy(self, x: float, y: float) -> RouteProjection:
        best: tuple[float, float, float, tuple[float, float]] | None = None
        for start, end in zip(self.route_points, self.route_points[1:]):
            vx = float(end.x) - float(start.x)
            vy = float(end.y) - float(start.y)
            segment_len_sq = vx * vx + vy * vy
            if segment_len_sq <= 1e-9:
                continue
            wx = float(x) - float(start.x)
            wy = float(y) - float(start.y)
            ratio = max(0.0, min(1.0, (wx * vx + wy * vy) / segment_len_sq))
            px = float(start.x) + ratio * vx
            py = float(start.y) + ratio * vy
            dx = float(x) - px
            dy = float(y) - py
            distance_sq = dx * dx + dy * dy
            segment_len = math.sqrt(segment_len_sq)
            progress = float(start.s_m) + ratio * max(float(end.s_m) - float(start.s_m), segment_len)
            lateral = dx * (-vy / segment_len) + dy * (vx / segment_len)
            candidate = (distance_sq, progress, lateral, (vx / segment_len, vy / segment_len))
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            return RouteProjection(None, None, None, (0.0, 0.0), False)
        distance = math.sqrt(float(best[0]))
        return RouteProjection(
            progress_m=float(best[1]),
            lateral_error_m=float(best[2]),
            distance_to_route_m=distance,
            tangent_xy=best[3],
            valid=distance <= self.route_tolerance_m,
        )


def _time_to_collision(longitudinal_gap_m: float | None, closing_speed_mps: float) -> float | None:
    if longitudinal_gap_m is None:
        return None
    if longitudinal_gap_m > 0.0:
        if closing_speed_mps <= 0.05:
            return math.inf
        return float(longitudinal_gap_m) / float(closing_speed_mps)
    if longitudinal_gap_m < 0.0:
        rear_closing_speed = -float(closing_speed_mps)
        if rear_closing_speed <= 0.05:
            return math.inf
        return abs(float(longitudinal_gap_m)) / rear_closing_speed
    if abs(float(closing_speed_mps)) <= 0.05:
        return math.inf
    return 0.0


def _direction_dot(yaw_deg: float | None, tangent_xy: tuple[float, float]) -> float | None:
    if yaw_deg is None:
        return None
    yaw_rad = math.radians(float(yaw_deg))
    return math.cos(yaw_rad) * float(tangent_xy[0]) + math.sin(yaw_rad) * float(tangent_xy[1])
