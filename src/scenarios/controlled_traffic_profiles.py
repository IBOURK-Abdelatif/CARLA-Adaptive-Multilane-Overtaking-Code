"""Route-aware controllable traffic profile definitions.

These profiles are intentionally separate from the older Phase 2 global traffic
profiles so experiments can request reproducible, route-centered traffic without
changing the validated background-traffic layer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ControlledTrafficProfile:
    name: str
    vehicle_count: int
    minimum_spacing_m: float
    minimum_cross_lane_spacing_m: float
    speed_jitter_fraction: float
    overtaking_windows_target: tuple[int, int]
    lane_occupancy_weights: tuple[float, ...]
    ahead_fraction: float = 0.70
    spawn_start_offset_m: float = 35.0
    spawn_end_offset_m: float = 35.0
    lane_continuity_m: float = 80.0
    automatic_lane_change: bool = False

    def __post_init__(self) -> None:
        if self.vehicle_count < 0:
            raise ValueError("vehicle_count must be non-negative.")
        if self.minimum_spacing_m <= 0.0:
            raise ValueError("minimum_spacing_m must be positive.")
        if self.minimum_cross_lane_spacing_m < 0.0:
            raise ValueError("minimum_cross_lane_spacing_m must be non-negative.")
        if self.speed_jitter_fraction < 0.0:
            raise ValueError("speed_jitter_fraction must be non-negative.")
        if not self.lane_occupancy_weights:
            raise ValueError("lane_occupancy_weights must not be empty.")
        if any(float(weight) < 0.0 for weight in self.lane_occupancy_weights):
            raise ValueError("lane_occupancy_weights must be non-negative.")
        if sum(float(weight) for weight in self.lane_occupancy_weights) <= 0.0:
            raise ValueError("at least one lane_occupancy_weight must be positive.")


CONTROLLED_TRAFFIC_PROFILES: dict[str, ControlledTrafficProfile] = {
    "light": ControlledTrafficProfile(
        name="light",
        vehicle_count=22,
        minimum_spacing_m=28.0,
        minimum_cross_lane_spacing_m=3.0,
        speed_jitter_fraction=0.012,
        overtaking_windows_target=(6, 8),
        lane_occupancy_weights=(0.30, 0.30, 0.30, 0.10),
        ahead_fraction=0.62,
    ),
    "medium": ControlledTrafficProfile(
        name="medium",
        vehicle_count=34,
        minimum_spacing_m=22.0,
        minimum_cross_lane_spacing_m=3.0,
        speed_jitter_fraction=0.010,
        overtaking_windows_target=(3, 5),
        lane_occupancy_weights=(0.30, 0.30, 0.30, 0.10),
        ahead_fraction=0.62,
    ),
    "dense": ControlledTrafficProfile(
        name="dense",
        vehicle_count=44,
        minimum_spacing_m=17.0,
        minimum_cross_lane_spacing_m=2.5,
        speed_jitter_fraction=0.008,
        overtaking_windows_target=(2, 3),
        lane_occupancy_weights=(0.30, 0.30, 0.30, 0.10),
        ahead_fraction=0.62,
    ),
}


LANE_RANK_SPEED_LIMIT_FRACTIONS: tuple[tuple[float, float], ...] = (
    (0.73, 0.79),
    (0.80, 0.86),
    (0.88, 0.94),
    (0.92, 0.98),
)


def resolve_controlled_traffic_profile(name: str) -> ControlledTrafficProfile:
    key = str(name or "").strip().lower()
    if key not in CONTROLLED_TRAFFIC_PROFILES:
        valid = ", ".join(sorted(CONTROLLED_TRAFFIC_PROFILES))
        raise ValueError(f"Unknown controlled traffic profile {name!r}. Valid profiles: {valid}")
    return CONTROLLED_TRAFFIC_PROFILES[key]


def speed_fraction_for_lane_rank(lane_rank: int, lane_count: int) -> tuple[float, float]:
    """Return monotonic speed-limit fractions for a logical same-direction rank."""

    rank = max(0, int(lane_rank))
    lane_count = max(1, int(lane_count))
    if rank < len(LANE_RANK_SPEED_LIMIT_FRACTIONS):
        return LANE_RANK_SPEED_LIMIT_FRACTIONS[rank]
    # If a map exposes more lanes than expected, keep the leftmost lanes fast
    # without exceeding the local speed limit.
    return LANE_RANK_SPEED_LIMIT_FRACTIONS[-1]
