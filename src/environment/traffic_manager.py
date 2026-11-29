"""Traffic Manager configuration helpers for Phase 2 background traffic."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random

from contracts.traffic_types import TrafficManagerConfig


MAX_VALID_SPEED_LIMIT_KPH = 200.0


@dataclass(frozen=True)
class TrafficSpeedAssignmentRecord:
    actor_id: int | None
    requested_speed_mps: float | None
    requested_speed_kph: float | None
    raw_speed_limit_kph: float | None
    speed_limit_valid: bool
    assignment_method: str
    reference_speed_limit_kph: float | None
    percentage_difference: float | None
    numeric_value_passed_to_tm: float | None
    fallback_reason: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def mps_to_kph(speed_mps: float | None) -> float | None:
    if speed_mps is None:
        return None
    return float(speed_mps) * 3.6


def is_valid_speed_limit_kph(speed_limit_kph: float | None) -> bool:
    return (
        speed_limit_kph is not None
        and math.isfinite(float(speed_limit_kph))
        and float(speed_limit_kph) > 0.0
        and float(speed_limit_kph) <= MAX_VALID_SPEED_LIMIT_KPH
    )


def normalize_speed_limit_kph(speed_limit_value: float | None) -> float | None:
    if speed_limit_value is None:
        return None
    try:
        numeric_value = float(speed_limit_value)
    except Exception:
        return None
    if not math.isfinite(numeric_value) or numeric_value <= 0.0:
        return None
    if not is_valid_speed_limit_kph(numeric_value):
        return None
    return float(numeric_value)


def compute_percentage_speed_difference(
    *,
    requested_speed_kph: float,
    reference_speed_limit_kph: float,
) -> float:
    percentage_difference = 100.0 * (
        1.0 - (float(requested_speed_kph) / float(reference_speed_limit_kph))
    )
    return max(-80.0, min(95.0, float(percentage_difference)))


class TrafficManagerController:
    """Configure the CARLA Traffic Manager consistently for background traffic."""

    def __init__(self, client, config: TrafficManagerConfig, rng: random.Random | None = None) -> None:
        self.client = client
        self.config = config
        self.rng = rng or random.Random(config.seed)
        self.tm = client.get_trafficmanager(config.port)

    def configure_global(self) -> None:
        self.tm.set_synchronous_mode(bool(self.config.synchronous_mode))
        self.tm.set_random_device_seed(int(self.config.seed))
        self.tm.set_hybrid_physics_mode(bool(self.config.hybrid_physics_enabled))
        if self.config.hybrid_physics_enabled and hasattr(self.tm, "set_hybrid_physics_radius"):
            self.tm.set_hybrid_physics_radius(float(self.config.hybrid_physics_radius_m))
        if (
            hasattr(self.tm, "global_percentage_speed_difference")
            and abs(
                float(self.config.global_speed_difference_percentage_min)
                - float(self.config.global_speed_difference_percentage_max)
            ) <= 1e-6
        ):
            self.tm.global_percentage_speed_difference(
                float(self.config.global_speed_difference_percentage_min)
            )

    def enable_actor_autopilot(self, actor) -> float:
        actor.set_autopilot(True, self.tm.get_port())
        if hasattr(self.tm, "auto_lane_change"):
            self.tm.auto_lane_change(actor, bool(self.config.automatic_lane_change))
        if hasattr(self.tm, "distance_to_leading_vehicle"):
            self.tm.distance_to_leading_vehicle(actor, float(self.config.follow_distance_m))
        if hasattr(self.tm, "ignore_lights_percentage"):
            self.tm.ignore_lights_percentage(actor, float(self.config.ignore_lights_percentage))
        if hasattr(self.tm, "ignore_signs_percentage"):
            self.tm.ignore_signs_percentage(actor, float(self.config.ignore_signs_percentage))
        speed_delta = self.rng.uniform(
            float(self.config.global_speed_difference_percentage_min),
            float(self.config.global_speed_difference_percentage_max),
        )
        if hasattr(self.tm, "vehicle_percentage_speed_difference"):
            self.tm.vehicle_percentage_speed_difference(actor, speed_delta)
        return speed_delta

    def lock_actor_lane_change(self, actor) -> None:
        """Keep a controlled route actor in its planned lane when supported by TM."""

        if hasattr(self.tm, "auto_lane_change"):
            self._try_tm_actor_call(self.tm.auto_lane_change, actor, False)
        if hasattr(self.tm, "random_left_lanechange_percentage"):
            self._try_tm_actor_call(self.tm.random_left_lanechange_percentage, actor, 0.0)
        if hasattr(self.tm, "random_right_lanechange_percentage"):
            self._try_tm_actor_call(self.tm.random_right_lanechange_percentage, actor, 0.0)
        if hasattr(self.tm, "keep_right_rule_percentage"):
            self._try_tm_actor_call(self.tm.keep_right_rule_percentage, actor, 0.0)

    @staticmethod
    def _try_tm_actor_call(fn, actor, value) -> bool:
        try:
            fn(actor, value)
            return True
        except RuntimeError:
            return False

    def assign_actor_desired_speed(
        self,
        actor,
        *,
        requested_speed_mps: float | None = None,
        requested_speed_kph: float | None = None,
        scenario_reference_speed_limit_kph: float | None = None,
    ) -> TrafficSpeedAssignmentRecord:
        requested_speed_kph_value = (
            float(requested_speed_kph)
            if requested_speed_kph is not None
            else mps_to_kph(requested_speed_mps)
        )
        if requested_speed_kph_value is None:
            return TrafficSpeedAssignmentRecord(
                actor_id=int(getattr(actor, "id", 0)) or None,
                requested_speed_mps=None if requested_speed_mps is None else float(requested_speed_mps),
                requested_speed_kph=None,
                raw_speed_limit_kph=None,
                speed_limit_valid=False,
                assignment_method="ASSIGNMENT_REJECTED",
                reference_speed_limit_kph=None,
                percentage_difference=None,
                numeric_value_passed_to_tm=None,
                fallback_reason="missing_requested_speed",
            )

        raw_speed_limit_kph = None
        try:
            raw_speed_limit_kph = normalize_speed_limit_kph(float(actor.get_speed_limit()))
        except Exception:
            raw_speed_limit_kph = None
        speed_limit_valid = is_valid_speed_limit_kph(raw_speed_limit_kph)

        direct_speed_api = getattr(self.tm, "set_desired_speed", None)
        if callable(direct_speed_api):
            direct_speed_api(actor, float(requested_speed_kph_value))
            return TrafficSpeedAssignmentRecord(
                actor_id=int(getattr(actor, "id", 0)) or None,
                requested_speed_mps=None if requested_speed_mps is None else float(requested_speed_mps),
                requested_speed_kph=float(requested_speed_kph_value),
                raw_speed_limit_kph=raw_speed_limit_kph,
                speed_limit_valid=bool(speed_limit_valid),
                assignment_method="TM_DIRECT_DESIRED_SPEED",
                reference_speed_limit_kph=None,
                percentage_difference=None,
                numeric_value_passed_to_tm=float(requested_speed_kph_value),
                fallback_reason=None if speed_limit_valid else "INVALID_SPEED_LIMIT_METADATA",
            )

        if speed_limit_valid:
            reference_speed_limit_kph = float(raw_speed_limit_kph)
            assignment_method = "TM_PERCENTAGE_FROM_VALID_LIMIT"
            fallback_reason = None
        elif is_valid_speed_limit_kph(scenario_reference_speed_limit_kph):
            reference_speed_limit_kph = float(scenario_reference_speed_limit_kph)
            assignment_method = "TM_PERCENTAGE_FROM_SCENARIO_REFERENCE"
            fallback_reason = "INVALID_SPEED_LIMIT_METADATA"
        else:
            return TrafficSpeedAssignmentRecord(
                actor_id=int(getattr(actor, "id", 0)) or None,
                requested_speed_mps=None if requested_speed_mps is None else float(requested_speed_mps),
                requested_speed_kph=float(requested_speed_kph_value),
                raw_speed_limit_kph=raw_speed_limit_kph,
                speed_limit_valid=False,
                assignment_method="ASSIGNMENT_REJECTED",
                reference_speed_limit_kph=None,
                percentage_difference=None,
                numeric_value_passed_to_tm=None,
                fallback_reason="INVALID_SPEED_LIMIT_METADATA",
            )

        percentage_difference = compute_percentage_speed_difference(
            requested_speed_kph=float(requested_speed_kph_value),
            reference_speed_limit_kph=float(reference_speed_limit_kph),
        )
        if hasattr(self.tm, "vehicle_percentage_speed_difference"):
            self.tm.vehicle_percentage_speed_difference(actor, float(percentage_difference))
        return TrafficSpeedAssignmentRecord(
            actor_id=int(getattr(actor, "id", 0)) or None,
            requested_speed_mps=None if requested_speed_mps is None else float(requested_speed_mps),
            requested_speed_kph=float(requested_speed_kph_value),
            raw_speed_limit_kph=raw_speed_limit_kph,
            speed_limit_valid=bool(speed_limit_valid),
            assignment_method=assignment_method,
            reference_speed_limit_kph=float(reference_speed_limit_kph),
            percentage_difference=float(percentage_difference),
            numeric_value_passed_to_tm=float(percentage_difference),
            fallback_reason=fallback_reason,
        )

    def restore_defaults(self) -> None:
        try:
            self.tm.set_synchronous_mode(False)
        except Exception:
            pass
