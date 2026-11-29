"""Weather and motion-profile helpers for Phase 4."""
from __future__ import annotations

import math
import random

from contracts import ActorMotionProfile, ScenarioActorSpec, SpeedRangeKmh

WEATHER_PRESETS = {
    "CLEAR": {
        "cloudiness": 5.0,
        "precipitation": 0.0,
        "precipitation_deposits": 0.0,
        "wetness": 0.0,
        "fog_density": 0.0,
        "fog_distance": 100.0,
        "sun_altitude_angle": 68.0,
    },
    "CLOUDY": {
        "cloudiness": 70.0,
        "precipitation": 0.0,
        "precipitation_deposits": 0.0,
        "wetness": 0.0,
        "fog_density": 2.0,
        "fog_distance": 80.0,
        "sun_altitude_angle": 55.0,
    },
    "WET": {
        "cloudiness": 45.0,
        "precipitation": 0.0,
        "precipitation_deposits": 35.0,
        "wetness": 55.0,
        "fog_density": 4.0,
        "fog_distance": 75.0,
        "sun_altitude_angle": 48.0,
    },
    "RAIN": {
        "cloudiness": 90.0,
        "precipitation": 45.0,
        "precipitation_deposits": 65.0,
        "wetness": 85.0,
        "fog_density": 10.0,
        "fog_distance": 55.0,
        "sun_altitude_angle": 35.0,
    },
}


def weather_parameters_for_category(category: str) -> dict[str, float]:
    key = str(category).strip().upper()
    if key not in WEATHER_PRESETS:
        raise KeyError(f"Unsupported weather category: {category}")
    return dict(WEATHER_PRESETS[key])


def apply_weather_category(world, category: str) -> dict[str, float]:
    params = weather_parameters_for_category(category)
    try:
        import carla
    except ImportError as exc:  # pragma: no cover - live CARLA only
        raise RuntimeError("CARLA Python API is required to apply weather.") from exc
    weather = carla.WeatherParameters(**params)
    world.set_weather(weather)
    return params


def build_motion_profile_parameters(
    profile: ActorMotionProfile,
    speed_range: SpeedRangeKmh,
    rng: random.Random,
) -> dict[str, float]:
    span = float(speed_range.max_kmh) - float(speed_range.min_kmh)
    midpoint = float(speed_range.min_kmh) + (span / 2.0)
    if profile == ActorMotionProfile.STATIONARY:
        return {"initial_speed_kmh": 0.0}
    if profile == ActorMotionProfile.CONSTANT_SLOW:
        return {"initial_speed_kmh": round(float(speed_range.min_kmh) + span * 0.2, 3)}
    if profile == ActorMotionProfile.CONSTANT_MODERATE:
        return {"initial_speed_kmh": round(midpoint, 3)}
    if profile == ActorMotionProfile.GENTLE_DECELERATION:
        return {
            "initial_speed_kmh": round(float(speed_range.max_kmh) - max(2.0, span * 0.15), 3),
            "deceleration_kmh_per_s": round(max(0.6, span * 0.03), 3),
            "min_speed_kmh": round(float(speed_range.min_kmh), 3),
        }
    if profile == ActorMotionProfile.GENTLE_ACCELERATION:
        return {
            "initial_speed_kmh": round(float(speed_range.min_kmh) + max(2.0, span * 0.1), 3),
            "acceleration_kmh_per_s": round(max(0.6, span * 0.03), 3),
            "max_speed_kmh": round(float(speed_range.max_kmh), 3),
        }
    if profile == ActorMotionProfile.VARIABLE_BOUNDED:
        amplitude = max(1.5, span * 0.35)
        return {
            "initial_speed_kmh": round(midpoint, 3),
            "anchor_speed_kmh": round(midpoint, 3),
            "amplitude_kmh": round(min(amplitude, max(1.5, span / 2.0)), 3),
            "period_s": round(rng.uniform(6.0, 12.0), 3),
            "phase_rad": round(rng.uniform(0.0, math.tau), 6),
            "min_speed_kmh": round(float(speed_range.min_kmh), 3),
            "max_speed_kmh": round(float(speed_range.max_kmh), 3),
        }
    raise KeyError(f"Unsupported motion profile: {profile}")


def speed_for_motion_profile(
    profile: ActorMotionProfile,
    profile_parameters: dict[str, float] | None,
    elapsed_s: float,
) -> float:
    params = dict(profile_parameters or {})
    elapsed = max(float(elapsed_s), 0.0)
    if profile == ActorMotionProfile.STATIONARY:
        return 0.0
    if profile in {ActorMotionProfile.CONSTANT_SLOW, ActorMotionProfile.CONSTANT_MODERATE}:
        return float(params.get("initial_speed_kmh", 0.0))
    if profile == ActorMotionProfile.GENTLE_DECELERATION:
        start = float(params.get("initial_speed_kmh", 0.0))
        decel = float(params.get("deceleration_kmh_per_s", 0.0))
        minimum = float(params.get("min_speed_kmh", 0.0))
        return max(minimum, start - decel * elapsed)
    if profile == ActorMotionProfile.GENTLE_ACCELERATION:
        start = float(params.get("initial_speed_kmh", 0.0))
        accel = float(params.get("acceleration_kmh_per_s", 0.0))
        maximum = float(params.get("max_speed_kmh", start))
        return min(maximum, start + accel * elapsed)
    if profile == ActorMotionProfile.VARIABLE_BOUNDED:
        anchor = float(params.get("anchor_speed_kmh", params.get("initial_speed_kmh", 0.0)))
        amplitude = float(params.get("amplitude_kmh", 0.0))
        period_s = max(float(params.get("period_s", 8.0)), 1.0)
        phase_rad = float(params.get("phase_rad", 0.0))
        minimum = float(params.get("min_speed_kmh", 0.0))
        maximum = float(params.get("max_speed_kmh", anchor))
        value = anchor + amplitude * math.sin((math.tau * elapsed / period_s) + phase_rad)
        return min(maximum, max(minimum, value))
    raise KeyError(f"Unsupported motion profile: {profile}")


def initial_speed_for_actor(actor_spec: ScenarioActorSpec) -> float:
    return speed_for_motion_profile(
        actor_spec.motion_profile,
        actor_spec.profile_parameters,
        0.0,
    )
