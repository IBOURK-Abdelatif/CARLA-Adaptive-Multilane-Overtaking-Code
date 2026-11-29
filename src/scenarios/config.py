"""Configuration and route-bank loading helpers for Phase 4."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from contracts import (
    ActorMotionProfile,
    FixedScenarioRequest,
    GapRangeM,
    PassingLaneState,
    QualifiedRoute,
    RouteDifficulty,
    RouteUsageCategory,
    ScalarRange,
    ScenarioConfig,
    ScenarioLevel,
    ScenarioRandomizationConfig,
    SpeedRangeKmh,
)
from routing.artifacts import load_route_artifact


@dataclass(frozen=True)
class ReviewedRouteBankBundle:
    route_bank_path: str
    review_version: str
    accepted_route_count: int
    routes: tuple[QualifiedRoute, ...]
    manifest: dict


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def deep_merge_dicts(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_scenario_config(defaults_path: str | Path, override_path: str | Path | None = None) -> ScenarioConfig:
    payload = load_json(defaults_path)
    if override_path is not None:
        payload = deep_merge_dicts(payload, load_json(override_path))
    return parse_scenario_config(payload)


def parse_scenario_config(payload: dict) -> ScenarioConfig:
    randomization_payload = payload.get("randomization", {})
    fixed_requests = tuple(
        _parse_fixed_request(item)
        for item in payload.get("fixed_requests", ())
    )
    return ScenarioConfig(
        scenario_level=ScenarioLevel(str(payload.get("scenario_level", ScenarioLevel.CONSTRAINED_RANDOM_DEVELOPMENT.value))),
        route_bank_path=str(payload["route_bank_path"]),
        map_name=str(payload.get("map_name", "Town04")),
        requested_episode_count=int(payload.get("requested_episode_count", max(len(fixed_requests), 1))),
        max_retry_count=int(payload.get("max_retry_count", 5)),
        fixed_delta_seconds=float(payload.get("fixed_delta_seconds", 0.05)),
        warmup_seconds=float(payload.get("warmup_seconds", 4.0)),
        observation_seconds=float(payload.get("observation_seconds", 8.0)),
        artifact_root=str(payload.get("artifact_root", "artifacts/runs/phase4")),
        spectator_mode=str(payload.get("spectator_mode", "off")),
        route_sampling_interval_m=float(payload.get("route_sampling_interval_m", 7.5)),
        corridor_half_width_m=float(payload.get("corridor_half_width_m", 12.0)),
        spawn_start_offset_m=float(payload.get("spawn_start_offset_m", 20.0)),
        spawn_end_offset_m=float(payload.get("spawn_end_offset_m", 20.0)),
        protected_ego_radius_m=float(payload.get("protected_ego_radius_m", 32.0)),
        minimum_longitudinal_spacing_m=(
            None
            if payload.get("minimum_longitudinal_spacing_m") is None
            else float(payload["minimum_longitudinal_spacing_m"])
        ),
        weather_visibility_warning_threshold=float(payload.get("weather_visibility_warning_threshold", 25.0)),
        validation_thresholds={
            str(key): float(value)
            for key, value in payload.get("validation_thresholds", {}).items()
        },
        randomization=_parse_randomization_config(randomization_payload),
        fixed_requests=fixed_requests,
    )


def load_reviewed_route_bank(
    route_bank_root: str | Path,
    *,
    route_ids: tuple[str, ...] = (),
    difficulties: tuple[RouteDifficulty, ...] = (),
    usage_categories: tuple[RouteUsageCategory, ...] = (),
) -> ReviewedRouteBankBundle:
    root = Path(route_bank_root)
    manifest = load_json(root / "manifest.json")
    route_paths = sorted(root.glob("qualified/*/*/route_validation.json"))
    routes = []
    route_id_filter = set(route_ids)
    difficulty_filter = set(difficulties)
    usage_filter = set(usage_categories)
    for path in route_paths:
        route = load_route_artifact(path)
        if route.status.value != "ACCEPTED":
            continue
        if route_id_filter and route.route_definition.route_id not in route_id_filter:
            continue
        if difficulty_filter and route.difficulty not in difficulty_filter:
            continue
        if usage_filter and route.usage_category not in usage_filter:
            continue
        routes.append(route)
    routes.sort(key=lambda item: item.route_definition.route_id)
    return ReviewedRouteBankBundle(
        route_bank_path=str(root),
        review_version=str(manifest.get("review_version", "unknown")),
        accepted_route_count=len(routes),
        routes=tuple(routes),
        manifest=manifest,
    )


def route_lookup(bundle: ReviewedRouteBankBundle) -> dict[str, QualifiedRoute]:
    return {
        route.route_definition.route_id: route
        for route in bundle.routes
    }


def _parse_randomization_config(payload: dict) -> ScenarioRandomizationConfig:
    return ScenarioRandomizationConfig(
        route_ids=tuple(str(value) for value in payload.get("route_ids", ())),
        allowed_difficulties=tuple(RouteDifficulty(str(value)) for value in payload.get("allowed_difficulties", ())),
        allowed_usage_categories=tuple(RouteUsageCategory(str(value)) for value in payload.get("allowed_usage_categories", ())),
        weather_categories=tuple(str(value) for value in payload.get("weather_categories", ("CLEAR", "CLOUDY", "WET", "RAIN"))),
        background_profiles=tuple(str(value) for value in payload.get("background_profiles", ("ZERO", "LIGHT", "MEDIUM", "DENSE"))),
        passing_lane_states=tuple(PassingLaneState(str(value)) for value in payload.get("passing_lane_states", (PassingLaneState.PASSING_LANE_EMPTY.value, PassingLaneState.PASSING_LANE_FRONT_ONLY.value, PassingLaneState.PASSING_LANE_REAR_ONLY.value, PassingLaneState.PASSING_LANE_FRONT_AND_REAR.value))),
        lead_motion_profiles=tuple(ActorMotionProfile(str(value)) for value in payload.get("lead_motion_profiles", (ActorMotionProfile.CONSTANT_SLOW.value, ActorMotionProfile.CONSTANT_MODERATE.value, ActorMotionProfile.GENTLE_DECELERATION.value, ActorMotionProfile.GENTLE_ACCELERATION.value, ActorMotionProfile.VARIABLE_BOUNDED.value))),
        target_route_vehicle_counts=tuple(int(value) for value in payload.get("target_route_vehicle_counts", (0, 10, 20, 32))),
        master_seed_values=tuple(int(value) for value in payload.get("master_seed_values", ())),
        ego_desired_speed_range_kmh=_parse_speed_range(payload.get("ego_desired_speed_range_kmh", {"min_kmh": 40.0, "max_kmh": 80.0})),
        lead_speed_range_kmh=_parse_speed_range(payload.get("lead_speed_range_kmh", {"min_kmh": 25.0, "max_kmh": 65.0})),
        initial_ego_lead_gap_range_m=_parse_gap_range(payload.get("initial_ego_lead_gap_range_m", {"min_m": 20.0, "max_m": 50.0})),
        passing_lane_front_gap_range_m=_parse_gap_range(payload.get("passing_lane_front_gap_range_m", {"min_m": 20.0, "max_m": 70.0})),
        passing_lane_rear_gap_range_m=_parse_gap_range(payload.get("passing_lane_rear_gap_range_m", {"min_m": 15.0, "max_m": 60.0})),
        rear_closing_speed_range_mps=_parse_scalar_range(payload.get("rear_closing_speed_range_mps", {"min_value": 0.0, "max_value": 8.0})),
        actor_blueprints=tuple(str(value) for value in payload.get("actor_blueprints", ())),
    )


def _parse_fixed_request(payload: dict) -> FixedScenarioRequest:
    return FixedScenarioRequest(
        scenario_id=str(payload["scenario_id"]),
        route_id=str(payload["route_id"]),
        weather_category=str(payload["weather_category"]),
        background_profile=str(payload.get("background_profile", "ZERO")),
        lead_motion_profile=ActorMotionProfile(str(payload.get("lead_motion_profile", ActorMotionProfile.CONSTANT_SLOW.value))),
        passing_lane_state=PassingLaneState(str(payload.get("passing_lane_state", PassingLaneState.PASSING_LANE_EMPTY.value))),
        master_seed=int(payload["master_seed"]),
        ego_desired_speed_kmh=float(payload["ego_desired_speed_kmh"]),
        lead_initial_speed_kmh=float(payload["lead_initial_speed_kmh"]),
        initial_ego_lead_gap_m=float(payload["initial_ego_lead_gap_m"]),
        corridor_index=None if payload.get("corridor_index") is None else int(payload["corridor_index"]),
        passing_lane_front_gap_m=None if payload.get("passing_lane_front_gap_m") is None else float(payload["passing_lane_front_gap_m"]),
        passing_lane_rear_gap_m=None if payload.get("passing_lane_rear_gap_m") is None else float(payload["passing_lane_rear_gap_m"]),
        rear_closing_speed_mps=None if payload.get("rear_closing_speed_mps") is None else float(payload["rear_closing_speed_mps"]),
        target_route_vehicle_count=None if payload.get("target_route_vehicle_count") is None else int(payload["target_route_vehicle_count"]),
    )


def _parse_speed_range(payload: dict) -> SpeedRangeKmh:
    return SpeedRangeKmh(
        min_kmh=float(payload["min_kmh"]),
        max_kmh=float(payload["max_kmh"]),
    )


def _parse_gap_range(payload: dict) -> GapRangeM:
    return GapRangeM(
        min_m=float(payload["min_m"]),
        max_m=float(payload["max_m"]),
    )


def _parse_scalar_range(payload: dict) -> ScalarRange:
    return ScalarRange(
        min_value=float(payload["min_value"]),
        max_value=float(payload["max_value"]),
    )
