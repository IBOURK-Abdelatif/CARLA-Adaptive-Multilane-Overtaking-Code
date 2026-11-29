"""Scenario-bank construction, retry handling, and seed partitioning for Phase 4."""
from __future__ import annotations

from contracts import (
    QualifiedRoute,
    RouteUsageCategory,
    ScenarioConfig,
    ScenarioDefinition,
    ScenarioInvalidReason,
    ScenarioLevel,
    ScenarioResultState,
)

from .generator import build_fixed_scenario_definition, generate_random_scenario_definition
from .reproducibility import derive_sub_seed


_LEVEL_BASE_SEEDS = {
    ScenarioLevel.FIXED_REGRESSION: 4100,
    ScenarioLevel.CONSTRAINED_RANDOM_DEVELOPMENT: 5100,
    ScenarioLevel.UNSEEN_RANDOM_EVALUATION: 9100,
}


def resolve_master_seed_values(config: ScenarioConfig) -> tuple[int, ...]:
    explicit = tuple(int(value) for value in config.randomization.master_seed_values)
    if explicit:
        return explicit
    base_seed = _LEVEL_BASE_SEEDS.get(config.scenario_level, 6100)
    return tuple(base_seed + index for index in range(int(config.requested_episode_count)))


def seed_space_overlap(*configs: ScenarioConfig) -> tuple[int, ...]:
    if len(configs) <= 1:
        return ()
    intersection = set(resolve_master_seed_values(configs[0]))
    for config in configs[1:]:
        intersection &= set(resolve_master_seed_values(config))
    return tuple(sorted(intersection))


def fixed_scenario_definitions(
    config: ScenarioConfig,
    routes_by_id: dict[str, QualifiedRoute],
) -> tuple[ScenarioDefinition, ...]:
    definitions = []
    for request in config.fixed_requests:
        route = routes_by_id.get(request.route_id)
        if route is None:
            raise KeyError(f"Fixed Phase 4 request references unknown route_id: {request.route_id}")
        definitions.append(build_fixed_scenario_definition(config, route, request))
    return tuple(definitions)


def retry_random_scenario_definition(
    config: ScenarioConfig,
    routes: tuple[QualifiedRoute, ...],
    *,
    master_seed: int,
) -> tuple[ScenarioDefinition | None, tuple[dict, ...]]:
    attempt_records = []
    for attempt_index in range(max(int(config.max_retry_count), 1)):
        attempt_seed = (
            int(master_seed)
            if attempt_index == 0
            else int(derive_sub_seed(int(master_seed), f"retry_{attempt_index:02d}"))
        )
        try:
            definition = generate_random_scenario_definition(
                config,
                routes,
                master_seed=attempt_seed,
            )
            attempt_records.append(
                {
                    "attempt_index": attempt_index,
                    "requested_master_seed": int(master_seed),
                    "attempt_master_seed": int(attempt_seed),
                    "scenario_id": definition.scenario_id,
                    "status": ScenarioResultState.SCENARIO_VALID.value,
                    "invalid_reason": None,
                    "error": None,
                }
            )
            return definition, tuple(attempt_records)
        except Exception as exc:
            reason = classify_invalid_reason_from_error(str(exc))
            attempt_records.append(
                {
                    "attempt_index": attempt_index,
                    "requested_master_seed": int(master_seed),
                    "attempt_master_seed": int(attempt_seed),
                    "scenario_id": None,
                    "status": ScenarioResultState.ENVIRONMENT_INVALID.value,
                    "invalid_reason": reason.value,
                    "error": str(exc),
                }
            )
    return None, tuple(attempt_records)


def random_scenario_bank(
    config: ScenarioConfig,
    routes: tuple[QualifiedRoute, ...],
) -> tuple[tuple[ScenarioDefinition, ...], tuple[dict, ...]]:
    definitions = []
    attempt_records = []
    requested_seeds = resolve_master_seed_values(config)
    for master_seed in requested_seeds[: int(config.requested_episode_count)]:
        definition, attempts = retry_random_scenario_definition(
            config,
            routes,
            master_seed=int(master_seed),
        )
        attempt_records.extend(attempts)
        if definition is not None:
            definitions.append(definition)
    return tuple(definitions), tuple(attempt_records)


def classify_invalid_reason_from_error(message: str) -> ScenarioInvalidReason:
    text = str(message or "").strip().lower()
    if "corridor" in text and "no corridor" in text:
        return ScenarioInvalidReason.CORRIDOR_NOT_FOUND
    if "no valid phase 4 corridor" in text or "no corridor found" in text:
        return ScenarioInvalidReason.CORRIDOR_NOT_FOUND
    if "lead_not_ahead" in text or "lead not ahead" in text:
        return ScenarioInvalidReason.LEAD_NOT_AHEAD
    if "insufficient_route_distance" in text or "tail_after_corridor" in text:
        return ScenarioInvalidReason.INSUFFICIENT_ROUTE_DISTANCE
    if "invalid_front_gap" in text or "front_gap" in text:
        return ScenarioInvalidReason.INVALID_FRONT_GAP
    if "invalid_rear_gap" in text or "rear_gap" in text:
        return ScenarioInvalidReason.INVALID_REAR_GAP
    if "closing_speed" in text:
        return ScenarioInvalidReason.INVALID_CLOSING_SPEED
    if "route" in text and "unknown route_id" in text:
        return ScenarioInvalidReason.ROUTE_LOAD_FAILED
    return ScenarioInvalidReason.PHYSICALLY_IMPOSSIBLE_SETUP


def build_level_seed_partition_summary(*configs: ScenarioConfig) -> dict[str, dict[str, object]]:
    summary = {}
    for config in configs:
        seeds = resolve_master_seed_values(config)
        summary[config.scenario_level.value] = {
            "seed_count": len(seeds),
            "min_seed": min(seeds) if seeds else None,
            "max_seed": max(seeds) if seeds else None,
            "seed_values": seeds,
            "usage_categories": tuple(value.value for value in config.randomization.allowed_usage_categories),
            "route_ids": tuple(config.randomization.route_ids),
        }
    if len(configs) >= 2:
        summary["overlap"] = {
            "master_seed_intersection": seed_space_overlap(*configs),
        }
    return summary


def allowed_usage_categories_for_level(level: ScenarioLevel) -> tuple[RouteUsageCategory, ...]:
    if level == ScenarioLevel.UNSEEN_RANDOM_EVALUATION:
        return (RouteUsageCategory.EVALUATION, RouteUsageCategory.HOLDOUT)
    return (
        RouteUsageCategory.REFERENCE,
        RouteUsageCategory.DEVELOPMENT,
        RouteUsageCategory.REGRESSION,
        RouteUsageCategory.TUNING,
    )
