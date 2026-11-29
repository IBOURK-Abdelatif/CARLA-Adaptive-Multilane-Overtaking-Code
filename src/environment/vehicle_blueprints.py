"""Vehicle-blueprint filtering helpers for Phase 2 traffic."""
from __future__ import annotations

import random

from contracts.traffic_types import BlueprintFilterConfig

PREFERRED_STANDARD_PASSENGER_BLUEPRINT_IDS = (
    "vehicle.tesla.model3",
    "vehicle.lincoln.mkz_2020",
    "vehicle.audi.etron",
    "vehicle.audi.a2",
    "vehicle.mercedes.coupe",
)

_NORMAL_PASSENGER_EXCLUDED_KEYWORDS = (
    "ambulance",
    "firetruck",
    "police",
    "carlacola",
    "cybertruck",
    "microlino",
    "sprinter",
    "t2",
    "truck",
    "van",
    "bike",
    "bicycle",
    "motorcycle",
    "vespa",
    "yamaha",
    "kawasaki",
    "harley",
    "mini.cooper_s_2021",
)

_ROLE_COLOR_PREFERENCES = {
    "ego": ("blue", "navy", "white", "silver", "gray", "grey", "black"),
    "lead": ("red", "maroon", "silver", "gray", "grey", "black", "white"),
}


def is_allowed_vehicle_blueprint(blueprint, config: BlueprintFilterConfig) -> bool:
    type_id = str(getattr(blueprint, "id", getattr(blueprint, "type_id", "")) or "").lower()
    if not type_id:
        return False
    if not any(_match_simple_pattern(type_id, pattern.lower()) for pattern in config.include_patterns):
        return False
    if any(keyword.lower() in type_id for keyword in config.excluded_keywords):
        return False
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("number_of_wheels"):
        try:
            wheel_count = int(blueprint.get_attribute("number_of_wheels").as_int())
        except Exception:
            wheel_count = None
        if wheel_count is not None and wheel_count != int(config.required_wheels):
            return False
    return True


def filter_vehicle_blueprints(blueprint_library, config: BlueprintFilterConfig) -> tuple:
    selected = []
    for pattern in config.include_patterns:
        for blueprint in blueprint_library.filter(pattern):
            if is_allowed_vehicle_blueprint(blueprint, config):
                selected.append(blueprint)
    deduped = {}
    for blueprint in selected:
        blueprint_id = str(getattr(blueprint, "id", getattr(blueprint, "type_id", "")))
        deduped[blueprint_id] = blueprint
    return tuple(deduped[key] for key in sorted(deduped))


def choose_vehicle_blueprint(blueprints: tuple, rng: random.Random, role_name: str):
    if not blueprints:
        raise RuntimeError("No eligible vehicle blueprints are available.")
    blueprint = rng.choice(blueprints)
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("color"):
        colors = list(getattr(blueprint.get_attribute("color"), "recommended_values", []) or [])
        if colors:
            blueprint.set_attribute("color", rng.choice(colors))
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("driver_id"):
        drivers = list(getattr(blueprint.get_attribute("driver_id"), "recommended_values", []) or [])
        if drivers:
            blueprint.set_attribute("driver_id", rng.choice(drivers))
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", str(role_name))
    return blueprint


def resolve_standard_passenger_blueprint(
    blueprint_library,
    *,
    config: BlueprintFilterConfig,
    rng: random.Random,
    role_name: str,
    requested_blueprint_id: str | None = None,
    requested_color: str | None = None,
    preferred_blueprint_ids: tuple[str, ...] = PREFERRED_STANDARD_PASSENGER_BLUEPRINT_IDS,
    avoid_blueprint_ids: tuple[str, ...] = (),
):
    blueprints = filter_vehicle_blueprints(blueprint_library, config)
    if not blueprints:
        raise RuntimeError("No eligible vehicle blueprints are available.")
    selected = None
    if requested_blueprint_id:
        for blueprint in blueprints:
            blueprint_id = str(getattr(blueprint, "id", getattr(blueprint, "type_id", "")) or "")
            if blueprint_id == str(requested_blueprint_id):
                selected = blueprint
                break
        if selected is None:
            raise RuntimeError(f"Requested passenger blueprint is unavailable or invalid: {requested_blueprint_id}")
    else:
        pool = [
            blueprint
            for blueprint in blueprints
            if _is_normal_passenger_vehicle(blueprint)
            and str(getattr(blueprint, "id", getattr(blueprint, "type_id", "")) or "") not in set(avoid_blueprint_ids)
        ]
        if not pool:
            raise RuntimeError("No standard passenger vehicle blueprint is available in this CARLA installation.")
        pool_by_id = {
            str(getattr(blueprint, "id", getattr(blueprint, "type_id", "")) or ""): blueprint
            for blueprint in pool
        }
        for blueprint_id in preferred_blueprint_ids:
            if blueprint_id in pool_by_id:
                selected = pool_by_id[blueprint_id]
                break
        if selected is None:
            selected = sorted(
                pool,
                key=lambda item: str(getattr(item, "id", getattr(item, "type_id", "")) or ""),
            )[0]
    color = _apply_blueprint_identity(
        selected,
        rng=rng,
        role_name=role_name,
        requested_color=requested_color,
    )
    return selected, color


def _is_normal_passenger_vehicle(blueprint) -> bool:
    type_id = str(getattr(blueprint, "id", getattr(blueprint, "type_id", "")) or "").lower()
    if not type_id:
        return False
    if any(keyword in type_id for keyword in _NORMAL_PASSENGER_EXCLUDED_KEYWORDS):
        return False
    return True


def _apply_blueprint_identity(
    blueprint,
    *,
    rng: random.Random,
    role_name: str,
    requested_color: str | None,
) -> str | None:
    selected_color = None
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("color"):
        colors = list(getattr(blueprint.get_attribute("color"), "recommended_values", []) or [])
        if colors:
            selected_color = _resolve_blueprint_color(
                colors,
                role_name=role_name,
                requested_color=requested_color,
            )
            blueprint.set_attribute("color", str(selected_color))
        elif requested_color:
            blueprint.set_attribute("color", str(requested_color))
            selected_color = str(requested_color)
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("driver_id"):
        drivers = list(getattr(blueprint.get_attribute("driver_id"), "recommended_values", []) or [])
        if drivers:
            blueprint.set_attribute("driver_id", rng.choice(drivers))
    if hasattr(blueprint, "has_attribute") and blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", str(role_name))
    return None if selected_color is None else str(selected_color)


def _resolve_blueprint_color(colors: list[str], *, role_name: str, requested_color: str | None) -> str:
    if requested_color:
        requested_norm = _normalize_color_token(requested_color)
        for color in colors:
            if _normalize_color_token(color) == requested_norm:
                return str(color)
    role_key = "ego" if "ego" in str(role_name).lower() else "lead"
    preferences = _ROLE_COLOR_PREFERENCES.get(role_key, ())
    for keyword in preferences:
        for color in colors:
            if keyword in _normalize_color_token(color):
                return str(color)
    return str(colors[0])


def _normalize_color_token(value: str) -> str:
    return str(value or "").strip().lower().replace(" ", "")


def _match_simple_pattern(value: str, pattern: str) -> bool:
    if pattern == "*":
        return True
    if "*" not in pattern:
        return value == pattern
    prefix, _, suffix = pattern.partition("*")
    return value.startswith(prefix) and value.endswith(suffix)
