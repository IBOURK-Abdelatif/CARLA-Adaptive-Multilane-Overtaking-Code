"""Pure helpers for CARLA map names, settings snapshots, and transforms."""
from __future__ import annotations

from contracts import EnvironmentConfig, TransformSpec, WorldSettingsSnapshot


def normalize_host(host: str) -> str:
    normalized = str(host or "").strip()
    if not normalized or normalized.lower() == "localhost":
        return "127.0.0.1"
    return normalized


def normalize_map_name(map_name: str) -> str:
    normalized = str(map_name or "").strip().replace("\\", "/")
    if not normalized:
        raise ValueError("map_name must not be empty.")
    return normalized.split("/")[-1]


def map_name_aliases(map_name: str) -> tuple[str, ...]:
    token = normalize_map_name(map_name)
    aliases = [token.lower()]
    if token.lower().endswith("_opt"):
        aliases.append(token[:-4].lower())
    elif token.lower().startswith("town"):
        aliases.append(f"{token}_Opt".lower())
    return tuple(dict.fromkeys(aliases))


def map_names_match(left: str, right: str) -> bool:
    return bool(set(map_name_aliases(left)).intersection(map_name_aliases(right)))


def resolve_requested_map_name(
    requested_map_name: str,
    available_maps: tuple[str, ...],
) -> str | None:
    requested_aliases = set(map_name_aliases(requested_map_name))
    for candidate in available_maps:
        if requested_aliases.intersection(map_name_aliases(candidate)):
            return candidate
    return None


def transform_to_spec(transform) -> TransformSpec | None:
    if transform is None:
        return None
    location = getattr(transform, "location", None)
    rotation = getattr(transform, "rotation", None)
    if location is None or rotation is None:
        return None
    return TransformSpec(
        x=float(getattr(location, "x", 0.0)),
        y=float(getattr(location, "y", 0.0)),
        z=float(getattr(location, "z", 0.0)),
        pitch=float(getattr(rotation, "pitch", 0.0)),
        yaw=float(getattr(rotation, "yaw", 0.0)),
        roll=float(getattr(rotation, "roll", 0.0)),
    )


def capture_world_settings(settings) -> WorldSettingsSnapshot:
    return WorldSettingsSnapshot(
        synchronous_mode=getattr(settings, "synchronous_mode", None),
        fixed_delta_seconds=getattr(settings, "fixed_delta_seconds", None),
        no_rendering_mode=getattr(settings, "no_rendering_mode", None),
        substepping=getattr(settings, "substepping", None),
        max_substep_delta_time=getattr(settings, "max_substep_delta_time", None),
        max_substeps=getattr(settings, "max_substeps", None),
        deterministic_ragdolls=getattr(settings, "deterministic_ragdolls", None),
    )


def apply_session_settings(world, config: EnvironmentConfig) -> WorldSettingsSnapshot:
    settings = world.get_settings()
    settings.synchronous_mode = bool(config.synchronous_mode)
    settings.fixed_delta_seconds = float(config.fixed_delta_seconds)
    if hasattr(settings, "no_rendering_mode"):
        settings.no_rendering_mode = bool(config.no_rendering_mode)
    world.apply_settings(settings)
    return capture_world_settings(world.get_settings())


def restore_world_settings(world, original_settings) -> WorldSettingsSnapshot:
    world.apply_settings(original_settings)
    return capture_world_settings(world.get_settings())


def world_settings_match(
    left: WorldSettingsSnapshot | None,
    right: WorldSettingsSnapshot | None,
) -> bool:
    if left is None or right is None:
        return left is right
    return left == right

