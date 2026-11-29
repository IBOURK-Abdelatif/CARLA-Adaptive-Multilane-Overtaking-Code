"""Small CARLA weather preset resolver used by live demo scripts."""

from __future__ import annotations


def _set_weather_attr(weather, attr: str, value: float) -> None:
    if hasattr(weather, attr):
        setattr(weather, attr, value)


def _custom_weather(
    carla_module,
    *,
    cloudiness: float = 5.0,
    precipitation: float = 0.0,
    precipitation_deposits: float = 0.0,
    wind_intensity: float = 5.0,
    sun_altitude_angle: float = 70.0,
    sun_azimuth_angle: float = 0.0,
    fog_density: float = 0.0,
    fog_distance: float = 100000.0,
    wetness: float = 0.0,
):
    weather = carla_module.WeatherParameters()
    _set_weather_attr(weather, "cloudiness", cloudiness)
    _set_weather_attr(weather, "precipitation", precipitation)
    _set_weather_attr(weather, "precipitation_deposits", precipitation_deposits)
    _set_weather_attr(weather, "wind_intensity", wind_intensity)
    _set_weather_attr(weather, "sun_altitude_angle", sun_altitude_angle)
    _set_weather_attr(weather, "sun_azimuth_angle", sun_azimuth_angle)
    _set_weather_attr(weather, "fog_density", fog_density)
    _set_weather_attr(weather, "fog_distance", fog_distance)
    _set_weather_attr(weather, "fog_falloff", 1.0)
    _set_weather_attr(weather, "wetness", wetness)
    return weather


def resolve_weather(carla_module, weather_name: str):
    """Resolve the project weather names into CARLA WeatherParameters."""

    key = str(weather_name or "morning-clear").strip().lower().replace("_", "-")
    aliases = {
        "clear": "morning-clear",
        "clair": "morning-clear",
        "claire": "morning-clear",
        "morning": "morning-clear",
        "morning-clair": "morning-clear",
        "morning-claire": "morning-clear",
        "morning-fogy": "morning-foggy",
        "fogy": "morning-foggy",
        "foggy": "morning-foggy",
        "fog": "morning-foggy",
        "rain": "morning-rainy",
        "rainy": "morning-rainy",
        "raining": "morning-rainy",
        "night": "night-clear",
        "night-clair": "night-clear",
        "night-claire": "night-clear",
    }
    key = aliases.get(key, key)
    direct_name = str(weather_name or "").strip()
    if direct_name and hasattr(carla_module.WeatherParameters, direct_name):
        return direct_name, getattr(carla_module.WeatherParameters, direct_name)
    if key == "morning-clear":
        return "MorningCustom", _custom_weather(
            carla_module,
            cloudiness=8.0,
            wind_intensity=8.0,
            sun_altitude_angle=22.0,
            sun_azimuth_angle=55.0,
        )
    if key == "morning-foggy":
        return "MorningFoggyLightCustom", _custom_weather(
            carla_module,
            cloudiness=35.0,
            wind_intensity=4.0,
            sun_altitude_angle=22.0,
            sun_azimuth_angle=55.0,
            fog_density=28.0,
            fog_distance=55.0,
            wetness=5.0,
        )
    if key == "morning-rainy":
        return "MorningRainyModerateCustom", _custom_weather(
            carla_module,
            cloudiness=75.0,
            precipitation=35.0,
            precipitation_deposits=25.0,
            wind_intensity=20.0,
            sun_altitude_angle=22.0,
            sun_azimuth_angle=55.0,
            fog_density=8.0,
            fog_distance=80.0,
            wetness=35.0,
        )
    if key == "night-clear":
        return "NightClearCustom", _custom_weather(
            carla_module,
            cloudiness=8.0,
            wind_intensity=5.0,
            sun_altitude_angle=-35.0,
            sun_azimuth_angle=250.0,
            fog_density=2.0,
            fog_distance=120.0,
        )
    valid = "morning-clear, morning-foggy, morning-rainy, night-clear"
    raise ValueError(f"Unsupported weather {weather_name!r}. Use one of: {valid}.")


def apply_weather(world, carla_module, weather_name: str) -> str:
    label, weather = resolve_weather(carla_module, weather_name)
    world.set_weather(weather)
    return label
