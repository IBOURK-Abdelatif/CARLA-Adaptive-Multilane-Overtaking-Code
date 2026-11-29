"""Physical CARLA runner for the adaptive unified overtaking policy.

The ego is controlled by the existing PID tactical executor, while target
selection and lane-change decisions come from route-relative unified perception.
Traffic actors are scenario setup only; decisions never depend on actor labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LEGACY_ROOT = ROOT / "legacy_reference_multi_overtake_scenario"

from contracts import TrafficManagerConfig, TransformSpec  # noqa: E402
from environment.traffic_config import DEFAULT_BLUEPRINT_FILTER  # noqa: E402
from environment.traffic_manager import TrafficManagerController  # noqa: E402
from environment.weather_presets import apply_weather as _shared_apply_weather  # noqa: E402
from environment.vehicle_blueprints import (  # noqa: E402
    choose_vehicle_blueprint,
    filter_vehicle_blueprints,
    resolve_standard_passenger_blueprint,
)
from scenarios.config import load_reviewed_route_bank, route_lookup  # noqa: E402
from scenarios.controlled_traffic_profiles import resolve_controlled_traffic_profile  # noqa: E402
from scenarios.route_aware_traffic import (  # noqa: E402
    PlannedTrafficActor,
    RouteTrafficPlan,
    logical_lane_rank_from_waypoint,
    plan_route_aware_traffic,
    same_direction_lane_count,
    waypoint_for_logical_lane_rank,
    write_plan_artifacts,
)
from scripts.run_controlled_traffic_demo import (  # noqa: E402
    _attach_collision_sensor,
    _load_or_reuse_world,
    _poll_view_command,
    _print_view_controls,
    _route_transform_at_s,
    _set_fixed_top_spectator,
    _spawn_row,
    _spectator_target_actor,
    _speed_mps,
    _transform_from_spec,
    _update_spectator,
)
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))
from overtaking.execution import PIDTacticalExecutor  # noqa: E402
from overtaking.state import MinimalOvertakingState, lane_rank_from_rightmost  # noqa: E402
from overtaking.tactical_decision import TacticalDecision  # noqa: E402
from unified_rule_overtaking.decision import DecisionExplanation, FollowingConfig, UnifiedRulePolicy  # noqa: E402
from unified_rule_overtaking.metrics import compute_principal_run_metrics  # noqa: E402
from unified_rule_overtaking.perception import (  # noqa: E402
    LaneGaps,
    RoutePoint,
    RouteRelativePerception,
    VehicleObservation,
    VehicleSnapshot,
)

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


DEFAULT_ROUTE_BANK_ROOT = ROOT / "artifacts" / "route_bank" / "town04_reviewed_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "runs" / "unified_physical_overtaking_demo"


def _set_weather_attr(weather, attr: str, value: float) -> None:
    if hasattr(weather, attr):
        setattr(weather, attr, value)


def _custom_weather(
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
    weather = carla.WeatherParameters()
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


def _resolve_weather(weather_name: str):
    key = str(weather_name or "clear").strip().lower().replace("_", "-")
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
    if direct_name and hasattr(carla.WeatherParameters, direct_name):
        return direct_name, getattr(carla.WeatherParameters, direct_name)
    if key == "morning-clear":
        return "MorningCustom", _custom_weather(
            cloudiness=8.0,
            wind_intensity=8.0,
            sun_altitude_angle=22.0,
            sun_azimuth_angle=55.0,
        )
    if key == "morning-foggy":
        return "MorningFoggyLightCustom", _custom_weather(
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
            cloudiness=8.0,
            wind_intensity=5.0,
            sun_altitude_angle=-35.0,
            sun_azimuth_angle=250.0,
            fog_density=2.0,
            fog_distance=120.0,
        )
    valid = "morning-clear, morning-foggy, morning-rainy, night-clear"
    raise ValueError(f"Unsupported weather {weather_name!r}. Use one of: {valid}.")


def _apply_requested_weather(world, weather_name: str) -> str:
    return _shared_apply_weather(world, carla, weather_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run adaptive unified overtaking with physical ego control.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--map", default="Town04")
    parser.add_argument(
        "--weather",
        default="clear",
        help=(
            "Weather preset/name. Options: morning-clear, morning-foggy, morning-rainy, night-clear."
        ),
    )
    parser.add_argument("--route", "--route-id", dest="route_id", default="town04_candidate_006")
    parser.add_argument("--route-bank-root", default=str(DEFAULT_ROUTE_BANK_ROOT))
    parser.add_argument("--profile", choices=("light", "medium", "dense"), default="light")
    parser.add_argument(
        "--traffic-scene",
        choices=("route-aware", "legacy-nested"),
        default="route-aware",
        help="route-aware uses the current controllable traffic generator; legacy-nested uses the fixed A/B/C/D scene.",
    )
    parser.add_argument(
        "--opportunity-mode",
        choices=("default", "chain"),
        default="default",
        help="default keeps the stable traffic seed; chain adds an explicit second blocker for multi-lane opportunities.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--stop-at-route-end", action="store_true")
    parser.add_argument("--route-end-buffer-m", type=float, default=8.0)
    parser.add_argument("--fixed-delta-seconds", type=float, default=0.05)
    parser.add_argument("--ego-speed-mps", type=float, default=15.0)
    parser.add_argument("--traffic-speed-scale", type=float, default=0.58)
    parser.add_argument("--ego-route-s-m", type=float, default=120.0)
    parser.add_argument("--vehicle-a-distance-m", type=float, default=40.0)
    parser.add_argument("--vehicle-b-distance-m", type=float, default=54.0)
    parser.add_argument("--vehicle-c-distance-m", type=float, default=69.0)
    parser.add_argument("--vehicle-d-distance-m", type=float, default=58.0)
    parser.add_argument("--vehicle-e-distance-m", type=float, default=78.0)
    parser.add_argument("--vehicle-f-distance-m", type=float, default=92.0)
    parser.add_argument("--lead-a-speed-mps", type=float, default=11.0)
    parser.add_argument("--lead-b-speed-mps", type=float, default=11.2)
    parser.add_argument("--lead-c-speed-mps", type=float, default=11.5)
    parser.add_argument("--lane1-blocker-speed-mps", type=float, default=10.5)
    parser.add_argument("--lane2-blocker-speed-mps", type=float, default=10.0)
    parser.add_argument("--lane1-second-blocker-speed-mps", type=float, default=10.8)
    parser.add_argument(
        "--legacy-nested-include-lane2",
        action="store_true",
        help="Add a deterministic controllable blocker in lane rank 2.",
    )
    parser.add_argument(
        "--legacy-nested-template",
        choices=("profile", "manual"),
        default="profile",
        help=(
            "profile uses the density-specific grouped traffic templates; "
            "manual preserves the explicit A/B/C/D/F/E command-line layout."
        ),
    )
    parser.add_argument(
        "--legacy-nested-repeat-count",
        type=int,
        default=0,
        help=(
            "Number of deterministic traffic groups to place. "
            "0 auto-fills repeated groups along the route using --legacy-nested-repeat-spacing-m."
        ),
    )
    parser.add_argument(
        "--legacy-nested-repeat-spacing-m",
        type=float,
        default=120.0,
        help=(
            "Requested longitudinal spacing between repeated legacy-nested traffic groups. "
            "The runner applies profile-specific safety floors: light keeps blocks closer, "
            "while medium/dense keep more return space."
        ),
    )
    parser.add_argument(
        "--legacy-nested-max-auto-repeat-count",
        type=int,
        default=4,
        help=(
            "Maximum repeated traffic groups when --legacy-nested-repeat-count is 0. "
            "Keeps long routes from spawning too many actors and becoming slow."
        ),
    )
    parser.add_argument(
        "--legacy-nested-include-rear-traffic",
        action="store_true",
        help="Add slower traffic behind the ego for visual context without pressuring lane changes.",
    )
    parser.add_argument("--rear-traffic-distance-m", type=float, default=80.0)
    parser.add_argument("--rear-traffic-spacing-m", type=float, default=35.0)
    parser.add_argument("--rear-traffic-speed-mps", type=float, default=10.0)
    parser.add_argument(
        "--rear-traffic-speed-step-mps",
        type=float,
        default=0.0,
        help="Optional per-lane rear speed increase for rear-TTC tests. Keep small to avoid unsafe pressure.",
    )
    parser.add_argument("--dynamic-detection-range-m", type=float, default=120.0)
    parser.add_argument(
        "--junction-speed-cap-mps",
        type=float,
        default=9.0,
        help="Soft ego target-speed cap when a junction/intersection is close ahead.",
    )
    parser.add_argument(
        "--junction-speed-lookahead-m",
        type=float,
        default=55.0,
        help="Forward route distance used to activate the junction/intersection speed cap.",
    )
    parser.add_argument(
        "--curve-speed-cap-mps",
        type=float,
        default=11.0,
        help="Soft ego target-speed cap when the route heading changes sharply ahead.",
    )
    parser.add_argument(
        "--curve-heading-change-threshold-deg",
        type=float,
        default=18.0,
        help="Heading-change threshold that activates the curve speed cap.",
    )
    parser.add_argument(
        "--maximum-overtake-lane-rank",
        type=int,
        default=2,
        help="Highest same-direction lane rank the unified policy may use for overtaking.",
    )
    parser.add_argument("--print-every-seconds", type=float, default=1.0)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--speed-policy", choices=("map-limit", "scenario-defined"), default="scenario-defined")
    parser.add_argument(
        "--spectator-mode",
        choices=("follow", "chase", "rear", "front", "hood", "top", "top-fixed", "top-free"),
        default="chase",
    )
    parser.add_argument(
        "--spectator-target",
        choices=("ego", "nearest-front", "nearest-traffic"),
        default="ego",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if carla is None:
        raise RuntimeError("CARLA Python API is required for the unified physical overtaking demo.")

    route_bank = load_reviewed_route_bank(Path(args.route_bank_root))
    routes_by_id = route_lookup(route_bank)
    if args.route_id not in routes_by_id:
        raise RuntimeError(f"Route {args.route_id!r} not found in {args.route_bank_root}")
    route = routes_by_id[args.route_id]
    profile = resolve_controlled_traffic_profile(args.profile)
    output_dir = _run_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, int(args.port))
    client.set_timeout(20.0)
    world = _load_or_reuse_world(client, args.map)
    active_weather = _apply_requested_weather(world, args.weather)
    print(f"[INFO] Active weather: {active_weather}")
    world_map = world.get_map()
    original_settings = world.get_settings()
    actors = []
    collision_events: list[dict[str, object]] = []

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(args.fixed_delta_seconds)
        if hasattr(settings, "no_rendering_mode"):
            settings.no_rendering_mode = False
        world.apply_settings(settings)

        tm_config = TrafficManagerConfig(
            port=int(args.tm_port),
            synchronous_mode=True,
            seed=int(args.seed),
            hybrid_physics_enabled=False,
            hybrid_physics_radius_m=70.0,
            automatic_lane_change=bool(profile.automatic_lane_change),
            global_speed_difference_percentage_min=0.0,
            global_speed_difference_percentage_max=0.0,
            follow_distance_m=8.0,
            ignore_lights_percentage=0.0,
            ignore_signs_percentage=0.0,
        )
        tm_controller = TrafficManagerController(client, tm_config, rng=random.Random(int(args.seed)))
        tm_controller.configure_global()

        if str(args.traffic_scene) == "legacy-nested":
            if float(args.ego_route_s_m) < 0.0:
                if bool(args.legacy_nested_include_rear_traffic):
                    rear_lane_count = 3 if bool(args.legacy_nested_include_lane2) else 2
                    farthest_rear_m = float(args.rear_traffic_distance_m) + max(0, rear_lane_count - 1) * float(args.rear_traffic_spacing_m)
                    args.ego_route_s_m = max(120.0, farthest_rear_m + 30.0)
                else:
                    args.ego_route_s_m = 0.0
            plan = _build_legacy_nested_traffic_plan(route=route, args=args, world_map=world_map)
            print(
                "[INFO] Using deterministic legacy-nested traffic scene: "
                "lane0=3 cars, lane1=2 cars, optional lane2=1 car, lane3 free."
            )
        elif float(args.ego_route_s_m) < 0.0:
            args.ego_route_s_m, plan = _select_auto_ego_start_and_plan(
                route=route,
                profile_name=args.profile,
                seed=int(args.seed),
                world_map=world_map,
                opportunity_mode=args.opportunity_mode,
            )
            print(f"[INFO] Auto-selected ego route s={float(args.ego_route_s_m):.1f}m for local overtaking traffic.")
        else:
            plan = plan_route_aware_traffic(
                route=route,
                profile_name=args.profile,
                seed=int(args.seed),
                world_map=world_map,
                ego_route_s_m=float(args.ego_route_s_m),
                opportunity_mode=args.opportunity_mode,
            )
        artifact_paths = write_plan_artifacts(plan, output_dir)

        blueprint_library = world.get_blueprint_library()
        rng = random.Random(int(args.seed))
        allowed_blueprints = filter_vehicle_blueprints(blueprint_library, DEFAULT_BLUEPRINT_FILTER)
        ego_blueprint, _ego_color = resolve_standard_passenger_blueprint(
            blueprint_library,
            config=DEFAULT_BLUEPRINT_FILTER,
            rng=rng,
            role_name="unified_physical_ego",
            requested_blueprint_id="vehicle.tesla.model3",
        )
        ego = world.try_spawn_actor(
            ego_blueprint,
            _transform_from_spec(_route_transform_at_s(route, float(args.ego_route_s_m)), z_offset_m=0.5),
        )
        if ego is None:
            raise RuntimeError("Could not spawn unified physical ego.")
        actors.append(ego)

        collision_sensor = _attach_collision_sensor(world, ego, collision_events)
        if collision_sensor is not None:
            actors.append(collision_sensor)

        spawned_rows = []
        traffic_actors = []
        for actor_plan in plan.actors:
            blueprint = choose_vehicle_blueprint(allowed_blueprints, rng, "unified_physical_traffic")
            actor = world.try_spawn_actor(blueprint, _transform_from_spec(actor_plan.transform, z_offset_m=0.5))
            if actor is None:
                spawned_rows.append(_spawn_row(actor_plan, None, "spawn_occupied_or_invalid"))
                continue
            actors.append(actor)
            traffic_actors.append(actor)
            tm_controller.enable_actor_autopilot(actor)
            tm_controller.lock_actor_lane_change(actor)
            if str(args.traffic_scene) == "legacy-nested":
                requested_speed = max(0.0, float(actor_plan.requested_speed_mps))
            else:
                requested_speed = max(0.0, float(actor_plan.requested_speed_mps) * float(args.traffic_speed_scale))
            assignment = tm_controller.assign_actor_desired_speed(actor, requested_speed_mps=requested_speed)
            row = _spawn_row(actor_plan, actor, "spawned", assignment.to_dict())
            row["scaled_requested_speed_mps"] = round(requested_speed, 3)
            spawned_rows.append(row)
        _write_csv(output_dir / "traffic_actor_assignments.csv", spawned_rows)

        route_points = _route_points_from_route(route)
        route_samples = tuple(sample.transform for sample in route.sampled_waypoints)
        home_waypoint = world_map.get_waypoint(ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
        lane_mapping = _lane_rank_mapping_from_plan(plan, base_waypoint=home_waypoint)
        perception = RouteRelativePerception(
            route_points,
            lane_rank_by_physical_lane_id=lane_mapping,
            detection_range_m=float(args.dynamic_detection_range_m),
            route_tolerance_m=10.0,
        )
        policy = UnifiedRulePolicy(
            FollowingConfig(
                cruise_speed_mps=float(args.ego_speed_mps),
                maximum_overtake_lane_rank=int(args.maximum_overtake_lane_rank),
            )
        )
        executor = PIDTacticalExecutor(
            dt=float(args.fixed_delta_seconds),
            follow_distance_m=10.0,
            speed_policy=str(args.speed_policy),
        )
        home_lane_id = None if home_waypoint is None else int(home_waypoint.lane_id)
        # Reviewed Town04 scenarios spawn ego in route-relative lane rank 0.
        # Raw CARLA lane ids can vary by section, so do not derive home rank
        # from a raw lane-id mapping here.
        home_lane_rank = 0

        print(
            f"[SCENARIO] route={args.route_id} scene={args.traffic_scene} profile={args.profile} seed={args.seed} "
            f"ego={ego.id} spawned={len(traffic_actors)} traffic_speed_scale={args.traffic_speed_scale}"
        )
        _print_view_controls()
        spectator_mode = str(args.spectator_mode)
        spectator_target = str(args.spectator_target)
        if spectator_mode in {"top-fixed", "top-free"}:
            _set_fixed_top_spectator(world, route_samples)

        rows = []
        lane_sequence: list[int] = []
        previous_action = None
        route_completed = False
        termination_reason = "duration_cap"
        total_ticks = max(1, int(round(float(args.duration_seconds) / float(args.fixed_delta_seconds))))
        print_period_ticks = max(1, int(round(float(args.print_every_seconds) / float(args.fixed_delta_seconds))))
        start_wall = time.perf_counter()
        for tick in range(total_ticks):
            world.tick()
            t_s = (tick + 1) * float(args.fixed_delta_seconds)
            live_traffic = [actor for actor in traffic_actors if actor.is_alive]
            view_change = _poll_view_command()
            if view_change is not None:
                spectator_mode, spectator_target = view_change
                print(f"[VIEW] mode={spectator_mode} target={spectator_target}")
                if spectator_mode in {"top-fixed", "top-free"}:
                    _set_fixed_top_spectator(world, route_samples)
            if spectator_mode not in {"top-fixed", "top-free"}:
                target_actor = _spectator_target_actor(ego, live_traffic, target=spectator_target, route_samples=route_samples)
                _update_spectator(world, target_actor, mode=spectator_mode)

            observation = _observe_decide_and_execute(
                t_s=t_s,
                ego=ego,
                traffic_actors=live_traffic,
                world_map=world_map,
                perception=perception,
                policy=policy,
                executor=executor,
                route_length_m=float(route.metrics.route_length_m),
                route_points=route_points,
                route_samples=tuple(route.sampled_waypoints),
                args=args,
                home_lane_id=home_lane_id,
                home_lane_rank=home_lane_rank,
            )
            observation["frame"] = int(tick + 1)
            ego.apply_control(observation.pop("_control"))
            execution_snapshot = observation.pop("_execution_snapshot")
            observation["collision_count"] = len(collision_events)
            observation["execution_mode"] = execution_snapshot.execution_mode
            observation["execution_reason"] = execution_snapshot.execution_reason
            observation["execution_heading_error_deg"] = _round_or_none(execution_snapshot.heading_error_deg)
            observation["execution_lateral_error_m"] = _round_or_none(execution_snapshot.lateral_error_m)
            observation["execution_lane_center_correction_deg"] = _round_or_none(execution_snapshot.lane_center_correction_deg)
            observation["execution_front_guard_state"] = execution_snapshot.front_guard_state
            rows.append(observation)
            if execution_snapshot.current_lane_rank is not None and (
                not lane_sequence or lane_sequence[-1] != int(execution_snapshot.current_lane_rank)
            ):
                lane_sequence.append(int(execution_snapshot.current_lane_rank))
            if tick % print_period_ticks == 0 or tick == total_ticks - 1 or observation["decision"] != previous_action:
                print(_format_status_line(observation))
            previous_action = observation["decision"]
            if collision_events:
                print("[STOP] collision detected; ending run early")
                termination_reason = "collision"
                break
            route_remaining = observation.get("route_remaining_m")
            route_progress = observation.get("route_progress_m")
            route_length = float(route.metrics.route_length_m)
            reached_route_end = False
            if bool(args.stop_at_route_end):
                if route_remaining is not None and math.isfinite(float(route_remaining)):
                    reached_route_end = float(route_remaining) <= float(args.route_end_buffer_m)
                elif route_progress is not None:
                    reached_route_end = float(route_progress) >= route_length - float(args.route_end_buffer_m)
            if reached_route_end:
                route_completed = True
                termination_reason = "route_end"
                remaining_text = "unknown" if route_remaining is None else f"{float(route_remaining):.2f}m"
                print(
                    f"[STOP] route end reached; remaining={remaining_text} "
                    f"buffer={float(args.route_end_buffer_m):.2f}m"
                )
                break

        wall_duration_s = time.perf_counter() - start_wall
        summary = {
            "route_id": args.route_id,
            "profile": args.profile,
            "traffic_scene": args.traffic_scene,
            "opportunity_mode": args.opportunity_mode,
            "weather": args.weather,
            "active_weather": active_weather,
            "seed": int(args.seed),
            "ego_route_s_m": round(float(args.ego_route_s_m), 3),
            "duration_seconds": float(args.duration_seconds),
            "route_length_m": float(route.metrics.route_length_m),
            "route_completed": bool(route_completed),
            "termination_reason": termination_reason,
            "spawned_traffic": len(traffic_actors),
            "traffic_speed_scale": float(args.traffic_speed_scale),
            "desired_cruise_speed_mps": float(args.ego_speed_mps),
            "lane_sequence": lane_sequence,
            "collision_count": len(collision_events),
            "realtime_factor": round(float(rows[-1]["t_s"] if rows else 0.0) / max(wall_duration_s, 1e-6), 3),
            "artifacts": artifact_paths,
        }
        principal_metrics = compute_principal_run_metrics(
            rows,
            summary,
            collision_events,
            desired_cruise_speed_mps=float(args.ego_speed_mps),
            route_length_m=float(route.metrics.route_length_m),
            route_end_buffer_m=float(args.route_end_buffer_m),
        )
        summary["principal_metrics"] = principal_metrics
        _write_csv(output_dir / "unified_physical_timeseries.csv", rows)
        (output_dir / "unified_physical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output_dir / "unified_principal_metrics.json").write_text(json.dumps(principal_metrics, indent=2), encoding="utf-8")
        print(f"[DONE] lane_sequence={lane_sequence} collisions={len(collision_events)} artifacts={output_dir}")
    finally:
        for actor in actors:
            try:
                if actor is not None and hasattr(actor, "stop"):
                    actor.stop()
            except Exception:
                pass
        try:
            destroy_commands = [
                carla.command.DestroyActor(actor.id)
                for actor in reversed(actors)
                if actor is not None and getattr(actor, "id", None) is not None
            ]
            if destroy_commands:
                client.apply_batch_sync(destroy_commands, True)
        except Exception:
            pass
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass


def _observe_decide_and_execute(
    *,
    t_s: float,
    ego,
    traffic_actors,
    world_map,
    perception: RouteRelativePerception,
    policy: UnifiedRulePolicy,
    executor: PIDTacticalExecutor,
    route_length_m: float,
    route_points: tuple[RoutePoint, ...],
    route_samples: tuple[object, ...],
    args: argparse.Namespace,
    home_lane_id: int | None,
    home_lane_rank: int | None,
) -> dict[str, object]:
    ego_snapshot = _vehicle_snapshot(ego, world_map)
    snapshots = [_vehicle_snapshot(actor, world_map) for actor in traffic_actors]
    ego_projection, observations = perception.observe(ego_snapshot, snapshots)
    current_waypoint = world_map.get_waypoint(ego.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
    current_lane_rank = ego_snapshot.lane_rank
    if current_lane_rank is None:
        current_lane_rank = perception.lane_rank(ego_snapshot.physical_lane_id)
    route_active_lead = perception.active_lead(ego_snapshot, observations, current_lane_rank=current_lane_rank)
    active_lead = route_active_lead
    active_lead_source = "route" if active_lead is not None else "none"
    physical_front_lead = perception.physical_front_lead(
        ego_snapshot,
        snapshots,
        current_lane_rank=current_lane_rank,
        forward_range_m=float(args.dynamic_detection_range_m),
        lateral_window_m=3.6,
    )
    if physical_front_lead is not None and (
        active_lead is None
        or active_lead.longitudinal_gap_m is None
        or float(physical_front_lead.longitudinal_gap_m) < float(active_lead.longitudinal_gap_m) - 0.5
    ):
        active_lead = physical_front_lead
        active_lead_source = "physical"
    ranks = sorted(set(perception.lane_rank_by_physical_lane_id.values()))
    left_rank = None if current_lane_rank is None else int(current_lane_rank) + 1
    right_rank = None if current_lane_rank is None else int(current_lane_rank) - 1
    left_waypoint = (
        None
        if current_waypoint is None or left_rank is None or left_rank not in ranks
        else waypoint_for_logical_lane_rank(current_waypoint, int(left_rank))
    )
    right_waypoint = (
        None
        if current_waypoint is None or right_rank is None or right_rank not in ranks or int(right_rank) < 0
        else waypoint_for_logical_lane_rank(current_waypoint, int(right_rank))
    )
    left_available = left_waypoint is not None
    right_available = right_waypoint is not None
    current_gaps = perception.lane_gaps(observations, lane_rank=current_lane_rank) if current_lane_rank is not None else None
    left_gaps = perception.lane_gaps(observations, lane_rank=left_rank) if left_available and left_rank is not None else None
    right_gaps = perception.lane_gaps(observations, lane_rank=right_rank) if right_available and right_rank is not None else None
    target_observation = _target_observation(policy, observations)
    route_remaining_m = math.inf
    if ego_projection.valid and ego_projection.progress_m is not None:
        route_remaining_m = max(0.0, float(route_length_m) - float(ego_projection.progress_m))
    decision = policy.decide(
        ego_speed_mps=float(ego_snapshot.speed_mps),
        current_lane_rank=current_lane_rank,
        active_lead=active_lead,
        left_lane_available=left_available,
        left_lane_gaps=left_gaps,
        current_target_observation=target_observation,
        home_lane_gaps=right_gaps,
        route_remaining_m=route_remaining_m,
    )
    speed_cap_info = _geometry_speed_cap(
        ego_progress_m=ego_projection.progress_m if ego_projection.valid else None,
        route_points=route_points,
        route_samples=route_samples,
        args=args,
    )
    if speed_cap_info["active"] and float(decision.target_speed_mps) > float(speed_cap_info["cap_mps"]):
        decision = replace(
            decision,
            target_speed_mps=float(speed_cap_info["cap_mps"]),
            reason=f"{decision.reason}; geometry speed cap near {speed_cap_info['reason']}",
            blocking_reason=str(speed_cap_info["reason"]),
        )
    target_gaps = _target_gaps_for_decision(decision, left_gaps, right_gaps)
    tactical_state = _minimal_state_from_dynamic(
        ego_speed_mps=float(ego_snapshot.speed_mps),
        current_waypoint=current_waypoint,
        current_lane_rank=current_lane_rank,
        home_lane_id=home_lane_id,
        home_lane_rank=home_lane_rank,
        active_lead=active_lead,
        target_gaps=target_gaps,
        left_available=left_available,
        right_available=right_available,
    )
    pending_lane_change_rank = _pending_lane_change_rank(policy)
    if decision.action == "PASS" and pending_lane_change_rank is not None and current_lane_rank != pending_lane_change_rank:
        legacy_decision = _legacy_decision_from_unified(decision, force_action="LANE_CHANGE")
        displayed_action = "LANE_CHANGE"
        displayed_target_lane_rank = pending_lane_change_rank
    else:
        legacy_decision = _legacy_decision_from_unified(decision)
        displayed_action = decision.action
        displayed_target_lane_rank = decision.target_lane_rank
    control, execution_snapshot = executor.step(world_map, ego, tactical_state, legacy_decision, home_lane_id)
    front_gap = None if active_lead is None else active_lead.longitudinal_gap_m
    rear_gap = current_gaps.rear_gap_m if current_gaps is not None and math.isfinite(current_gaps.rear_gap_m) else None
    current_rear_ttc = None if current_gaps is None else current_gaps.rear_ttc_s
    target_front_gap = None if target_gaps is None or math.isinf(target_gaps.front_gap_m) else target_gaps.front_gap_m
    target_rear_gap = None if target_gaps is None or math.isinf(target_gaps.rear_gap_m) else target_gaps.rear_gap_m
    target_front_ttc = None if target_gaps is None else target_gaps.front_ttc_s
    target_rear_ttc = None if target_gaps is None else target_gaps.rear_ttc_s
    return {
        "t_s": round(float(t_s), 3),
        "decision": displayed_action,
        "reason": decision.reason,
        "blocking_reason": decision.blocking_reason,
        "ttc_s": _round_or_none(decision.ttc_s),
        "lead_id": None if active_lead is None else active_lead.actor_id,
        "lead_source": active_lead_source,
        "lead_gap_m": _round_or_none(front_gap),
        "lead_speed_mps": None if active_lead is None else round(float(active_lead.speed_mps), 3),
        "lane_rank": current_lane_rank,
        "home_lane_rank": home_lane_rank,
        "target_lane_rank": displayed_target_lane_rank,
        "left_available": bool(left_available),
        "right_available": bool(right_available),
        "front_route_gap_m": _round_or_none(front_gap),
        "rear_route_gap_m": _round_or_none(rear_gap),
        "current_lane_rear_ttc_s": _round_or_none(current_rear_ttc),
        "target_lane_front_gap_m": _round_or_none(target_front_gap),
        "target_lane_rear_gap_m": _round_or_none(target_rear_gap),
        "target_lane_front_ttc_s": _round_or_none(target_front_ttc),
        "target_lane_rear_ttc_s": _round_or_none(target_rear_ttc),
        "target_speed_mps": round(float(decision.target_speed_mps), 3),
        "geometry_speed_cap_active": bool(speed_cap_info["active"]),
        "geometry_speed_cap_reason": speed_cap_info["reason"],
        "geometry_speed_cap_mps": _round_or_none(speed_cap_info["cap_mps"]),
        "geometry_lookahead_heading_change_deg": _round_or_none(speed_cap_info["heading_change_deg"]),
        "geometry_junction_distance_m": _round_or_none(speed_cap_info["junction_distance_m"]),
        "ego_speed_mps": round(float(ego_snapshot.speed_mps), 3),
        "throttle": round(float(control.throttle), 3),
        "brake": round(float(control.brake), 3),
        "steer": round(float(control.steer), 3),
        "route_progress_m": _round_or_none(ego_projection.progress_m),
        "route_remaining_m": _round_or_none(route_remaining_m),
        "_control": control,
        "_execution_snapshot": execution_snapshot,
    }


def _minimal_state_from_dynamic(
    *,
    ego_speed_mps: float,
    current_waypoint,
    current_lane_rank: int | None,
    home_lane_id: int | None,
    home_lane_rank: int | None,
    active_lead: VehicleObservation | None,
    target_gaps: LaneGaps | None,
    left_available: bool,
    right_available: bool,
) -> MinimalOvertakingState:
    return MinimalOvertakingState(
        ego_speed_mps=float(ego_speed_mps),
        current_lane_id=None if current_waypoint is None else int(current_waypoint.lane_id),
        home_lane_id=home_lane_id,
        current_lane_rank=current_lane_rank,
        home_lane_rank=home_lane_rank,
        lead_vehicle_distance_m=None if active_lead is None else max(0.0, float(active_lead.longitudinal_gap_m)),
        lead_vehicle_speed_mps=None if active_lead is None else float(active_lead.speed_mps),
        relative_speed_mps=None if active_lead is None else float(active_lead.relative_speed_mps),
        left_lane_available=bool(left_available),
        right_lane_available=bool(right_available),
        target_lane_side=None,
        target_lane_front_gap_m=None if target_gaps is None or math.isinf(target_gaps.front_gap_m) else float(target_gaps.front_gap_m),
        target_lane_rear_gap_m=None if target_gaps is None or math.isinf(target_gaps.rear_gap_m) else float(target_gaps.rear_gap_m),
        time_to_collision_s=None if active_lead is None or math.isinf(active_lead.ttc_s or math.inf) else active_lead.ttc_s,
        risk_level=_risk_level(None if active_lead is None else active_lead.longitudinal_gap_m, None if active_lead is None else active_lead.ttc_s),
    )


def _geometry_speed_cap(
    *,
    ego_progress_m: float | None,
    route_points: tuple[RoutePoint, ...],
    route_samples: tuple[object, ...],
    args: argparse.Namespace,
) -> dict[str, object]:
    if ego_progress_m is None or not route_points:
        return _speed_cap_result(False, None, None, None, None)
    progress = float(ego_progress_m)
    junction_distance = _distance_to_next_junction(progress, route_samples, float(args.junction_speed_lookahead_m))
    heading_change = _max_heading_change_ahead(progress, route_points, float(args.junction_speed_lookahead_m))
    caps: list[tuple[str, float]] = []
    if junction_distance is not None:
        caps.append(("junction", max(0.0, float(args.junction_speed_cap_mps))))
    if heading_change is not None and heading_change >= float(args.curve_heading_change_threshold_deg):
        caps.append(("curve", max(0.0, float(args.curve_speed_cap_mps))))
    if not caps:
        return _speed_cap_result(False, None, None, heading_change, junction_distance)
    reason, cap = min(caps, key=lambda item: item[1])
    return _speed_cap_result(True, reason, cap, heading_change, junction_distance)


def _speed_cap_result(
    active: bool,
    reason: str | None,
    cap_mps: float | None,
    heading_change_deg: float | None,
    junction_distance_m: float | None,
) -> dict[str, object]:
    return {
        "active": bool(active),
        "reason": reason,
        "cap_mps": cap_mps,
        "heading_change_deg": heading_change_deg,
        "junction_distance_m": junction_distance_m,
    }


def _distance_to_next_junction(progress_m: float, route_samples: tuple[object, ...], lookahead_m: float) -> float | None:
    best: float | None = None
    for sample in route_samples:
        sample_s = float(getattr(sample, "distance_m", 0.0))
        distance_ahead = sample_s - float(progress_m)
        if distance_ahead < 0.0 or distance_ahead > float(lookahead_m):
            continue
        if bool(getattr(sample, "is_junction", False)):
            best = distance_ahead if best is None else min(best, distance_ahead)
    return best


def _max_heading_change_ahead(progress_m: float, route_points: tuple[RoutePoint, ...], lookahead_m: float) -> float | None:
    window = [
        point for point in route_points
        if point.yaw_deg is not None and 0.0 <= float(point.s_m) - float(progress_m) <= float(lookahead_m)
    ]
    if len(window) < 2:
        return None
    base_yaw = float(window[0].yaw_deg)
    return max(abs(_angle_diff_deg(float(point.yaw_deg), base_yaw)) for point in window[1:])


def _angle_diff_deg(a: float, b: float) -> float:
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0


def _legacy_decision_from_unified(decision: DecisionExplanation, *, force_action: str | None = None) -> TacticalDecision:
    action = str(force_action or decision.action)
    state_map = {
        "LANE_CHANGE": ("initiate_overtake", "left"),
        "PASS": ("continue_overtake", "left"),
        "RETURN": ("return", "right"),
    }
    tactical_state, side = state_map.get(action, ("follow", None))
    return TacticalDecision(
        previous_state="unified",
        tactical_state=tactical_state,
        decision=action.lower(),
        target_lane_side=side,
        target_lane_id=None,
        target_speed_mps=max(0.0, float(decision.target_speed_mps)),
        reason_code=str(decision.blocking_reason or decision.action),
        reason_text=str(decision.reason),
    )


def _pending_lane_change_rank(policy: UnifiedRulePolicy) -> int | None:
    path_id = policy.memory.active_path_id
    if not path_id or not str(path_id).startswith("lane_change_to_"):
        return None
    parts = str(path_id).split("_")
    if len(parts) < 4:
        return None
    try:
        return int(parts[3])
    except ValueError:
        return None


def _target_gaps_for_decision(decision: DecisionExplanation, left_gaps: LaneGaps | None, right_gaps: LaneGaps | None) -> LaneGaps | None:
    if decision.action in {"LANE_CHANGE", "PASS"}:
        return left_gaps
    if decision.action == "RETURN":
        return right_gaps
    return left_gaps


def _format_status_line(row: dict[str, object]) -> str:
    return (
        f"[STATE] t={row['t_s']:>5.1f}s action={row['decision']} "
        f"ttc={_fmt(row['ttc_s'])} lead={_fmt(row['lead_id'])} lead_src={_fmt(row['lead_source'])} "
        f"lead_gap={_fmt(row['lead_gap_m'])}m lead_v={_fmt(row['lead_speed_mps'])}m/s "
        f"lane={_fmt(row['lane_rank'])} home={_fmt(row['home_lane_rank'])} target={_fmt(row['target_lane_rank'])} "
        f"left={row['left_available']} right={row['right_available']} "
        f"front_gap={_fmt(row['front_route_gap_m'])}m rear_gap={_fmt(row['rear_route_gap_m'])}m "
        f"ego_v={_fmt(row['ego_speed_mps'])}m/s target_v={_fmt(row['target_speed_mps'])}m/s "
        f"thr={row['throttle']} brk={row['brake']} steer={row['steer']} "
        f"block={_fmt(row['blocking_reason'])} collisions={row['collision_count']}"
    )


def _vehicle_snapshot(actor, world_map) -> VehicleSnapshot:
    transform = actor.get_transform()
    location = transform.location
    waypoint = world_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
    return VehicleSnapshot(
        actor_id=int(actor.id),
        x=float(location.x),
        y=float(location.y),
        speed_mps=float(_speed_mps(actor)),
        physical_lane_id=None if waypoint is None else int(waypoint.lane_id),
        lane_rank=logical_lane_rank_from_waypoint(waypoint),
        road_id=None if waypoint is None else int(waypoint.road_id),
        section_id=None if waypoint is None else int(waypoint.section_id),
        yaw_deg=float(transform.rotation.yaw),
    )


def _build_legacy_nested_traffic_plan(*, route, args: argparse.Namespace, world_map) -> RouteTrafficPlan:
    """Build a deterministic legacy-style multi-lane scene as a route-aware traffic plan."""

    ego_s = max(0.0, float(args.ego_route_s_m))
    route_length_m = float(route.metrics.route_length_m)
    base_spec = _route_transform_at_s(route, ego_s)
    base_waypoint = world_map.get_waypoint(
        carla.Location(x=float(base_spec.x), y=float(base_spec.y), z=float(base_spec.z)),
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if base_waypoint is None:
        raise RuntimeError(f"Could not resolve route s={ego_s:.1f}m to a driving waypoint.")

    if str(getattr(args, "legacy_nested_template", "profile")) == "profile":
        base_layout = _profile_group_layout(args.profile, args)
    else:
        base_layout = [
            ("lead_a", float(args.vehicle_a_distance_m), 0, float(args.lead_a_speed_mps)),
            ("lead_b", float(args.vehicle_b_distance_m), 0, float(args.lead_b_speed_mps)),
            ("lead_c", float(args.vehicle_c_distance_m), 0, float(args.lead_c_speed_mps)),
            ("lane1_blocker_d", float(args.vehicle_d_distance_m), 1, float(args.lane1_blocker_speed_mps)),
            ("lane1_blocker_f", float(args.vehicle_f_distance_m), 1, float(args.lane1_second_blocker_speed_mps)),
        ]
        if bool(args.legacy_nested_include_lane2):
            base_layout.append(("lane2_blocker_e", float(args.vehicle_e_distance_m), 2, float(args.lane2_blocker_speed_mps)))
    layout = []
    profile_spacing_floor_m = {
        "light": 110.0,
        "medium": 150.0,
        "dense": 170.0,
    }.get(str(args.profile).lower(), 150.0)
    repeat_spacing_m = max(profile_spacing_floor_m, float(args.legacy_nested_repeat_spacing_m))
    repeat_count = int(args.legacy_nested_repeat_count)
    if repeat_count <= 0:
        farthest_group_distance_m = max(float(distance_m) for _, distance_m, _, _ in base_layout)
        usable_forward_m = max(0.0, route_length_m - 20.0 - ego_s - farthest_group_distance_m)
        repeat_count = 1 + int(usable_forward_m // repeat_spacing_m)
        max_auto_repeat_count = max(1, int(getattr(args, "legacy_nested_max_auto_repeat_count", 4)))
        repeat_count = min(repeat_count, max_auto_repeat_count)
    repeat_count = max(1, repeat_count)
    for repeat_index in range(repeat_count):
        offset_m = repeat_index * repeat_spacing_m
        suffix = "" if repeat_index == 0 else f"_r{repeat_index + 1}"
        for bucket, distance_m, lane_rank, speed_mps in base_layout:
            layout.append((f"{bucket}{suffix}", float(distance_m) + offset_m, lane_rank, speed_mps))
    if bool(args.legacy_nested_include_rear_traffic):
        rear_base_m = max(35.0, float(args.rear_traffic_distance_m))
        rear_spacing_m = max(20.0, float(args.rear_traffic_spacing_m))
        rear_speed_mps = max(0.0, float(args.rear_traffic_speed_mps))
        rear_speed_step_mps = float(args.rear_traffic_speed_step_mps)
        rear_lanes = [0, 1]
        if bool(args.legacy_nested_include_lane2):
            rear_lanes.append(2)
        for rear_index, lane_rank in enumerate(rear_lanes):
            distance_m = -(rear_base_m + rear_index * rear_spacing_m)
            speed_mps = max(0.0, rear_speed_mps + rear_index * rear_speed_step_mps)
            layout.append((f"rear_lane{lane_rank}", distance_m, lane_rank, speed_mps))
    actors: list[PlannedTrafficActor] = []
    rejected: dict[str, int] = {}
    for index, (bucket, distance_m, lane_rank, speed_mps) in enumerate(layout):
        route_s = ego_s + float(distance_m)
        if route_s < 5.0:
            raise RuntimeError(
                f"Legacy-nested actor {bucket} at s={route_s:.1f}m is before the valid route corridor. "
                "Increase --ego-route-s-m or reduce --rear-traffic-distance-m."
            )
        if route_s >= route_length_m - 5.0:
            raise RuntimeError(
                f"Legacy-nested actor {bucket} at s={route_s:.1f}m is too close to route end "
                f"(route length {route_length_m:.1f}m)."
            )
        route_spec = _route_transform_at_s(route, route_s)
        route_waypoint = world_map.get_waypoint(
            carla.Location(x=float(route_spec.x), y=float(route_spec.y), z=float(route_spec.z)),
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        lane_waypoint = waypoint_for_logical_lane_rank(route_waypoint, int(lane_rank))
        if lane_waypoint is None:
            rejected[f"lane_rank_{lane_rank}_unavailable"] = rejected.get(f"lane_rank_{lane_rank}_unavailable", 0) + 1
            continue
        transform = _transform_spec_from_waypoint(lane_waypoint)
        speed_limit_kph = _safe_speed_limit_kph(lane_waypoint)
        actors.append(
            PlannedTrafficActor(
                actor_index=index,
                candidate_index=9000 + index,
                transform=transform,
                road_id=None if lane_waypoint is None else int(lane_waypoint.road_id),
                section_id=None if lane_waypoint is None else int(lane_waypoint.section_id),
                physical_lane_id=None if lane_waypoint is None else int(lane_waypoint.lane_id),
                lane_rank=int(lane_rank),
                route_s_m=round(route_s, 3),
                distance_from_ego_m=round(float(distance_m), 3),
                requested_speed_mps=round(float(speed_mps), 3),
                requested_speed_kph=round(float(speed_mps) * 3.6, 3),
                local_speed_limit_kph=speed_limit_kph,
                bucket=str(bucket),
            )
        )

    return RouteTrafficPlan(
        route_id=str(route.route_definition.route_id),
        map_name=str(route.route_definition.map_name),
        profile_name="legacy-nested",
        requested_count=len(actors),
        spawned_plan_count=len(actors),
        candidate_count=len(actors),
        route_length_m=round(route_length_m, 3),
        available_lane_count=max(1, same_direction_lane_count(base_waypoint)),
        actors=tuple(actors),
        rejected_candidate_reasons=rejected,
        unsupported_profile_reasons=(),
        opportunity_estimates=(
            {
                "mode": "legacy_nested",
                "template": str(getattr(args, "legacy_nested_template", "profile")),
                "density_profile": str(args.profile),
                "group_actor_count": len(base_layout),
                "repeat_count": repeat_count,
                "repeat_spacing_m": round(repeat_spacing_m, 3),
                "lane2_included": bool(args.legacy_nested_include_lane2),
                "rear_traffic_included": bool(args.legacy_nested_include_rear_traffic),
                "rear_traffic_distance_m": round(float(args.rear_traffic_distance_m), 3),
                "rear_traffic_speed_mps": round(float(args.rear_traffic_speed_mps), 3),
                "rear_traffic_speed_step_mps": round(float(args.rear_traffic_speed_step_mps), 3),
                "lead_lane_rank": 0,
                "lead_distance_m": round(float(args.vehicle_a_distance_m), 3),
                "lane1_blocker_distance_m": round(float(args.vehicle_d_distance_m), 3),
                "lane2_blocker_distance_m": (
                    round(float(args.vehicle_e_distance_m), 3)
                    if bool(args.legacy_nested_include_lane2)
                    else None
                ),
            },
        ),
    )


def _profile_group_layout(profile_name: str, args: argparse.Namespace) -> list[tuple[str, float, int, float]]:
    """Return the repeated traffic group drawn by the user for each density.

    The group is intentionally staggered instead of row-aligned, so duplicated
    groups create repeated overtaking opportunities rather than one solid wall.
    """

    ego_speed = max(0.0, float(args.ego_speed_mps))
    lane0_speed = min(float(args.lead_a_speed_mps), ego_speed - 2.5)
    lane1_speed = min(float(args.lane1_blocker_speed_mps), ego_speed - 3.0)
    lane2_speed = min(float(args.lane2_blocker_speed_mps), ego_speed - 3.5)
    lane0_speed = max(6.0, lane0_speed)
    lane1_speed = max(6.0, lane1_speed)
    lane2_speed = max(6.0, lane2_speed)
    dense_context_lane1_speed = max(lane1_speed, max(6.0, ego_speed - 0.5))
    dense_context_lane2_speed = max(lane2_speed, max(6.0, ego_speed - 0.3))

    if str(profile_name).lower() == "light":
        return [
            ("light_lane0_a", 40.0, 0, lane0_speed),
            ("light_lane0_b", 55.0, 0, lane0_speed + 0.2),
            ("light_lane0_c", 72.0, 0, lane0_speed + 0.4),
            ("light_lane1_d", 58.0, 1, lane1_speed),
        ]
    if str(profile_name).lower() == "medium":
        return [
            ("medium_lane0_a", 40.0, 0, lane0_speed),
            ("medium_lane0_b", 54.0, 0, lane0_speed + 0.2),
            ("medium_lane0_c", 70.0, 0, lane0_speed + 0.4),
            ("medium_lane0_d", 88.0, 0, lane0_speed + 0.6),
            ("medium_lane1_e", 52.0, 1, lane1_speed),
            ("medium_lane1_f", 78.0, 1, lane1_speed + 0.3),
            ("medium_lane2_g", 66.0, 2, lane2_speed),
        ]
    return [
        ("dense_lane0_a", 40.0, 0, lane0_speed),
        ("dense_lane0_b", 55.0, 0, lane0_speed + 0.2),
        ("dense_lane0_c", 72.0, 0, lane0_speed + 0.4),
        ("dense_lane1_d", 62.0, 1, dense_context_lane1_speed),
        ("dense_lane1_e", 94.0, 1, lane1_speed + 0.3),
        ("dense_lane1_h", 124.0, 1, lane1_speed + 0.5),
        ("dense_lane2_f", 78.0, 2, dense_context_lane2_speed),
        ("dense_lane2_g", 116.0, 2, lane2_speed + 0.3),
    ]


def _transform_spec_from_waypoint(waypoint) -> TransformSpec:
    transform = waypoint.transform
    location = transform.location
    rotation = transform.rotation
    return TransformSpec(
        x=float(location.x),
        y=float(location.y),
        z=float(location.z),
        pitch=float(rotation.pitch),
        yaw=float(rotation.yaw),
        roll=float(rotation.roll),
    )


def _safe_speed_limit_kph(waypoint) -> float:
    try:
        value = float(waypoint.get_speed_limit())
        if math.isfinite(value) and value > 0.0:
            return round(value, 3)
    except Exception:
        pass
    return 90.0


def _route_points_from_route(route) -> tuple[RoutePoint, ...]:
    points = []
    fallback_s = 0.0
    previous = None
    for sample in tuple(route.sampled_waypoints):
        transform = sample.transform
        if previous is not None:
            fallback_s += math.hypot(float(transform.x) - float(previous.x), float(transform.y) - float(previous.y))
        points.append(
            RoutePoint(
                x=float(transform.x),
                y=float(transform.y),
                s_m=float(getattr(sample, "distance_m", fallback_s)),
                yaw_deg=float(getattr(sample, "yaw_deg", transform.yaw)),
            )
        )
        previous = transform
    return tuple(points)


def _lane_rank_mapping_from_plan(plan, *, base_waypoint=None) -> dict[int, int]:
    mapping: dict[int, int] = {}
    if base_waypoint is not None:
        for lane_rank in range(max(1, same_direction_lane_count(base_waypoint))):
            waypoint = waypoint_for_logical_lane_rank(base_waypoint, lane_rank)
            if waypoint is not None and getattr(waypoint, "lane_id", None) is not None:
                mapping[int(waypoint.lane_id)] = int(lane_rank)
    for actor_plan in getattr(plan, "actors", ()) or ():
        lane_id = getattr(actor_plan, "physical_lane_id", None)
        lane_rank = getattr(actor_plan, "lane_rank", None)
        if lane_id is not None and lane_rank is not None:
            mapping[int(lane_id)] = int(lane_rank)
    if not mapping:
        mapping = {6: 0, 5: 1, 4: 2, 3: 3}
    return mapping


def _target_observation(policy: UnifiedRulePolicy, observations) -> VehicleObservation | None:
    target_id = policy.memory.current_target_actor_id
    if target_id is None:
        return None
    return next((item for item in observations if int(item.actor_id) == int(target_id)), None)


def _risk_level(gap_m: float | None, ttc_s: float | None) -> str:
    if gap_m is not None and float(gap_m) < 8.0:
        return "high"
    if ttc_s is not None and not math.isinf(float(ttc_s)) and float(ttc_s) < 3.0:
        return "high"
    if gap_m is not None and float(gap_m) < 15.0:
        return "medium"
    if ttc_s is not None and not math.isinf(float(ttc_s)) and float(ttc_s) < 6.0:
        return "medium"
    return "low"


def _round_or_none(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isinf(value):
        return value
    return round(float(value), 3)


def _fmt(value) -> str:
    if value is None:
        return "None"
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return str(value)


def _run_output_dir(args: argparse.Namespace) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(args.output_root) / f"{args.route_id}_{args.profile}_s{args.seed}_{stamp}"


def _select_auto_ego_start_and_plan(
    *,
    route,
    profile_name: str,
    seed: int,
    world_map,
    opportunity_mode: str = "default",
):
    route_length_m = float(route.metrics.route_length_m)
    candidate_s_values = []
    for sample in tuple(route.sampled_waypoints):
        route_s = float(sample.distance_m)
        if route_s < 45.0 or route_length_m - route_s < 220.0:
            continue
        if bool(getattr(sample, "is_junction", False)):
            continue
        if int(getattr(sample, "same_direction_lane_count", 1) or 1) < 2:
            continue
        candidate_s_values.append(route_s)
    if not candidate_s_values:
        fallback_s = min(120.0, max(0.0, route_length_m * 0.25))
        return fallback_s, plan_route_aware_traffic(
            route=route,
            profile_name=profile_name,
            seed=int(seed),
            world_map=world_map,
            ego_route_s_m=fallback_s,
            opportunity_mode=opportunity_mode,
        )
    # Keep the scan cheap by testing spread-out route samples.
    step = max(1, len(candidate_s_values) // 36)
    scanned_s_values = candidate_s_values[::step]
    best = None
    for ego_s in scanned_s_values:
        plan = plan_route_aware_traffic(
            route=route,
            profile_name=profile_name,
            seed=int(seed),
            world_map=world_map,
            ego_route_s_m=float(ego_s),
            opportunity_mode=opportunity_mode,
        )
        lane0_ahead = [
            actor for actor in plan.actors
            if int(actor.lane_rank) == 0 and 25.0 <= float(actor.distance_from_ego_m) <= 80.0
        ]
        preferred_lane0_ahead = [
            actor for actor in plan.actors
            if int(actor.lane_rank) == 0 and 30.0 <= float(actor.distance_from_ego_m) <= 70.0
        ]
        nearest_lane0_gap = min((float(actor.distance_from_ego_m) for actor in lane0_ahead), default=120.0)
        local_ahead = [
            actor for actor in plan.actors
            if 0.0 <= float(actor.distance_from_ego_m) <= 140.0
        ]
        local_behind = [
            actor for actor in plan.actors
            if -100.0 <= float(actor.distance_from_ego_m) < 0.0
        ]
        score = (
            120.0 * len(plan.opportunity_estimates)
            + 240.0 * min(1, len(preferred_lane0_ahead))
            + 90.0 * min(1, len(lane0_ahead))
            + max(0.0, 70.0 - abs(nearest_lane0_gap - 45.0))
            + 8.0 * len(local_ahead)
            + 3.0 * len(local_behind)
            - 0.01 * abs(float(ego_s) - 120.0)
        )
        if str(profile_name).lower() == "light" and not lane0_ahead:
            score -= 300.0
        if best is None or score > best[0]:
            best = (score, float(ego_s), plan)
    assert best is not None
    return best[1], best[2]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
