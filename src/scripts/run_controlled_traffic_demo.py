"""Live demo for route-aware controllable traffic without overtaking enabled."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    import msvcrt
except ImportError:  # pragma: no cover - Windows-only live hotkeys.
    msvcrt = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import TrafficManagerConfig, TransformSpec  # noqa: E402
from environment.settings import map_names_match  # noqa: E402
from environment.traffic_config import DEFAULT_BLUEPRINT_FILTER  # noqa: E402
from environment.traffic_manager import TrafficManagerController  # noqa: E402
from environment.weather_presets import apply_weather  # noqa: E402
from environment.vehicle_blueprints import (  # noqa: E402
    choose_vehicle_blueprint,
    filter_vehicle_blueprints,
    resolve_standard_passenger_blueprint,
)
from scenarios.config import load_reviewed_route_bank, route_lookup  # noqa: E402
from scenarios.controlled_traffic_profiles import resolve_controlled_traffic_profile  # noqa: E402
from scenarios.route_aware_traffic import (  # noqa: E402
    PlannedTrafficActor,
    logical_lane_rank_from_waypoint,
    plan_route_aware_traffic,
    scan_route_profile_compatibility,
    write_plan_artifacts,
)

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


DEFAULT_ROUTE_BANK_ROOT = ROOT / "artifacts" / "route_bank" / "town04_reviewed_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "runs" / "controlled_traffic_demo"
TOP_FOLLOW_HEIGHT_M = 55.0
TOP_FOLLOW_POSITION_ALPHA = 0.12
TOP_FOLLOW_YAW_DEG = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize route-aware controllable traffic with a normal non-overtaking ego."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--map", default="Town04")
    parser.add_argument(
        "--weather",
        default="morning-clear",
        help="Weather preset: morning-clear, morning-foggy, morning-rainy, or night-clear.",
    )
    parser.add_argument("--route", "--route-id", dest="route_id", default="town04_candidate_006")
    parser.add_argument("--route-bank-root", default=str(DEFAULT_ROUTE_BANK_ROOT))
    parser.add_argument("--profile", choices=("light", "medium", "dense"), default="light")
    parser.add_argument(
        "--opportunity-mode",
        choices=("default", "chain"),
        default="default",
        help="default keeps the stable traffic seed; chain adds an explicit second blocker for multi-lane opportunities.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--fixed-delta-seconds", type=float, default=0.05)
    parser.add_argument(
        "--spectator-mode",
        choices=("follow", "chase", "rear", "front", "hood", "top", "top-fixed", "top-free"),
        default="top-fixed",
        help=(
            "Camera mode. top/top-fixed/top-free show traffic distribution; "
            "follow/chase/rear/front/hood attach the spectator to a vehicle."
        ),
    )
    parser.add_argument(
        "--spectator-target",
        choices=("ego", "nearest-front", "nearest-traffic"),
        default="ego",
        help="Vehicle used by attached spectator modes.",
    )
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--scan-routes", action="store_true")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--ego-speed-mps", type=float, default=13.0)
    parser.add_argument(
        "--ego-route-s-m",
        type=float,
        default=120.0,
        help="Route-relative ego spawn progress. Use 0 for the original route start; positive values allow traffic behind ego.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    route_bank = load_reviewed_route_bank(Path(args.route_bank_root))
    routes_by_id = route_lookup(route_bank)
    if args.scan_routes:
        rows = scan_route_profile_compatibility(
            routes=route_bank.routes,
            profile_names=("light", "medium", "dense"),
        )
        output_dir = _run_output_dir(args)
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(output_dir / "route_traffic_compatibility_scan.csv", rows)
        print(f"[SCAN] wrote {output_dir / 'route_traffic_compatibility_scan.csv'}")
        return

    if args.route_id not in routes_by_id:
        raise RuntimeError(f"Route {args.route_id!r} not found in {args.route_bank_root}")
    route = routes_by_id[args.route_id]
    profile = resolve_controlled_traffic_profile(args.profile)
    output_dir = _run_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    if carla is None:
        raise RuntimeError("CARLA Python API is required for the live controlled traffic demo.")

    client = carla.Client(args.host, int(args.port))
    client.set_timeout(20.0)
    world = _load_or_reuse_world(client, args.map)
    active_weather = apply_weather(world, carla, args.weather)
    print(f"[INFO] Active weather: {active_weather}")
    original_settings = world.get_settings()
    actors = []
    collision_sensor = None
    recorder_started = False
    collision_events = []
    recorder_path = output_dir / "controlled_traffic_demo.log"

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

        plan = plan_route_aware_traffic(
            route=route,
            profile_name=args.profile,
            seed=int(args.seed),
            world_map=world.get_map(),
            ego_route_s_m=float(args.ego_route_s_m),
            opportunity_mode=args.opportunity_mode,
        )
        artifact_paths = write_plan_artifacts(plan, output_dir)
        print(
            f"[PLAN] route={plan.route_id} profile={plan.profile_name} "
            f"requested={plan.requested_count} planned={plan.spawned_plan_count} "
            f"lanes={plan.available_lane_count} opportunities={len(plan.opportunity_estimates)}"
        )
        if plan.unsupported_profile_reasons:
            print("[WARN] profile not fully supported: " + ", ".join(plan.unsupported_profile_reasons))

        blueprint_library = world.get_blueprint_library()
        allowed_blueprints = filter_vehicle_blueprints(blueprint_library, DEFAULT_BLUEPRINT_FILTER)
        rng = random.Random(int(args.seed))
        ego_blueprint, _ego_color = resolve_standard_passenger_blueprint(
            blueprint_library,
            config=DEFAULT_BLUEPRINT_FILTER,
            rng=rng,
            role_name="controlled_traffic_demo_ego",
            requested_blueprint_id="vehicle.tesla.model3",
        )
        route_samples = tuple(sample.transform for sample in route.sampled_waypoints)
        ego_transform = _transform_from_spec(
            _route_transform_at_s(route, float(args.ego_route_s_m)),
            z_offset_m=0.5,
        )
        ego = world.try_spawn_actor(ego_blueprint, ego_transform)
        if ego is None:
            raise RuntimeError("Could not spawn demo ego at route start.")
        actors.append(ego)
        tm_controller.enable_actor_autopilot(ego)
        tm_controller.assign_actor_desired_speed(ego, requested_speed_mps=float(args.ego_speed_mps))

        collision_sensor = _attach_collision_sensor(world, ego, collision_events)
        if collision_sensor is not None:
            actors.append(collision_sensor)

        spawned_rows = []
        for actor_plan in plan.actors:
            blueprint = choose_vehicle_blueprint(allowed_blueprints, rng, "controlled_route_traffic")
            actor = world.try_spawn_actor(blueprint, _transform_from_spec(actor_plan.transform, z_offset_m=0.5))
            if actor is None:
                spawned_rows.append(_spawn_row(actor_plan, None, "spawn_occupied_or_invalid"))
                continue
            actors.append(actor)
            tm_controller.enable_actor_autopilot(actor)
            tm_controller.lock_actor_lane_change(actor)
            assignment = tm_controller.assign_actor_desired_speed(
                actor,
                requested_speed_mps=float(actor_plan.requested_speed_mps),
            )
            spawned_rows.append(_spawn_row(actor_plan, actor, "spawned", assignment.to_dict()))

        _write_csv(output_dir / "traffic_actor_assignments.csv", spawned_rows)
        print(
            f"[SPAWN] requested={plan.requested_count} "
            f"planned_lanes={dict(Counter(str(actor.lane_rank) for actor in plan.actors))} "
            f"spawned={sum(1 for row in spawned_rows if row['status'] == 'spawned')} "
            f"spawned_lanes={dict(Counter(str(row['lane_rank']) for row in spawned_rows if row['status'] == 'spawned'))}"
        )

        if args.record:
            client.start_recorder(str(recorder_path))
            recorder_started = True

        spectator_mode = str(args.spectator_mode)
        spectator_target = str(args.spectator_target)
        _print_view_controls()
        if spectator_mode in {"top-fixed", "top-free"}:
            _set_fixed_top_spectator(world, route_samples)
            if spectator_mode == "top-free":
                print("[VIEW] top-free: spectator set above the route once; move the CARLA camera manually if needed.")
        planned_distribution = _planned_distribution_stats(plan.actors)
        metrics_rows = []
        total_ticks = max(1, int(round(float(args.duration) / float(args.fixed_delta_seconds))))
        last_print_bucket = -1
        last_lane_by_actor_id: dict[int, tuple[int, int, int]] = {}
        lane_change_count = 0
        start_wall = time.perf_counter()
        for tick in range(total_ticks):
            world.tick()
            sim_time_s = (tick + 1) * float(args.fixed_delta_seconds)
            traffic_actors = [
                actor for actor in actors
                if getattr(actor, "type_id", "").startswith("vehicle.") and actor.id != ego.id
            ]
            view_change = _poll_view_command()
            if view_change is not None:
                spectator_mode, spectator_target = view_change
                print(f"[VIEW] mode={spectator_mode} target={spectator_target}")
                if spectator_mode in {"top-fixed", "top-free"}:
                    _set_fixed_top_spectator(world, route_samples)
            if spectator_mode not in {"top-fixed", "top-free"}:
                spectator_actor = _spectator_target_actor(
                    ego,
                    traffic_actors,
                    target=spectator_target,
                    route_samples=route_samples,
                )
                _update_spectator(world, spectator_actor, mode=spectator_mode)
            lane_change_count = _update_lane_change_count(
                traffic_actors,
                world_map=world.get_map(),
                last_lane_by_actor_id=last_lane_by_actor_id,
                current_count=lane_change_count,
            )
            print_bucket = int(sim_time_s // 5.0)
            if print_bucket != last_print_bucket or tick == total_ticks - 1:
                last_print_bucket = print_bucket
                row = _sample_runtime_metrics(
                    t_s=sim_time_s,
                    ego=ego,
                    traffic_actors=traffic_actors,
                    route_samples=route_samples,
                    world_map=world.get_map(),
                    plan=plan,
                    collision_count=len(collision_events),
                    lane_change_count=lane_change_count,
                    planned_distribution=planned_distribution,
                )
                metrics_rows.append(row)
                print(
                    f"[LIVE] t={sim_time_s:5.1f}s ego={row['ego_speed_mps']:.2f}m/s "
                    f"progress={row['ego_route_progress_m']:.1f}m front={row['nearest_front_actor_id']} "
                    f"gap={row['nearest_front_gap_m']} moving={row['moving_actor_count']} "
                    f"planned_lanes={row['planned_vehicle_count_by_lane']} "
                    f"actual_lanes={row['actual_vehicle_count_by_lane']} "
                    f"avg_v={row['planned_avg_speed_by_lane_mps']} "
                    f"spread={row['planned_longitudinal_spread_by_lane_m']} "
                    f"gap_min/avg={row['planned_min_inter_vehicle_gap_m']}/"
                    f"{row['planned_avg_inter_vehicle_gap_m']} "
                    f"lc={lane_change_count} opp={row['estimated_overtaking_opportunities']} "
                    f"collisions={len(collision_events)}"
                )

        wall_duration_s = time.perf_counter() - start_wall
        summary = {
            "route_id": route.route_definition.route_id,
            "profile": args.profile,
            "weather": str(args.weather),
            "active_weather": active_weather,
            "seed": int(args.seed),
            "requested_count": plan.requested_count,
            "planned_count": plan.spawned_plan_count,
            "spawned_count": sum(1 for row in spawned_rows if row["status"] == "spawned"),
            "traffic_count_by_lane_rank": dict(Counter(str(row["lane_rank"]) for row in spawned_rows if row["status"] == "spawned")),
            "planned_mean_speed_by_lane_rank_mps": _mean_planned_speed_by_lane(plan.actors),
            "planned_longitudinal_spread_by_lane_m": planned_distribution["longitudinal_spread_by_lane_m"],
            "planned_min_inter_vehicle_gap_m": planned_distribution["min_inter_vehicle_gap_m"],
            "planned_avg_inter_vehicle_gap_m": planned_distribution["avg_inter_vehicle_gap_m"],
            "lane_change_count": int(lane_change_count),
            "estimated_overtaking_opportunities": len(plan.opportunity_estimates),
            "collision_count": len(collision_events),
            "wall_duration_s": round(float(wall_duration_s), 3),
            "sim_duration_s": round(float(args.duration), 3),
            "realtime_factor": round(float(args.duration) / max(wall_duration_s, 1e-6), 3),
            "artifacts": artifact_paths,
            "carla_recorder": str(recorder_path) if args.record else None,
        }
        _write_csv(output_dir / "traffic_runtime_metrics.csv", metrics_rows)
        (output_dir / "controlled_traffic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[DONE] artifacts={output_dir}")
    finally:
        if recorder_started:
            try:
                client.stop_recorder()
            except Exception:
                pass
        for actor in reversed(actors):
            try:
                if actor is not None and actor.is_alive:
                    if hasattr(actor, "stop"):
                        try:
                            actor.stop()
                        except Exception:
                            pass
                    actor.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass


def _load_or_reuse_world(client, map_name: str):
    world = client.get_world()
    if map_names_match(world.get_map().name, map_name):
        print(f"[INFO] Reusing map: {world.get_map().name}")
        return world
    requested = str(map_name)
    if requested.lower().startswith("town") and "/" not in requested:
        requested = f"Carla/Maps/{requested}_Opt"
    print(f"[INFO] Loading map: {requested}")
    try:
        return client.load_world(requested)
    except RuntimeError:
        if requested.startswith("Carla/Maps/"):
            fallback = "/Game/" + requested
            print(f"[INFO] Retrying map load with Unreal package path: {fallback}")
            return client.load_world(fallback)
        raise


def _run_output_dir(args: argparse.Namespace) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(args.output_root) / f"{args.route_id}_{args.profile}_s{args.seed}_{stamp}"


def _route_transform_at_s(route, route_s_m: float) -> TransformSpec:
    samples = tuple(getattr(route, "sampled_waypoints", ()) or ())
    if not samples or float(route_s_m) <= 0.0:
        return route.route_definition.start_transform
    target_s = min(
        float(route_s_m),
        max(float(getattr(sample, "distance_m", 0.0)) for sample in samples),
    )
    nearest = min(samples, key=lambda sample: abs(float(getattr(sample, "distance_m", 0.0)) - target_s))
    return nearest.transform


def _transform_from_spec(spec: TransformSpec, *, z_offset_m: float = 0.0):
    return carla.Transform(
        carla.Location(x=float(spec.x), y=float(spec.y), z=float(spec.z) + float(z_offset_m)),
        carla.Rotation(pitch=float(spec.pitch), yaw=float(spec.yaw), roll=float(spec.roll)),
    )


def _attach_collision_sensor(world, ego, collision_events: list[dict[str, object]]):
    blueprint = world.get_blueprint_library().find("sensor.other.collision")
    sensor = world.try_spawn_actor(blueprint, carla.Transform(), attach_to=ego)
    if sensor is None:
        return None

    def _on_collision(event):
        collision_events.append(
            {
                "frame": int(getattr(event, "frame", 0)),
                "other_actor_id": getattr(getattr(event, "other_actor", None), "id", None),
                "other_actor_type": getattr(getattr(event, "other_actor", None), "type_id", None),
            }
        )

    sensor.listen(_on_collision)
    return sensor


def _spawn_row(actor_plan: PlannedTrafficActor, actor, status: str, assignment: dict | None = None) -> dict[str, object]:
    return {
        "actor_id": None if actor is None else int(actor.id),
        "status": status,
        "actor_index": actor_plan.actor_index,
        "lane_rank": actor_plan.lane_rank,
        "route_s_m": actor_plan.route_s_m,
        "distance_from_ego_m": actor_plan.distance_from_ego_m,
        "requested_speed_mps": actor_plan.requested_speed_mps,
        "requested_speed_kph": actor_plan.requested_speed_kph,
        "local_speed_limit_kph": actor_plan.local_speed_limit_kph,
        "assignment_method": None if assignment is None else assignment.get("assignment_method"),
        "assignment_fallback": None if assignment is None else assignment.get("fallback_reason"),
    }


def _sample_runtime_metrics(
    *,
    t_s,
    ego,
    traffic_actors,
    route_samples,
    world_map,
    plan: object,
    collision_count: int,
    lane_change_count: int,
    planned_distribution: dict[str, object],
) -> dict[str, object]:
    ego_progress = _nearest_route_progress(ego.get_location(), route_samples)
    nearest_front = None
    nearest_front_gap = None
    moving_count = 0
    stuck_count = 0
    actual_lane_counts = Counter()
    for actor in traffic_actors:
        try:
            actor_progress = _nearest_route_progress(actor.get_location(), route_samples)
            speed = _speed_mps(actor)
            waypoint = world_map.get_waypoint(actor.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
            lane_rank = logical_lane_rank_from_waypoint(waypoint)
            actual_lane_counts[str(lane_rank) if lane_rank is not None else "unknown"] += 1
        except Exception:
            continue
        if speed > 0.5:
            moving_count += 1
        else:
            stuck_count += 1
        gap = None if actor_progress is None or ego_progress is None else actor_progress - ego_progress
        if gap is not None and gap > 0.0 and (nearest_front_gap is None or gap < nearest_front_gap):
            nearest_front_gap = gap
            nearest_front = actor
    return {
        "t_s": round(float(t_s), 3),
        "ego_speed_mps": round(float(_speed_mps(ego)), 3),
        "ego_route_progress_m": None if ego_progress is None else round(float(ego_progress), 3),
        "nearest_front_actor_id": None if nearest_front is None else int(nearest_front.id),
        "nearest_front_gap_m": None if nearest_front_gap is None else round(float(nearest_front_gap), 3),
        "moving_actor_count": int(moving_count),
        "stuck_actor_count": int(stuck_count),
        "estimated_overtaking_opportunities": len(getattr(plan, "opportunity_estimates", ()) or ()),
        "planned_vehicle_count_by_lane": json.dumps(planned_distribution["lane_counts"], sort_keys=True),
        "actual_vehicle_count_by_lane": json.dumps(dict(sorted(actual_lane_counts.items())), sort_keys=True),
        "planned_avg_speed_by_lane_mps": json.dumps(planned_distribution["avg_speed_by_lane_mps"], sort_keys=True),
        "planned_longitudinal_spread_by_lane_m": json.dumps(planned_distribution["longitudinal_spread_by_lane_m"], sort_keys=True),
        "planned_min_inter_vehicle_gap_m": planned_distribution["min_inter_vehicle_gap_m"],
        "planned_avg_inter_vehicle_gap_m": planned_distribution["avg_inter_vehicle_gap_m"],
        "lane_change_count": int(lane_change_count),
        "collision_count": int(collision_count),
    }


def _nearest_route_progress(location, route_samples: tuple[TransformSpec, ...]) -> float | None:
    if not route_samples:
        return None
    best_index = None
    best_distance = None
    cumulative = 0.0
    best_progress = 0.0
    previous = None
    for index, sample in enumerate(route_samples):
        if previous is not None:
            cumulative += math.hypot(float(sample.x) - float(previous.x), float(sample.y) - float(previous.y))
        distance = math.hypot(float(location.x) - float(sample.x), float(location.y) - float(sample.y))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_index = index
            best_progress = cumulative
        previous = sample
    return None if best_index is None else float(best_progress)


def _speed_mps(actor) -> float:
    velocity = actor.get_velocity()
    return math.sqrt(float(velocity.x) ** 2 + float(velocity.y) ** 2 + float(velocity.z) ** 2)


def _print_view_controls() -> None:
    print("[VIEW] Hotkeys in this terminal:")
    print("[VIEW] 1=top-free  2=top-follow  3=ego-chase  4=ego-front  5=ego-hood  6=front-car-chase  7=nearest-traffic-chase")


def _poll_view_command() -> tuple[str, str] | None:
    if msvcrt is None or not msvcrt.kbhit():
        return None
    key = msvcrt.getch()
    if key in {b"\x00", b"\xe0"} and msvcrt.kbhit():
        key = msvcrt.getch()
    try:
        text = key.decode("ascii").lower()
    except UnicodeDecodeError:
        return None
    return {
        "1": ("top-free", "ego"),
        "2": ("top", "ego"),
        "3": ("chase", "ego"),
        "4": ("front", "ego"),
        "5": ("hood", "ego"),
        "6": ("chase", "nearest-front"),
        "7": ("chase", "nearest-traffic"),
    }.get(text)


def _update_spectator(world, ego, *, mode: str) -> None:
    spectator = world.get_spectator()
    transform = ego.get_transform()
    location = transform.location
    yaw_rad = math.radians(float(transform.rotation.yaw))
    if mode == "top":
        target_x = float(location.x)
        target_y = float(location.y)
        target_z = float(location.z) + TOP_FOLLOW_HEIGHT_M
        previous = getattr(_update_spectator, "_top_transform", None)
        if previous is None:
            smoothed_x = target_x
            smoothed_y = target_y
            smoothed_z = target_z
        else:
            smoothed_x = _lerp(float(previous.location.x), target_x, TOP_FOLLOW_POSITION_ALPHA)
            smoothed_y = _lerp(float(previous.location.y), target_y, TOP_FOLLOW_POSITION_ALPHA)
            smoothed_z = _lerp(float(previous.location.z), target_z, TOP_FOLLOW_POSITION_ALPHA)
        smoothed = carla.Transform(
            carla.Location(x=smoothed_x, y=smoothed_y, z=smoothed_z),
            carla.Rotation(pitch=-90.0, yaw=TOP_FOLLOW_YAW_DEG, roll=0.0),
        )
        setattr(_update_spectator, "_top_transform", smoothed)
        spectator.set_transform(smoothed)
        return
    if hasattr(_update_spectator, "_top_transform"):
        delattr(_update_spectator, "_top_transform")
    if mode == "front":
        spectator.set_transform(
            carla.Transform(
                carla.Location(
                    x=location.x + 9.0 * math.cos(yaw_rad),
                    y=location.y + 9.0 * math.sin(yaw_rad),
                    z=location.z + 3.0,
                ),
                carla.Rotation(pitch=-10.0, yaw=transform.rotation.yaw + 180.0, roll=0.0),
            )
        )
        return
    if mode == "hood":
        spectator.set_transform(
            carla.Transform(
                carla.Location(
                    x=location.x + 1.8 * math.cos(yaw_rad),
                    y=location.y + 1.8 * math.sin(yaw_rad),
                    z=location.z + 1.65,
                ),
                carla.Rotation(pitch=-5.0, yaw=transform.rotation.yaw, roll=0.0),
            )
        )
        return
    spectator.set_transform(
        carla.Transform(
            carla.Location(
                x=location.x - 11.0 * math.cos(yaw_rad),
                y=location.y - 11.0 * math.sin(yaw_rad),
                z=location.z + 5.0,
            ),
            carla.Rotation(pitch=-16.0, yaw=transform.rotation.yaw, roll=0.0),
        )
    )


def _lerp(start: float, end: float, alpha: float) -> float:
    bounded_alpha = min(1.0, max(0.0, float(alpha)))
    return float(start) + (float(end) - float(start)) * bounded_alpha


def _spectator_target_actor(ego, traffic_actors, *, target: str, route_samples: tuple[TransformSpec, ...]):
    if target == "ego" or not traffic_actors:
        return ego
    if target == "nearest-traffic":
        ego_location = ego.get_location()
        return min(
            traffic_actors,
            key=lambda actor: actor.get_location().distance(ego_location),
            default=ego,
        )
    if target == "nearest-front":
        ego_progress = _route_progress_m(ego.get_location(), route_samples)
        front_candidates = []
        if ego_progress is not None:
            for actor in traffic_actors:
                actor_progress = _route_progress_m(actor.get_location(), route_samples)
                if actor_progress is None:
                    continue
                gap_m = float(actor_progress) - float(ego_progress)
                if gap_m > 0.0:
                    front_candidates.append((gap_m, actor))
        if front_candidates:
            return min(front_candidates, key=lambda item: item[0])[1]
    return ego


def _set_fixed_top_spectator(world, route_samples: tuple[TransformSpec, ...]) -> None:
    if not route_samples:
        return
    xs = [float(sample.x) for sample in route_samples]
    ys = [float(sample.y) for sample in route_samples]
    center_x = (min(xs) + max(xs)) * 0.5
    center_y = (min(ys) + max(ys)) * 0.5
    span = max(max(xs) - min(xs), max(ys) - min(ys), 120.0)
    spectator = world.get_spectator()
    spectator.set_transform(
        carla.Transform(
            carla.Location(x=center_x, y=center_y, z=max(120.0, span * 0.85)),
            carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
        )
    )


def _update_lane_change_count(
    traffic_actors,
    *,
    world_map,
    last_lane_by_actor_id: dict[int, tuple[int, int, int]],
    current_count: int,
) -> int:
    count = int(current_count)
    for actor in traffic_actors:
        try:
            waypoint = world_map.get_waypoint(actor.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
            lane_key = (int(waypoint.road_id), int(waypoint.section_id), int(waypoint.lane_id))
            actor_id = int(actor.id)
        except Exception:
            continue
        previous_lane_key = last_lane_by_actor_id.get(actor_id)
        if (
            previous_lane_key is not None
            and previous_lane_key[:2] == lane_key[:2]
            and previous_lane_key[2] != lane_key[2]
        ):
            count += 1
        last_lane_by_actor_id[actor_id] = lane_key
    return count


def _planned_distribution_stats(actors: tuple[PlannedTrafficActor, ...]) -> dict[str, object]:
    by_lane: dict[int, list[PlannedTrafficActor]] = defaultdict(list)
    for actor in actors:
        by_lane[int(actor.lane_rank)].append(actor)
    lane_counts = {}
    avg_speed_by_lane = {}
    spread_by_lane = {}
    gaps = []
    for lane_rank, lane_actors in sorted(by_lane.items()):
        lane_actors.sort(key=lambda item: float(item.route_s_m))
        lane_key = str(lane_rank)
        lane_counts[lane_key] = len(lane_actors)
        avg_speed_by_lane[lane_key] = round(
            sum(float(actor.requested_speed_mps) for actor in lane_actors) / max(1, len(lane_actors)),
            3,
        )
        min_s = min(float(actor.route_s_m) for actor in lane_actors)
        max_s = max(float(actor.route_s_m) for actor in lane_actors)
        spread_by_lane[lane_key] = round(max_s - min_s, 3)
        for first, second in zip(lane_actors, lane_actors[1:]):
            gaps.append(float(second.route_s_m) - float(first.route_s_m))
    return {
        "lane_counts": lane_counts,
        "avg_speed_by_lane_mps": avg_speed_by_lane,
        "longitudinal_spread_by_lane_m": spread_by_lane,
        "min_inter_vehicle_gap_m": None if not gaps else round(min(gaps), 3),
        "avg_inter_vehicle_gap_m": None if not gaps else round(sum(gaps) / len(gaps), 3),
    }


def _mean_planned_speed_by_lane(actors: tuple[PlannedTrafficActor, ...]) -> dict[str, float]:
    lanes = defaultdict(list)
    for actor in actors:
        lanes[str(actor.lane_rank)].append(float(actor.requested_speed_mps))
    return {
        lane: round(sum(values) / len(values), 3)
        for lane, values in sorted(lanes.items(), key=lambda item: int(item[0]))
        if values
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
