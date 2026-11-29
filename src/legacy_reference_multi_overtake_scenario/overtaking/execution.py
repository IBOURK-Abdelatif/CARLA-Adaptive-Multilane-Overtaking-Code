"""Execution layer that turns tactical intent into actual ego vehicle control."""

from __future__ import annotations

import math
from dataclasses import dataclass

from overtaking.control import PIDVehicleController, clamp, normalize_angle_rad
from overtaking.state import lane_rank_from_rightmost

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


@dataclass
class ExecutionSnapshot:
    """Compact summary of one executed low-level control step."""

    current_lane_id: int | None
    target_lane_id: int | None
    target_lane_rank: int | None
    current_lane_rank: int | None
    home_lane_rank: int | None
    execution_mode: str
    current_speed_mps: float
    target_speed_mps: float
    speed_mode: str
    speed_limit_mps: float | None
    throttle: float
    brake: float
    steer: float
    turn_label: str
    merge_stabilizing: bool
    curve_control_active: bool
    heading_error_deg: float | None
    lateral_error_m: float | None
    lane_center_correction_deg: float | None
    front_gap_m: float | None
    desired_follow_gap_m: float | None
    follow_gap_error_m: float | None
    follow_mode_active: bool
    front_ttc_s: float | None
    front_guard_state: str
    lane_change_committed: bool
    maneuver_executing: bool
    stepwise_return_active: bool
    target_waypoint_distance_m: float | None
    execution_reason: str


def format_execution_snapshot(snapshot: ExecutionSnapshot):
    """Return one readable execution log line."""

    target_distance = "None"
    if snapshot.target_waypoint_distance_m is not None:
        target_distance = f"{snapshot.target_waypoint_distance_m:.2f}m"

    speed_limit_text = "None"
    if snapshot.speed_limit_mps is not None:
        speed_limit_text = f"{snapshot.speed_limit_mps:.2f}m/s"
    front_gap_text = "None"
    if snapshot.front_gap_m is not None:
        front_gap_text = f"{snapshot.front_gap_m:.2f}m"
    desired_follow_gap_text = "None"
    if snapshot.desired_follow_gap_m is not None:
        desired_follow_gap_text = f"{snapshot.desired_follow_gap_m:.2f}m"
    follow_gap_error_text = "None"
    if snapshot.follow_gap_error_m is not None:
        follow_gap_error_text = f"{snapshot.follow_gap_error_m:.2f}m"
    front_ttc_text = "None"
    if snapshot.front_ttc_s is not None:
        front_ttc_text = f"{snapshot.front_ttc_s:.2f}s"

    return (
        f"[EXECUTION] lane={snapshot.current_lane_id} "
        f"target_lane={snapshot.target_lane_id} "
        f"lane_rank={snapshot.current_lane_rank}/{snapshot.home_lane_rank} "
        f"target_lane_rank={snapshot.target_lane_rank} "
        f"mode={snapshot.execution_mode} "
        f"speed={snapshot.current_speed_mps:.2f}m/s "
        f"target_speed={snapshot.target_speed_mps:.2f}m/s "
        f"speed_mode={snapshot.speed_mode} "
        f"speed_limit={speed_limit_text} "
        f"thr={snapshot.throttle:.2f} "
        f"brk={snapshot.brake:.2f} "
        f"str={snapshot.steer:.2f} "
        f"turn={snapshot.turn_label} "
        f"merge_stabilizing={snapshot.merge_stabilizing} "
        f"curve_ctrl={snapshot.curve_control_active} "
        f"heading_err={snapshot.heading_error_deg:.2f}deg "
        f"lat_err={snapshot.lateral_error_m:.2f}m "
        f"lane_corr={snapshot.lane_center_correction_deg:.2f}deg "
        f"front_gap={front_gap_text} "
        f"desired_gap={desired_follow_gap_text} "
        f"gap_err={follow_gap_error_text} "
        f"follow_mode={snapshot.follow_mode_active} "
        f"front_ttc={front_ttc_text} "
        f"front_guard={snapshot.front_guard_state} "
        f"committed={snapshot.lane_change_committed} "
        f"executing={snapshot.maneuver_executing} "
        f"stepwise_return={snapshot.stepwise_return_active} "
        f"target_wp_dist={target_distance} "
        f"reason={snapshot.execution_reason}"
    )


class PIDTacticalExecutor:
    """Dedicated execution path for the modular tactical overtaking rebuild."""

    def __init__(
        self,
        dt,
        lane_change_lookahead_m=8.0,
        max_lookahead_m=28.0,
        launch_speed_floor_mps=5.5,
        stuck_speed_threshold_mps=0.5,
        stuck_ticks_before_boost=9,
        merge_stabilization_seconds=2.0,
        follow_distance_m=12.0,
        follow_time_headway_s=0.85,
        follow_gap_standstill_buffer_m=4.0,
        speed_policy="map-limit",
    ):
        if carla is None:
            raise RuntimeError("CARLA Python API is required for the execution layer.")

        self.dt = dt
        self.controller = PIDVehicleController(dt)
        self.lane_change_lookahead_m = lane_change_lookahead_m
        self.max_lookahead_m = max_lookahead_m
        self.launch_speed_floor_mps = launch_speed_floor_mps
        self.stuck_speed_threshold_mps = stuck_speed_threshold_mps
        self.stuck_ticks_before_boost = stuck_ticks_before_boost
        self.follow_distance_m = max(6.0, float(follow_distance_m))
        self.follow_time_headway_s = max(0.6, float(follow_time_headway_s))
        self.follow_gap_standstill_buffer_m = max(2.0, float(follow_gap_standstill_buffer_m))
        self.speed_policy = str(speed_policy or "map-limit").strip().lower()
        if self.speed_policy not in {"map-limit", "scenario-defined"}:
            raise ValueError(f"Unsupported speed policy: {speed_policy!r}")
        self.merge_stabilization_tick_budget = max(
            1,
            int(round(merge_stabilization_seconds / max(dt, 1e-3))),
        )
        self.stuck_ticks = 0
        self.follow_gap_violation_count = 0
        self.invalid_direct_return_blocked_count = 0
        self.merge_stabilization_ticks = 0
        self.merge_stabilizing_lane_id = None
        self.merge_stabilizing_from_state = None
        self.last_lane_change_needed = False
        self.last_maneuver_target_lane_id = None
        self.last_maneuver_state = None

    def reset(self):
        """Reset controller memory between episodes."""

        self.controller.reset()
        self.stuck_ticks = 0
        self.follow_gap_violation_count = 0
        self.invalid_direct_return_blocked_count = 0
        self.merge_stabilization_ticks = 0
        self.merge_stabilizing_lane_id = None
        self.merge_stabilizing_from_state = None
        self.last_lane_change_needed = False
        self.last_maneuver_target_lane_id = None
        self.last_maneuver_state = None

    def step(self, world_map, ego_vehicle, state, decision, home_lane_id):
        """Execute one low-level control step for the current tactical decision."""

        current_waypoint = world_map.get_waypoint(
            ego_vehicle.get_location(),
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        current_lane_id = getattr(current_waypoint, "lane_id", None) if current_waypoint else None
        requested_target_lane_id = self._pick_target_lane_id(
            current_waypoint,
            decision,
            home_lane_id,
            state,
        )
        lane_change_needed = (
            decision.tactical_state in {"initiate_overtake", "return"}
            and requested_target_lane_id is not None
            and current_lane_id is not None
            and current_lane_id != requested_target_lane_id
        )
        merge_stabilizing = self._update_merge_stabilization(
            current_lane_id,
            decision.tactical_state,
        )
        target_lane_id = requested_target_lane_id
        if merge_stabilizing and self.merge_stabilizing_lane_id is not None:
            # Keep the lane target fixed briefly after merge completion so the
            # controller can settle into the new lane instead of snapping
            # straight back into full lane-centering corrections in curves.
            target_lane_id = self.merge_stabilizing_lane_id
        lane_change_side = self._side_toward_lane(current_waypoint, target_lane_id)
        lane_waypoint = self._find_lane_waypoint(current_waypoint, target_lane_id)
        target_lane_rank = lane_rank_from_rightmost(lane_waypoint)
        turn_label = self._estimate_turn_label(lane_waypoint)
        execution_mode = self._execution_mode(
            decision.tactical_state,
            current_lane_id=current_lane_id,
            target_lane_id=target_lane_id,
            merge_stabilizing=merge_stabilizing,
        )
        target_waypoint = self._target_waypoint_for_lane(
            lane_waypoint,
            max(state.ego_speed_mps, 0.0),
            turn_label=turn_label,
            execution_mode=execution_mode,
        )

        lane_change_committed = (
            target_lane_id is not None
            and current_lane_id is not None
            and current_lane_id == target_lane_id
        )
        maneuver_executing = (
            decision.tactical_state in {"initiate_overtake", "return"}
            and target_lane_id is not None
            and current_lane_id != target_lane_id
        )
        stepwise_return_active = (
            decision.tactical_state == "return"
            and state.current_lane_rank is not None
            and state.home_lane_rank is not None
            and target_lane_rank is not None
            and abs(int(state.current_lane_rank) - int(target_lane_rank)) == 1
            and int(target_lane_rank) >= int(state.home_lane_rank)
        )
        speed_mode = self._speed_mode(decision.tactical_state)
        speed_limit_mps = self._speed_limit_mps(ego_vehicle)
        speed_limit_for_target_mps = None if self.speed_policy == "scenario-defined" else speed_limit_mps
        desired_follow_gap_m = self._desired_follow_gap_m(state, decision.tactical_state)
        follow_gap_error_m = None
        if state.lead_vehicle_distance_m is not None and desired_follow_gap_m is not None:
            follow_gap_error_m = float(state.lead_vehicle_distance_m) - float(desired_follow_gap_m)
        follow_mode_active = (
            state.lead_vehicle_distance_m is not None
            and desired_follow_gap_m is not None
        )
        target_speed_mps = self._resolve_target_speed(
            decision,
            state,
            speed_mode=speed_mode,
            speed_limit_mps=speed_limit_for_target_mps,
            desired_follow_gap_m=desired_follow_gap_m,
            follow_gap_error_m=follow_gap_error_m,
            lane_change_committed=lane_change_committed,
        )
        if decision.tactical_state == "return":
            target_speed_mps = min(float(target_speed_mps), 13.0)
        if execution_mode == "return_merge_stabilizing":
            target_speed_mps = min(float(target_speed_mps), 12.0)

        control = self.controller.compute_control(
            ego_vehicle,
            target_waypoint,
            target_speed_mps,
            turn_label=turn_label,
            execution_mode=execution_mode,
        )
        control, front_guard_state = self._apply_front_safety_guard(
            control,
            state,
            decision.tactical_state,
            lane_change_committed=lane_change_committed,
            desired_follow_gap_m=desired_follow_gap_m,
            follow_gap_error_m=follow_gap_error_m,
        )
        if follow_gap_error_m is not None and follow_gap_error_m < 0.0:
            self.follow_gap_violation_count += 1
        if front_guard_state == "clear" and not (
            follow_mode_active and follow_gap_error_m is not None and follow_gap_error_m < -3.0
        ):
            control = self._apply_lane_change_launch_assist(
                control,
                ego_vehicle,
                target_waypoint,
                decision.tactical_state,
                target_lane_id,
                current_lane_id,
                target_speed_mps,
                state.ego_speed_mps,
                lane_change_side,
                turn_label,
            )
            control = self._apply_stuck_launch_boost(
                control,
                ego_vehicle,
                target_waypoint,
                decision.tactical_state,
                target_speed_mps,
                state.ego_speed_mps,
                current_lane_id,
                target_lane_id,
                lane_change_side,
            turn_label,
        )
        if execution_mode == "return_merge_stabilizing":
            control = self._dampen_return_merge_control(control)
        else:
            self.stuck_ticks = 0

        ego_location = ego_vehicle.get_location()
        target_distance = ego_location.distance(target_waypoint.transform.location)
        snapshot = ExecutionSnapshot(
            current_lane_id=current_lane_id,
            target_lane_id=target_lane_id,
            target_lane_rank=target_lane_rank,
            current_lane_rank=state.current_lane_rank,
            home_lane_rank=state.home_lane_rank,
            execution_mode=execution_mode,
            current_speed_mps=max(state.ego_speed_mps, 0.0),
            target_speed_mps=target_speed_mps,
            speed_mode=speed_mode,
            speed_limit_mps=speed_limit_mps,
            throttle=control.throttle,
            brake=control.brake,
            steer=control.steer,
            turn_label=turn_label,
            merge_stabilizing=merge_stabilizing,
            curve_control_active=turn_label != "straight",
            heading_error_deg=math.degrees(self.controller.last_heading_error_rad),
            lateral_error_m=float(self.controller.last_cross_track_error_m),
            lane_center_correction_deg=math.degrees(self.controller.last_cross_track_correction_rad),
            front_gap_m=state.lead_vehicle_distance_m,
            desired_follow_gap_m=desired_follow_gap_m,
            follow_gap_error_m=follow_gap_error_m,
            follow_mode_active=follow_mode_active,
            front_ttc_s=state.time_to_collision_s,
            front_guard_state=front_guard_state,
            lane_change_committed=lane_change_committed,
            maneuver_executing=maneuver_executing,
            stepwise_return_active=stepwise_return_active,
            target_waypoint_distance_m=target_distance,
            execution_reason=self._execution_reason(
                decision.tactical_state,
                current_lane_id,
                target_lane_id,
                lane_change_committed,
                maneuver_executing,
                execution_mode,
            ),
        )
        self._remember_lane_change_request(
            lane_change_needed=lane_change_needed,
            tactical_state=decision.tactical_state,
            target_lane_id=requested_target_lane_id,
        )
        self._advance_merge_stabilization(merge_stabilizing)
        return control, snapshot

    def _dampen_return_merge_control(self, control):
        """Avoid hard braking while the return merge settles laterally."""

        brake = float(control.brake)
        throttle = min(float(control.throttle), 0.24)
        lateral_error = abs(float(self.controller.last_cross_track_error_m))
        if lateral_error > 0.45:
            throttle = min(throttle, 0.08)
            brake = min(max(brake, 0.03), 0.08)
        elif brake > 0.08:
            brake = 0.08
        return carla.VehicleControl(
            throttle=float(throttle),
            steer=float(control.steer),
            brake=float(brake),
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
        )

    def _execution_reason(
        self,
        tactical_state,
        current_lane_id,
        target_lane_id,
        lane_change_committed,
        maneuver_executing,
        execution_mode,
    ):
        if execution_mode == "merge_stabilizing":
            return "holding the merged lane briefly so curved-road tracking settles before normal lane centering resumes"
        if tactical_state == "follow":
            return "tracking the home-lane center with cruise/follow speed"
        if tactical_state == "initiate_overtake":
            if maneuver_executing:
                return "steering toward the adjacent passing-lane center"
            if lane_change_committed:
                return "lane change reached the target lane center"
            return "building lateral commitment toward the passing lane"
        if tactical_state == "continue_overtake":
            if current_lane_id == target_lane_id:
                return "holding the passing-lane center while progressing forward"
            return "continuing to settle onto the passing lane"
        if tactical_state == "return":
            if maneuver_executing:
                return "steering back toward the original lane center"
            if lane_change_committed:
                return "return reached the original lane center"
            return "maintaining return intent toward the original lane"
        return "tracking the selected target lane"

    def _target_waypoint_for_lane(
        self,
        lane_waypoint,
        current_speed_mps,
        turn_label="straight",
        execution_mode="lane_follow",
    ):
        if lane_waypoint is None:
            raise RuntimeError("Could not resolve a driving waypoint for the ego vehicle.")

        lookahead_m = max(
            self.lane_change_lookahead_m,
            min(self.max_lookahead_m, 6.0 + current_speed_mps * 0.9),
        )
        if execution_mode == "lane_change":
            lookahead_m = max(lookahead_m, 10.0 + current_speed_mps * 0.75)
        curve_gain = 1.0
        if turn_label == "gentle":
            curve_gain = 1.02
        elif turn_label == "medium":
            curve_gain = 1.10
        elif turn_label == "sharp":
            curve_gain = 1.20
        if execution_mode == "return_merge_stabilizing":
            lookahead_m = max(
                self.lane_change_lookahead_m,
                min(self.max_lookahead_m, 5.0 + current_speed_mps * 0.55),
            )
            curve_gain = 1.0
        elif execution_mode == "merge_stabilizing":
            if turn_label == "straight":
                curve_gain = max(curve_gain, 1.06)
            elif turn_label == "gentle":
                curve_gain = max(curve_gain, 1.18)
            elif turn_label == "medium":
                curve_gain = max(curve_gain, 1.30)
            elif turn_label == "sharp":
                curve_gain = max(curve_gain, 1.42)
            lookahead_m = max(lookahead_m, self.lane_change_lookahead_m + 4.0)
        lookahead_m *= curve_gain
        next_waypoints = lane_waypoint.next(lookahead_m)
        if next_waypoints:
            return next_waypoints[0]
        return lane_waypoint

    def _execution_mode(
        self,
        tactical_state,
        *,
        current_lane_id,
        target_lane_id,
        merge_stabilizing,
    ):
        if merge_stabilizing:
            if self.merge_stabilizing_from_state == "return":
                return "return_merge_stabilizing"
            return "merge_stabilizing"
        if (
            tactical_state in {"initiate_overtake", "return"}
            and current_lane_id is not None
            and target_lane_id is not None
            and current_lane_id != target_lane_id
        ):
            return "lane_change"
        return "lane_follow"

    def _speed_mode(self, tactical_state):
        if tactical_state == "follow":
            return "follow_speed"
        if tactical_state == "return":
            return "return_speed"
        return "passing_speed"

    def _speed_limit_mps(self, ego_vehicle):
        try:
            speed_limit_kmh = float(ego_vehicle.get_speed_limit())
        except (RuntimeError, TypeError, ValueError):
            return None
        if speed_limit_kmh <= 0.0:
            return None
        return speed_limit_kmh / 3.6

    def _resolve_target_speed(
        self,
        decision,
        state,
        *,
        speed_mode,
        speed_limit_mps,
        desired_follow_gap_m,
        follow_gap_error_m,
        lane_change_committed,
    ):
        base_target = max(decision.target_speed_mps, 0.0)
        resolved = base_target
        lead_speed = state.lead_vehicle_speed_mps

        if speed_mode == "passing_speed":
            pass_reference = lead_speed if lead_speed is not None else base_target
            resolved = max(base_target, pass_reference + 2.5)
        elif speed_mode == "return_speed":
            return_reference = lead_speed if lead_speed is not None else base_target
            resolved = max(min(base_target, base_target * 0.95), return_reference + 0.8)

        if (
            state.lead_vehicle_distance_m is not None
            and desired_follow_gap_m is not None
            and follow_gap_error_m is not None
        ):
            lead_reference_speed = max(float(lead_speed or 0.0), 0.0)
            relative_speed = max(float(state.relative_speed_mps or 0.0), 0.0)
            if follow_gap_error_m < 0.0:
                severity = min(
                    1.0,
                    abs(float(follow_gap_error_m)) / max(float(desired_follow_gap_m), 1.0),
                )
                if lane_change_committed and speed_mode == "passing_speed":
                    resolved = min(resolved, max(lead_reference_speed, 0.0) + 0.5)
                else:
                    resolved = min(
                        resolved,
                        max(0.0, lead_reference_speed - (0.4 + severity * 2.6)),
                    )
            elif (
                follow_gap_error_m < max(4.0, 0.25 * float(desired_follow_gap_m))
                and relative_speed > 0.0
            ):
                headroom = min(2.0, max(0.0, follow_gap_error_m * 0.20))
                if lane_change_committed and speed_mode == "passing_speed":
                    headroom = min(headroom, 1.0)
                resolved = min(resolved, lead_reference_speed + headroom)

        if speed_limit_mps is not None:
            resolved = min(resolved, speed_limit_mps)
        return max(resolved, 0.0)

    def _pick_target_lane_id(self, current_waypoint, decision, home_lane_id, state):
        current_lane_id = getattr(current_waypoint, "lane_id", None) if current_waypoint else None
        current_lane_rank = getattr(state, "current_lane_rank", None)
        home_lane_rank = getattr(state, "home_lane_rank", None)
        current_lane_is_home = (
            current_lane_rank is not None
            and home_lane_rank is not None
            and current_lane_rank == home_lane_rank
        )
        if current_waypoint is None:
            return home_lane_id

        if decision.tactical_state == "return":
            stepwise_target_lane_id = self._pick_stepwise_return_lane_id(
                current_waypoint,
                current_lane_rank=current_lane_rank,
                home_lane_rank=home_lane_rank,
                home_lane_id=home_lane_id,
            )
            if (
                decision.target_lane_id is not None
                and stepwise_target_lane_id is not None
                and decision.target_lane_id != stepwise_target_lane_id
            ):
                self.invalid_direct_return_blocked_count += 1
            return stepwise_target_lane_id

        if decision.tactical_state == "follow":
            return current_lane_id if current_lane_id is not None else home_lane_id

        if decision.tactical_state in {"initiate_overtake", "continue_overtake"}:
            if decision.tactical_state == "continue_overtake":
                if not current_lane_is_home and current_lane_id is not None:
                    return current_lane_id

            if (
                decision.tactical_state == "initiate_overtake"
                and current_lane_id is not None
                and not current_lane_is_home
                and decision.target_lane_side != "left"
            ):
                return current_lane_id

            # Phase 4.5 directional policy: new overtakes may only begin to the
            # left from the rightmost/home lane. Returning right is handled by
            # the explicit return state above.
            if decision.target_lane_side == "left":
                neighbor = self._neighbor_waypoint(current_waypoint, "left")
                if neighbor is not None:
                    return getattr(neighbor, "lane_id", None)

        if decision.target_lane_id is not None:
            return decision.target_lane_id

        return current_lane_id if current_lane_id is not None else home_lane_id

    def _pick_stepwise_return_lane_id(
        self,
        current_waypoint,
        *,
        current_lane_rank,
        home_lane_rank,
        home_lane_id,
    ):
        current_lane_id = getattr(current_waypoint, "lane_id", None) if current_waypoint else None
        if current_waypoint is None:
            return home_lane_id
        if current_lane_rank is None or home_lane_rank is None:
            return home_lane_id
        if current_lane_rank == home_lane_rank:
            return current_lane_id if current_lane_id is not None else home_lane_id
        if current_lane_rank > home_lane_rank:
            neighbor = self._neighbor_waypoint(current_waypoint, "right")
            if neighbor is not None:
                return getattr(neighbor, "lane_id", None)
        if current_lane_rank < home_lane_rank:
            neighbor = self._neighbor_waypoint(current_waypoint, "left")
            if neighbor is not None:
                return getattr(neighbor, "lane_id", None)
        return current_lane_id if current_lane_id is not None else home_lane_id

    def _update_merge_stabilization(self, current_lane_id, tactical_state):
        just_committed = (
            self.last_lane_change_needed
            and self.last_maneuver_target_lane_id is not None
            and current_lane_id is not None
            and current_lane_id == self.last_maneuver_target_lane_id
            and tactical_state in {"initiate_overtake", "continue_overtake", "return", "follow"}
        )
        if just_committed:
            stabilization_ticks = self.merge_stabilization_tick_budget
            if self.last_maneuver_state == "return":
                # Return maneuvers are more prone to overshooting into the
                # next/right lane, so hold the target-lane center a little
                # longer before handing back to normal lane following.
                stabilization_ticks = int(round(stabilization_ticks * 1.35))
            self.merge_stabilization_ticks = max(1, stabilization_ticks)
            self.merge_stabilizing_lane_id = current_lane_id
            self.merge_stabilizing_from_state = self.last_maneuver_state
            return True

        if self.merge_stabilization_ticks <= 0 or self.merge_stabilizing_lane_id is None:
            self.merge_stabilization_ticks = 0
            self.merge_stabilizing_lane_id = None
            self.merge_stabilizing_from_state = None
            return False

        if current_lane_id is not None and current_lane_id != self.merge_stabilizing_lane_id:
            if self.merge_stabilizing_from_state == "return":
                # During a rightward return CARLA can project the ego into the
                # next/right lane for a few centimeters before the body is truly
                # centered. Keep targeting the intended return lane instead of
                # accepting the lower lane and side-swiping traffic there.
                return True
            self.merge_stabilization_ticks = 0
            self.merge_stabilizing_lane_id = None
            self.merge_stabilizing_from_state = None
            return False
        return True

    def _advance_merge_stabilization(self, merge_stabilizing):
        if not merge_stabilizing:
            return
        self.merge_stabilization_ticks = max(0, self.merge_stabilization_ticks - 1)
        if self.merge_stabilization_ticks == 0:
            self.merge_stabilizing_lane_id = None
            self.merge_stabilizing_from_state = None

    def _remember_lane_change_request(self, lane_change_needed, tactical_state, target_lane_id):
        self.last_lane_change_needed = lane_change_needed
        if lane_change_needed:
            self.last_maneuver_target_lane_id = target_lane_id
            self.last_maneuver_state = tactical_state
        else:
            self.last_maneuver_target_lane_id = None
            self.last_maneuver_state = None

    def _neighbor_waypoint(self, waypoint, side):
        if waypoint is None:
            return None
        return waypoint.get_left_lane() if side == "left" else waypoint.get_right_lane()

    def _find_lane_waypoint(self, current_waypoint, target_lane_id, max_hops=4):
        if current_waypoint is None or target_lane_id is None:
            return current_waypoint
        if getattr(current_waypoint, "lane_id", None) == target_lane_id:
            return current_waypoint

        frontier = [current_waypoint]
        visited = {getattr(current_waypoint, "lane_id", None)}
        for _ in range(max_hops):
            next_frontier = []
            for waypoint in frontier:
                for side in ("left", "right"):
                    neighbor = self._neighbor_waypoint(waypoint, side)
                    if neighbor is None:
                        continue
                    lane_id = getattr(neighbor, "lane_id", None)
                    if lane_id in visited:
                        continue
                    visited.add(lane_id)
                    if lane_id == target_lane_id:
                        return neighbor
                    next_frontier.append(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        return current_waypoint

    def _side_toward_lane(self, current_waypoint, target_lane_id, max_hops=4):
        if current_waypoint is None or target_lane_id is None:
            return None
        if getattr(current_waypoint, "lane_id", None) == target_lane_id:
            return None

        frontier = [(current_waypoint, None)]
        visited = {getattr(current_waypoint, "lane_id", None)}
        for _ in range(max_hops):
            next_frontier = []
            for waypoint, first_side in frontier:
                for side in ("left", "right"):
                    neighbor = self._neighbor_waypoint(waypoint, side)
                    if neighbor is None:
                        continue
                    lane_id = getattr(neighbor, "lane_id", None)
                    if lane_id in visited:
                        continue
                    visited.add(lane_id)
                    side_hint = side if first_side is None else first_side
                    if lane_id == target_lane_id:
                        return side_hint
                    next_frontier.append((neighbor, side_hint))
            frontier = next_frontier
            if not frontier:
                break
        return None

    def _apply_front_safety_guard(
        self,
        control,
        state,
        tactical_state,
        lane_change_committed,
        *,
        desired_follow_gap_m,
        follow_gap_error_m,
    ):
        if state.lead_vehicle_distance_m is None:
            return control, "clear"

        ttc = state.time_to_collision_s
        closing_speed = state.relative_speed_mps or 0.0
        front_gap_m = state.lead_vehicle_distance_m
        passing_mode = tactical_state in {"initiate_overtake", "continue_overtake"}

        desired_follow_gap_m = max(
            0.0,
            float(desired_follow_gap_m or self.follow_distance_m),
        )
        emergency_gap_m = max(
            4.8 if passing_mode and lane_change_committed else 5.5,
            desired_follow_gap_m * 0.42,
        )
        heavy_gap_m = max(
            7.5 if passing_mode else 8.5,
            desired_follow_gap_m * 0.66,
        )
        caution_gap_m = max(
            11.5 if passing_mode else 13.0,
            desired_follow_gap_m * 0.92,
        )

        emergency_ttc_s = 0.9 if passing_mode else 1.1
        heavy_ttc_s = 1.5 if passing_mode else 1.8
        caution_ttc_s = 2.6 if passing_mode else 3.0

        if front_gap_m <= emergency_gap_m or (ttc is not None and ttc <= emergency_ttc_s):
            return (
                carla.VehicleControl(
                    throttle=0.0,
                    steer=control.steer,
                    brake=max(control.brake, 0.90),
                    hand_brake=False,
                    reverse=False,
                    manual_gear_shift=False,
                ),
                "emergency_brake",
            )

        if front_gap_m <= heavy_gap_m or (ttc is not None and ttc <= heavy_ttc_s):
            return (
                carla.VehicleControl(
                    throttle=0.0,
                    steer=control.steer,
                    brake=max(control.brake, 0.55),
                    hand_brake=False,
                    reverse=False,
                    manual_gear_shift=False,
                ),
                "heavy_brake",
            )

        if (
            front_gap_m <= caution_gap_m
            or (ttc is not None and ttc <= caution_ttc_s)
            or (closing_speed > 1.0 and front_gap_m <= max(14.0, state.ego_speed_mps * 1.4))
        ):
            return (
                carla.VehicleControl(
                    throttle=0.0,
                    steer=control.steer,
                    brake=max(control.brake, 0.22 if passing_mode else 0.28),
                    hand_brake=False,
                    reverse=False,
                    manual_gear_shift=False,
                ),
                "caution_cap",
            )

        if (
            follow_gap_error_m is not None
            and follow_gap_error_m < -0.75
        ):
            severity = min(
                1.0,
                abs(float(follow_gap_error_m)) / max(desired_follow_gap_m, 1.0),
            )
            return (
                carla.VehicleControl(
                    throttle=0.0,
                    steer=control.steer,
                    brake=max(control.brake, 0.16 + severity * 0.24),
                    hand_brake=False,
                    reverse=False,
                    manual_gear_shift=False,
                ),
                "follow_gap_control",
            )

        return control, "clear"

    def _desired_follow_gap_m(self, state, tactical_state):
        if state.lead_vehicle_distance_m is None:
            return None

        ego_speed_mps = max(float(state.ego_speed_mps or 0.0), 0.0)
        speed_gap_m = (
            ego_speed_mps * self.follow_time_headway_s
            + self.follow_gap_standstill_buffer_m
        )
        desired_gap_m = min(
            max(7.0, speed_gap_m),
            self.follow_distance_m + ego_speed_mps * 0.30,
        )
        if tactical_state in {"initiate_overtake", "continue_overtake"}:
            desired_gap_m = min(
                max(6.0, speed_gap_m * 0.88),
                max(self.follow_distance_m - 1.5, 8.5),
            )
        return max(6.0, float(desired_gap_m))

    def _apply_lane_change_launch_assist(
        self,
        control,
        ego_vehicle,
        target_waypoint,
        tactical_state,
        target_lane_id,
        current_lane_id,
        target_speed_mps,
        current_speed_mps,
        lane_change_side,
        turn_label,
    ):
        if tactical_state not in {"initiate_overtake", "return"}:
            return control
        if target_lane_id is None or current_lane_id is None or target_lane_id == current_lane_id:
            return control
        if tactical_state == "return" and current_speed_mps > target_speed_mps + 0.4:
            overspeed_mps = current_speed_mps - target_speed_mps
            brake = 0.0
            if overspeed_mps > 2.5:
                brake = min(max(float(control.brake), 0.04), 0.08)
            return carla.VehicleControl(
                throttle=0.0,
                steer=float(control.steer),
                brake=float(brake),
                hand_brake=False,
                reverse=False,
                manual_gear_shift=False,
            )

        steer_hint_side = lane_change_side if tactical_state == "return" else None
        steer_sign = self._steer_sign_toward_waypoint(
            ego_vehicle,
            target_waypoint,
            control.steer,
            desired_side=steer_hint_side,
        )
        min_steer = 0.095 if tactical_state == "return" else 0.17
        if current_speed_mps > 12.0:
            min_steer *= 0.78
        if current_speed_mps > 14.0:
            min_steer *= 0.74
        if turn_label == "gentle":
            min_steer *= 0.92
        elif turn_label == "medium":
            min_steer *= 0.82
        elif turn_label == "sharp":
            min_steer *= 0.72
        steer = control.steer
        if abs(steer) < min_steer or steer * steer_sign < min_steer * 0.70:
            steer = steer_sign * max(abs(steer), min_steer)

        launch_throttle = 0.10 if tactical_state == "return" else 0.20
        if current_speed_mps < self.launch_speed_floor_mps and target_speed_mps > 1.0:
            launch_throttle = max(launch_throttle, 0.26 if tactical_state == "initiate_overtake" else 0.16)
        if turn_label == "gentle":
            launch_throttle *= 0.94
        elif turn_label == "medium":
            launch_throttle *= 0.84
        elif turn_label == "sharp":
            launch_throttle *= 0.74

        return carla.VehicleControl(
            throttle=max(control.throttle, launch_throttle),
            steer=float(clamp(steer, -1.0, 1.0)),
            brake=0.0,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
        )

    def _apply_stuck_launch_boost(
        self,
        control,
        ego_vehicle,
        target_waypoint,
        tactical_state,
        target_speed_mps,
        current_speed_mps,
        current_lane_id,
        target_lane_id,
        lane_change_side,
        turn_label,
    ):
        lane_change_needed = (
            tactical_state in {"initiate_overtake", "return"}
            and current_lane_id is not None
            and target_lane_id is not None
            and current_lane_id != target_lane_id
        )
        if not lane_change_needed:
            self.stuck_ticks = 0
            return control

        safe_to_boost = target_speed_mps > 1.0
        if current_speed_mps < self.stuck_speed_threshold_mps and safe_to_boost:
            self.stuck_ticks += 1
        else:
            self.stuck_ticks = 0

        if self.stuck_ticks < self.stuck_ticks_before_boost:
            return control

        steer = control.steer
        if lane_change_needed:
            steer_hint_side = lane_change_side if tactical_state == "return" else None
            steer_sign = self._steer_sign_toward_waypoint(
                ego_vehicle,
                target_waypoint,
                control.steer,
                desired_side=steer_hint_side,
            )
            steer = 0.18 * steer_sign
            if tactical_state == "return":
                steer *= 0.62
            if turn_label == "medium":
                steer *= 0.82
            elif turn_label == "sharp":
                steer *= 0.68

        boost_throttle = 0.42
        if turn_label == "gentle":
            boost_throttle = 0.38
        elif turn_label == "medium":
            boost_throttle = 0.34
        elif turn_label == "sharp":
            boost_throttle = 0.28

        return carla.VehicleControl(
            throttle=boost_throttle,
            steer=float(clamp(steer, -1.0, 1.0)),
            brake=0.0,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
        )

    def _estimate_turn_label(self, lane_waypoint):
        if lane_waypoint is None:
            return "straight"

        base_yaw_rad = math.radians(lane_waypoint.transform.rotation.yaw)
        max_delta_deg = 0.0
        frontier = [lane_waypoint]
        for step_m in (8.0, 14.0, 20.0):
            next_frontier = []
            for waypoint in frontier:
                next_waypoints = waypoint.next(step_m)
                if next_waypoints:
                    next_frontier.append(next_waypoints[0])
            if not next_frontier:
                break
            for waypoint in next_frontier:
                yaw_rad = math.radians(waypoint.transform.rotation.yaw)
                delta_deg = abs(math.degrees(normalize_angle_rad(yaw_rad - base_yaw_rad)))
                max_delta_deg = max(max_delta_deg, delta_deg)
            frontier = next_frontier

        if max_delta_deg >= 26.0:
            return "sharp"
        if max_delta_deg >= 14.0:
            return "medium"
        if max_delta_deg >= 6.0:
            return "gentle"
        return "straight"

    def _steer_sign_toward_waypoint(self, ego_vehicle, target_waypoint, current_steer, desired_side=None):
        if desired_side == "left":
            return -1.0
        if desired_side == "right":
            return 1.0

        if abs(current_steer) > 0.05:
            return 1.0 if current_steer >= 0.0 else -1.0

        ego_transform = ego_vehicle.get_transform()
        ego_location = ego_transform.location
        target_location = target_waypoint.transform.location
        right_vector = ego_transform.get_right_vector()

        rel_x = target_location.x - ego_location.x
        rel_y = target_location.y - ego_location.y
        rel_z = target_location.z - ego_location.z
        lateral_projection = (
            rel_x * right_vector.x + rel_y * right_vector.y + rel_z * right_vector.z
        )
        return 1.0 if lateral_projection >= 0.0 else -1.0
