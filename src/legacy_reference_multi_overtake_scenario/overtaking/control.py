"""Simple PID-based control for the rule-based overtaking baseline."""

from __future__ import annotations

import math

from overtaking.state import speed_mps

try:
    import carla
except ImportError:  # pragma: no cover - depends on local CARLA install.
    carla = None


def clamp(value, lower, upper):
    """Clamp a numeric value into a closed interval."""

    return max(lower, min(value, upper))


def normalize_angle_rad(angle):
    """Wrap an angle in radians to the [-pi, pi] interval."""

    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class PIDController:
    """Tiny reusable PID controller with clamped output."""

    def __init__(self, kp, ki, kd, dt, output_limits=(-1.0, 1.0)):
        """Store PID gains, step time, and output limits."""

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.output_limits = output_limits
        self.integral = 0.0
        self.previous_error = 0.0

    def reset(self):
        """Reset the controller state between episodes."""

        self.integral = 0.0
        self.previous_error = 0.0

    def step(self, error):
        """Advance the PID controller by one fixed step."""

        self.integral += error * self.dt
        derivative = (error - self.previous_error) / self.dt if self.dt > 0.0 else 0.0
        self.previous_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return clamp(output, self.output_limits[0], self.output_limits[1])


class PIDVehicleController:
    """Small combined longitudinal and lateral PID controller."""

    def __init__(self, dt):
        """Create one PID loop for speed and one for steering."""

        self.dt = dt
        # The goal-driven Town04 runner needs lane changes that commit sooner
        # than the older tuning, but still remain smooth enough for long runs.
        self.speed_pid = PIDController(0.42, 0.03, 0.03, dt, output_limits=(-1.0, 1.0))
        self.steer_pid = PIDController(0.72, 0.00, 0.04, dt, output_limits=(-1.0, 1.0))
        self.previous_steer = 0.0
        self.max_steer_delta = 0.072
        self.lane_center_gain = 0.30
        self.last_heading_error_rad = 0.0
        self.last_cross_track_error_m = 0.0
        self.last_cross_track_correction_rad = 0.0
        self.last_raw_steer = 0.0
        self.last_smoothed_steer = 0.0

    def reset(self):
        """Reset both PID loops."""

        self.speed_pid.reset()
        self.steer_pid.reset()
        self.previous_steer = 0.0
        self.last_heading_error_rad = 0.0
        self.last_cross_track_error_m = 0.0
        self.last_cross_track_correction_rad = 0.0
        self.last_raw_steer = 0.0
        self.last_smoothed_steer = 0.0

    def _smooth_steer(self, raw_steer, turn_label="straight", execution_mode="lane_follow"):
        """Rate-limit steering so lane changes stay deliberate instead of twitchy."""

        max_delta = self.max_steer_delta
        if turn_label == "gentle":
            max_delta *= 0.86
        elif turn_label == "medium":
            max_delta *= 0.68
        elif turn_label == "sharp":
            max_delta *= 0.56
        if execution_mode == "lane_change":
            max_delta *= 0.82
        if execution_mode in {"merge_stabilizing", "return_merge_stabilizing"}:
            max_delta *= 0.48

        # In curves, tiny sign flips are usually controller chatter rather than
        # real directional intent. Preserve the current steering side briefly so
        # the vehicle settles instead of vibrating left/right after a merge.
        if (
            turn_label in {"medium", "sharp"}
            and abs(self.previous_steer) > 0.03
            and raw_steer * self.previous_steer < 0.0
        ):
            sign_flip_guard = 0.18 if execution_mode == "merge_stabilizing" else 0.14
            if abs(raw_steer) < sign_flip_guard:
                raw_steer = 0.55 * self.previous_steer

        steer_delta = clamp(
            raw_steer - self.previous_steer,
            -max_delta,
            max_delta,
        )
        smoothed_steer = clamp(self.previous_steer + steer_delta, -1.0, 1.0)
        self.previous_steer = smoothed_steer
        self.last_smoothed_steer = smoothed_steer
        return smoothed_steer

    def _cross_track_heading_correction(
        self,
        vehicle,
        target_waypoint,
        current_speed,
        turn_label="straight",
        execution_mode="lane_follow",
    ):
        """Return a small steering-angle correction that recenters the vehicle in-lane."""

        vehicle_location = vehicle.get_transform().location
        target_location = target_waypoint.transform.location
        target_right = target_waypoint.transform.get_right_vector()

        rel_x = vehicle_location.x - target_location.x
        rel_y = vehicle_location.y - target_location.y
        rel_z = vehicle_location.z - target_location.z
        cross_track_m = (
            rel_x * target_right.x + rel_y * target_right.y + rel_z * target_right.z
        )
        self.last_cross_track_error_m = cross_track_m
        center_deadband_m = 0.18
        if execution_mode == "return_merge_stabilizing":
            center_deadband_m = 0.045
        elif execution_mode == "merge_stabilizing":
            center_deadband_m = 0.10
        if execution_mode in {"lane_follow", "merge_stabilizing"} and abs(cross_track_m) < center_deadband_m:
            self.last_cross_track_correction_rad = 0.0
            return 0.0

        # Stanley-like lateral correction: the farther we drift from the lane
        # center, the stronger the steering request back toward it. Using speed
        # in the denominator keeps the correction gentle at higher speeds.
        lane_center_gain = self.lane_center_gain
        if turn_label == "gentle":
            lane_center_gain *= 0.92
        elif turn_label == "medium":
            lane_center_gain *= 0.78
        elif turn_label == "sharp":
            lane_center_gain *= 0.62
        if execution_mode == "return_merge_stabilizing":
            lane_center_gain *= 0.78
        elif execution_mode == "merge_stabilizing":
            lane_center_gain *= 0.58
        elif execution_mode == "lane_change":
            lane_center_gain *= 0.82

        correction = math.atan2(
            -lane_center_gain * cross_track_m,
            max(current_speed, 1.0),
        )
        self.last_cross_track_correction_rad = correction
        return correction

    def compute_control(
        self,
        vehicle,
        target_waypoint,
        target_speed_mps,
        turn_label="straight",
        execution_mode="lane_follow",
    ):
        """Compute one CARLA VehicleControl command toward a target waypoint."""

        if carla is None:
            raise RuntimeError("CARLA Python API is required to compute vehicle control.")

        target_speed_mps = max(0.0, target_speed_mps)
        current_speed = speed_mps(vehicle)
        speed_error = target_speed_mps - current_speed
        accel_command = self.speed_pid.step(speed_error)

        throttle = clamp(accel_command, 0.0, 0.75)
        brake = clamp(-accel_command, 0.0, 0.85)
        if brake > 0.05:
            throttle = 0.0

        vehicle_transform = vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        vehicle_yaw = math.radians(vehicle_transform.rotation.yaw)

        target_location = target_waypoint.transform.location
        heading_to_target = math.atan2(
            target_location.y - vehicle_location.y,
            target_location.x - vehicle_location.x,
        )
        heading_error = normalize_angle_rad(heading_to_target - vehicle_yaw)
        heading_error += self._cross_track_heading_correction(
            vehicle,
            target_waypoint,
            current_speed,
            turn_label=turn_label,
            execution_mode=execution_mode,
        )
        heading_limit = 0.42
        if execution_mode == "lane_change":
            heading_limit = 0.36
            if turn_label == "gentle":
                heading_limit = 0.33
            elif turn_label == "medium":
                heading_limit = 0.28
            elif turn_label == "sharp":
                heading_limit = 0.24
        if execution_mode == "lane_follow":
            if turn_label == "medium":
                heading_limit = 0.38
            elif turn_label == "sharp":
                heading_limit = 0.32
        if execution_mode == "return_merge_stabilizing":
            heading_limit = 0.18 if turn_label in {"medium", "sharp"} else 0.20
        elif execution_mode == "merge_stabilizing":
            heading_limit = 0.22 if turn_label in {"medium", "sharp"} else 0.25
        heading_error = clamp(heading_error, -heading_limit, heading_limit)
        self.last_heading_error_rad = heading_error
        raw_steer = self.steer_pid.step(heading_error)
        self.last_raw_steer = raw_steer
        steer = self._smooth_steer(
            raw_steer,
            turn_label=turn_label,
            execution_mode=execution_mode,
        )

        return carla.VehicleControl(
            throttle=float(throttle),
            steer=float(clamp(steer, -1.0, 1.0)),
            brake=float(brake),
            hand_brake=False,
            reverse=False,
        )
