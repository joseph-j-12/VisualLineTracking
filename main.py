import math
import threading
import time

import cv2
import RPi.GPIO as GPIO

from line_detector_main import (
    initialize_camera,
    get_frame_and_points,
    release_camera,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)
from visual_odometry import (
    VisualOdometry,
    draw_trajectory_map,
    draw_debug_overlay,
)
from webserver_main import (
    run_server,
    update_frame,
    update_path_map,
    is_robot_running,
    set_server_config,
    get_server_config,
)


# ---------------------------------------------------------------------------
# Tracking & Web Dashboard Configuration
# ---------------------------------------------------------------------------

# Master flag: Enable or disable motion tracking (Visual Odometry)
ENABLE_TRACKING = True

# True  -> Use direct trigonometric projection (No BEV image warping)
# False -> Use standard BEV (Bird's Eye View) planar tracking
USE_TRIG_MODE = False

# Camera physical geometry (used in Trigonometric Mode)
CAMERA_HEIGHT_CM = 12.0  # Camera height above the ground in cm
CAMERA_PITCH_DEG = 30.0  # Down-tilt angle from horizontal in degrees (0 = looking horizontal)
CAMERA_FOV_DEG = 62.2    # Camera horizontal FOV in degrees (e.g. 62.2 for Raspberry Pi Cam v2)

# True  -> Show path live in real-time on the webpage while running
# False -> Keep path hidden during run, display saved complete path on STOP
SHOW_LIVE_PATH = True

# True  -> Draw optical flow tracked points/vectors on the live video stream
# False -> Keep live video stream clean (only line follower overlays)
SHOW_TRACKED_POINTS = True


# ---------------------------------------------------------------------------
# Speed parameters
# ---------------------------------------------------------------------------

# Max speed of either wheel (0-100 duty cycle)
MAX_SPEED = 75

# Slowest the inner wheel may go while line-following.
#   0   -> inner wheel can stop but never reverse
#  <0   -> inner wheel may reverse for very sharp turns (e.g. -15)
MIN_WHEEL_SPEED = 0

# Largest left/right difference. Derived so the full range is actually usable
# (the old fixed value of 50 was larger than MAX_SPEED, so 40-50 did nothing).
MAX_SPEED_DIFFERENCE = MAX_SPEED - MIN_WHEEL_SPEED


# ---------------------------------------------------------------------------
# Error calculation
# ---------------------------------------------------------------------------

# Which detected point is the "target" the robot steers toward
# (0 = point at the bottom of the image). Larger = smoother but slower to react.
LOOKAHEAD_INDEX = 3

# How many of the first points are averaged for the lateral offset
NEAR_POINTS = 2

# Error = PURSUIT_WEIGHT * pursuit_angle + LATERAL_WEIGHT * lateral_offset
# Both terms are normalised to roughly -1..+1 so mixing them makes sense.
PURSUIT_WEIGHT = 0.7
LATERAL_WEIGHT = 0.3

# Need at least this many points to trust a detection
MIN_VALID_POINTS = 2


# ---------------------------------------------------------------------------
# PID parameters (error is normalised, so gains are in "speed units per 1.0 error")
# ---------------------------------------------------------------------------

KP = 60.0
KI = 0.0
KD = 6.0

INTEGRAL_LIMIT = 1.0

# 0..1, lower = smoother derivative (less noise spikes)
DERIVATIVE_FILTER = 0.3

# Steering rate limits (speed units per control frame).
# Steering is allowed to build up slowly but to come back toward zero quickly,
# which removes most of the overshoot caused by rate-limit lag.
DIFF_RISE_LIMIT = 8.0
DIFF_FALL_LIMIT = 20.0


# ---------------------------------------------------------------------------
# Lost-line recovery parameters
# ---------------------------------------------------------------------------

# Keep the last steering command for this long after losing the line
# (covers single dropped frames)
LOST_HOLD_TIME = 0.2

# After that, pivot toward the side the line was last seen on
SEARCH_SPEED = 40

# Give up and stop after this long without a line
SEARCH_TIMEOUT = 3.0

# Errors smaller than this don't update the "last seen side"
SIDE_DEADBAND = 0.1


# ---------------------------------------------------------------------------
# Error from line points
# ---------------------------------------------------------------------------

def compute_error(points):
    """
    Returns a normalised steering error (+ = line is to the right).

    Instead of averaging position and direction separately (they can cancel
    each other out), this uses:

      pursuit angle: angle from the robot (bottom centre of the image) to a
                     look-ahead point on the line. This already captures
                     both where the line is and where it is going.
      lateral:       small extra term for the offset of the nearest points.
    """
    n = len(points)

    robot_x = FRAME_WIDTH / 2
    robot_y = FRAME_HEIGHT
    half_width = FRAME_WIDTH / 2

    near = points[:min(NEAR_POINTS, n)]
    near_x = sum(p[0] for p in near) / len(near)
    lateral = max(-1.0, min(1.0, (near_x - robot_x) / half_width))

    target_x, target_y = points[min(LOOKAHEAD_INDEX, n - 1)]
    forward = max(robot_y - target_y, 1.0)
    pursuit = math.atan2(target_x - robot_x, forward) / (math.pi / 2)

    return PURSUIT_WEIGHT * pursuit + LATERAL_WEIGHT * lateral


def wheels_from_difference(diff):
    """Positive diff = turn right (right wheel slower)."""
    if diff >= 0:
        left = MAX_SPEED
        right = MAX_SPEED - diff
    else:
        left = MAX_SPEED + diff
        right = MAX_SPEED

    left = max(MIN_WHEEL_SPEED, min(MAX_SPEED, left))
    right = max(MIN_WHEEL_SPEED, min(MAX_SPEED, right))
    return left, right


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class LineController:
    def __init__(self):
        self.speed_diff = 0.0
        self.last_seen_time = None
        self.last_side = 1          # +1 = right, -1 = left
        self.searching = False
        self._reset_pid()

    def _reset_pid(self):
        self.prev_error = None
        self.prev_time = None
        self.integral = 0.0
        self.filtered_derivative = 0.0

    # -------------------------------------------------------------------
    def update(self, points):
        """Returns (left_speed, right_speed, error, state_text)."""
        now = time.monotonic()

        if len(points) >= MIN_VALID_POINTS:
            return self._track(points, now)

        return self._lost(now)

    # -------------------------------------------------------------------
    def _track(self, points, now):
        # Coming back from a search: start steering from neutral
        if self.searching:
            self.speed_diff = 0.0
            self.searching = False

        error = compute_error(points)

        # Time step
        if self.prev_time is None:
            dt = 1.0 / 30.0
        else:
            dt = max(0.005, min(0.2, now - self.prev_time))
        self.prev_time = now

        # Integral with anti-windup
        self.integral += error * dt
        self.integral = max(-INTEGRAL_LIMIT, min(INTEGRAL_LIMIT, self.integral))

        # Filtered derivative (zero on the first frame after (re)acquiring)
        if self.prev_error is None:
            raw_derivative = 0.0
        else:
            raw_derivative = (error - self.prev_error) / dt
        self.prev_error = error

        self.filtered_derivative = (
            DERIVATIVE_FILTER * raw_derivative
            + (1.0 - DERIVATIVE_FILTER) * self.filtered_derivative
        )

        desired = KP * error + KI * self.integral + KD * self.filtered_derivative
        desired = max(-MAX_SPEED_DIFFERENCE, min(MAX_SPEED_DIFFERENCE, desired))

        # Asymmetric rate limit: slow to build steering, fast to remove it
        change = desired - self.speed_diff

        if self.speed_diff * change < 0:
            limit = DIFF_FALL_LIMIT   # moving toward / through zero
        else:
            limit = DIFF_RISE_LIMIT   # moving away from zero

        change = max(-limit, min(limit, change))
        self.speed_diff += change

        # Remember which side the line was on
        if abs(error) > SIDE_DEADBAND:
            self.last_side = 1 if error > 0 else -1

        self.last_seen_time = now

        left, right = wheels_from_difference(self.speed_diff)
        return left, right, error, "TRACK"

    # -------------------------------------------------------------------
    def _lost(self, now):
        self._reset_pid()

        # Never saw a line yet -> stay still
        if self.last_seen_time is None:
            return 0.0, 0.0, None, "NO LINE"

        elapsed = now - self.last_seen_time

        # 1. Brief dropout: keep doing what we were doing
        if elapsed <= LOST_HOLD_TIME:
            left, right = wheels_from_difference(self.speed_diff)
            return left, right, None, "HOLD"

        # 2. Pivot toward the side the line was last seen on
        if elapsed <= SEARCH_TIMEOUT:
            self.searching = True

            if self.last_side > 0:
                return SEARCH_SPEED, -SEARCH_SPEED, None, "SEARCH RIGHT"
            return -SEARCH_SPEED, SEARCH_SPEED, None, "SEARCH LEFT"

        # 3. Give up
        self.searching = False
        return 0.0, 0.0, None, "LOST - STOPPED"


# ---------------------------------------------------------------------------
# Motor driver
# ---------------------------------------------------------------------------

LEFT_IN1 = 17
LEFT_IN2 = 27

RIGHT_IN1 = 23
RIGHT_IN2 = 24

PWM_FREQ = 1000  # 1 kHz

GPIO.setmode(GPIO.BCM)

GPIO.setup(LEFT_IN1, GPIO.OUT)
GPIO.setup(LEFT_IN2, GPIO.OUT)
GPIO.setup(RIGHT_IN1, GPIO.OUT)
GPIO.setup(RIGHT_IN2, GPIO.OUT)

left_pwm1 = GPIO.PWM(LEFT_IN1, PWM_FREQ)
left_pwm2 = GPIO.PWM(LEFT_IN2, PWM_FREQ)

right_pwm1 = GPIO.PWM(RIGHT_IN1, PWM_FREQ)
right_pwm2 = GPIO.PWM(RIGHT_IN2, PWM_FREQ)

left_pwm1.start(0)
left_pwm2.start(0)
right_pwm1.start(0)
right_pwm2.start(0)


def set_motor(pwm_forward, pwm_reverse, speed):
    """+100 = full forward, 0 = stop, -100 = full reverse."""
    speed = max(-100, min(100, speed))

    if speed > 0:
        pwm_reverse.ChangeDutyCycle(0)
        pwm_forward.ChangeDutyCycle(speed)
    elif speed < 0:
        pwm_forward.ChangeDutyCycle(0)
        pwm_reverse.ChangeDutyCycle(-speed)
    else:
        pwm_forward.ChangeDutyCycle(0)
        pwm_reverse.ChangeDutyCycle(0)


def set_motors(left_speed, right_speed):
    set_motor(left_pwm1, left_pwm2, left_speed)
    set_motor(right_pwm1, right_pwm2, right_speed)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    initialize_camera()

    # Inform the webserver of the tracking and display settings
    set_server_config(
        enable_tracking=ENABLE_TRACKING,
        show_live_path=SHOW_LIVE_PATH,
        show_tracked_points=SHOW_TRACKED_POINTS,
        use_trig_mode=USE_TRIG_MODE,
        cam_height_cm=CAMERA_HEIGHT_CM,
        pitch_deg=CAMERA_PITCH_DEG,
        fov_deg=CAMERA_FOV_DEG,
    )

    web_thread = threading.Thread(
        target=run_server,
        daemon=True,
        name="webserver"
    )
    web_thread.start()

    controller = LineController()
    vo = VisualOdometry(
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
        warp_bev=False,
        use_trig_mode=USE_TRIG_MODE,
        cam_height_cm=CAMERA_HEIGHT_CM,
        pitch_deg=CAMERA_PITCH_DEG,
        fov_deg=CAMERA_FOV_DEG,
    )

    # Pre-render initial map if live path view is enabled
    if ENABLE_TRACKING and SHOW_LIVE_PATH:
        update_path_map(draw_trajectory_map(vo.trajectory, (0.0, 0.0, 0.0)))

    print("Line follower started.")
    print("Debug stream & dashboard: http://<PI-IP>:5000")
    print(f"Initial: Tracking={ENABLE_TRACKING} | Live Path={SHOW_LIVE_PATH} | Overlay Points={SHOW_TRACKED_POINTS}")

    was_running = False

    try:
        while True:
            # 1. Camera + vision + live configuration sync
            frame, points, _ = get_frame_and_points()
            running = is_robot_running()
            cfg = get_server_config()
            tracking_enabled = cfg.get("enable_tracking", ENABLE_TRACKING)
            live_path_enabled = cfg.get("show_live_path", SHOW_LIVE_PATH)
            show_points_enabled = cfg.get("show_tracked_points", SHOW_TRACKED_POINTS)
            use_trig = cfg.get("use_trig_mode", USE_TRIG_MODE)

            # Sync dynamic geometry and mode
            vo.set_trig_mode(use_trig)
            vo.set_trig_parameters(
                cfg.get("cam_height_cm", CAMERA_HEIGHT_CM),
                cfg.get("pitch_deg", CAMERA_PITCH_DEG),
                cfg.get("fov_deg", CAMERA_FOV_DEG),
            )
            unit_label = "cm" if use_trig else "px"

            # Handle start/stop run state transitions
            if running and not was_running:
                print(">> RUN STARTED")
                if tracking_enabled:
                    vo.reset()
                    if live_path_enabled:
                        update_path_map(draw_trajectory_map(vo.trajectory, (0.0, 0.0, 0.0), unit_label=unit_label))
                    else:
                        update_path_map(None)
                was_running = True
            elif not running and was_running:
                print(">> RUN STOPPED")
                if tracking_enabled:
                    final_map = draw_trajectory_map(vo.trajectory, (vo.world_x, vo.world_y, vo.world_theta), unit_label=unit_label)
                    update_path_map(final_map)
                was_running = False

            # 2. Control, Drive & Tracking
            if running:
                left_speed, right_speed, error, state = controller.update(points)
                set_motors(left_speed, right_speed)

                if tracking_enabled:
                    curr_x, curr_y, curr_th, debug_info = vo.update(frame)

                    if show_points_enabled:
                        frame = draw_debug_overlay(frame, debug_info)

                    if live_path_enabled:
                        map_img = draw_trajectory_map(vo.trajectory, (curr_x, curr_y, curr_th), unit_label=unit_label)
                        update_path_map(map_img)
            else:
                controller._reset_pid()
                left_speed, right_speed, error, state = 0.0, 0.0, None, "STANDBY"
                set_motors(0, 0)

            # 3. Debug overlay + stream
            cv2.putText(
                frame, state, (5, FRAME_HEIGHT - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if running else (0, 165, 255), 1, cv2.LINE_AA
            )
            update_frame(frame)

            err_text = f"{error:+.2f}" if error is not None else "  -  "
            tracking_info = ""
            if tracking_enabled and running:
                tracking_info = f" | pose=({vo.world_x:+.1f},{vo.world_y:+.1f},{math.degrees(vo.world_theta):+.0f}deg)"

            print(
                f"{state:<14} | points={len(points):2d} | "
                f"err={err_text} | L={left_speed:5.1f} | R={right_speed:5.1f}{tracking_info}"
            )

    except KeyboardInterrupt:
        print("\nStopping line follower...")

    finally:
        set_motors(0, 0)
        release_camera()

        left_pwm1.stop()
        left_pwm2.stop()
        right_pwm1.stop()
        right_pwm2.stop()
        GPIO.cleanup()


if __name__ == "__main__":
    main()
