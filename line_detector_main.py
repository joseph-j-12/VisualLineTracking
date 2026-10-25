import math
import time

import cv2
import numpy as np
from libcamera import Transform
from picamera2 import Picamera2

FRAME_WIDTH = 320
FRAME_HEIGHT = 240

# ---------------------------------------------------------------------------
# Line-start search parameters
# ---------------------------------------------------------------------------

# The start of the line is searched in horizontal bands from the bottom of the
# BEV image upwards. If the bottom band is empty (sharp turn, line has left the
# bottom edge) the next band up is tried, and so on.
START_BAND_HEIGHT = 15
START_NUM_BANDS = 4
START_MIN_AREA = 30

# Tracking parameters
MAX_TURN_PER_STEP = math.radians(35)   # max heading change between two steps
MIN_STEP_FOR_HEADING = 3.0             # px; ignore heading update if the centroid barely moved

_camera = None

# X of the last detected line start. Used so that when several blobs are
# visible (junction, noise) we keep following the one we were already on.
_last_start_x = None


def find_line_start(binary_bev):
    """
    Find the start point (x, y) of the line near the bottom of the BEV image.

    Returns None if no line is found. (The old version returned a fake
    centre point, which produced a bogus 'line' that the controller then
    tried to follow.)
    """
    global _last_start_x

    h, w = binary_bev.shape
    reference_x = _last_start_x if _last_start_x is not None else w / 2

    for band in range(START_NUM_BANDS):
        y_bottom = h - band * START_BAND_HEIGHT
        y_top = max(0, y_bottom - START_BAND_HEIGHT)

        if y_bottom <= y_top:
            break

        strip = binary_bev[y_top:y_bottom, :]

        contours, _ = cv2.findContours(
            strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best = None
        best_dist = float("inf")

        for c in contours:
            M = cv2.moments(c)

            if M["m00"] < START_MIN_AREA:
                continue

            cx = M["m10"] / M["m00"]
            cy = y_top + M["m01"] / M["m00"]

            # Prefer the blob closest to where the line was last seen
            dist = abs(cx - reference_x)

            if dist < best_dist:
                best_dist = dist
                best = (cx, cy)

        if best is not None:
            _last_start_x = best[0]
            return best

    return None


def oriented_vector_tracking(binary_bev, step_dist=20, radius=25,
                             max_steps=12, minpix=30):
    """
    Trace the line by stepping along the local path direction.

    Returns:
        line_points:    [(x, y), ...] starting at the bottom of the image
        search_circles: [(x, y, r), ...] for visualisation

    Returns ([], []) when no line is found.
    """
    h, w = binary_bev.shape

    start = find_line_start(binary_bev)

    if start is None:
        return [], []

    curr_x, curr_y = float(start[0]), float(start[1])
    curr_theta = -math.pi / 2.0  # heading straight up the image

    line_points = [(int(curr_x), int(curr_y))]
    search_circles = []

    mask = np.zeros_like(binary_bev)

    for _ in range(max_steps):
        next_x = curr_x + step_dist * math.cos(curr_theta)
        next_y = curr_y + step_dist * math.sin(curr_theta)

        if next_x < 0 or next_x >= w or next_y < 0 or next_y >= h:
            break

        search_circles.append((int(next_x), int(next_y), radius))

        mask[:] = 0
        cv2.circle(mask, (int(next_x), int(next_y)), radius, 255, -1)

        roi = cv2.bitwise_and(binary_bev, binary_bev, mask=mask)
        nonzero = roi.nonzero()

        if len(nonzero[0]) <= minpix:
            break  # line ended or turned sharper than the search circle

        mean_y = float(np.mean(nonzero[0]))
        mean_x = float(np.mean(nonzero[1]))

        dx = mean_x - curr_x
        dy = mean_y - curr_y

        # Update heading, but limit how fast it may swing so that a stray
        # blob or a junction can't throw the trace sideways.
        if math.hypot(dx, dy) >= MIN_STEP_FOR_HEADING:
            desired_theta = math.atan2(dy, dx)

            delta = (desired_theta - curr_theta + math.pi) % (2 * math.pi) - math.pi
            delta = max(-MAX_TURN_PER_STEP, min(MAX_TURN_PER_STEP, delta))

            curr_theta += delta

        curr_x, curr_y = mean_x, mean_y
        line_points.append((int(curr_x), int(curr_y)))

    return line_points, search_circles


# ---------------------------------------------------------------------------
# Picamera2 + synchronous frame-processing interface
# ---------------------------------------------------------------------------

def initialize_camera():
    """Initialize the Pi camera. Call once from main.py."""
    global _camera

    _camera = Picamera2()

    config = _camera.create_video_configuration(
        main={
            "size": (FRAME_WIDTH, FRAME_HEIGHT),
            "format": "BGR888"
        }
    )

    # Camera is mounted upside down
    config["transform"] = Transform(hflip=True, vflip=True)

    _camera.configure(config)
    _camera.start()

    time.sleep(0.5)


def get_frame_and_points():
    """
    Capture and process ONE frame.

    Returns:
        frame:  processed BEV OpenCV BGR image
        points: detected line points [(x, y), ...] (empty if no line)
        errors: (e_near, e_far) in px, or (None, None)
    """
    if _camera is None:
        raise RuntimeError(
            "Camera is not initialized. Call initialize_camera() first."
        )

    frame = _camera.capture_array()

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    h, w, _ = frame.shape

    # Perspective warp (BEV)
    src_pts = np.float32([
        [w * 0.25, h * 0.25],
        [w * 0.75, h * 0.25],
        [w * 0.95, h * 0.95],
        [w * 0.05, h * 0.95]
    ])

    dst_pts = np.float32([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    bev = cv2.warpPerspective(frame, M, (w, h))

    # Thresholding
    gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        7,
        2
    )

    line_points, circles = oriented_vector_tracking(binary)

    # Visualization
    for (x, y, r) in circles:
        cv2.circle(bev, (x, y), r, (255, 255, 255), 1)

    for x, y in line_points:
        cv2.circle(bev, (x, y), 3, (0, 0, 255), -1)

    e_near = None
    e_far = None

    if len(line_points) > 1:
        e_near = line_points[0][0] - (w // 2)
        e_far = line_points[-1][0] - (w // 2)

        cv2.putText(bev, f"e_near: {e_near:+d}px", (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bev, f"e_far:  {e_far:+d}px", (5, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    return bev, line_points, (e_near, e_far)


def release_camera():
    """Release the Pi camera when main.py exits."""
    global _camera

    if _camera is not None:
        _camera.stop()
        _camera.close()
        _camera = None
