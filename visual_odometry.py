"""
visual_odometry.py - Planar Visual Odometry for Line Follower Robot

Supports two tracking modes:
  1. BEV Mode (Inverse Perspective Mapping):
     Tracks motion on the warped top-down image grid.
  2. Trigonometric / Geometry Mode (No Image Warping):
     Directly uses the camera frame, tracking features with optical flow and projecting
     them to physical ground coordinates (cm) using camera height, down-tilt pitch,
     and Field-Of-View (FOV) trigonometry.
"""

import argparse
import math
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


class TrigonometricGroundProjector:
    """
    Directly converts image pixel coordinates (u, v) into physical ground coordinates (X_cm, Y_cm)
    using the camera's height, down-tilt angle, and field-of-view (FOV).
    """

    def __init__(
        self,
        cam_height_cm: float = 12.0,
        pitch_deg: float = 30.0,
        fov_deg: float = 62.2,
        width: int = 320,
        height: int = 240,
    ):
        self.cam_height_cm = float(cam_height_cm)
        self.pitch_deg = float(pitch_deg)
        self.alpha = math.radians(pitch_deg)
        self.fov_deg = float(fov_deg)
        self.w = width
        self.h = height
        self.cu = width / 2.0
        self.cv = height / 2.0

        # Focal length in pixels derived from horizontal FOV
        self.f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)

    def set_parameters(self, cam_height_cm: float, pitch_deg: float, fov_deg: float):
        self.cam_height_cm = float(cam_height_cm)
        self.pitch_deg = float(pitch_deg)
        self.alpha = math.radians(pitch_deg)
        self.fov_deg = float(fov_deg)
        self.f = (self.w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)

    def pixels_to_ground(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Projects array of (u, v) points to ground plane:
          X_cm: lateral distance from optical axis (+ = right)
          Y_cm: forward distance ahead of camera (+ = forward)
        """
        pts_arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        u = pts_arr[:, 0]
        v = pts_arr[:, 1]

        # Vertical angle relative to optical center
        theta_y = np.arctan((v - self.cv) / self.f)
        total_tilt = self.alpha + theta_y

        # Ray must point downwards towards the ground ahead (at least 2 degrees)
        valid = total_tilt > math.radians(2.0)

        y_fwd = np.zeros_like(v)
        x_lat = np.zeros_like(u)

        if np.any(valid):
            y_fwd[valid] = self.cam_height_cm / np.tan(total_tilt[valid])
            x_lat[valid] = y_fwd[valid] * ((u[valid] - self.cu) / self.f)

        ground_pts = np.column_stack([x_lat, y_fwd]).astype(np.float32)
        return ground_pts, valid


class VisualOdometry:
    """
    Planar Visual Odometry supporting both BEV-based and Direct Trigonometric projection modes.
    """

    def __init__(
        self,
        frame_width: int = 320,
        frame_height: int = 240,
        warp_bev: bool = True,
        use_trig_mode: bool = False,
        cam_height_cm: float = 12.0,
        pitch_deg: float = 30.0,
        fov_deg: float = 62.2,
        max_features: int = 80,
        min_features: int = 30,
        quality_level: float = 0.015,
        min_feature_dist: float = 8.0,
        top_crop_ratio: float = 0.15,
        pivot_y: Optional[float] = None,
        cm_per_pixel: Optional[float] = None,
    ):
        self.w = frame_width
        self.h = frame_height
        self.warp_bev = warp_bev
        self.use_trig_mode = use_trig_mode

        self.max_features = max_features
        self.min_features = min_features
        self.quality_level = quality_level
        self.min_feature_dist = min_feature_dist
        self.top_crop_y = int(self.h * top_crop_ratio)
        self.cm_per_pixel = cm_per_pixel

        # Trigonometric ground projector
        self.projector = TrigonometricGroundProjector(
            cam_height_cm=cam_height_cm,
            pitch_deg=pitch_deg,
            fov_deg=fov_deg,
            width=frame_width,
            height=frame_height,
        )

        # Pivot point (center of wheel axle) in coordinates
        self.pivot_x = self.w / 2.0
        self.pivot_y = float(frame_height) if pivot_y is None else float(pivot_y)

        # BEV Homography Matrix
        src_pts = np.float32([
            [self.w * 0.25, self.h * 0.25],
            [self.w * 0.75, self.h * 0.25],
            [self.w * 0.95, self.h * 0.95],
            [self.w * 0.05, self.h * 0.95],
        ])
        dst_pts = np.float32([
            [0, 0],
            [self.w, 0],
            [self.w, self.h],
            [0, self.h],
        ])
        self.M_bev = cv2.getPerspectiveTransform(src_pts, dst_pts)

        # State
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None  # (N, 1, 2) float32

        # Robot Pose in World Coordinates:
        # X: Forward initial direction
        # Y: Left initial direction
        # Theta: Heading in radians (0 = along +X, counter-clockwise positive)
        self.world_x = 0.0
        self.world_y = 0.0
        self.world_theta = 0.0
        self.total_distance = 0.0

        # Trajectory history: [(x, y, theta), ...]
        self.trajectory: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]

        # Diagnostic stats for current frame
        self.last_inliers_count = 0
        self.last_tracked_count = 0
        self.last_dx_robot = 0.0
        self.last_dy_robot = 0.0
        self.last_d_theta = 0.0

    def set_trig_mode(self, enabled: bool):
        """Toggle between BEV mode and Direct Trigonometric projection mode."""
        if self.use_trig_mode != enabled:
            self.use_trig_mode = enabled
            self.reset()

    def set_trig_parameters(self, cam_height_cm: float, pitch_deg: float, fov_deg: float):
        self.projector.set_parameters(cam_height_cm, pitch_deg, fov_deg)

    def reset(self):
        """Resets pose and feature tracker."""
        self.prev_gray = None
        self.prev_pts = None
        self.world_x = 0.0
        self.world_y = 0.0
        self.world_theta = 0.0
        self.total_distance = 0.0
        self.trajectory = [(0.0, 0.0, 0.0)]
        self.last_inliers_count = 0
        self.last_tracked_count = 0

    def _create_floor_mask(self, gray: np.ndarray, line_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Creates a tracking ROI mask:
          - Excludes distant top area.
          - Excludes image borders.
          - Excludes continuous line structures (area > 150 px).
        """
        mask = np.ones_like(gray, dtype=np.uint8) * 255

        # In trig mode, floor is mainly in the lower 70% of the raw view
        crop_top = int(self.h * 0.30) if self.use_trig_mode else self.top_crop_y
        mask[:crop_top, :] = 0

        # Ignore outer borders (8px margin)
        b = 8
        mask[:b, :] = 0
        mask[-b:, :] = 0
        mask[:, :b] = 0
        mask[:, -b:] = 0

        # Exclude line
        if line_mask is not None:
            dilated = cv2.dilate(line_mask, np.ones((7, 7), np.uint8))
            mask[dilated > 0] = 0
        else:
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)

            detected_line = np.zeros_like(thresh)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if cv2.contourArea(c) > 150:
                    cv2.drawContours(detected_line, [c], -1, 255, -1)

            dilated = cv2.dilate(detected_line, np.ones((7, 7), np.uint8))
            mask[dilated > 0] = 0

        return mask

    def _detect_features(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
        existing_pts: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Finds prominent texture points on the floor."""
        if existing_pts is not None and len(existing_pts) > 0:
            target_mask = mask.copy()
            for pt in existing_pts.reshape(-1, 2):
                cv2.circle(target_mask, (int(pt[0]), int(pt[1])), int(self.min_feature_dist), 0, -1)
        else:
            target_mask = mask

        new_pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_features,
            qualityLevel=self.quality_level,
            minDistance=self.min_feature_dist,
            mask=target_mask,
            blockSize=3,
        )

        if new_pts is None:
            return existing_pts if existing_pts is not None else np.empty((0, 1, 2), dtype=np.float32)

        if existing_pts is not None and len(existing_pts) > 0:
            combined = np.vstack([existing_pts, new_pts])
            return combined[:self.max_features].astype(np.float32)

        return new_pts.astype(np.float32)

    def update(
        self,
        frame: np.ndarray,
        line_binary_mask: Optional[np.ndarray] = None
    ) -> Tuple[float, float, float, dict]:
        """
        Process a new frame and update the estimated robot pose.

        Args:
            frame: Input camera frame.
            line_binary_mask: Optional binary mask where line=255.

        Returns:
            world_x: Current world X position.
            world_y: Current world Y position.
            world_theta: Current world heading (radians).
            debug_info: Dictionary containing tracking diagnostics and overlays.
        """
        # Prepare processing frame:
        # In trig mode: directly process the frame without warping
        # In BEV mode with warp_bev=True: warp to BEV
        if not self.use_trig_mode and self.warp_bev:
            if frame.shape[:2] != (self.h, self.w):
                resized = cv2.resize(frame, (self.w, self.h))
            else:
                resized = frame
            proc_frame = cv2.warpPerspective(resized, self.M_bev, (self.w, self.h))
        else:
            proc_frame = frame if frame.shape[:2] == (self.h, self.w) else cv2.resize(frame, (self.w, self.h))

        if len(proc_frame.shape) == 3:
            curr_gray = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = proc_frame.copy()

        floor_mask = self._create_floor_mask(curr_gray, line_binary_mask)

        # First frame initialization
        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < self.min_features:
            self.prev_pts = self._detect_features(curr_gray, floor_mask)
            self.prev_gray = curr_gray
            debug_info = {
                "frame": proc_frame,
                "inliers": 0,
                "tracked": len(self.prev_pts),
                "pts_prev": np.empty((0, 2)),
                "pts_curr": np.empty((0, 2)),
                "inlier_mask": np.empty((0,), dtype=bool),
                "dx": 0.0, "dy": 0.0, "d_theta": 0.0,
            }
            return self.world_x, self.world_y, self.world_theta, debug_info

        # 1. Sparse Optical Flow (Lucas-Kanade)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            curr_gray,
            self.prev_pts,
            None,
            winSize=(25, 25),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        valid_idx = (status.ravel() == 1)
        pts_prev_matched = self.prev_pts[valid_idx]
        pts_curr_matched = next_pts[valid_idx]

        self.last_tracked_count = len(pts_curr_matched)
        dx_robot = 0.0
        dy_robot = 0.0
        d_theta = 0.0
        inlier_mask = np.zeros(len(pts_curr_matched), dtype=bool)
        active_pts = np.empty((0, 1, 2), dtype=np.float32)

        # 2. Estimate 2D Rigid Motion
        if len(pts_curr_matched) >= 6:
            if self.use_trig_mode:
                # Project raw pixel coordinates to physical ground coordinates (cm)
                p0_cm, valid0 = self.projector.pixels_to_ground(pts_prev_matched)
                p1_cm, valid1 = self.projector.pixels_to_ground(pts_curr_matched)
                both_valid = valid0 & valid1

                if np.count_nonzero(both_valid) >= 6:
                    p0_fit = p0_cm[both_valid]
                    p1_fit = p1_cm[both_valid]

                    M, inliers = cv2.estimateAffinePartial2D(
                        p0_fit,
                        p1_fit,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=2.5,
                        maxIters=1000,
                    )

                    if M is not None and inliers is not None:
                        sub_inliers = inliers.ravel().astype(bool)
                        # Map back to full matched array for debug overlay
                        full_inliers = np.zeros(len(pts_curr_matched), dtype=bool)
                        valid_indices = np.where(both_valid)[0]
                        full_inliers[valid_indices[sub_inliers]] = True
                        inlier_mask = full_inliers
                        self.last_inliers_count = int(np.sum(sub_inliers))

                        if self.last_inliers_count >= 5:
                            active_pts = pts_curr_matched[inlier_mask]

                            # M decomposes floor motion in cm:
                            # Ground frame: X = lateral (+right), Y = forward (+ahead)
                            phi = math.atan2(M[1, 0], M[0, 0])
                            scale = math.hypot(M[0, 0], M[1, 0])
                            tx = M[0, 2]  # floor lateral shift (cm)
                            ty = M[1, 2]  # floor forward shift (cm)

                            if 0.75 <= scale <= 1.30:
                                # When robot drives forward, ground features shift backward (ty < 0)
                                dx_robot = ty
                                dy_robot = tx
                                d_theta = -phi

                                step_dist = math.hypot(dx_robot, dy_robot)
                                self.total_distance += step_dist

                                cos_th = math.cos(self.world_theta)
                                sin_th = math.sin(self.world_theta)

                                delta_world_x = dx_robot * cos_th - dy_robot * sin_th
                                delta_world_y = dx_robot * sin_th + dy_robot * cos_th

                                self.world_x += delta_world_x
                                self.world_y += delta_world_y
                                self.world_theta = (self.world_theta + d_theta + math.pi) % (2 * math.pi) - math.pi

                                self.trajectory.append((self.world_x, self.world_y, self.world_theta))

            else:
                # Standard BEV Mode
                M, inliers = cv2.estimateAffinePartial2D(
                    pts_prev_matched,
                    pts_curr_matched,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=2.0,
                    maxIters=1000,
                )

                if M is not None and inliers is not None:
                    inlier_mask = inliers.ravel().astype(bool)
                    num_inliers = int(np.sum(inlier_mask))
                    self.last_inliers_count = num_inliers

                    if num_inliers >= 5:
                        active_pts = pts_curr_matched[inlier_mask]

                        phi = math.atan2(M[1, 0], M[0, 0])
                        scale = math.hypot(M[0, 0], M[1, 0])
                        tx = M[0, 2]
                        ty = M[1, 2]

                        if 0.80 <= scale <= 1.25:
                            cos_phi = math.cos(phi)
                            sin_phi = math.sin(phi)
                            cx, cy = self.pivot_x, self.pivot_y

                            t_pivot_x = tx - ((1.0 - cos_phi) * cx + sin_phi * cy)
                            t_pivot_y = ty - (-sin_phi * cx + (1.0 - cos_phi) * cy)

                            dx_robot = t_pivot_y
                            dy_robot = t_pivot_x
                            d_theta = -phi

                            if self.cm_per_pixel is not None:
                                dx_robot *= self.cm_per_pixel
                                dy_robot *= self.cm_per_pixel

                            step_dist = math.hypot(dx_robot, dy_robot)
                            self.total_distance += step_dist

                            cos_th = math.cos(self.world_theta)
                            sin_th = math.sin(self.world_theta)

                            delta_world_x = dx_robot * cos_th - dy_robot * sin_th
                            delta_world_y = dx_robot * sin_th + dy_robot * cos_th

                            self.world_x += delta_world_x
                            self.world_y += delta_world_y
                            self.world_theta = (self.world_theta + d_theta + math.pi) % (2 * math.pi) - math.pi

                            self.trajectory.append((self.world_x, self.world_y, self.world_theta))

        self.last_dx_robot = dx_robot
        self.last_dy_robot = dy_robot
        self.last_d_theta = d_theta

        # 3. Re-seed features if active tracked count is below minimum
        if len(active_pts) < self.min_features:
            self.prev_pts = self._detect_features(curr_gray, floor_mask, active_pts)
        else:
            self.prev_pts = active_pts.astype(np.float32)

        self.prev_gray = curr_gray

        debug_info = {
            "frame": proc_frame,
            "inliers": self.last_inliers_count,
            "tracked": self.last_tracked_count,
            "pts_prev": pts_prev_matched.reshape(-1, 2) if len(pts_prev_matched) > 0 else np.empty((0, 2)),
            "pts_curr": pts_curr_matched.reshape(-1, 2) if len(pts_curr_matched) > 0 else np.empty((0, 2)),
            "inlier_mask": inlier_mask,
            "dx": dx_robot,
            "dy": dy_robot,
            "d_theta": d_theta,
            "trig_mode": self.use_trig_mode,
        }

        return self.world_x, self.world_y, self.world_theta, debug_info


# ---------------------------------------------------------------------------
# Visualization & Dashboard Utilities
# ---------------------------------------------------------------------------

def draw_trajectory_map(
    trajectory: List[Tuple[float, float, float]],
    current_pose: Tuple[float, float, float],
    canvas_size: Tuple[int, int] = (360, 360),
    margin: int = 35,
    unit_label: str = "px",
) -> np.ndarray:
    """Renders an auto-scaling 2D top-down minimap of the robot's traveled path."""
    cw, ch = canvas_size
    canvas = np.full((ch, cw, 3), 20, dtype=np.uint8)

    # Grid lines
    grid_spacing = 40
    for x in range(0, cw, grid_spacing):
        cv2.line(canvas, (x, 0), (x, ch), (35, 35, 35), 1)
    for y in range(0, ch, grid_spacing):
        cv2.line(canvas, (0, y), (cw, y), (35, 35, 35), 1)

    if not trajectory:
        return canvas

    xs = [p[0] for p in trajectory]
    ys = [p[1] for p in trajectory]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max(max_x - min_x, 10.0)
    span_y = max(max_y - min_y, 10.0)
    max_span = max(span_x, span_y)

    scale = (min(cw, ch) - 2 * margin) / max_span
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0

    def world_to_canvas(wx: float, wy: float) -> Tuple[int, int]:
        cx_pt = int(cw / 2.0 - (wy - center_y) * scale)
        cy_pt = int(ch / 2.0 - (wx - center_x) * scale)
        return cx_pt, cy_pt

    # Draw path polyline
    if len(trajectory) > 1:
        pts = [world_to_canvas(p[0], p[1]) for p in trajectory]
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (0, 220, 255), 2, cv2.LINE_AA)

    # Start point marker
    start_pt = world_to_canvas(trajectory[0][0], trajectory[0][1])
    cv2.circle(canvas, start_pt, 5, (0, 255, 0), -1)
    cv2.putText(canvas, "START", (start_pt[0] + 7, start_pt[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)

    # Current robot position and heading arrow
    curr_x, curr_y, curr_th = current_pose
    curr_pt = world_to_canvas(curr_x, curr_y)

    arrow_len = 16
    arrow_end_x = int(curr_pt[0] - arrow_len * math.sin(curr_th))
    arrow_end_y = int(curr_pt[1] - arrow_len * math.cos(curr_th))

    cv2.circle(canvas, curr_pt, 6, (0, 0, 255), -1)
    cv2.arrowedLine(canvas, curr_pt, (arrow_end_x, arrow_end_y), (0, 0, 255), 2, tipLength=0.35)

    cv2.putText(canvas, f"TRAJECTORY MAP ({unit_label})", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return canvas


def draw_debug_overlay(frame: np.ndarray, debug_info: dict) -> np.ndarray:
    """Draws tracked optical flow vectors and inliers on the camera frame."""
    vis = frame.copy()
    pts_prev = debug_info.get("pts_prev", np.empty((0, 2)))
    pts_curr = debug_info.get("pts_curr", np.empty((0, 2)))
    inlier_mask = debug_info.get("inlier_mask", np.empty((0,), dtype=bool))

    for i in range(len(pts_curr)):
        x0, y0 = int(pts_prev[i][0]), int(pts_prev[i][1])
        x1, y1 = int(pts_curr[i][0]), int(pts_curr[i][1])
        is_inlier = bool(inlier_mask[i]) if i < len(inlier_mask) else False

        if is_inlier:
            cv2.line(vis, (x0, y0), (x1, y1), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(vis, (x1, y1), 3, (0, 255, 0), -1)
        else:
            cv2.circle(vis, (x1, y1), 2, (0, 0, 220), -1)

    return vis
