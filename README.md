# Vision-Based Autonomous Line Follower & Motion Tracking Robot

This project implements an autonomous line-following robot powered by a Raspberry Pi, combining computer vision (OpenCV, Picamera2), classical control systems (asymmetric PID, rate-limited steering), and visual motion tracking (Planar Visual Odometry via BEV and Direct Trigonometric projection). It also features a real-time web dashboard for telemetry, control, and trajectory visualization.

---

## 1. System Architecture Overview

```
                      [Raspberry Pi Camera (320x240)]
                                     │
                                     ▼
                        [Inverse Perspective Mapping]
                                     │
                        ┌────────────┴────────────┐
                        │                         │
                        ▼                         ▼
            [Line Detection Pipeline]   [Visual Odometry (VO)]
            - Adaptive Gaussian Thresh  - Mode 1: BEV Isometry
            - Multi-Band Line Start     - Mode 2: Trig Projection
            - Vector Search Circles     - Lucas-Kanade Flow
                        │               - RANSAC Rigid SE(2)
                        │               - Trajectory Integration
                        ▼                         │
               [LineController (PID)]             │
               - Pursuit + Lateral Error          │
               - Asymmetric Rate Limits           │
               - Lost-Line State Machine          │
                        │                         │
            ┌───────────┴───────────┐             │
            ▼                       ▼             ▼
     [Motor Hardware]        [Flask MJPEG Web Dashboard]
     Dual H-Bridge (PWM)     - Live Video Feed
     Left: GPIO 17, 27       - Live/Static Path Minimap
     Right: GPIO 23, 24      - Start/Stop & Config Controls
```

### Module Breakdown

| Module | Core Responsibility |
| :--- | :--- |
| [`line_detector_main.py`](line_detector_main.py) | Camera capture (`Picamera2`), Bird's-Eye View (BEV) warp, adaptive thresholding, multi-band line acquisition, and oriented vector tracking. |
| [`main.py`](main.py) | Main control loop, error metric computation, PID steering controller, lost-line recovery state machine, GPIO motor PWM output. |
| [`visual_odometry.py`](visual_odometry.py) | Planar visual odometry, Lucas-Kanade optical flow, RANSAC 2D rigid motion estimation, trigonometric ground projection, trajectory map generation. |
| [`webserver_main.py`](webserver_main.py) | Multi-threaded Flask web server, dual MJPEG streams (`/video_feed`, `/path_feed`), REST API for Start/Stop and configuration toggles. |

---

## 2. Line Detection Pipeline (`line_detector_main.py`)

### 2.1 Camera Initialization & Mounting Correction
The camera captures frames at \(320 \times 240\) resolution in `BGR888` format. Because the camera is physically mounted upside-down on the chassis, hardware flipping is applied during configuration:
```python
config["transform"] = Transform(hflip=True, vflip=True)
```

### 2.2 Bird's-Eye View (Inverse Perspective Mapping)
Standard forward-facing cameras suffer from perspective distortion: parallel lines converge toward the vanishing point, and distances along the vertical axis are non-linear. To rectify the ground plane:
- Four trapezoidal source points (`src_pts`) corresponding to a ground quadrangle are mapped to an orthographic rectangle (`dst_pts`).
- `cv2.getPerspectiveTransform(src_pts, dst_pts)` calculates the \(3 \times 3\) homography matrix \(M\).
- `cv2.warpPerspective(frame, M, (w, h))` generates a Bird's-Eye View (BEV) where 1 cm on the ground maps linearly to a fixed number of pixels across both \(X\) and \(Y\) axes.

### 2.3 Adaptive Gaussian Thresholding
Uneven illumination and shadows are handled using local adaptive thresholding rather than a fixed global threshold:
```python
gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
binary = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    blockSize=7, C=2
)
```
- `cv2.GaussianBlur` suppresses high-frequency sensor noise.
- `cv2.ADAPTIVE_THRESH_GAUSSIAN_C` computes a weighted mean over a \(7 \times 7\) neighborhood minus a constant \(C=2\).
- `cv2.THRESH_BINARY_INV` ensures the dark line becomes white (\(255\)) and the bright floor becomes black (\(0\)).

### 2.4 Multi-Band Line Start Detection (`find_line_start`)
A common issue in line following is identifying where the line enters the camera view, particularly during sharp turns where the line exits the bottom edge of the image:
1. The lower region of the BEV image is divided into `START_NUM_BANDS = 4` horizontal strips, each `START_BAND_HEIGHT = 15` pixels tall, scanning upwards from the bottom.
2. For each strip, `cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` identifies connected components.
3. For each contour, spatial moments are computed via `cv2.moments(c)`. Blobs smaller than `START_MIN_AREA = 30` pixels are rejected as noise.
4. The centroid coordinates are calculated:
   \[
c_x = \frac{M_{10}}{M_{00}}, \quad c_y = y_{top} + \frac{M_{01}}{M_{00}}
\]
5. **Hysteresis / Track Continuity**: If multiple blobs exist (e.g., at an intersection or branching path), the algorithm selects the blob whose centroid \(c_x\) is closest to `_last_start_x` (the previous frame's line position). This prevents the robot from jittering between multiple branches.

### 2.5 Oriented Vector Tracking (`oriented_vector_tracking`)
Once the start point \((x_0, y_0)\) is identified, the path of the line is traced iteratively using directional search circles:
1. The initial heading angle \(\theta\) is set pointing straight forward (\(-\pi/2\) radians in image coordinates).
2. At each step, a candidate center is projected forward by `step_dist = 20` pixels:
   \[
x_{next} = x_{curr} + \text{step\_dist} \cdot \cos(\theta)
\]
   \[
y_{next} = y_{curr} + \text{step\_dist} \cdot \sin(\theta)
\]
3. A circular Region of Interest (ROI) mask of `radius = 25` pixels is created at \((x_{next}, y_{next})\).
4. `cv2.bitwise_and` extracts the active line pixels inside this circle.
5. If the number of line pixels exceeds `minpix = 30`, the new centroid \((mean_x, mean_y)\) of the pixels within the circle is computed.
6. **Heading Slew Limiter**: The direction vector to the new centroid \((\Delta x, \Delta y)\) is computed. If the displacement exceeds `MIN_STEP_FOR_HEADING = 3.0` px, the heading update \(\Delta\theta\) is clamped to `MAX_TURN_PER_STEP = 35°`:
   \[
\Delta\theta = \text{clamp}(\text{angle\_diff}(\theta_{desired}, \theta_{curr}), -35^\circ, +35^\circ)
\]
7. The point is appended to `line_points`, and the process repeats up to `max_steps = 12` iterations.

---

## 3. Steering & Control Systems (`main.py`)

### 3.1 Error Calculation (`compute_error`)
Steering errors are derived from a normalized combination of **lookahead pursuit angle** and **lateral offset**:

\[
e = w_{pursuit} \cdot e_{pursuit} + w_{lateral} \cdot e_{lateral}
\]

Where (\(w_{pursuit} = 0.7\), \(w_{lateral} = 0.3\)):
- **Lateral Error (\(e_{lateral}\))**: The average \(x\)-position of the nearest 2 detected line points relative to the robot's center (\(W/2\)), normalized to \([-1.0, +1.0]\).
- **Pursuit Angle (\(e_{pursuit}\))**: The heading angle from the robot base \((W/2, H)\) to a lookahead point `LOOKAHEAD_INDEX = 3` along the line:
  \[
e_{pursuit} = \frac{\arctan2(x_{target} - x_{robot}, y_{robot} - y_{target})}{\pi / 2}
\]

This hybrid error prevents hunting (overshoot caused by tracking position alone) and compensates for line curvature well in advance.

### 3.2 Asymmetric Filtered PID Controller (`LineController`)
The PID algorithm converts the error into a differential wheel speed:
1. **Loop Timing (\(\Delta t\))**: Dynamically measured using `time.monotonic()`, clamped between \(0.005\) s and \(0.2\) s.
2. **Anti-Windup Integral**: 
   \[
I_k = \text{clamp}(I_{k-1} + e \cdot \Delta t, -1.0, +1.0)
\]
3. **Filtered Derivative**: Pure numerical differentiation amplifies high-frequency vision jitter. A first-order low-pass filter is applied:
   \[
D_{raw} = \frac{e_k - e_{k-1}}{\Delta t}
\]
   \[
D_{filtered} = \alpha \cdot D_{raw} + (1 - \alpha) \cdot D_{filtered, k-1} \quad (\alpha = 0.3)
\]
4. **PID Output**:
   \[
\text{desired\_diff} = K_p \cdot e + K_i \cdot I + K_d \cdot D_{filtered} \quad (K_p = 60.0, K_i = 0.0, K_d = 6.0)
\]
5. **Asymmetric Rate Limiting**: Mechanical steering inertia causes overshoot if steering decreases as slowly as it increases. An asymmetric slew rate limit is enforced:
   - When building steering away from zero: rate clamped by `DIFF_RISE_LIMIT = 8.0` units/frame.
   - When returning steering toward zero: rate clamped by `DIFF_FALL_LIMIT = 20.0` units/frame.

### 3.3 Lost-Line State Machine
When fewer than `MIN_VALID_POINTS = 2` are detected, the controller switches states:
1. **`HOLD`** (\(t \le 0.2\) s): Retains the previous steering command to glide through brief frame drops or lighting flickers.
2. **`SEARCH`** (\(0.2\text{ s} < t \le 3.0\) s): Pivots in place toward the side the line was last seen on (`last_side` retained with a deadband of \(0.1\)).
3. **`LOST - STOPPED`** (\(t > 3.0\) s): Safely cuts motor power to zero.

---

## 4. Visual Motion Tracking & Odometry (`visual_odometry.py`)

Visual Odometry (VO) estimates the robot's \((X, Y, \theta)\) trajectory purely from video. Two selectable projection modes are supported:

### 4.1 Mode 1: Bird's-Eye View (BEV) Tracking
1. The frame is rectified into the orthographic BEV plane.
2. On this plane, ground motion between two successive frames is an exact 2D rigid Euclidean isometry (\(SE(2)\)).
3. The motion matrix \(M\) is decomposed into pixel displacement and rotation angle.

### 4.2 Mode 2: Direct Trigonometric Projection (No Image Warping)
To avoid the computational cost of full-image perspective warping, points can be tracked directly on raw camera frames and projected to ground coordinates via pinhole trigonometry:
Given camera height \(h\), down-tilt pitch angle \(\alpha\), focal length \(f = \frac{W/2}{\tan(\text{FOV}/2)}\), and optical center \((c_u, c_v)\):
1. For any pixel \((u, v)\), the vertical and horizontal ray angles are:
   \[
\theta_y = \arctan\left(\frac{v - c_v}{f}\right), \quad \theta_x = \arctan\left(\frac{u - c_u}{f}\right)
\]
2. The total downward angle of the ray to the floor is \(\alpha_{total} = \alpha + \theta_y\).
3. Forward distance (\(Y_{cm}\)) and lateral distance (\(X_{cm}\)) are:
   \[
Y_{cm} = \frac{h}{\tan(\alpha + \theta_y)}, \quad X_{cm} = Y_{cm} \cdot \left(\frac{u - c_u}{f}\right)
\]

### 4.3 Feature Detection & Line Masking (`_create_floor_mask`)
Tracking features on a uniform black line leads to the **aperture problem** (motion along a straight edge is ambiguous). 
- The line is segmented using Gaussian blur and intensity thresholding.
- Contours are extracted: components with `area > 150` pixels (the actual line) are drawn onto a mask and dilated by a \(7 \times 7\) kernel.
- Small texture dots, speckles, and grain (area \(\le 150\) px) remain unmasked.
- Shi-Tomasi corners (`cv2.goodFeaturesToTrack`) are detected only on the textured floor background:
  - `maxCorners = 80`, `qualityLevel = 0.015`, `minDistance = 8.0` px.

### 4.4 Lucas-Kanade Optical Flow & RANSAC Alignment
1. Features are tracked from frame \(t-1\) to frame \(t\) using pyramidal Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`) with a \(25 \times 25\) window and 3 pyramid levels.
2. `cv2.estimateAffinePartial2D` with RANSAC computes the rigid transformation between point sets:
   \[
M = \begin{bmatrix} s \cos\phi & -s \sin\phi & t_x \\ s \sin\phi & s \cos\phi & t_y \end{bmatrix}
\]
   - Outliers and moving shadows are rejected (`ransacReprojThreshold = 2.0`).
   - Scale factor \(s\) is verified to remain within \([0.80, 1.25]\) (constant camera height constraint).

### 4.5 Wheel Axle Pivot Compensation
The camera is mounted at a distance \(L\) ahead of the wheel axle pivot \(C = (c_x, c_y)\). Turning in place causes the camera to sweep an arc. The translation at the axle is isolated via:
\[
T_{pivot} = T_{measured} - (I - R) \cdot C
\]

Local displacements are then integrated into the global world pose:
\[
\Delta X_{world} = \Delta x \cos(\theta) - \Delta y \sin(\theta)
\]
\[
\Delta Y_{world} = \Delta x \sin(\theta) + \Delta y \cos(\theta)
\]
\[
\theta_{world} = \theta_{world} + \Delta\theta
\]

---

## 5. Web Dashboard & Server (`webserver_main.py`)

A threaded Flask server runs on port 5000, streaming multipart JPEG frames and providing a dynamic UI.

### Web Endpoints

| Route | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Main control dashboard with live feeds and controls. |
| `/video_feed` | `GET` | Multipart MJPEG stream of the live camera view with detection overlays. |
| `/path_feed` | `GET` | Multipart MJPEG stream of the real-time 2D trajectory minimap. |
| `/path_map` | `GET` | Static JPEG snapshot of the completed trajectory map. |
| `/status` | `GET` | Returns JSON status: run state, tracking state, and geometry parameters. |
| `/start` | `POST` | Activates line following and begins trajectory recording. |
| `/stop` | `POST` | Stops motors and finalizes trajectory map. |
| `/config` | `POST` | Updates flags (`enable_tracking`, `show_live_path`, `show_tracked_points`, `use_trig_mode`) and camera geometry (`cam_height_cm`, `pitch_deg`, `fov_deg`). |

### Web Interface Features
- **Start / Stop Controls**: Green/red buttons trigger instant state changes.
- **Dynamic Settings Panel**: Toggle switches allow toggling tracking, live streaming, point overlays, and trigonometric mode on the fly.
- **Interactive Geometry Calibration**: Text fields allow tuning camera height, tilt pitch, and FOV with instant live updates.
- **Dual Display Cards**: Shows the live camera feed on the left card and the trajectory minimap (live stream or saved snapshot on stop) on the right card.

---

## 6. Configuration Quick Reference (`main.py`)

```python
# Master tracking toggle
ENABLE_TRACKING = True

# Tracking mode: True for Trigonometric (No BEV), False for standard BEV
USE_TRIG_MODE = False

# Physical camera parameters
CAMERA_HEIGHT_CM = 12.0   # Height from floor to lens
CAMERA_PITCH_DEG = 30.0   # Downward tilt angle (degrees from horizontal)
CAMERA_FOV_DEG = 62.2     # Horizontal field of view (Pi Cam v2 = 62.2°)

# Visualization preferences
SHOW_LIVE_PATH = True      # Stream path in real time vs show on stop
SHOW_TRACKED_POINTS = True # Show optical flow vectors on video feed

# Motor speed parameters
MAX_SPEED = 75            # Duty cycle limit (0-100)
MIN_WHEEL_SPEED = 0       # Floor limit for inner wheel during turns
```
