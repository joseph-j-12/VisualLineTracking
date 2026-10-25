from flask import Flask, Response, jsonify, request, render_template_string
import cv2
import time
import threading


app = Flask(__name__)

# Locks & State
_frame_lock = threading.Lock()
_latest_frame = None

_path_lock = threading.Lock()
_latest_path_map = None

_state_lock = threading.Lock()
_is_running = False

_config_lock = threading.Lock()
_config = {
    "enable_tracking": True,
    "show_live_path": True,
    "show_tracked_points": True,
    "use_trig_mode": False,
    "cam_height_cm": 12.0,
    "pitch_deg": 30.0,
    "fov_deg": 62.2,
}


def set_server_config(
    enable_tracking: bool,
    show_live_path: bool,
    show_tracked_points: bool,
    use_trig_mode: bool = False,
    cam_height_cm: float = 12.0,
    pitch_deg: float = 30.0,
    fov_deg: float = 62.2,
):
    """Update configuration flags for display and sync with main loop."""
    global _config
    with _config_lock:
        _config["enable_tracking"] = bool(enable_tracking)
        _config["show_live_path"] = bool(show_live_path)
        _config["show_tracked_points"] = bool(show_tracked_points)
        _config["use_trig_mode"] = bool(use_trig_mode)
        _config["cam_height_cm"] = float(cam_height_cm)
        _config["pitch_deg"] = float(pitch_deg)
        _config["fov_deg"] = float(fov_deg)


def get_server_config():
    """Retrieve current configuration flags."""
    with _config_lock:
        return _config.copy()


def update_frame(frame):
    """Receive the latest processed camera frame from main.py."""
    global _latest_frame
    with _frame_lock:
        _latest_frame = frame.copy()


def get_frame():
    """Return a copy of the latest camera frame."""
    with _frame_lock:
        if _latest_frame is None:
            return None
        return _latest_frame.copy()


def is_robot_running():
    """Check if the robot should be driving."""
    with _state_lock:
        return _is_running


def set_robot_running(running: bool):
    """Set running state."""
    global _is_running
    with _state_lock:
        _is_running = running


def update_path_map(map_img):
    """Store the latest trajectory map image."""
    global _latest_path_map
    with _path_lock:
        _latest_path_map = map_img.copy() if map_img is not None else None


def get_path_map():
    """Retrieve a copy of the latest trajectory map image."""
    with _path_lock:
        if _latest_path_map is None:
            return None
        return _latest_path_map.copy()


def generate_frames():
    """Streams live camera frames."""
    while True:
        frame = get_frame()

        if frame is None:
            time.sleep(0.015)
            continue

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() +
            b"\r\n"
        )

        time.sleep(0.015)


def generate_path_frames():
    """Streams live path map frames when SHOW_LIVE_PATH is enabled."""
    while True:
        frame = get_path_map()

        if frame is None:
            time.sleep(0.03)
            continue

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() +
            b"\r\n"
        )

        time.sleep(0.03)


@app.route("/")
def index():
    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Line Follower Robot</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {
                margin: 0;
                padding: 15px;
                background: #121318;
                color: #e5e7eb;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                text-align: center;
            }
            h1 {
                margin: 8px 0 14px;
                font-size: 1.6rem;
                font-weight: 600;
                letter-spacing: 0.5px;
            }
            .badges-container {
                display: flex;
                justify-content: center;
                gap: 10px;
                flex-wrap: wrap;
                margin-bottom: 12px;
            }
            .status-badge {
                display: inline-block;
                padding: 6px 14px;
                border-radius: 20px;
                font-size: 0.82rem;
                font-weight: bold;
                letter-spacing: 0.5px;
            }
            .status-running {
                background: #064e3b;
                color: #34d399;
                border: 1px solid #059669;
            }
            .status-stopped {
                background: #451a1a;
                color: #f87171;
                border: 1px solid #dc2626;
            }
            .info-badge {
                background: #1f2937;
                color: #93c5fd;
                border: 1px solid #374151;
            }
            .controls {
                display: flex;
                justify-content: center;
                gap: 16px;
                margin: 10px 0 16px;
            }
            .btn {
                padding: 12px 32px;
                font-size: 1.05rem;
                font-weight: bold;
                border: none;
                border-radius: 6px;
                cursor: pointer;
                transition: background-color 0.15s, transform 0.05s;
            }
            .btn:active {
                transform: scale(0.97);
            }
            .btn-start {
                background: #10b981;
                color: #ffffff;
            }
            .btn-start:hover {
                background: #059669;
            }
            .btn-stop {
                background: #ef4444;
                color: #ffffff;
            }
            .btn-stop:hover {
                background: #dc2626;
            }

            /* Settings Panel */
            .settings-panel {
                background: #1a1b23;
                border: 1px solid #2d2f3d;
                border-radius: 8px;
                max-width: 840px;
                margin: 0 auto 20px;
                padding: 14px 18px;
                display: flex;
                flex-direction: column;
                gap: 14px;
            }
            .toggles-row {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-around;
                align-items: center;
                gap: 14px;
            }
            .params-row {
                display: flex;
                flex-wrap: wrap;
                justify-content: center;
                gap: 15px;
                padding-top: 10px;
                border-top: 1px solid #2d2f3d;
                align-items: center;
                font-size: 0.85rem;
            }
            .param-item {
                display: flex;
                align-items: center;
                gap: 6px;
                color: #9ca3af;
            }
            .param-input {
                background: #111217;
                border: 1px solid #374151;
                color: #e5e7eb;
                padding: 5px 8px;
                border-radius: 4px;
                width: 65px;
                text-align: center;
                font-size: 0.88rem;
            }
            .param-input:focus {
                outline: none;
                border-color: #3b82f6;
                background: #181924;
            }
            .btn-save-params {
                background: #2563eb;
                color: white;
                border: none;
                padding: 6px 14px;
                border-radius: 4px;
                cursor: pointer;
                font-size: 0.82rem;
                font-weight: 600;
                transition: background-color 0.15s;
            }
            .btn-save-params:hover {
                background: #1d4ed8;
            }

            .toggle-item {
                display: flex;
                align-items: center;
                gap: 10px;
                font-size: 0.88rem;
                font-weight: 500;
                color: #d1d5db;
                cursor: pointer;
            }
            .switch {
                position: relative;
                display: inline-block;
                width: 44px;
                height: 24px;
                flex-shrink: 0;
            }
            .switch input {
                opacity: 0;
                width: 0;
                height: 0;
            }
            .slider {
                position: absolute;
                cursor: pointer;
                top: 0; left: 0; right: 0; bottom: 0;
                background-color: #374151;
                transition: .25s;
                border-radius: 24px;
            }
            .slider:before {
                position: absolute;
                content: "";
                height: 18px;
                width: 18px;
                left: 3px;
                bottom: 3px;
                background-color: white;
                transition: .25s;
                border-radius: 50%;
            }
            input:checked + .slider {
                background-color: #3b82f6;
            }
            input:checked + .slider:before {
                transform: translateX(20px);
            }

            .grid-container {
                display: flex;
                flex-wrap: wrap;
                justify-content: center;
                gap: 20px;
                max-width: 1200px;
                margin: 0 auto;
            }
            .card {
                background: #1c1d24;
                border-radius: 10px;
                padding: 14px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4);
                flex: 1 1 420px;
                max-width: 540px;
            }
            .card h2 {
                font-size: 1.05rem;
                margin: 4px 0 12px;
                color: #c7d2fe;
            }
            .preview-img {
                width: 100%;
                height: auto;
                max-height: 380px;
                object-fit: contain;
                border-radius: 6px;
                background: #000;
                border: 1px solid #333;
                display: block;
            }
            .placeholder {
                display: flex;
                align-items: center;
                justify-content: center;
                height: 280px;
                background: #111217;
                border-radius: 6px;
                color: #9ca3af;
                font-size: 0.95rem;
                border: 1px dashed #374151;
                padding: 15px;
                box-sizing: border-box;
            }
        </style>
    </head>
    <body>
        <h1>Line Follower Robot Dashboard</h1>

        <div class="badges-container">
            <span id="statusBadge" class="status-badge status-stopped">STOPPED</span>
            <span id="trackingBadge" class="status-badge info-badge">TRACKING: ON</span>
            <span id="modeBadge" class="status-badge info-badge">MODE: BEV</span>
            <span id="displayBadge" class="status-badge info-badge">PATH: LIVE</span>
        </div>

        <div class="controls">
            <button class="btn btn-start" onclick="sendCommand('start')">START</button>
            <button class="btn btn-stop" onclick="sendCommand('stop')">STOP</button>
        </div>

        <!-- Configuration Toggle Panel -->
        <div class="settings-panel">
            <div class="toggles-row">
                <label class="toggle-item">
                    <div class="switch">
                        <input type="checkbox" id="toggleTracking" onchange="toggleOption('enable_tracking', this.checked)">
                        <span class="slider"></span>
                    </div>
                    <span>Enable Tracking</span>
                </label>

                <label class="toggle-item">
                    <div class="switch">
                        <input type="checkbox" id="toggleTrig" onchange="toggleOption('use_trig_mode', this.checked)">
                        <span class="slider"></span>
                    </div>
                    <span>Trig Mode (No BEV)</span>
                </label>

                <label class="toggle-item">
                    <div class="switch">
                        <input type="checkbox" id="toggleLivePath" onchange="toggleOption('show_live_path', this.checked)">
                        <span class="slider"></span>
                    </div>
                    <span>Show Live Path</span>
                </label>

                <label class="toggle-item">
                    <div class="switch">
                        <input type="checkbox" id="togglePoints" onchange="toggleOption('show_tracked_points', this.checked)">
                        <span class="slider"></span>
                    </div>
                    <span>Overlay Points</span>
                </label>
            </div>

            <div class="params-row" id="trigParamsRow">
                <div class="param-item">
                    <span>Height:</span>
                    <input type="number" id="paramHeight" class="param-input" step="0.5" value="12.0"> cm
                </div>
                <div class="param-item">
                    <span>Pitch (Down):</span>
                    <input type="number" id="paramPitch" class="param-input" step="1.0" value="30.0"> &deg;
                </div>
                <div class="param-item">
                    <span>FOV:</span>
                    <input type="number" id="paramFov" class="param-input" step="0.5" value="62.2"> &deg;
                </div>
                <button class="btn-save-params" id="btnSaveParams" onclick="saveTrigParams()">Update Geometry</button>
            </div>
        </div>

        <div class="grid-container">
            <div class="card">
                <h2>Live Camera Feed</h2>
                <img class="preview-img" src="/video_feed" alt="Camera Feed">
            </div>

            <div class="card">
                <h2 id="pathCardTitle">Path Trajectory</h2>
                <div id="mapWrapper">
                    <img id="pathImg" class="preview-img" style="display:none;" alt="Path Map"
                         onload="document.getElementById('mapPlaceholder').style.display='none'; this.style.display='block';"
                         onerror="this.style.display='none'; document.getElementById('mapPlaceholder').style.display='flex';">
                    <div id="mapPlaceholder" class="placeholder">
                        Path will appear here when tracking starts or stops
                    </div>
                </div>
            </div>
        </div>

        <script>
            let currentPathMode = '';
            let hasLoadedConfig = false;

            // Track input focus so background polling never overwrites user while typing
            const paramInputs = [
                document.getElementById('paramHeight'),
                document.getElementById('paramPitch'),
                document.getElementById('paramFov')
            ];
            let isAnyInputFocused = false;
            paramInputs.forEach(el => {
                el.addEventListener('focus', () => { isAnyInputFocused = true; });
                el.addEventListener('blur', () => { isAnyInputFocused = false; });
            });

            async function updateStatus() {
                try {
                    const res = await fetch('/status');
                    const data = await res.json();

                    // 1. Status badge
                    const badge = document.getElementById('statusBadge');
                    if (data.running) {
                        badge.className = 'status-badge status-running';
                        badge.innerText = 'RUNNING';
                    } else {
                        badge.className = 'status-badge status-stopped';
                        badge.innerText = 'STOPPED';
                    }

                    // 2. Info badges
                    document.getElementById('trackingBadge').innerText = data.enable_tracking ? 'TRACKING: ON' : 'TRACKING: OFF';
                    document.getElementById('modeBadge').innerText = data.use_trig_mode ? 'MODE: TRIG (NO BEV)' : 'MODE: BEV';
                    document.getElementById('displayBadge').innerText = data.show_live_path ? 'PATH: LIVE' : 'PATH: ON STOP';

                    // Update toggles
                    document.getElementById('toggleTracking').checked = data.enable_tracking;
                    document.getElementById('toggleTrig').checked = data.use_trig_mode;
                    document.getElementById('toggleLivePath').checked = data.show_live_path;
                    document.getElementById('togglePoints').checked = data.show_tracked_points;

                    // Update numeric inputs only on initial load or if user is NOT currently typing in them
                    if (!hasLoadedConfig || !isAnyInputFocused) {
                        document.getElementById('paramHeight').value = data.cam_height_cm;
                        document.getElementById('paramPitch').value = data.pitch_deg;
                        document.getElementById('paramFov').value = data.fov_deg;
                        hasLoadedConfig = true;
                    }

                    document.getElementById('trigParamsRow').style.opacity = data.use_trig_mode ? '1.0' : '0.45';

                    // 3. Trajectory Display handling
                    const pathTitle = document.getElementById('pathCardTitle');
                    const pathImg = document.getElementById('pathImg');
                    const placeholder = document.getElementById('mapPlaceholder');

                    if (!data.enable_tracking) {
                        pathTitle.innerText = 'Trajectory Tracking (Disabled)';
                        pathImg.style.display = 'none';
                        placeholder.style.display = 'flex';
                        placeholder.innerText = 'Visual tracking is disabled (toggle above to enable)';
                        currentPathMode = 'disabled';
                    } else if (data.show_live_path) {
                        pathTitle.innerText = data.use_trig_mode ? 'Live Trajectory Map (Metric cm)' : 'Live Trajectory Map (BEV)';
                        if (currentPathMode !== 'live') {
                            currentPathMode = 'live';
                            pathImg.src = '/path_feed';
                        }
                    } else {
                        pathTitle.innerText = 'Traced Path (Saved on Stop)';
                        if (data.running) {
                            pathImg.style.display = 'none';
                            placeholder.style.display = 'flex';
                            placeholder.innerText = 'Tracking path in background... will be displayed on STOP.';
                            currentPathMode = 'running_hidden';
                        } else {
                            // Robot is stopped and live path is disabled: show the static map
                            if (currentPathMode !== 'stopped_static') {
                                currentPathMode = 'stopped_static';
                                pathImg.src = '/path_map?t=' + Date.now();
                            }
                        }
                    }
                } catch (e) {
                    console.error('Status fetch error:', e);
                }
            }

            async function toggleOption(key, value) {
                try {
                    await fetch('/config', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ [key]: value })
                    });
                    // Reset mode so the image tag cleanly reloads the appropriate stream or static map
                    currentPathMode = '';
                    await updateStatus();
                } catch (e) {
                    console.error('Config update error:', e);
                }
            }

            async function saveTrigParams() {
                const btn = document.getElementById('btnSaveParams');
                btn.innerText = 'Saving...';
                const h = parseFloat(document.getElementById('paramHeight').value) || 12.0;
                const p = parseFloat(document.getElementById('paramPitch').value) || 30.0;
                const f = parseFloat(document.getElementById('paramFov').value) || 62.2;
                try {
                    await fetch('/config', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            cam_height_cm: h,
                            pitch_deg: p,
                            fov_deg: f
                        })
                    });
                    btn.innerText = 'Saved!';
                    setTimeout(() => { btn.innerText = 'Update Geometry'; }, 1000);
                    await updateStatus();
                } catch (e) {
                    console.error('Geometry save error:', e);
                    btn.innerText = 'Error';
                    setTimeout(() => { btn.innerText = 'Update Geometry'; }, 1500);
                }
            }

            async function sendCommand(cmd) {
                try {
                    await fetch('/' + cmd, { method: 'POST' });
                    // Reset display mode on stop so image reloads
                    if (cmd === 'stop') {
                        currentPathMode = '';
                    }
                    setTimeout(updateStatus, 150);
                } catch (e) {
                    console.error('Command error:', e);
                }
            }

            setInterval(updateStatus, 1000);
            updateStatus();
        </script>
    </body>
    </html>
    """)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/path_feed")
def path_feed():
    return Response(
        generate_path_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/path_map")
def path_map():
    """Serves the latest path map as a JPEG."""
    img = get_path_map()
    if img is None:
        return Response("No path recorded yet", status=404)
    success, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        return Response("Encoding error", status=500)
    return Response(buffer.tobytes(), mimetype="image/jpeg")


@app.route("/status")
def status():
    with _config_lock:
        cfg = _config.copy()
    cfg["running"] = is_robot_running()
    return jsonify(cfg)


@app.route("/config", methods=["POST"])
def update_config():
    """Allows updating any configuration flags from the web UI."""
    data = request.get_json(silent=True) or {}
    global _config
    with _config_lock:
        for key in ["enable_tracking", "show_live_path", "show_tracked_points", "use_trig_mode"]:
            if key in data:
                _config[key] = bool(data[key])
        for key in ["cam_height_cm", "pitch_deg", "fov_deg"]:
            if key in data:
                _config[key] = float(data[key])
        current = _config.copy()
    return jsonify({"status": "ok", "config": current})


@app.route("/start", methods=["POST"])
def start_robot():
    set_robot_running(True)
    return jsonify({"status": "started", "running": True})


@app.route("/stop", methods=["POST"])
def stop_robot():
    set_robot_running(False)
    return jsonify({"status": "stopped", "running": False})


def run_server():
    """Run Flask. main.py starts this in a background thread."""
    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        debug=False,
        use_reloader=False
    )
