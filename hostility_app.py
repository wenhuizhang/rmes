#!/usr/bin/env python3
"""
Hostility detection from live camera: open MacBook camera, run face + emotion recognition,
classify hostile vs non-hostile, and show the end-to-end workflow on a website.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string

from hostility import get_hostility_label, is_hostile
from video_emotion_recognition import analyze_frame

app = Flask(__name__)

# Global state for the video thread
analysis_active = False
workflow_result = {
    "step_camera": True,
    "step_face": None,   # True / False / null (unknown)
    "step_emotion": None,  # e.g. "Angry", "Happy"
    "step_hostile": None,  # "Hostile" / "Non-hostile"
    "active": False,
}

# Run emotion every N frames to balance latency and CPU
EMOTION_EVERY_N_FRAMES = 3
_frame_counter = 0


def video_stream_gen(camera_index=0):
    global workflow_result, analysis_active, _frame_counter

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            placeholder, "Camera not available", (120, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        ret, buf = cv2.imencode(".jpg", placeholder)
        if ret:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        return

    while True:
        success, frame = cap.read()
        if not success:
            continue

        if analysis_active:
            _frame_counter += 1
            run_emotion = _frame_counter % EMOTION_EVERY_N_FRAMES == 0

            dominant, label, emotions = None, None, None
            if run_emotion:
                dominant, label, emotions = analyze_frame(frame, enforce_detection=False)

            if dominant is not None and label is not None:
                workflow_result["step_face"] = True
                workflow_result["step_emotion"] = label
                workflow_result["step_hostile"] = get_hostility_label(dominant, emotions)
            else:
                workflow_result["step_face"] = False
                workflow_result["step_emotion"] = "—"
                workflow_result["step_hostile"] = "—"

            workflow_result["active"] = True

            # Overlay on frame
            cv2.putText(frame, f"Emotion: {workflow_result['step_emotion']}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            hostile_txt = workflow_result["step_hostile"]
            color = (0, 0, 255) if hostile_txt == "Hostile" else (0, 255, 0)
            cv2.putText(frame, f"Hostility: {hostile_txt}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            workflow_result["active"] = False
            workflow_result["step_face"] = None
            workflow_result["step_emotion"] = None
            workflow_result["step_hostile"] = None

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"

    cap.release()


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hostility Detection — End-to-End Workflow</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.2.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        :root {
            --bg: #0d1117;
            --card: #161b22;
            --border: #30363d;
            --text: #e6edf3;
            --muted: #8b949e;
            --hostile: #f85149;
            --safe: #3fb950;
        }
        body { background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, sans-serif; min-height: 100vh; }
        .container { max-width: 1100px; margin: 0 auto; padding: 2rem; }
        h1 { font-size: 1.75rem; margin-bottom: 0.5rem; }
        .subtitle { color: var(--muted); margin-bottom: 2rem; }
        .workflow {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 1.5rem;
            padding: 1rem;
            background: var(--card);
            border-radius: 12px;
            border: 1px solid var(--border);
        }
        .workflow-step {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.6rem 1rem;
            background: var(--bg);
            border-radius: 8px;
            border: 2px solid var(--border);
        }
        .workflow-step.active { border-color: #58a6ff; box-shadow: 0 0 0 2px rgba(88,166,255,0.3); }
        .workflow-step.done { border-color: var(--safe); }
        .workflow-step.alert { border-color: var(--hostile); }
        .workflow-step .label { font-size: 0.7rem; text-transform: uppercase; color: var(--muted); }
        .workflow-step .value { font-weight: 600; font-size: 1rem; }
        .arrow { color: var(--muted); font-size: 1.2rem; }
        .video-wrap {
            position: relative;
            border-radius: 12px;
            overflow: hidden;
            border: 2px solid var(--border);
            background: #000;
            margin-bottom: 1.5rem;
        }
        .video-wrap img { width: 100%; height: auto; display: block; max-height: 70vh; }
        .btn-start { background: var(--safe); border: none; color: #000; font-weight: 600; }
        .btn-start:hover { background: #56d364; color: #000; }
        .btn-stop { background: var(--hostile); border: none; color: #fff; font-weight: 600; }
        .btn-stop:hover { background: #da3633; color: #fff; }
        .map-section { margin-top: 2rem; padding: 1rem; background: var(--card); border-radius: 12px; border: 1px solid var(--border); }
        .map-section h2 { font-size: 1.1rem; margin-bottom: 0.75rem; }
        #deliveryCanvas { display: block; border-radius: 8px; background: #1a2332; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Hostility Detection from Facial Expressions</h1>
        <p class="subtitle">Live camera → Face → Emotion → Hostile event classification</p>

        <div class="workflow" id="workflow">
            <div class="workflow-step" id="step-camera">
                <div>
                    <div class="label">1. Camera</div>
                    <div class="value" id="val-camera">Live</div>
                </div>
            </div>
            <span class="arrow">→</span>
            <div class="workflow-step" id="step-face">
                <div>
                    <div class="label">2. Face</div>
                    <div class="value" id="val-face">—</div>
                </div>
            </div>
            <span class="arrow">→</span>
            <div class="workflow-step" id="step-emotion">
                <div>
                    <div class="label">3. Emotion</div>
                    <div class="value" id="val-emotion">—</div>
                </div>
            </div>
            <span class="arrow">→</span>
            <div class="workflow-step" id="step-hostile">
                <div>
                    <div class="label">4. Hostility</div>
                    <div class="value" id="val-hostile">—</div>
                </div>
            </div>
        </div>

        <div class="video-wrap">
            <img src="{{ url_for('video_feed') }}" alt="Live camera">
        </div>

        <div class="d-flex gap-2 justify-content-center">
            <button class="btn btn-start btn-lg px-4" onclick="setActive(true)">Start recognition</button>
            <button class="btn btn-stop btn-lg px-4" onclick="setActive(false)">Stop</button>
        </div>

        <div class="map-section">
            <h2>Delivery robot map</h2>
            <p class="subtitle" style="margin-bottom:0.75rem;">Green path = direct route. Red path = robot walks around hostile person, then continues to destination.</p>
            <canvas id="deliveryCanvas" width="640" height="360"></canvas>
        </div>
    </div>

    <script>
        function setActive(active) {
            fetch('/set_active/' + (active ? 'true' : 'false'));
            if (!active) {
                document.getElementById('val-face').textContent = '—';
                document.getElementById('val-emotion').textContent = '—';
                document.getElementById('val-hostile').textContent = '—';
                ['step-face','step-emotion','step-hostile'].forEach(id => {
                    const el = document.getElementById(id);
                    el.classList.remove('done', 'alert', 'active');
                });
            }
        }

        setInterval(function() {
            fetch('/api/workflow')
                .then(r => r.json())
                .then(data => {
                    if (!data.active) return;
                    document.getElementById('step-camera').classList.add('active');
                    document.getElementById('val-camera').textContent = 'Live';

                    const faceVal = data.step_face === true ? 'Detected' : (data.step_face === false ? 'No face' : '—');
                    document.getElementById('val-face').textContent = faceVal;
                    document.getElementById('val-emotion').textContent = data.step_emotion || '—';
                    document.getElementById('val-hostile').textContent = data.step_hostile || '—';

                    const faceEl = document.getElementById('step-face');
                    const emotionEl = document.getElementById('step-emotion');
                    const hostileEl = document.getElementById('step-hostile');

                    faceEl.classList.remove('done', 'alert', 'active');
                    if (data.step_face === true) faceEl.classList.add('done');
                    else if (data.step_face === false) faceEl.classList.add('alert');

                    emotionEl.classList.remove('done', 'alert', 'active');
                    if (data.step_emotion && data.step_emotion !== '—') emotionEl.classList.add('done');

                    hostileEl.classList.remove('done', 'alert', 'active');
                    if (data.step_hostile === 'Hostile') hostileEl.classList.add('alert');
                    else if (data.step_hostile === 'Non-hostile') hostileEl.classList.add('done');

                    if (typeof updateDeliveryMap === 'function') updateDeliveryMap(data.step_hostile === 'Hostile');
                });
        }, 200);

        (function() {
            const canvas = document.getElementById('deliveryCanvas');
            const ctx = canvas.getContext('2d');
            const W = canvas.width, H = canvas.height;
            const start = { x: 50, y: H - 50 };
            const dest = { x: W - 60, y: 50 };
            const human = { x: W * 0.45, y: H * 0.5 };
            const humanRadius = 28;
            let isHostile = false;
            let pathProgress = 0;
            let pathPoints = [];

            function getPathPoints(hostile) {
                if (!hostile) {
                    return [start, dest];
                }
                const avoidRadius = humanRadius + 55;
                const goAbove = human.y < H * 0.55;
                const c1 = { x: human.x - avoidRadius, y: goAbove ? human.y - avoidRadius : human.y };
                const c2 = { x: human.x + avoidRadius, y: goAbove ? human.y - avoidRadius : human.y };
                return [start, c1, c2, dest];
            }

            function pointOnPath(points, t) {
                if (points.length === 2) {
                    return { x: points[0].x + t * (points[1].x - points[0].x), y: points[0].y + t * (points[1].y - points[0].y) };
                }
                const total = 3;
                const seg = Math.min(Math.floor(t * total), total - 1);
                const localT = (t * total) - seg;
                const a = points[seg], b = points[seg + 1];
                return { x: a.x + localT * (b.x - a.x), y: a.y + localT * (b.y - a.y) };
            }

            function drawMap() {
                ctx.fillStyle = '#1a2332';
                ctx.fillRect(0, 0, W, H);
                ctx.strokeStyle = '#30363d';
                ctx.lineWidth = 1;
                for (let i = 0; i <= 8; i++) {
                    ctx.beginPath();
                    ctx.moveTo(0, i * (H/8));
                    ctx.lineTo(W, i * (H/8));
                    ctx.stroke();
                    ctx.beginPath();
                    ctx.moveTo(i * (W/8), 0);
                    ctx.lineTo(i * (W/8), H);
                    ctx.stroke();
                }
                ctx.fillStyle = '#238636';
                ctx.font = 'bold 12px sans-serif';
                ctx.fillText('START', start.x - 12, start.y + 5);
                ctx.beginPath();
                ctx.arc(start.x, start.y, 14, 0, Math.PI * 2);
                ctx.fill();
                ctx.strokeStyle = '#e6edf3';
                ctx.stroke();
                ctx.fillStyle = '#f85149';
                ctx.fillText('DEST', dest.x - 10, dest.y - 12);
                ctx.beginPath();
                ctx.rect(dest.x - 12, dest.y - 12, 24, 24);
                ctx.fill();
                ctx.stroke();
            }

            function drawHuman(hostile) {
                ctx.fillStyle = hostile ? '#f85149' : '#8b949e';
                ctx.strokeStyle = hostile ? '#ff7b72' : '#6e7681';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(human.x, human.y - 4, 8, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
                ctx.fillStyle = '#e6edf3';
                ctx.fillRect(human.x - 6, human.y + 6, 12, 14);
                ctx.strokeRect(human.x - 6, human.y + 6, 12, 14);
                ctx.font = '10px sans-serif';
                ctx.fillStyle = '#8b949e';
                ctx.fillText(hostile ? 'Hostile' : 'Person', human.x - 18, human.y + humanRadius + 4);
            }

            function drawPath(hostile) {
                const pts = getPathPoints(hostile);
                ctx.strokeStyle = hostile ? '#f85149' : '#3fb950';
                ctx.lineWidth = 4;
                ctx.setLineDash(hostile ? [8, 6] : []);
                ctx.beginPath();
                ctx.moveTo(pts[0].x, pts[0].y);
                if (pts.length === 2) {
                    ctx.lineTo(pts[1].x, pts[1].y);
                } else {
                    ctx.lineTo(pts[1].x, pts[1].y);
                    ctx.lineTo(pts[2].x, pts[2].y);
                    ctx.lineTo(pts[3].x, pts[3].y);
                }
                ctx.stroke();
                ctx.setLineDash([]);
            }

            function drawRobot(pos) {
                const x = pos.x, y = pos.y;
                ctx.fillStyle = '#58a6ff';
                ctx.strokeStyle = '#79c0ff';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(x, y, 16, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
                ctx.fillStyle = '#0d1117';
                ctx.fillRect(x - 6, y - 10, 12, 8);
                ctx.fillStyle = '#e6edf3';
                ctx.font = '10px sans-serif';
                ctx.fillText('Bot', x - 8, y + 4);
            }

            window.updateDeliveryMap = function(hostile) {
                if (hostile !== isHostile) {
                    isHostile = hostile;
                    pathPoints = getPathPoints(isHostile);
                    pathProgress = 0;
                }
                pathProgress += 0.008;
                if (pathProgress > 1) pathProgress = 0;
                drawMap();
                drawHuman(isHostile);
                drawPath(isHostile);
                const robotPos = pointOnPath(pathPoints, pathProgress);
                drawRobot(robotPos);
            };

            setInterval(function() {
                if (pathPoints.length === 0) pathPoints = getPathPoints(isHostile);
                pathProgress += 0.006;
                if (pathProgress > 1) pathProgress = 0;
                drawMap();
                drawHuman(isHostile);
                drawPath(isHostile);
                drawRobot(pointOnPath(pathPoints, pathProgress));
            }, 80);
        })();
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/video_feed")
def video_feed():
    return Response(
        video_stream_gen(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/set_active/<state>")
def set_active(state):
    global analysis_active
    analysis_active = state == "true"
    return jsonify({"success": True})


@app.route("/api/workflow")
def api_workflow():
    return jsonify(workflow_result)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Hostility detection from camera — workflow website.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (0.0.0.0 for LAN)")
    p.add_argument("--port", type=int, default=5001, help="Port")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    print(f"Open http://{args.host}:{args.port} for the workflow website.")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
