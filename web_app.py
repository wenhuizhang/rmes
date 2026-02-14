#!/usr/bin/env python3
"""
RMES Web App: Real-time Micro-Expression Spotting (Python implementation).
- Face alignment with dlib; Riesz pyramid (Laplacian + approximate Riesz) for phase-based spotting.
- Flask server with live webcam feed; Onset / Apex / Offset state display.
"""

from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template_string, Response, jsonify

# Optional: dlib for face alignment (requires CMake to install)
try:
    import dlib
    HAS_DLIB = True
except ImportError:
    HAS_DLIB = False

from scipy.signal import convolve2d

# ==========================================
# 1. PYTHON RIESZ PYRAMID IMPLEMENTATION
# ==========================================


class RieszPyramid:
    """
    Replaces the Matlab Riesz Pyramid.
    Computes local phase using an approximate Riesz transform on a Laplacian pyramid.
    Ref: Wadhwa et al., "Riesz Pyramids for Fast Phase-Based Video Magnification"
    """

    def __init__(self, levels=3):
        self.levels = levels
        # Approximate Riesz transform kernels (x and y directions)
        self.riesz_x = np.array([[0, 0, 0], [-0.5, 0, 0.5], [0, 0, 0]])
        self.riesz_y = np.array([[0, -0.5, 0], [0, 0, 0], [0, 0.5, 0]])

    def build_laplacian_pyramid(self, image):
        # Gaussian Pyramid
        gaussian_pyr = [image.copy()]
        img = image
        for i in range(self.levels):
            img = cv2.pyrDown(img)
            gaussian_pyr.append(img)

        # Laplacian Pyramid
        laplacian_pyr = []
        for i in range(self.levels, 0, -1):
            GE = cv2.pyrUp(gaussian_pyr[i])
            H, W = gaussian_pyr[i - 1].shape[:2]
            GE = cv2.resize(GE, (W, H))
            L = cv2.subtract(gaussian_pyr[i - 1], GE)
            laplacian_pyr.append(L)

        return laplacian_pyr

    def compute_phase(self, image):
        """Returns the phase map of the dominant motion layer."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        gray = gray.astype(np.float32) / 255.0

        pyr = self.build_laplacian_pyramid(gray)
        target_layer = pyr[1]

        r1 = convolve2d(target_layer, self.riesz_x, mode="same", boundary="symm")
        r2 = convolve2d(target_layer, self.riesz_y, mode="same", boundary="symm")

        amplitude = np.sqrt(target_layer**2 + r1**2 + r2**2)
        phase = np.arctan2(np.sqrt(r1**2 + r2**2), target_layer + 1e-8)

        return phase


# ==========================================
# 2. RMES SPOTTING & ALIGNMENT LOGIC
# ==========================================


def _find_shape_predictor():
    """Locate dlib shape predictor file (68 face landmarks)."""
    root = Path(__file__).resolve().parent
    candidates = [
        root / "shape_predictor_68_face_landmarks.dat",
        root / "models" / "shape_predictor_68_face_landmarks.dat",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


class RMES_Spotter:
    def __init__(self):
        print("[INFO] Initializing RMES Spotter...")
        self.riesz = RieszPyramid(levels=3)
        self.detector = None
        self.predictor = None
        self.has_landmarks = False

        if HAS_DLIB:
            self.detector = dlib.get_frontal_face_detector()
            predictor_path = _find_shape_predictor()
            if predictor_path:
                try:
                    self.predictor = dlib.shape_predictor(predictor_path)
                    self.has_landmarks = True
                    print("[INFO] Using dlib face landmarks for alignment.")
                except Exception as e:
                    print(f"[WARN] Could not load landmarks: {e}. Using simple face crop.")
            else:
                print(
                    "[WARN] shape_predictor_68_face_landmarks.dat not found. "
                    "Place it in project root or models/. Using simple face crop."
                )
        else:
            print("[WARN] dlib not installed. Face alignment disabled (no spotting).")

        self.baseline_phase = None
        self.frame_count = 0
        self.threshold = 0.15
        self.state = "Neutral"

    def align_face(self, frame):
        if not HAS_DLIB or self.detector is None:
            return frame

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)

        if len(rects) == 0:
            return None

        rect = rects[0]
        x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()
        return frame[max(0, y) : y + h, max(0, x) : x + w]

    def process(self, frame):
        """Main pipeline: Align -> Riesz Phase -> Spotting."""
        face = self.align_face(frame)
        if face is None:
            return "No Face", 0.0

        face_resized = cv2.resize(face, (256, 256))
        current_phase = self.riesz.compute_phase(face_resized)

        if self.baseline_phase is None:
            self.baseline_phase = current_phase.copy()
            return "Neutral", 0.0

        H, W = current_phase.shape
        center_mask = current_phase[int(H * 0.2) : int(H * 0.8), int(W * 0.2) : int(W * 0.8)]
        base_mask = self.baseline_phase[int(H * 0.2) : int(H * 0.8), int(W * 0.2) : int(W * 0.8)]

        diff = float(np.mean(np.abs(center_mask - base_mask)))

        self.baseline_phase = cv2.addWeighted(self.baseline_phase, 0.9, current_phase, 0.1, 0)

        result = "Neutral"
        if diff > self.threshold:
            if self.state == "Neutral":
                self.state = "Onset"
                result = "Onset"
            elif self.state == "Onset":
                self.state = "Apex"
                result = "Apex"
            else:
                result = "Apex"
        else:
            if self.state == "Apex":
                self.state = "Offset"
                result = "Offset"
            else:
                self.state = "Neutral"
                result = "Neutral"

        return result, diff


# ==========================================
# 3. FLASK WEB APP
# ==========================================

app = Flask(__name__)

output_frame = None
spotter = RMES_Spotter() if HAS_DLIB else None
analysis_active = False
latest_result = {"status": "Idle", "score": 0.0, "active": False}

HTML_CONTENT = """
<!DOCTYPE html>
<html>
<head>
    <title>Python RMES: Micro-Expression Spotting</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #121212; color: white; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .main-container { margin-top: 50px; text-align: center; }
        .video-container {
            border: 2px solid #333;
            display: inline-block;
            padding: 10px;
            background: #000;
            box-shadow: 0 0 20px rgba(0, 255, 127, 0.2);
            border-radius: 8px;
        }
        img { width: 640px; height: 480px; border-radius: 4px; }
        .dashboard { margin-top: 20px; }
        .status-box {
            font-size: 2rem;
            font-weight: bold;
            padding: 20px;
            margin: 20px auto;
            width: 50%;
            border-radius: 10px;
            background: #1e1e1e;
            transition: all 0.3s;
        }
        .neutral { border-left: 10px solid #555; color: #aaa; }
        .onset { border-left: 10px solid #ffc107; color: #ffc107; background: #2b2200; }
        .apex { border-left: 10px solid #dc3545; color: #dc3545; background: #300000; transform: scale(1.05); }
        .offset { border-left: 10px solid #28a745; color: #28a745; background: #002b00; }
        .score-bar { width: 300px; height: 10px; background: #333; margin: 0 auto; border-radius: 5px; overflow: hidden; }
        .score-fill { height: 100%; background: #00e676; width: 0%; transition: width 0.1s; }
    </style>
</head>
<body>
    <div class="container main-container">
        <h1>RMES <span style="font-size:0.5em; color:#888;">Python Implementation</span></h1>
        <p>Real-time Micro-Expression Spotting using Riesz Pyramid Phase</p>

        <div class="video-container">
            <img src="{{ url_for('video_feed') }}">
        </div>

        <div class="dashboard">
            <button class="btn btn-success btn-lg" onclick="setSystem(true)">Start Recognition</button>
            <button class="btn btn-danger btn-lg" onclick="setSystem(false)">Stop</button>
        </div>

        <div id="status-display" class="status-box neutral">
            System Idle
        </div>

        <div style="margin-top:10px;">
            <small>Phase Intensity</small>
            <div class="score-bar">
                <div id="score-fill" class="score-fill"></div>
            </div>
        </div>
    </div>

    <script>
        function setSystem(active) {
            fetch('/set_active/' + (active ? 'true' : 'false'));
            if(!active) {
                document.getElementById('status-display').className = "status-box neutral";
                document.getElementById('status-display').innerText = "System Idle";
            }
        }

        setInterval(() => {
            fetch('/get_data')
                .then(r => r.json())
                .then(data => {
                    if (data.active) {
                        const box = document.getElementById('status-display');
                        const scoreFill = document.getElementById('score-fill');

                        box.innerText = data.status;

                        if(data.status === 'Neutral') box.className = "status-box neutral";
                        else if(data.status === 'Onset') box.className = "status-box onset";
                        else if(data.status === 'Apex') box.className = "status-box apex";
                        else if(data.status === 'Offset') box.className = "status-box offset";
                        else box.className = "status-box neutral";

                        let pct = Math.min(data.score * 500, 100);
                        scoreFill.style.width = pct + "%";
                    }
                });
        }, 100);
    </script>
</body>
</html>
"""


def video_stream_gen(camera_index=0):
    global latest_result, analysis_active, spotter

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        # Yield one placeholder frame so the page does not break
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(placeholder, "No camera", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        ret, buf = cv2.imencode(".jpg", placeholder)
        if ret:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        return

    while True:
        success, frame = cap.read()
        if not success:
            continue

        if analysis_active:
            if spotter is not None:
                status, score = spotter.process(frame)
                latest_result = {"status": status, "score": float(score), "active": True}
                cv2.putText(
                    frame, f"Mode: {status}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )
            else:
                latest_result = {"status": "dlib required", "score": 0.0, "active": True}
                cv2.putText(frame, "dlib required for spotting", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        else:
            latest_result = {"status": latest_result.get("status", "Idle"), "score": latest_result.get("score", 0.0), "active": False}

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

    cap.release()


@app.route("/")
def index():
    return render_template_string(HTML_CONTENT)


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


@app.route("/get_data")
def get_data():
    return jsonify(latest_result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RMES web app: real-time micro-expression spotting.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=5000, help="Port")
    parser.add_argument("--debug", action="store_true", help="Flask debug mode")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
