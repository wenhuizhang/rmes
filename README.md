# rmes
RMES: real-time micro-expression spotting using phase (Riesz/monogenic pyramid), with face alignment and onset–apex–offset outputs.

---

## RMES Web App (Real-time Micro-Expression Spotting)

Python-only implementation: Riesz pyramid (NumPy/OpenCV), phase-based spotting, and a Flask UI for live webcam.

**Architecture**

- **Face alignment**: dlib stabilizes the face (optional 68-landmark predictor for better alignment).
- **Riesz pyramid**: Laplacian pyramid + approximate Riesz transform to get local phase (motion).
- **Spotting**: Monitors phase change over time; sudden subtle shift triggers **Onset** → **Apex** → **Offset**.
- **Web UI**: Live video feed, Start/Stop, and status (Neutral / Onset / Apex / Offset) with phase intensity bar.

**Setup**

```bash
pip install -r requirements-web.txt
```

Requires: `flask`, `opencv-python`, `numpy`, `scipy`, `imutils`, `dlib`.  
**dlib** needs CMake; if you cannot install it, run without it (alignment falls back to a simple face crop and spotting may be less accurate).

**Optional**: For better alignment, download the 68-face-landmarks predictor and place it in the project root or in `models/`:

- File: `shape_predictor_68_face_landmarks.dat`
- Source: [dlib face landmarks](https://github.com/davisking/dlib-models) (e.g. `shape_predictor_68_face_landmarks.dat.bz2` — uncompress to `.dat`).

**Run**

```bash
python web_app.py
# Open http://localhost:5000 — click "Start Recognition" for live spotting.
python web_app.py --port 8080   # custom port
```

---

## Hostility Detection (Live Camera + Website)

Uses the **MacBook (or default) camera** to detect **hostile events** from facial expressions and shows the **end-to-end workflow** on a single page.

**Pipeline:** Camera → Face detection → Emotion (Angry, Happy, etc.) → **Hostile** / **Non-hostile**.

Hostility is derived from emotion: **Angry** and **Disgust** are classified as hostile; all others as non-hostile (configurable in `hostility.py`).

**Setup**

```bash
pip install -r requirements-hostility.txt
```

Requires: `flask`, `opencv-python` (for camera), `deepface`. First run will download the emotion model.

**Run**

```bash
python hostility_app.py
# Open http://127.0.0.1:5001 — click "Start recognition" to begin.
python hostility_app.py --port 8080   # custom port
python hostility_app.py --host 0.0.0.0   # allow LAN access
```

**Website:** Live video feed plus a 4-step workflow strip: **1. Camera** (Live) → **2. Face** (Detected / No face) → **3. Emotion** (e.g. Angry, Happy) → **4. Hostility** (Hostile / Non-hostile). Steps update in real time; hostile result is highlighted in red.

---

## Video Emotion Recognition

Face detection and emotion classification on video: outputs **Angry, Happy, Sad, Excited (Surprise), Disgust, Fear, Neutral** and overall statistics. All labels and output are in English.

### Setup

```bash
pip install -r requirements.txt
```

Requires `opencv-python-headless` (video I/O) and `deepface` (face + emotion model). Weights are downloaded on first run.

### Usage

```bash
# Run emotion recognition (default: 1 frame/sec, max 60 frames)
python video_emotion_recognition.py /path/to/your/video.mp4

# Higher sampling: 2 fps, max 120 frames
python video_emotion_recognition.py /path/to/video.mp4 --fps 2 --max-frames 120

# Print per-frame results
python video_emotion_recognition.py /path/to/video.mp4 --verbose

# Show "surprise" as "Surprise" instead of "Excited"
python video_emotion_recognition.py /path/to/video.mp4 --no-excited
```

### API

```python
from video_emotion_recognition import run, EMOTION_CLASSES, EMOTION_LABELS

result = run("your_video.mp4", fps_sample=1.0, max_frames=60)
print(result["summary"]["dominant_emotion"])        # e.g. happy, angry
print(result["summary"]["dominant_emotion_label"])  # e.g. Happy, Angry
print(result["summary"]["emotion_counts"])          # counts by class key
print(result["summary"]["emotion_classes"])         # all 7 class keys
# result["frames"]: per-frame "dominant", "dominant_label", "emotions"
```

### Emotion classes

| Key        | Label    | Description        |
|------------|----------|--------------------|
| angry      | Angry    | Anger              |
| disgust    | Disgust  | Disgust            |
| fear       | Fear     | Fear               |
| happy      | Happy    | Happiness          |
| sad        | Sad      | Sadness            |
| surprise   | Excited* | Surprise / excited |
| neutral    | Neutral  | Neutral            |

\* By default `surprise` is shown as **Excited**; use `--no-excited` to keep **Surprise**.

### Demos and tests

**Fetch a sample video and run the demo:**

```bash
# Download a short sample video (saved to demo/sample_video.mp4)
python demo/download_sample_video.py

# Optional: custom output path
python demo/download_sample_video.py -o /path/to/my_sample.mp4

# Run emotion recognition on the sample (downloads video if missing)
python demo/run_demo.py
```

**Run tests:**

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v -m "not integration"   # unit tests only
python -m pytest tests/ -v                        # include integration (uses demo/sample_video.mp4 if present)
```

---

## Docker

One image runs **both** the **video emotion recognition** CLI and the **hostility web app** (and supports the RMES `web_app.py` stack). Uses `opencv-python-headless` and Python 3.11.

**Build**

```bash
docker build -t rmes .
```

**Run the hostility web app (default)**

```bash
docker run -p 5001:5001 rmes
# Open http://localhost:5001
```

**Run with host camera (Linux)**

```bash
docker run -p 5001:5001 --device /dev/video0:/dev/video0 rmes
```

**Run the RMES spotting web app (port 5000)**

```bash
docker run -p 5000:5000 rmes python web_app.py --host 0.0.0.0 --port 5000
```

**Run video emotion recognition on a file**

```bash
docker run -v /path/to/your/video.mp4:/data/video.mp4 rmes python video_emotion_recognition.py /data/video.mp4
```
