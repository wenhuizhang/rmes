# Dockerfile for RMES: video emotion recognition CLI + hostility web app (+ optional RMES web app)
# Build: docker build -t rmes .
# Run web app:  docker run -p 5001:5001 rmes
# Run with camera: docker run -p 5001:5001 --device /dev/video0:/dev/video0 rmes
# Run recognition on a file: docker run -v /path/to/video.mp4:/data/video.mp4 rmes python video_emotion_recognition.py /data/video.mp4

FROM python:3.11-slim

# OpenCV headless runtime deps (no X11)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (recognition + web apps)
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# App code (see .dockerignore for exclusions)
COPY . .

EXPOSE 5001

# Default: run hostility detection web app
CMD ["python", "hostility_app.py", "--host", "0.0.0.0", "--port", "5001"]
