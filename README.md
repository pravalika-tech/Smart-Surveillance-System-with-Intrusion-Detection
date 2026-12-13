# SMART SURVEILLANCE SYSTEM WITH INTRUSION DETECTION

A futuristic, full-stack AI-powered surveillance dashboard built with **React**, **Chart.js**, **Python Flask**, **OpenCV**, and **SQLite**, organized cleanly into `frontend/` and `backend/` directories.

---

## Key Capabilities

- **Dashboard Overview**: Animated KPI cards (Total Cameras, Active Cameras, Detected Movements, Intrusion Alerts, System Status, AI Detection Status), central camera monitor, live alerts feed, and activity trend charts.
- **Live Monitoring**: Multi-channel camera grid (`CAM-01` to `CAM-04`) with clear Simulation vs. Live Source indicators, webcam connection attempt with automatic simulation fallback, video file upload, snapshot capture, offline simulation, and fullscreen modal.
- **Video Preprocessing & Motion Detection**:
  - Interactive OpenCV preprocessing pipeline (FPS limit, image resizing, grayscale conversion, bilateral denoising, CLAHE contrast enhancement, Gaussian blur) with live Before/After frames.
  - Real-time MOG2 Background Subtraction mask, contour extraction, bounding boxes, centroids, and Farneback Dense Optical Flow vectors.
- **AI Object Detection & Object Tracking**:
  - MediaPipe ONNX model integration + labeled demo detections (`person`, `vehicle`) with confidence scores, category distribution chart, persistent Track IDs (`TRK-101`, ...), movement trajectory map, and dwell timers.
- **Intrusion Detection Zones**:
  - Interactive HTML5 `<canvas>` polygon boundary editor over camera imagery with directional crossing rules (`ANY`, `INBOUND`, `OUTBOUND`), loitering duration thresholds, and simulated intrusion triggers.
- **Anomaly Analysis**: 12x8 spatial activity heatmap, anomaly indicator cards, and temporal anomaly vs. baseline charts.
- **Alerts & Notifications**: Severity-coded alerts (Red = High, Yellow = Warning, Green = Resolved), Acknowledge/Resolve workflow, Web Audio siren chime, and simulated notification dispatchers.
- **Event History & Storage**: Persistent SQLite database with search, date/camera/event-type/severity filters, snapshot lightbox, and CSV export.
- **Performance Metrics**: Precision, Recall, mAP@0.5, FPS, and stage-by-stage latency breakdown charts (sample benchmark metrics clearly labeled).
- **Security & Privacy, Sensor Fusion & System Architecture**: Role-Based Access Control (RBAC), privacy-preserving bystander Gaussian blur (no facial recognition/biometrics), data retention settings, Camera + PIR + mmWave Radar → Edge Computing → Cloud Sync diagram, and clickable 10-stage System Architecture pipeline.

---

## Folder Structure

```text
smart surveliance/
├── backend/
│   ├── app.py                     # Flask entry point & blueprint registration
│   ├── config.py                  # Paths, server config & default camera channels
│   ├── database.py                # SQLite schema, demo seed data & CRUD helpers
│   ├── vision_engine.py           # OpenCV simulator, ONNX/MOG2, optical flow, tracker & privacy blur
│   ├── requirements.txt           # Python dependencies
│   ├── test_backend.py            # Automated backend API & CV verification suite
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── dashboard_routes.py    # /api/dashboard/stats
│   │   ├── camera_routes.py       # /api/cameras, MJPEG streams, upload & snapshots
│   │   ├── cv_routes.py           # /api/cv/preprocess, /motion, /detections, /tracking
│   │   ├── zone_routes.py         # /api/zones CRUD & breach simulation
│   │   ├── alert_routes.py        # /api/alerts & simulated alert triggers
│   │   ├── event_routes.py        # /api/events filtering & CSV export
│   │   └── analytics_routes.py    # /api/anomaly/analysis, /metrics/performance, /sensor-fusion, /settings
│   └── static/
│       ├── snapshots/             # Captured evidence snapshots
│       └── uploads/               # Uploaded test videos
│
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js             # Proxies /api, /video_feed, /snapshots to Flask :5000
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── index.css              # Dark glassmorphism SOC design system
│       ├── api/client.js          # REST API client
│       ├── components/            # Sidebar, Topbar, StatCard, CameraFeedCard, ToastContainer
│       └── pages/                 # All 10 dashboard modules
│
├── models/
│   └── person_detection_mediapipe_2023mar.onnx
├── run_dev.ps1                    # PowerShell launcher for Backend + Frontend
└── README.md
```

---

## Installation & Running in VS Code

### 1. Prerequisites
- **Python 3.10+** (`python --version`)
- **Node.js 18+** & **npm** (`node --version`, `npm --version`)

### 2. Install Backend Dependencies
Open a terminal in VS Code (`Ctrl + `` `):
```powershell
cd backend
pip install -r requirements.txt
```

### 3. Install Frontend Dependencies
Open a second terminal in VS Code:
```powershell
cd frontend
npm install
```

### 4. Run Both Servers in VS Code
- **Terminal 1 (Flask Backend on port 5000)**:
  ```powershell
  cd backend
  python app.py
  ```
- **Terminal 2 (React Vite Frontend on port 5173)**:
  ```powershell
  cd frontend
  npm run dev
  ```
Then open **`http://localhost:5173`** in your browser.

> **Optional Production Build (Single Flask Server)**:
> Run `npm run build` inside `frontend/`, then start `python backend/app.py` and open `http://127.0.0.1:5000`.

### 5. Run Backend Self-Tests
```powershell
python backend/test_backend.py
```
