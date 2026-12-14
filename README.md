# AI Athletic Movement Analysis

A CPU-friendly prototype web application for 2D athletic movement review, combining automated pose tracking, joint angle calculation, measurement-grounded descriptive feedback, a FastAPI backend, and a React + TypeScript analytics dashboard.

> **Project Scope:** Educational and coaching-support prototype. It is **not** a medical diagnostic tool or a scientifically validated performance/talent predictor.

---

## Problem Statement

Objective sprint and athletic movement review often depends on expensive multi-camera motion-capture setups, wearable sensors, or tedious manual frame-by-frame inspection. Coaches and athletes working with standard single-camera recordings need an accessible, transparent tool that:

- Tracks a target athlete on standard CPU hardware without requiring a dedicated GPU.
- Extracts interpretable 2D joint and trunk angles where keypoint visibility allows.
- Reports strictly measurement-grounded, neutral descriptive statistics—clearly surfacing sample counts, missing data, tracking coverage, and 2D measurement limitations instead of fabricating coaching claims.

---

## Key Features

- **Posture-Aware CPU Pose Tracking (`backend/pose_detection.py`):**
  - Uses RTMLib Body (`mode="balanced"`, `backend="onnxruntime"`, `device="cpu"`) and OpenCV to detect 17 COCO keypoints and track a single target athlete (`rightmost`, `leftmost`, or `largest` initial selection strategy).
  - Separates pre-acquisition `waiting_frames`, `tracked_frames`, `ordinary_lost_frames`, and trailing `likely_boundary_exit_frames`, computing in-frame tracking coverage over trackable frames (`total_frames - waiting_frames - likely_boundary_exit_frames`).
  - Generates annotated `.mp4` videos showing skeleton overlays, target bounding boxes, and per-frame tracking status.
- **2D Joint & Trunk Kinematics (`backend/movement_analysis.py`):**
  - Computes frame-level `left_knee_angle_deg`, `right_knee_angle_deg`, `left_hip_angle_deg`, `right_hip_angle_deg`, and `trunk_inclination_deg` (relative to upward vertical) with keypoint confidence filtering and safe handling of missing or non-finite values.
- **Measurement-Grounded Neutral Feedback (`backend/feedback_engine.py`):**
  - Recomputes and validates frame-level metrics against `MovementSummary` to reject inconsistent inputs.
  - Reports valid sample count, mean, min, and max for all five measurements using strictly neutral numerical descriptions (no ideal ranges, pass/fail grades, or medical claims).
  - Gates bilateral left/right knee and hip mean comparisons behind a configurable minimum valid sample threshold (`3` per side by default) and documents 2D camera angle, movement phase, and visibility limitations.
- **FastAPI REST API (`backend/main.py`):**
  - `GET /health` for service metadata, supported extensions, and upload limits.
  - `POST /analyze` for validated `multipart/form-data` video uploads (extension, MIME type, non-empty/max-size streaming check, and OpenCV first-frame readability), controlled output storage under `outputs/annotated_videos/`, and automatic cleanup of temporary uploaded files.
  - `GET /outputs/{filename}` for safe retrieval of generated annotated videos.
- **React + TypeScript Dashboard (`frontend/`):**
  - Drag-and-drop video upload with client-side validation and file metadata display.
  - Collapsible Advanced Analysis Settings (hidden by default) for target selection strategy, keypoint confidence threshold, and minimum comparison samples.
  - Real byte-level upload progress (`XMLHttpRequest`), honest indeterminate server-processing indicator with elapsed timer, and request cancellation (`AbortController`).
  - Interactive results workspace with annotated video playback/download, segmented frame coverage bar, joint/trunk cards, bilateral comparison bars, copyable feedback report, and limitations panel.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Backend API** | Python, FastAPI, Uvicorn, Starlette, Pydantic, `python-multipart` |
| **Pose Estimation & Tracking** | RTMLib (`rtmlib`), ONNX Runtime (`onnxruntime`), OpenCV (`opencv-python`), NumPy |
| **Testing (Backend)** | Python built-in `unittest` |
| **Frontend UI** | React 19, TypeScript, Vite (with dev proxy to `127.0.0.1:8000`) |

---

## System Architecture

```text
+-----------------------------------+
|   React + TypeScript UI (:5173)   |
|  UploadPanel / Results Dashboard  |
+-----------------+-----------------+
                  |  Vite dev proxy (/health, /analyze, /outputs)
                  v
+-----------------------------------+
|     FastAPI Backend (:8000)       |
|         backend/main.py           |
+-----------------+-----------------+
                  |
                  +--> pose_detection.track_video()
                  |      -> writes outputs/annotated_videos/*_tracked.mp4
                  |      -> returns TrackingSummary + per-frame detections
                  |
                  +--> movement_analysis.analyze_tracked_sequence()
                  |      -> returns FrameMovementMetrics[] + MovementSummary
                  |
                  +--> feedback_engine.FeedbackEngine.generate_feedback()
                         -> validates consistency, returns FeedbackReport
```

---

## Project Folder Structure

```text
AI-Athletic-Movement-Analysis/
├── .gitignore
├── README.md
├── backend/
│   ├── main.py                  # FastAPI app (/health, /analyze, /outputs/{filename})
│   ├── pose_detection.py        # RTMLib CPU pose estimation & target athlete tracking
│   ├── movement_analysis.py     # Frame-level & summary joint/trunk angle calculations
│   ├── feedback_engine.py       # Validated neutral descriptive feedback & limitations
│   └── tests/
│       ├── test_api.py
│       ├── test_feedback_engine.py
│       ├── test_movement_analysis.py
│       └── test_pose_detection.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── tsconfig.node.json
│   ├── vite.config.ts           # Proxies /health, /analyze, /outputs -> 127.0.0.1:8000
│   └── src/
│       ├── App.tsx
│       ├── index.css
│       ├── main.tsx
│       ├── vite-env.d.ts
│       ├── api/client.ts
│       ├── components/
│       │   ├── AnnotatedVideoPlayer.tsx
│       │   ├── BilateralComparisonCard.tsx
│       │   ├── LimitationsPanel.tsx
│       │   ├── MetricsGrid.tsx
│       │   ├── TrackingCard.tsx
│       │   └── UploadPanel.tsx
│       ├── types/analysis.ts
│       └── utils/format.ts
├── outputs/                     # Generated annotated videos (git-ignored)
└── sample_videos/               # Local sample clips (videos git-ignored)
```

---

## Installation Instructions (Windows)

### Prerequisites
- **Python 3.10+** (verified on Python 3.13)
- **Node.js 18+** and **npm**

### 1. Backend Setup
From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi uvicorn python-multipart opencv-python numpy rtmlib onnxruntime
```

> **Note:** On first run, RTMLib downloads its ONNX pose model weights to the local user cache (`~/.cache/rtmlib`).

### 2. Frontend Setup
From the repository root:

```powershell
npm --prefix frontend install
```

---

## Running the Application

Start the backend and frontend in two separate PowerShell terminals from the repository root:

### Terminal 1 — Start FastAPI Backend
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```
- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Terminal 2 — Start Frontend Dev Server
```powershell
npm --prefix frontend run dev
```
- Open the dashboard at `http://localhost:5173`.
- Vite automatically proxies `/health`, `/analyze`, and `/outputs` to `http://127.0.0.1:8000`.

### Optional Environment Variables (Backend)
- `MOVEMENT_OUTPUT_DIR`: Directory where annotated `.mp4` videos are saved (defaults to `outputs/annotated_videos`).
- `MOVEMENT_MAX_UPLOAD_BYTES`: Maximum allowed upload size in bytes (defaults to `104857600`, i.e., 100 MiB).

---

## How to Upload and Analyse a Video

1. Open `http://localhost:5173` and verify the top-right badge shows **API Online**.
2. Drag and drop a video (`.mp4`, `.avi`, `.mov`, or `.mkv`) into the upload zone or click to browse.
3. *(Optional)* Expand **Advanced Analysis Settings** to adjust:
   - **Target Selection Strategy:** `rightmost` (default), `leftmost`, or `largest`.
   - **Keypoint Confidence Threshold:** minimum landmark score in `[0.05, 0.95]` (default `0.30`).
   - **Minimum Comparison Samples:** minimum valid samples required per side for bilateral mean comparisons (default `3`).
4. Click **Analyze Movement Video**.
   - The UI displays byte-level upload progress first, then switches to an indeterminate CPU-processing indicator with an elapsed timer (and a **Cancel** button).
5. Once complete, review:
   - **Annotated Tracking Playback:** Play inline or download the generated `_tracked.mp4`.
   - **Athlete Tracking & Frame Coverage:** In-frame tracking percentage over trackable frames alongside total, tracked, waiting, ordinary lost, and boundary-exit frame counts.
   - **Joint & Trunk Angle Measurements:** Valid sample counts, mean, min, and max in degrees.
   - **Bilateral Comparisons & Feedback:** Left/right mean differences (when sample thresholds are met) and the full neutral feedback summary.
   - **Analysis Limitations & Scope:** Explicit 2D camera, phase, and visibility notes.

---

## Testing & Build Verification

### Backend Unit & API Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s ".\backend\tests" -v
```
- **Observed result:** **39 tests passed** (`test_api.py`, `test_feedback_engine.py`, `test_movement_analysis.py`, `test_pose_detection.py`), 0 failures, 0 errors.

### Frontend Production Build
```powershell
npm --prefix frontend run build
```
- **Observed result:** `tsc -b && vite build` **succeeded with 0 errors**, generating `frontend/dist/`.

---

## Current Limitations

- **2D Planar Analysis:** Measurements are derived from 2D image-plane keypoints from a single camera, not 3D motion capture; out-of-plane movement and perspective foreshortening affect projected angles.
- **Camera Perspective & Visibility Sensitivity:** Camera distance, oblique viewing angles, motion blur, lighting, occlusion, and frame-boundary entry/exit reduce keypoint confidence or cause frames to be omitted rather than interpolated.
- **Unvalidated Coaching Feedback:** Output statistics aggregate all valid frames across the clip without phase segmentation (stance/swing/propulsion) and are descriptive only—not clinically validated coaching advice, injury screening, or talent selection criteria.
- **Browser Video Codec Compatibility:** Annotated videos are encoded with OpenCV's MPEG-4 (`mp4v`) codec in an `.mp4` container; some browsers may not decode `mp4v` streams inline. When inline playback fails, the player automatically displays a fallback message with a direct **Download MP4** link.
