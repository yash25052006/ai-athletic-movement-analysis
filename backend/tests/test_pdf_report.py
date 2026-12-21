"""Unit and FastAPI integration tests for athlete PDF performance report generation."""

import asyncio
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from pypdf import PdfReader

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as api_main  # noqa: E402
import movement_analysis as ma  # noqa: E402
import pdf_report  # noqa: E402
import pose_detection as pd  # noqa: E402


def _make_sample_analysis_payload() -> dict:
    """Create a realistic AnalyzeResponse payload matching backend/main.py."""
    return {
        "status": "completed",
        "analyzed_at": "2026-12-20T14:30:00+05:30",
        "video": {
            "original_filename": "sprint_session_trial_01.mp4",
            "size_bytes": 1048576,
            "strategy": "rightmost",
            "confidence_threshold": 0.3,
            "min_comparison_samples": 3,
            "fps": 30.0,
            "annotated_video_filename": "sprint_session_trial_01_abc123def456_tracked.mp4",
            "annotated_video_path": "outputs/annotated_videos/sprint_session_trial_01_abc123def456_tracked.mp4",
            "annotated_video_url": "/outputs/sprint_session_trial_01_abc123def456_tracked.mp4",
        },
        "tracking": {
            "total_frames": 90,
            "waiting_frames": 2,
            "tracked_frames": 82,
            "lost_frames": 6,
            "ordinary_lost_frames": 4,
            "likely_boundary_exit_frames": 2,
            "tracking_percentage": 95.3488,
            "boundary_exit_note": "Target exited frame near the end of the clip.",
            "fps": 30.0,
        },
        "movement_statistics": {
            "total_frames": 90,
            "frames_with_any_metric": 80,
            "left_knee_angle_deg": {
                "valid_count": 76,
                "min_deg": 94.5,
                "max_deg": 171.2,
                "mean_deg": 141.25,
            },
            "right_knee_angle_deg": {
                "valid_count": 74,
                "min_deg": 98.1,
                "max_deg": 169.8,
                "mean_deg": 134.80,
            },
            "left_hip_angle_deg": {
                "valid_count": 75,
                "min_deg": 122.0,
                "max_deg": 174.4,
                "mean_deg": 152.60,
            },
            "right_hip_angle_deg": {
                "valid_count": 72,
                "min_deg": 124.2,
                "max_deg": 173.9,
                "mean_deg": 150.10,
            },
            "trunk_inclination_deg": {
                "valid_count": 79,
                "min_deg": 4.2,
                "max_deg": 16.8,
                "mean_deg": 10.45,
            },
        },
        "feedback": {
            "total_frames": 90,
            "frames_with_any_metric": 80,
            "min_comparison_samples": 3,
            "left_knee": {
                "metric_key": "left_knee_angle_deg",
                "label": "Left knee angle",
                "valid_count": 76,
                "min_deg": 94.5,
                "max_deg": 171.2,
                "mean_deg": 141.25,
                "description": "Left knee angle: 76 valid sample(s); mean 141.25 deg, min 94.50 deg, max 171.20 deg.",
            },
            "right_knee": {
                "metric_key": "right_knee_angle_deg",
                "label": "Right knee angle",
                "valid_count": 74,
                "min_deg": 98.1,
                "max_deg": 169.8,
                "mean_deg": 134.80,
                "description": "Right knee angle: 74 valid sample(s); mean 134.80 deg, min 98.10 deg, max 169.80 deg.",
            },
            "left_hip": {
                "metric_key": "left_hip_angle_deg",
                "label": "Left hip angle",
                "valid_count": 75,
                "min_deg": 122.0,
                "max_deg": 174.4,
                "mean_deg": 152.60,
                "description": "Left hip angle: 75 valid sample(s); mean 152.60 deg, min 122.00 deg, max 174.40 deg.",
            },
            "right_hip": {
                "metric_key": "right_hip_angle_deg",
                "label": "Right hip angle",
                "valid_count": 72,
                "min_deg": 124.2,
                "max_deg": 173.9,
                "mean_deg": 150.10,
                "description": "Right hip angle: 72 valid sample(s); mean 150.10 deg, min 124.20 deg, max 173.90 deg.",
            },
            "trunk": {
                "metric_key": "trunk_inclination_deg",
                "label": "Trunk inclination",
                "valid_count": 79,
                "min_deg": 4.2,
                "max_deg": 16.8,
                "mean_deg": 10.45,
                "description": "Trunk inclination: 79 valid sample(s); mean 10.45 deg, min 4.20 deg, max 16.80 deg.",
            },
            "knee_comparison": {
                "joint": "knee",
                "left_valid_count": 76,
                "right_valid_count": 74,
                "min_samples_required": 3,
                "comparable": True,
                "left_mean_deg": 141.25,
                "right_mean_deg": 134.80,
                "mean_difference_deg": 6.45,
                "abs_mean_difference_deg": 6.45,
                "description": "Knee left/right mean comparison: left mean 141.25 deg, right mean 134.80 deg.",
            },
            "hip_comparison": {
                "joint": "hip",
                "left_valid_count": 75,
                "right_valid_count": 72,
                "min_samples_required": 3,
                "comparable": True,
                "left_mean_deg": 152.60,
                "right_mean_deg": 150.10,
                "mean_difference_deg": 2.50,
                "abs_mean_difference_deg": 2.50,
                "description": "Hip left/right mean comparison: left mean 152.60 deg, right mean 150.10 deg.",
            },
            "limitations": {
                "camera_angle_2d": "2D camera angle: Angles are computed from 2D image-plane keypoints.",
                "movement_phase": "Movement phase: Summary statistics aggregate all valid frames without phase segmentation.",
                "visibility": "Visibility and keypoint confidence: Occlusion and low-confidence keypoints are omitted.",
            },
            "summary_text": "Sequence coverage: 80 of 90 frame(s) contain at least one valid metric.",
        },
        "processing": {
            "total_time_sec": 3.42,
            "video_tracking_sec": 3.10,
            "inference_sec": 2.50,
            "kinematics_sec": 0.02,
            "feedback_sec": 0.01,
            "effective_fps": 29.03,
            "det_calls": 18,
            "pose_calls": 88,
            "execution_device": "cpu",
            "execution_provider": "CPUExecutionProvider",
            "video_codec": "mp4v",
            "model_reused": True,
        },
    }


async def _send_asgi_request(
    app,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    if body and not any(name == b"content-length" for name, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    request_sent = False
    response_done = asyncio.Event()
    response_status = 500
    response_headers: dict[str, str] = {}
    response_body = bytearray()

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await response_done.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal response_status, response_headers
        if message["type"] == "http.response.start":
            response_status = message["status"]
            response_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            response_body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                response_done.set()

    try:
        await app(scope, receive, send)
    finally:
        response_done.set()
    return response_status, response_headers, bytes(response_body)


def _request(
    app,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    return asyncio.run(
        _send_asgi_request(app, method, path, headers=headers, body=body)
    )


def _extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    reader = PdfReader(BytesIO(pdf_bytes))
    return [(page.extract_text() or "") for page in reader.pages]


class PDFReportGeneratorTests(unittest.TestCase):
    """Tests for PDF layout, content accuracy, edge cases, and FastAPI endpoint."""

    def test_generates_valid_pdf_with_all_ten_sections_and_exact_values(self) -> None:
        payload = _make_sample_analysis_payload()
        pdf_bytes = pdf_report.generate_athlete_pdf_report(payload)

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        pages = _extract_pdf_pages(pdf_bytes)
        self.assertGreaterEqual(len(pages), 4)

        # Ensure no unnecessary blank pages exist.
        for page_idx, text in enumerate(pages, start=1):
            self.assertGreater(
                len(text.strip()),
                60,
                f"Page {page_idx} appears unexpectedly sparse or blank.",
            )

        full_text = "\n".join(pages)
        # Cover page & project branding
        self.assertIn("AI Athletic Movement Analysis", pages[0])
        self.assertIn("sprint_session_trial_01.mp4", pages[0])

        # All 10 required sections
        required_sections = [
            "1. Athlete Session Overview",
            "2. Overall Analysis Summary",
            "3. Positive Observations",
            "4. Areas That May Need Attention",
            "5. Movement Measurement Details",
            "6. Personalized Improvement Suggestions",
            "7. Runner Development Guide",
            "8. Progress Tracking",
            "9. Limitations and Safety",
            "10. Conclusion and Next Steps",
        ]
        for heading in required_sections:
            self.assertIn(heading, full_text)

        # Exact numerical metrics match dashboard payload
        for expected_token in (
            "3.00 s",
            "30.00 fps",
            "95.35%",
            "141.25°",
            "134.80°",
            "152.60°",
            "150.10°",
            "10.45°",
            "6.45°",
            "2.50°",
            "CPUExecutionProvider",
        ):
            self.assertIn(expected_token, full_text)

        # Runner development topics
        for topic in (
            "Warm-Up",
            "Cool-Down",
            "Running Endurance",
            "Lower-Body Strength",
            "Mobility & Flexibility",
            "Recovery & Rest",
            "Training Consistency",
            "Hydration & Basic Nutrition",
        ):
            self.assertIn(topic, full_text)

        # Baseline state when no previous sessions exist
        self.assertIn("Baseline Report", full_text)
        self.assertIn("No Previous Session Data Available", full_text)

        # Safety & accuracy disclaimers
        self.assertIn("not a medical diagnostic system", full_text.lower())
        self.assertIn("does not predict injuries", full_text.lower())
        self.assertNotIn("abnormal", full_text.lower())

        # Footer page numbers on content pages
        self.assertIn(f"Page 2 of {len(pages)}", pages[1])

    def test_handles_zero_samples_missing_fps_and_long_filenames(self) -> None:
        payload = _make_sample_analysis_payload()
        payload["video"]["original_filename"] = (
            "very_long_athlete_track_trial_camera_view_angle_2_1080p_60fps_recording.mp4"
        )
        payload["video"]["fps"] = None
        payload["tracking"]["fps"] = None
        payload["tracking"]["tracked_frames"] = 0
        payload["tracking"]["tracking_percentage"] = 0.0
        payload["tracking"]["ordinary_lost_frames"] = 0
        payload["movement_statistics"]["frames_with_any_metric"] = 0
        payload["feedback"]["frames_with_any_metric"] = 0

        for key in ("left_knee", "right_knee", "left_hip", "right_hip", "trunk"):
            payload["feedback"][key]["valid_count"] = 0
            payload["feedback"][key]["min_deg"] = None
            payload["feedback"][key]["max_deg"] = None
            payload["feedback"][key]["mean_deg"] = None

        for comp_key in ("knee_comparison", "hip_comparison"):
            payload["feedback"][comp_key]["left_valid_count"] = 0
            payload["feedback"][comp_key]["right_valid_count"] = 0
            payload["feedback"][comp_key]["comparable"] = False
            payload["feedback"][comp_key]["left_mean_deg"] = None
            payload["feedback"][comp_key]["right_mean_deg"] = None
            payload["feedback"][comp_key]["mean_difference_deg"] = None
            payload["feedback"][comp_key]["abs_mean_difference_deg"] = None

        payload["processing"] = None

        pdf_bytes = pdf_report.generate_athlete_pdf_report(payload)
        pages = _extract_pdf_pages(pdf_bytes)
        full_text = "\n".join(pages)

        self.assertGreaterEqual(len(pages), 4)
        self.assertIn("Unavailable", full_text)
        self.assertIn("N/A", full_text)
        self.assertIn("Not reported", full_text)

    def test_progress_tracking_compares_prior_session_and_ignores_self(self) -> None:
        payload = _make_sample_analysis_payload()
        payload["previous_sessions"] = [
            {
                "session_id": "earlier_session_1_tracked.mp4",
                "analyzed_at": "2026-12-19T10:00:00+05:30",
                "original_filename": "earlier_sprint.mp4",
                "total_frames": 80,
                "tracked_frames": 70,
                "frames_with_any_metric": 68,
                "tracking_percentage": 87.5,
                "left_knee_mean_deg": 138.0,
                "right_knee_mean_deg": 133.0,
                "left_hip_mean_deg": 150.0,
                "right_hip_mean_deg": 149.0,
                "trunk_mean_deg": 11.45,
            },
            # Duplicate of current session must be ignored
            {
                "session_id": payload["video"]["annotated_video_filename"],
                "analyzed_at": payload["analyzed_at"],
                "original_filename": payload["video"]["original_filename"],
                "total_frames": 90,
                "tracked_frames": 82,
                "frames_with_any_metric": 80,
                "tracking_percentage": 95.3488,
                "left_knee_mean_deg": 141.25,
                "right_knee_mean_deg": 134.80,
                "left_hip_mean_deg": 152.60,
                "right_hip_mean_deg": 150.10,
                "trunk_mean_deg": 10.45,
            },
        ]

        pdf_bytes = pdf_report.generate_athlete_pdf_report(payload)
        full_text = "\n".join(_extract_pdf_pages(pdf_bytes))

        self.assertIn("earlier_sprint.mp4", full_text)
        self.assertIn("138.00°", full_text)
        self.assertIn("+3.25°", full_text)  # 141.25 - 138.00
        self.assertIn("-1.00°", full_text)  # 10.45 - 11.45
        self.assertNotIn("No Previous Session Data Available", full_text)

    def test_report_pdf_endpoint_and_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_dir = root / "outputs"
            temp_dir = root / "uploads"
            app = api_main.create_app(
                output_dir=output_dir,
                max_upload_bytes=2 * 1024 * 1024,
                temp_dir=temp_dir,
            )

            # Create minimal valid MP4 video
            video_path = root / "demo_clip.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (160, 120))
            try:
                for idx in range(4):
                    frame = np.zeros((120, 160, 3), dtype=np.uint8)
                    frame[:, :] = (30 + idx * 15, 50, 70)
                    writer.write(frame)
            finally:
                writer.release()
            video_bytes = video_path.read_bytes()

            kpts = np.zeros((1, 17, 2), dtype=float)
            scores = np.zeros((1, 17), dtype=float)
            pose = {
                0: (150.0, 20.0, 0.9),
                1: (148.0, 18.0, 0.9),
                2: (152.0, 18.0, 0.9),
                ma.LEFT_SHOULDER_IDX: (140.0, 40.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (160.0, 40.0, 0.9),
                ma.LEFT_HIP_IDX: (140.0, 70.0, 0.9),
                ma.RIGHT_HIP_IDX: (160.0, 70.0, 0.9),
                ma.LEFT_KNEE_IDX: (140.0, 95.0, 0.9),
                ma.RIGHT_KNEE_IDX: (160.0, 95.0, 0.9),
                ma.LEFT_ANKLE_IDX: (155.0, 95.0, 0.9),  # 90 deg
                ma.RIGHT_ANKLE_IDX: (160.0, 115.0, 0.9),  # 180 deg
            }
            for idx, (x, y, conf) in pose.items():
                kpts[0, idx] = [x, y]
                scores[0, idx] = conf

            boundary = "----TestBoundaryPDFReport123"
            multipart_body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="demo_runner.mp4"\r\n'
                "Content-Type: video/mp4\r\n\r\n"
            ).encode("utf-8") + video_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

            with mock.patch.object(
                pd,
                "initialize_pose_estimator",
                return_value=lambda _frame: (kpts.copy(), scores.copy()),
            ):
                analyze_status, _, analyze_raw = _request(
                    app,
                    "POST",
                    "/analyze",
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    body=multipart_body,
                )

            self.assertEqual(analyze_status, 200)
            analyze_json = json.loads(analyze_raw.decode("utf-8"))
            self.assertIn("analyzed_at", analyze_json)

            # Generate PDF directly from the actual /analyze response
            pdf_status, pdf_headers, pdf_bytes = _request(
                app,
                "POST",
                "/report/pdf",
                headers={"Content-Type": "application/json"},
                body=json.dumps(analyze_json).encode("utf-8"),
            )
            self.assertEqual(pdf_status, 200)
            self.assertEqual(pdf_headers.get("content-type"), "application/pdf")
            self.assertIn(
                "demo_runner_performance_report.pdf",
                pdf_headers.get("content-disposition", ""),
            )
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

            full_text = "\n".join(_extract_pdf_pages(pdf_bytes))
            self.assertIn("demo_runner.mp4", full_text)
            self.assertIn("90.00°", full_text)
            self.assertIn("180.00°", full_text)
            self.assertIn("0.00°", full_text)

            # Invalid payload returns 422
            bad_status, _, _ = _request(
                app,
                "POST",
                "/report/pdf",
                headers={"Content-Type": "application/json"},
                body=json.dumps({"invalid": True}).encode("utf-8"),
            )
            self.assertEqual(bad_status, 422)


if __name__ == "__main__":
    unittest.main()
