"""Focused API tests for the FastAPI movement analysis integration."""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as api_main  # noqa: E402
import movement_analysis as ma  # noqa: E402
import pose_detection as pd  # noqa: E402


def _build_multipart_body(
    *,
    file_field: tuple[str, str, bytes, str] | None = None,
    form_fields: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    """Build a multipart/form-data payload and its Content-Type header."""
    boundary = "----AntigravityTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []

    if form_fields:
        for name, value in form_fields.items():
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                    f"{value}\r\n"
                ).encode("utf-8")
            )

    if file_field is not None:
        field_name, filename, content, content_type = file_field
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
            + content
            + b"\r\n"
        )

    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


async def _send_asgi_request(
    app,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Execute an HTTP request directly against an ASGI app without httpx."""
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


def _create_sample_mp4_bytes(num_frames: int = 4) -> bytes:
    """Create a small valid MP4 video in memory using OpenCV."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        video_path = Path(tmp_dir) / "sample.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (160, 120))
        if not writer.isOpened():
            raise RuntimeError("Failed to create test MP4 with OpenCV.")
        try:
            for idx in range(num_frames):
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                frame[:, :] = (20 + idx * 10, 40, 60)
                writer.write(frame)
        finally:
            writer.release()
        return video_path.read_bytes()


def _make_fake_estimator():
    """Return a deterministic pose estimator producing valid COCO-17 keypoints."""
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
        ma.LEFT_ANKLE_IDX: (155.0, 95.0, 0.9),  # 90 deg left knee
        ma.RIGHT_ANKLE_IDX: (160.0, 115.0, 0.9),  # 180 deg right knee
    }
    for idx, (x, y, conf) in pose.items():
        kpts[0, idx] = [x, y]
        scores[0, idx] = conf

    def estimator(_frame):
        return kpts.copy(), scores.copy()

    return estimator


class FastAPIIntegrationTests(unittest.TestCase):
    """Tests for FastAPI health, validation, pipeline execution, and cleanup."""

    def setUp(self) -> None:
        self._root_tmp = tempfile.TemporaryDirectory()
        root_path = Path(self._root_tmp.name)
        self.output_dir = root_path / "outputs"
        self.temp_dir = root_path / "uploads"
        self.app = api_main.create_app(
            output_dir=self.output_dir,
            max_upload_bytes=2 * 1024 * 1024,
            temp_dir=self.temp_dir,
        )

    def tearDown(self) -> None:
        self._root_tmp.cleanup()

    def test_health_endpoint_returns_ok_and_config(self) -> None:
        status_code, _, raw = _request(self.app, "GET", "/health")
        self.assertEqual(status_code, 200)
        payload = json.loads(raw.decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(
            payload["supported_video_extensions"], [".avi", ".mkv", ".mov", ".mp4"]
        )
        self.assertEqual(payload["max_upload_bytes"], 2 * 1024 * 1024)

    def test_analyze_valid_video_pipeline_saves_output_and_cleans_temp(
        self,
    ) -> None:
        video_bytes = _create_sample_mp4_bytes(num_frames=4)
        body, content_type = _build_multipart_body(
            file_field=("file", "../sprint_clip.mp4", video_bytes, "video/mp4"),
            form_fields={
                "strategy": "rightmost",
                "confidence_threshold": "0.3",
                "min_samples": "3",
            },
        )

        with mock.patch.object(
            pd,
            "initialize_pose_estimator",
            return_value=_make_fake_estimator(),
        ):
            status_code, _, raw = _request(
                self.app,
                "POST",
                "/analyze",
                headers={"Content-Type": content_type},
                body=body,
            )

        self.assertEqual(status_code, 200)
        payload = json.loads(raw.decode("utf-8"))
        self.assertEqual(payload["status"], "completed")

        # Verify tracking, movement statistics, and feedback sections.
        self.assertEqual(payload["tracking"]["total_frames"], 4)
        self.assertEqual(payload["tracking"]["tracked_frames"], 4)
        self.assertAlmostEqual(
            payload["tracking"]["tracking_percentage"], 100.0
        )

        stats = payload["movement_statistics"]
        self.assertEqual(stats["total_frames"], 4)
        self.assertEqual(stats["frames_with_any_metric"], 4)
        self.assertAlmostEqual(
            stats["left_knee_angle_deg"]["mean_deg"], 90.0, places=4
        )
        self.assertAlmostEqual(
            stats["right_knee_angle_deg"]["mean_deg"], 180.0, places=4
        )
        self.assertAlmostEqual(
            stats["trunk_inclination_deg"]["mean_deg"], 0.0, places=4
        )

        feedback = payload["feedback"]
        self.assertTrue(feedback["knee_comparison"]["comparable"])
        self.assertAlmostEqual(
            feedback["knee_comparison"]["mean_difference_deg"], -90.0, places=4
        )
        self.assertIn("camera_angle_2d", feedback["limitations"])
        self.assertIn("movement_phase", feedback["limitations"])
        self.assertIn("visibility", feedback["limitations"])
        self.assertIn("summary_text", feedback)

        # Verify controlled output file exists and temp upload dir is clean.
        saved_filename = payload["video"]["annotated_video_filename"]
        saved_path = self.output_dir / saved_filename
        self.assertTrue(saved_path.is_file())
        self.assertGreater(saved_path.stat().st_size, 0)
        self.assertNotIn("..", saved_filename)
        self.assertEqual(list(self.temp_dir.iterdir()), [])

        # Verify annotated video can be retrieved from /outputs/{filename}.
        dl_status, dl_headers, dl_bytes = _request(
            self.app, "GET", payload["video"]["annotated_video_url"]
        )
        self.assertEqual(dl_status, 200)
        self.assertEqual(dl_headers.get("content-type"), "video/mp4")
        self.assertGreater(len(dl_bytes), 0)

    def test_rejects_unsupported_extension_and_mime_type(self) -> None:
        # Unsupported file extension.
        body, content_type = _build_multipart_body(
            file_field=("file", "notes.txt", b"hello", "text/plain")
        )
        status_code, _, _ = _request(
            self.app,
            "POST",
            "/analyze",
            headers={"Content-Type": content_type},
            body=body,
        )
        self.assertEqual(status_code, 415)

        # Spoofed extension with non-video MIME type.
        body2, content_type2 = _build_multipart_body(
            file_field=("file", "fake.mp4", b"hello", "text/plain")
        )
        status_code2, _, _ = _request(
            self.app,
            "POST",
            "/analyze",
            headers={"Content-Type": content_type2},
            body=body2,
        )
        self.assertEqual(status_code2, 415)
        self.assertEqual(list(self.temp_dir.iterdir()), [])
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_rejects_empty_and_oversized_uploads_with_cleanup(self) -> None:
        # Empty 0-byte upload.
        empty_body, empty_ct = _build_multipart_body(
            file_field=("file", "empty.mp4", b"", "video/mp4")
        )
        status_empty, _, _ = _request(
            self.app,
            "POST",
            "/analyze",
            headers={"Content-Type": empty_ct},
            body=empty_body,
        )
        self.assertEqual(status_empty, 400)
        self.assertEqual(list(self.temp_dir.iterdir()), [])

        # Exceeds configured max_upload_bytes.
        small_app = api_main.create_app(
            output_dir=self.output_dir,
            max_upload_bytes=100,
            temp_dir=self.temp_dir,
        )
        big_body, big_ct = _build_multipart_body(
            file_field=("file", "big.mp4", b"x" * 256, "video/mp4")
        )
        status_big, _, _ = _request(
            small_app,
            "POST",
            "/analyze",
            headers={"Content-Type": big_ct},
            body=big_body,
        )
        self.assertEqual(status_big, 413)
        self.assertEqual(list(self.temp_dir.iterdir()), [])
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_rejects_corrupt_video_and_invalid_parameters(self) -> None:
        # Corrupt video bytes.
        corrupt_body, corrupt_ct = _build_multipart_body(
            file_field=("file", "corrupt.mp4", b"not-a-real-mp4", "video/mp4")
        )
        status_corrupt, _, raw_corrupt = _request(
            self.app,
            "POST",
            "/analyze",
            headers={"Content-Type": corrupt_ct},
            body=corrupt_body,
        )
        self.assertEqual(status_corrupt, 400)
        self.assertIn("detail", json.loads(raw_corrupt.decode("utf-8")))
        self.assertEqual(list(self.temp_dir.iterdir()), [])
        self.assertEqual(list(self.output_dir.iterdir()), [])

        # Invalid tracking strategy parameter.
        bad_param_body, bad_param_ct = _build_multipart_body(
            file_field=("file", "clip.mp4", b"data", "video/mp4"),
            form_fields={"strategy": "centermost"},
        )
        status_param, _, _ = _request(
            self.app,
            "POST",
            "/analyze",
            headers={"Content-Type": bad_param_ct},
            body=bad_param_body,
        )
        self.assertEqual(status_param, 400)
        self.assertEqual(list(self.temp_dir.iterdir()), [])

    def test_internal_processing_error_returns_500_and_cleans_up(self) -> None:
        video_bytes = _create_sample_mp4_bytes(num_frames=2)
        body, content_type = _build_multipart_body(
            file_field=("file", "clip.mp4", video_bytes, "video/mp4")
        )

        with mock.patch.object(
            pd,
            "initialize_pose_estimator",
            side_effect=RuntimeError("sensitive internal model path"),
        ):
            status_code, _, raw = _request(
                self.app,
                "POST",
                "/analyze",
                headers={"Content-Type": content_type},
                body=body,
            )

        self.assertEqual(status_code, 500)
        detail = json.loads(raw.decode("utf-8"))["detail"]
        self.assertNotIn("sensitive internal model path", detail)
        self.assertEqual(list(self.temp_dir.iterdir()), [])
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_outputs_endpoint_rejects_invalid_and_missing_files(self) -> None:
        bad_status, _, _ = _request(
            self.app, "GET", "/outputs/invalid..name.mp4"
        )
        self.assertEqual(bad_status, 400)

        missing_status, _, _ = _request(
            self.app, "GET", "/outputs/nonexistent_123.mp4"
        )
        self.assertEqual(missing_status, 404)

    def test_async_job_start_poll_and_completion(self) -> None:
        video_bytes = _create_sample_mp4_bytes(num_frames=4)
        body, content_type = _build_multipart_body(
            file_field=("file", "sprint_async.mp4", video_bytes, "video/mp4"),
            form_fields={
                "strategy": "rightmost",
                "confidence_threshold": "0.3",
                "min_samples": "3",
            },
        )

        async def _run_async_flow():
            with mock.patch.object(
                pd,
                "initialize_pose_estimator",
                return_value=_make_fake_estimator(),
            ):
                start_status, _, start_raw = await _send_asgi_request(
                    self.app,
                    "POST",
                    "/analyze/start",
                    headers={"Content-Type": content_type},
                    body=body,
                )
                self.assertEqual(start_status, 202)
                job_id = json.loads(start_raw.decode("utf-8"))["job_id"]

                deadline = time.monotonic() + 10.0
                snapshot = None
                while time.monotonic() < deadline:
                    poll_status, _, poll_raw = await _send_asgi_request(
                        self.app, "GET", f"/analyze/jobs/{job_id}"
                    )
                    self.assertEqual(poll_status, 200)
                    snapshot = json.loads(poll_raw.decode("utf-8"))
                    if snapshot["status"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.05)

                self.assertIsNotNone(snapshot)
                self.assertEqual(snapshot["status"], "completed")
                self.assertEqual(snapshot["stage"], "completed")
                self.assertEqual(snapshot["processed_frames"], 4)
                self.assertEqual(snapshot["total_frames"], 4)
                self.assertEqual(snapshot["progress_percent"], 100.0)
                result = snapshot["result"]
                self.assertEqual(result["tracking"]["tracked_frames"], 4)
                self.assertIn("processing", result)
                self.assertGreaterEqual(result["processing"]["total_time_sec"], 0.0)
                saved_path = self.output_dir / result["video"]["annotated_video_filename"]
                self.assertTrue(saved_path.is_file())
                self.assertEqual(list(self.temp_dir.iterdir()), [])

        asyncio.run(_run_async_flow())

    def test_async_job_cancel_and_invalid_job_lookup(self) -> None:
        bad_status, _, _ = _request(self.app, "GET", "/analyze/jobs/bad!id")
        self.assertEqual(bad_status, 400)

        missing_status, _, _ = _request(
            self.app, "GET", "/analyze/jobs/missingjob1234"
        )
        self.assertEqual(missing_status, 404)

        video_bytes = _create_sample_mp4_bytes(num_frames=6)
        body, content_type = _build_multipart_body(
            file_field=("file", "cancel_clip.mp4", video_bytes, "video/mp4"),
        )
        base_est = _make_fake_estimator()

        def slow_estimator(frame):
            time.sleep(0.05)
            return base_est(frame)

        async def _run_cancel_flow():
            with mock.patch.object(
                pd, "initialize_pose_estimator", return_value=slow_estimator
            ):
                start_status, _, start_raw = await _send_asgi_request(
                    self.app,
                    "POST",
                    "/analyze/start",
                    headers={"Content-Type": content_type},
                    body=body,
                )
                self.assertEqual(start_status, 202)
                job_id = json.loads(start_raw.decode("utf-8"))["job_id"]

                await asyncio.sleep(0.05)
                del_status, _, _ = await _send_asgi_request(
                    self.app, "DELETE", f"/analyze/jobs/{job_id}"
                )
                self.assertEqual(del_status, 200)

                deadline = time.monotonic() + 10.0
                snapshot = None
                while time.monotonic() < deadline:
                    _, _, poll_raw = await _send_asgi_request(
                        self.app, "GET", f"/analyze/jobs/{job_id}"
                    )
                    snapshot = json.loads(poll_raw.decode("utf-8"))
                    if snapshot["status"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.05)

                self.assertIsNotNone(snapshot)
                self.assertEqual(snapshot["status"], "cancelled")
                self.assertEqual(list(self.temp_dir.iterdir()), [])
                self.assertEqual(list(self.output_dir.iterdir()), [])

        asyncio.run(_run_cancel_flow())


if __name__ == "__main__":
    unittest.main()
