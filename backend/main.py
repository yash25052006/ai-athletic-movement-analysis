"""FastAPI application integrating pose tracking, movement analysis, and feedback."""

from dataclasses import asdict
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

if __package__:
    from .feedback_engine import DEFAULT_MIN_COMPARISON_SAMPLES, FeedbackEngine
    from .movement_analysis import (
        DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
        MovementSummary,
        analyze_tracked_sequence,
    )
    from .pose_detection import (
        DEFAULT_SELECTION_STRATEGY,
        SUPPORTED_VIDEO_EXTENSIONS,
        TARGET_SELECTION_STRATEGIES,
        TrackingSummary,
        track_video,
    )
else:
    from feedback_engine import DEFAULT_MIN_COMPARISON_SAMPLES, FeedbackEngine
    from movement_analysis import (
        DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
        MovementSummary,
        analyze_tracked_sequence,
    )
    from pose_detection import (
        DEFAULT_SELECTION_STRATEGY,
        SUPPORTED_VIDEO_EXTENSIONS,
        TARGET_SELECTION_STRATEGIES,
        TrackingSummary,
        track_video,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "annotated_videos"
DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")
_SAFE_OUTPUT_FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+\.mp4$")


class InvalidVideoUploadError(ValueError):
    """Raised when an uploaded file fails video format or stream checks."""


def _sanitize_stem(filename: str) -> str:
    """Extract a filesystem-safe stem from an uploaded filename."""
    raw_stem = Path(filename).stem
    cleaned = _SAFE_STEM_PATTERN.sub("_", raw_stem).strip("_")
    return (cleaned or "video")[:64]


def _validate_upload_metadata(file: UploadFile) -> tuple[str, str]:
    """Validate uploaded filename extension and optional MIME content type."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a valid filename.",
        )

    safe_name = Path(file.filename).name
    extension = Path(safe_name).suffix.lower()
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported video extension '{extension or '(none)'}'. "
                f"Supported extensions: {supported}."
            ),
        )

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type and not (
        content_type.startswith("video/")
        or content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported media type '{content_type}'. "
                "Upload a valid video file."
            ),
        )

    return safe_name, extension


def _validate_analysis_params(
    strategy: str,
    confidence_threshold: float,
    min_samples: int,
) -> tuple[str, float, int]:
    """Validate query/form parameters for tracking, kinematics, and feedback."""
    if strategy not in TARGET_SELECTION_STRATEGIES:
        valid = ", ".join(TARGET_SELECTION_STRATEGIES)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported selection strategy '{strategy}'. Choose from: {valid}.",
        )

    if not math.isfinite(confidence_threshold) or not (
        0.0 <= confidence_threshold <= 1.0
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="confidence_threshold must be a finite number in [0.0, 1.0].",
        )

    if min_samples < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="min_samples must be at least 1.",
        )

    return strategy, float(confidence_threshold), int(min_samples)


async def _save_upload_with_limit(
    file: UploadFile,
    dest_path: Path,
    max_upload_bytes: int,
) -> int:
    """Stream uploaded bytes to dest_path while enforcing non-empty and max size."""
    total_bytes = 0
    with dest_path.open("wb") as out_handle:
        while True:
            chunk = await file.read(_UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=(
                        f"Uploaded video exceeds maximum allowed size of "
                        f"{max_upload_bytes} bytes."
                    ),
                )
            out_handle.write(chunk)

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video file is empty.",
        )

    return total_bytes


def _validate_video_stream(video_path: Path) -> None:
    """Verify the file can be opened by OpenCV and yields a valid first frame."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise InvalidVideoUploadError("Unable to open uploaded video stream.")
        ret, frame = cap.read()
        if not ret or frame is None or frame.ndim < 2:
            raise InvalidVideoUploadError(
                "Uploaded file does not contain a readable video frame."
            )
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            raise InvalidVideoUploadError(
                f"Invalid video frame dimensions ({width}x{height})."
            )
    finally:
        cap.release()


def _serialize_movement_summary(summary: MovementSummary) -> dict[str, Any]:
    """Convert MovementSummary dataclass to a JSON-serializable dict."""
    return asdict(summary)


def _serialize_tracking_summary(summary: TrackingSummary) -> dict[str, Any]:
    """Extract serializable tracking metrics from TrackingSummary."""
    return {
        "total_frames": summary.total_frames,
        "waiting_frames": summary.waiting_frames,
        "tracked_frames": summary.tracked_frames,
        "lost_frames": summary.lost_frames,
        "ordinary_lost_frames": summary.ordinary_lost_frames,
        "likely_boundary_exit_frames": summary.likely_boundary_exit_frames,
        "tracking_percentage": round(summary.tracking_percentage, 4),
        "boundary_exit_note": summary.boundary_exit_note,
        "fps": summary.fps,
    }


def _run_analysis_pipeline(
    input_video_path: Path,
    output_video_path: Path,
    strategy: str,
    confidence_threshold: float,
    min_samples: int,
) -> dict[str, Any]:
    """Execute validation, tracking, angle analysis, and feedback generation."""
    _validate_video_stream(input_video_path)

    try:
        tracking_summary = track_video(
            video_path=input_video_path,
            output_path=output_video_path,
            strategy=strategy,
        )
        per_frame_metrics, movement_summary = analyze_tracked_sequence(
            tracking_summary.tracked_detections,
            fps=tracking_summary.fps,
            confidence_threshold=confidence_threshold,
        )
        feedback_report = FeedbackEngine(
            min_samples=min_samples
        ).generate_feedback(
            movement_summary,
            per_frame_metrics,
        )
    except Exception:
        if output_video_path.exists():
            output_video_path.unlink(missing_ok=True)
        raise

    feedback_payload = feedback_report.to_dict()
    feedback_payload["summary_text"] = feedback_report.format_text()

    return {
        "tracking": _serialize_tracking_summary(tracking_summary),
        "movement_statistics": _serialize_movement_summary(movement_summary),
        "feedback": feedback_payload,
        "output_path": tracking_summary.output_path,
        "fps": tracking_summary.fps,
    }


def _resolve_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    parsed = int(raw)
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def create_app(
    output_dir: Path | str | None = None,
    max_upload_bytes: int | None = None,
    temp_dir: Path | str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_output_dir = Path(
        output_dir
        if output_dir is not None
        else os.environ.get("MOVEMENT_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    ).resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    resolved_max_bytes = (
        int(max_upload_bytes)
        if max_upload_bytes is not None
        else _resolve_env_int(
            "MOVEMENT_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES
        )
    )
    if resolved_max_bytes < 1:
        raise ValueError("max_upload_bytes must be a positive integer.")

    resolved_temp_dir = Path(temp_dir).resolve() if temp_dir is not None else None
    if resolved_temp_dir is not None:
        resolved_temp_dir.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title="AI Athletic Movement Analysis API",
        version="1.0.0",
        description=(
            "CPU-friendly 2D pose tracking, joint angle extraction, and "
            "measurement-grounded neutral feedback API."
        ),
    )
    application.state.output_dir = resolved_output_dir
    application.state.max_upload_bytes = resolved_max_bytes
    application.state.temp_dir = resolved_temp_dir

    @application.get("/health")
    def health_check() -> dict[str, Any]:
        """Return API health status and upload configuration metadata."""
        return {
            "status": "ok",
            "service": "AI Athletic Movement Analysis API",
            "supported_video_extensions": sorted(SUPPORTED_VIDEO_EXTENSIONS),
            "max_upload_bytes": resolved_max_bytes,
            "output_directory": str(resolved_output_dir),
        }

    @application.post("/analyze")
    async def analyze_video(
        file: UploadFile = File(...),
        strategy: str = Form(default=DEFAULT_SELECTION_STRATEGY),
        confidence_threshold: float = Form(
            default=DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD
        ),
        min_samples: int = Form(default=DEFAULT_MIN_COMPARISON_SAMPLES),
    ) -> dict[str, Any]:
        """Upload a sprint/movement video and return tracking, stats, and feedback."""
        try:
            safe_filename, extension = _validate_upload_metadata(file)
            valid_strategy, valid_conf, valid_min_samples = (
                _validate_analysis_params(
                    strategy=strategy,
                    confidence_threshold=confidence_threshold,
                    min_samples=min_samples,
                )
            )

            safe_stem = _sanitize_stem(safe_filename)
            unique_id = uuid.uuid4().hex[:12]
            output_filename = f"{safe_stem}_{unique_id}_tracked.mp4"
            output_video_path = (resolved_output_dir / output_filename).resolve()
            if output_video_path.parent != resolved_output_dir:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid output video filename.",
                )

            with tempfile.TemporaryDirectory(
                prefix="movement_upload_",
                dir=(
                    str(resolved_temp_dir)
                    if resolved_temp_dir is not None
                    else None
                ),
            ) as request_tmp_dir:
                temp_video_path = (
                    Path(request_tmp_dir) / f"upload_{unique_id}{extension}"
                )
                file_size_bytes = await _save_upload_with_limit(
                    file=file,
                    dest_path=temp_video_path,
                    max_upload_bytes=resolved_max_bytes,
                )

                try:
                    result = await run_in_threadpool(
                        _run_analysis_pipeline,
                        temp_video_path,
                        output_video_path,
                        valid_strategy,
                        valid_conf,
                        valid_min_samples,
                    )
                except InvalidVideoUploadError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=str(exc),
                    ) from exc
                except ValueError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=str(exc),
                    ) from exc
                except RuntimeError as exc:
                    message = str(exc)
                    if any(
                        token in message.lower()
                        for token in (
                            "failed to open video",
                            "failed to read",
                            "unreadable frame",
                            "invalid frame dimensions",
                        )
                    ):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Invalid or unreadable video: {message}",
                        ) from exc
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Video processing failed due to an internal error.",
                    ) from exc
                except Exception as exc:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Unexpected error while analyzing uploaded video.",
                    ) from exc

            saved_path = Path(result["output_path"]).resolve()
            return {
                "status": "completed",
                "video": {
                    "original_filename": safe_filename,
                    "size_bytes": file_size_bytes,
                    "strategy": valid_strategy,
                    "confidence_threshold": valid_conf,
                    "min_comparison_samples": valid_min_samples,
                    "fps": result["fps"],
                    "annotated_video_filename": saved_path.name,
                    "annotated_video_path": str(saved_path),
                    "annotated_video_url": f"/outputs/{saved_path.name}",
                },
                "tracking": result["tracking"],
                "movement_statistics": result["movement_statistics"],
                "feedback": result["feedback"],
            }
        finally:
            await file.close()

    @application.get("/outputs/{filename}")
    def get_annotated_video(filename: str) -> FileResponse:
        """Serve a generated annotated video from the controlled output directory."""
        if not _SAFE_OUTPUT_FILENAME_PATTERN.match(filename):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid annotated video filename.",
            )
        target_path = (resolved_output_dir / filename).resolve()
        if (
            target_path.parent != resolved_output_dir
            or not target_path.is_file()
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Annotated video not found.",
            )
        return FileResponse(
            path=target_path,
            media_type="video/mp4",
            filename=filename,
        )

    return application


app = create_app()
