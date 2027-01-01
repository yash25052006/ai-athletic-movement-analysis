"""FastAPI application integrating pose tracking, movement analysis, and feedback."""

from fastapi.middleware.cors import CORSMiddleware
import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

if __package__:
    from .feedback_engine import DEFAULT_MIN_COMPARISON_SAMPLES, FeedbackEngine
    from .movement_analysis import (
        DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
        MovementSummary,
        analyze_tracked_sequence,
    )
    from .pdf_report import (
        AthleteReportRequest,
        build_report_filename,
        generate_athlete_pdf_report,
    )
    from .pose_detection import (
        AnalysisCancelledError,
        DEFAULT_SELECTION_STRATEGY,
        SUPPORTED_VIDEO_EXTENSIONS,
        TARGET_SELECTION_STRATEGIES,
        TrackingSummary,
        get_runtime_device_info,
        track_video,
    )
else:
    from feedback_engine import DEFAULT_MIN_COMPARISON_SAMPLES, FeedbackEngine
    from movement_analysis import (
        DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
        MovementSummary,
        analyze_tracked_sequence,
    )
    from pdf_report import (
        AthleteReportRequest,
        build_report_filename,
        generate_athlete_pdf_report,
    )
    from pose_detection import (
        AnalysisCancelledError,
        DEFAULT_SELECTION_STRATEGY,
        SUPPORTED_VIDEO_EXTENSIONS,
        TARGET_SELECTION_STRATEGIES,
        TrackingSummary,
        get_runtime_device_info,
        track_video,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "annotated_videos"
DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_JOB_RETENTION_SECONDS = 900.0
_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")
_SAFE_OUTPUT_FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+\.mp4$")
_SAFE_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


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


def _validate_video_stream(video_path: Path) -> int | None:
    """Verify the file can be opened by OpenCV and return frame count if known."""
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
        raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if math.isfinite(raw_count) and raw_count > 0:
            return int(raw_count)
        return None
    finally:
        cap.release()


@dataclass
class _AnalysisJob:
    """Thread-safe live state for an asynchronous video analysis request."""

    job_id: str
    created_at: float
    started_at: float
    status: str = "queued"
    stage: str = "queued"
    stage_label: str = "Queued for processing"
    processed_frames: int = 0
    total_frames: int | None = None
    execution_device: str = "cpu"
    execution_provider: str = "CPUExecutionProvider"
    result: dict[str, Any] | None = None
    error_detail: str | None = None
    error_status_code: int | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, **kwargs: Any) -> None:
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            elapsed = (
                (self.finished_at or time.perf_counter()) - self.started_at
            )
            progress_percent: float | None = None
            if (
                self.status == "completed"
                and self.total_frames is not None
                and self.total_frames > 0
            ):
                progress_percent = 100.0
            elif self.total_frames is not None and self.total_frames > 0:
                progress_percent = round(
                    min(100.0, (self.processed_frames / self.total_frames) * 100.0),
                    1,
                )

            payload: dict[str, Any] = {
                "job_id": self.job_id,
                "status": self.status,
                "stage": self.stage,
                "stage_label": self.stage_label,
                "processed_frames": self.processed_frames,
                "total_frames": self.total_frames,
                "progress_percent": progress_percent,
                "elapsed_sec": round(max(0.0, elapsed), 2),
                "execution_device": self.execution_device,
                "execution_provider": self.execution_provider,
            }
            if self.result is not None:
                payload["result"] = self.result
            if self.error_detail is not None:
                payload["error"] = {
                    "status_code": self.error_status_code or 500,
                    "detail": self.error_detail,
                }
            return payload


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
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute validation, tracking, angle analysis, and feedback generation."""
    pipeline_t0 = time.perf_counter()

    def _emit(
        stage: str,
        stage_label: str,
        processed_frames: int = 0,
        total_frames: int | None = None,
    ) -> None:
        if progress_callback is None:
            return
        runtime = get_runtime_device_info()
        progress_callback(
            {
                "stage": stage,
                "stage_label": stage_label,
                "processed_frames": processed_frames,
                "total_frames": total_frames,
                "execution_device": runtime.get("device", "cpu"),
                "execution_provider": runtime.get(
                    "execution_provider", "CPUExecutionProvider"
                ),
            }
        )

    _emit("validating_video", "Validating video stream")
    expected_frames = _validate_video_stream(input_video_path)
    if cancel_check is not None and cancel_check():
        raise AnalysisCancelledError("Analysis cancelled by user.")

    try:
        runtime_before = get_runtime_device_info()
        init_label = (
            "Starting pose tracking (model ready)"
            if runtime_before.get("model_loaded")
            else "Initializing pose estimation models"
        )
        _emit("loading_model", init_label, 0, expected_frames)

        def _on_frame_progress(
            processed: int, total: int | None
        ) -> None:
            effective_total = total if total is not None else expected_frames
            label = (
                f"Tracking athlete & estimating poses (frame {processed} / {effective_total})"
                if effective_total
                else f"Tracking athlete & estimating poses (frame {processed})"
            )
            _emit("pose_tracking", label, processed, effective_total)

        t_track0 = time.perf_counter()
        tracking_summary = track_video(
            video_path=input_video_path,
            output_path=output_video_path,
            strategy=strategy,
            progress_callback=_on_frame_progress,
            cancel_check=cancel_check,
        )
        video_tracking_sec = time.perf_counter() - t_track0

        _emit(
            "kinematics",
            "Computing joint and trunk angles",
            tracking_summary.total_frames,
            tracking_summary.total_frames,
        )
        t_kin0 = time.perf_counter()
        per_frame_metrics, movement_summary = analyze_tracked_sequence(
            tracking_summary.tracked_detections,
            fps=tracking_summary.fps,
            confidence_threshold=confidence_threshold,
        )
        kinematics_sec = time.perf_counter() - t_kin0

        _emit(
            "feedback",
            "Validating statistics and generating feedback",
            tracking_summary.total_frames,
            tracking_summary.total_frames,
        )
        t_fb0 = time.perf_counter()
        feedback_report = FeedbackEngine(
            min_samples=min_samples
        ).generate_feedback(
            movement_summary,
            per_frame_metrics,
        )
        feedback_sec = time.perf_counter() - t_fb0
    except Exception:
        if output_video_path.exists():
            output_video_path.unlink(missing_ok=True)
        raise

    total_time_sec = time.perf_counter() - pipeline_t0
    effective_fps = (
        tracking_summary.total_frames / video_tracking_sec
        if video_tracking_sec > 0
        else 0.0
    )

    feedback_payload = feedback_report.to_dict()
    feedback_payload["summary_text"] = feedback_report.format_text()

    return {
        "tracking": _serialize_tracking_summary(tracking_summary),
        "movement_statistics": _serialize_movement_summary(movement_summary),
        "feedback": feedback_payload,
        "output_path": tracking_summary.output_path,
        "fps": tracking_summary.fps,
        "processing": {
            "total_time_sec": round(total_time_sec, 3),
            "video_tracking_sec": round(video_tracking_sec, 3),
            "inference_sec": round(tracking_summary.inference_time_sec, 3),
            "kinematics_sec": round(kinematics_sec, 4),
            "feedback_sec": round(feedback_sec, 4),
            "effective_fps": round(effective_fps, 2),
            "det_calls": tracking_summary.det_calls,
            "pose_calls": tracking_summary.pose_calls,
            "execution_device": tracking_summary.execution_device,
            "execution_provider": tracking_summary.execution_provider,
            "video_codec": tracking_summary.video_codec,
            "model_reused": tracking_summary.model_reused,
        },
    }


def _build_analyze_response(
    *,
    safe_filename: str,
    file_size_bytes: int,
    strategy: str,
    confidence_threshold: float,
    min_samples: int,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the canonical JSON response returned by /analyze and /analyze/jobs."""
    saved_path = Path(result["output_path"]).resolve()
    return {
        "status": "completed",
        "analyzed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "video": {
            "original_filename": safe_filename,
            "size_bytes": file_size_bytes,
            "strategy": strategy,
            "confidence_threshold": confidence_threshold,
            "min_comparison_samples": min_samples,
            "fps": result["fps"],
            "annotated_video_filename": saved_path.name,
            "annotated_video_path": str(saved_path),
            "annotated_video_url": f"/outputs/{saved_path.name}",
        },
        "tracking": result["tracking"],
        "movement_statistics": result["movement_statistics"],
        "feedback": result["feedback"],
        "processing": result["processing"],
    }


def _map_pipeline_exception(exc: Exception) -> tuple[int, str]:
    """Translate internal pipeline exceptions into safe HTTP status and detail."""
    if isinstance(exc, AnalysisCancelledError):
        return 499, "Video analysis was cancelled."
    if isinstance(exc, (InvalidVideoUploadError, ValueError)):
        return status.HTTP_400_BAD_REQUEST, str(exc)
    if isinstance(exc, RuntimeError):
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
            return (
                status.HTTP_400_BAD_REQUEST,
                f"Invalid or unreadable video: {message}",
            )
        return (
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Video processing failed due to an internal error.",
        )
    return (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Unexpected error while analyzing uploaded video.",
    )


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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "https://ai-athletic-movement-analysis.vercel.app",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.output_dir = resolved_output_dir
    application.state.max_upload_bytes = resolved_max_bytes
    application.state.temp_dir = resolved_temp_dir
    application.state.jobs: dict[str, _AnalysisJob] = {}
    application.state.jobs_lock = threading.Lock()

    def _prune_expired_jobs() -> None:
        now = time.perf_counter()
        with application.state.jobs_lock:
            expired = [
                jid
                for jid, j in application.state.jobs.items()
                if j.finished_at is not None
                and (now - j.finished_at) > _JOB_RETENTION_SECONDS
            ]
            for jid in expired:
                application.state.jobs.pop(jid, None)

    @application.get("/health")
    def health_check() -> dict[str, Any]:
        """Return API health status and upload configuration metadata."""
        return {
            "status": "ok",
            "service": "AI Athletic Movement Analysis API",
            "supported_video_extensions": sorted(SUPPORTED_VIDEO_EXTENSIONS),
            "max_upload_bytes": resolved_max_bytes,
            "output_directory": str(resolved_output_dir),
            "runtime": get_runtime_device_info(),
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
                except Exception as exc:
                    err_code, err_detail = _map_pipeline_exception(exc)
                    raise HTTPException(
                        status_code=err_code,
                        detail=err_detail,
                    ) from exc

            return _build_analyze_response(
                safe_filename=safe_filename,
                file_size_bytes=file_size_bytes,
                strategy=valid_strategy,
                confidence_threshold=valid_conf,
                min_samples=valid_min_samples,
                result=result,
            )
        finally:
            await file.close()

    @application.post("/analyze/start")
    async def start_analysis_job(
        file: UploadFile = File(...),
        strategy: str = Form(default=DEFAULT_SELECTION_STRATEGY),
        confidence_threshold: float = Form(
            default=DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD
        ),
        min_samples: int = Form(default=DEFAULT_MIN_COMPARISON_SAMPLES),
    ) -> JSONResponse:
        """Upload a video and start an asynchronous analysis job with live progress."""
        _prune_expired_jobs()
        request_tmp_dir: Path | None = None
        cleanup_in_endpoint = True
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

            request_tmp_dir = Path(
                tempfile.mkdtemp(
                    prefix="movement_upload_",
                    dir=(
                        str(resolved_temp_dir)
                        if resolved_temp_dir is not None
                        else None
                    ),
                )
            )
            temp_video_path = request_tmp_dir / f"upload_{unique_id}{extension}"
            file_size_bytes = await _save_upload_with_limit(
                file=file,
                dest_path=temp_video_path,
                max_upload_bytes=resolved_max_bytes,
            )

            job_id = uuid.uuid4().hex[:16]
            now = time.perf_counter()
            runtime = get_runtime_device_info()
            job = _AnalysisJob(
                job_id=job_id,
                created_at=now,
                started_at=now,
                status="running",
                stage="validating_video",
                stage_label="Starting analysis pipeline",
                execution_device=str(runtime.get("device", "cpu")),
                execution_provider=str(
                    runtime.get("execution_provider", "CPUExecutionProvider")
                ),
            )
            with application.state.jobs_lock:
                application.state.jobs[job_id] = job

            def _on_progress(update_data: dict[str, Any]) -> None:
                job.update(**update_data)

            async def _execute_job() -> None:
                try:
                    result = await run_in_threadpool(
                        _run_analysis_pipeline,
                        temp_video_path,
                        output_video_path,
                        valid_strategy,
                        valid_conf,
                        valid_min_samples,
                        progress_callback=_on_progress,
                        cancel_check=job.cancel_event.is_set,
                    )
                    response_payload = _build_analyze_response(
                        safe_filename=safe_filename,
                        file_size_bytes=file_size_bytes,
                        strategy=valid_strategy,
                        confidence_threshold=valid_conf,
                        min_samples=valid_min_samples,
                        result=result,
                    )
                    total_frames = int(result["tracking"]["total_frames"])
                    job.update(
                        status="completed",
                        stage="completed",
                        stage_label="Analysis completed",
                        processed_frames=total_frames,
                        total_frames=total_frames,
                        execution_device=result["processing"]["execution_device"],
                        execution_provider=result["processing"][
                            "execution_provider"
                        ],
                        result=response_payload,
                        finished_at=time.perf_counter(),
                    )
                except AnalysisCancelledError:
                    job.update(
                        status="cancelled",
                        stage="cancelled",
                        stage_label="Analysis cancelled",
                        finished_at=time.perf_counter(),
                    )
                except Exception as exc:
                    err_code, err_detail = _map_pipeline_exception(exc)
                    job.update(
                        status="failed",
                        stage="failed",
                        stage_label="Analysis failed",
                        error_status_code=err_code,
                        error_detail=err_detail,
                        finished_at=time.perf_counter(),
                    )
                finally:
                    if request_tmp_dir is not None:
                        shutil.rmtree(request_tmp_dir, ignore_errors=True)

            asyncio.create_task(_execute_job())
            cleanup_in_endpoint = False
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={"job_id": job_id, "status": job.status},
            )
        finally:
            await file.close()
            if cleanup_in_endpoint and request_tmp_dir is not None:
                shutil.rmtree(request_tmp_dir, ignore_errors=True)

    @application.get("/analyze/jobs/{job_id}")
    def get_analysis_job(job_id: str) -> dict[str, Any]:
        """Return live progress, stage, or final result for an analysis job."""
        if not _SAFE_JOB_ID_PATTERN.match(job_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid analysis job ID.",
            )
        with application.state.jobs_lock:
            job = application.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis job not found or expired.",
            )
        return job.snapshot()

    @application.delete("/analyze/jobs/{job_id}")
    def cancel_analysis_job(job_id: str) -> dict[str, Any]:
        """Request cancellation for an in-flight analysis job."""
        if not _SAFE_JOB_ID_PATTERN.match(job_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid analysis job ID.",
            )
        with application.state.jobs_lock:
            job = application.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis job not found or expired.",
            )
        job.cancel_event.set()
        snapshot = job.snapshot()
        if snapshot["status"] in ("queued", "running"):
            job.update(stage_label="Cancelling analysis...")
            snapshot = job.snapshot()
        return snapshot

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

    @application.post("/report/pdf")
    async def generate_pdf_report(report_request: AthleteReportRequest) -> Response:
        """Generate an athlete-friendly PDF performance report from analysis results."""
        try:
            pdf_bytes = await run_in_threadpool(
                generate_athlete_pdf_report, report_request
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate PDF performance report.",
            ) from exc

        pdf_filename = build_report_filename(report_request.video.original_filename)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{pdf_filename}"',
                "Cache-Control": "no-store",
            },
        )

    return application


app = create_app()
