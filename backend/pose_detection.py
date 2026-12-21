"""Pose estimation, first-frame preview, and optimized athlete tracking."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from rtmlib import Body

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_CONFIDENCE_THRESHOLD = 0.3
DEFAULT_FALLBACK_FPS = 30.0
TARGET_SELECTION_STRATEGIES = ("rightmost", "leftmost", "largest")
DEFAULT_SELECTION_STRATEGY = "rightmost"

# Conservative thresholds for reporting likely frame-boundary exits.
BOUNDARY_EXIT_MARGIN_RATIO = 0.03
MIN_BOUNDARY_EXIT_MARGIN_PX = 25.0
MIN_EXIT_UNRECOVERED_FRAMES = 3

# Tighter edge tolerance for detecting limb/bbox clipping during tracking:
# 1.5% of frame dimension (min 10 px) avoids updating reference scale when a
# subject is partially cut off at a border while leaving normal center motion untouched.
EDGE_CLIP_MARGIN_RATIO = 0.015
MIN_EDGE_CLIP_MARGIN_PX = 10.0
MIN_RELIABLE_SCALE_KEYPOINTS = 14

# Tracking thresholds (CPU-only spatial tracking without Re-ID embeddings).
MIN_VALID_KEYPOINTS = 4
INIT_MIN_VALID_KEYPOINTS = 8
INIT_MIN_MEAN_CONFIDENCE = 0.45
MIN_BBOX_HEIGHT_PX = 20.0
MIN_BBOX_WIDTH_PX = 5.0
PROMINENT_HEIGHT_RATIO = 0.4

MIN_IOU_CONSECUTIVE = 0.15
MAX_NORM_DIST_CONSECUTIVE = 0.40
MAX_HARD_NORM_DIST = 0.65
MIN_SCALE_RATIO = 0.55
MAX_SCALE_RATIO = 1.75
MIN_POSTURE_SCALE_RATIO = 0.40
POSTURE_EXCEPTION_MIN_IOU = 0.30
POSTURE_EXCEPTION_MAX_NORM_DIST = 0.25
MAX_PARTIAL_TO_FULL_SCALE_RATIO = 3.0
PARTIAL_EXPANSION_MIN_IOU = 0.25
PARTIAL_EXPANSION_MAX_NORM_DIST = 0.25

MAX_REACQUIRE_GAP_FRAMES = 15
MIN_IOU_REACQUIRE = 0.25
MAX_NORM_DIST_REACQUIRE = 0.45
MIN_IOU_REACQUIRE_STATIONARY = 0.10
MAX_NORM_DIST_REACQUIRE_STATIONARY = 0.20
AMBIGUITY_SCORE_MARGIN = 0.12

TORSO_KEYPOINT_INDICES = (5, 6, 11, 12)
MIN_VALID_TORSO_KEYPOINTS = 2

# Tracking-guided inference optimization parameters.
MIN_ROI_TRACKED_FRAMES = 3
DET_REFRESH_INTERVAL_SINGLE = 5
DET_REFRESH_INTERVAL_MULTI = 2
MIN_ROI_VALID_KEYPOINTS = 6
MAX_ROI_VELOCITY_PX = 120.0
_EMPTY_KEYPOINTS = np.empty((0, 0, 2), dtype=float)
_EMPTY_SCORES = np.empty((0, 0), dtype=float)

TARGET_COLOR_BGR = (0, 255, 0)
OTHER_PERSON_COLOR_BGR = (150, 150, 150)
LOST_STATUS_COLOR_BGR = (0, 0, 255)
WAITING_STATUS_COLOR_BGR = (0, 215, 255)

# Standard COCO 17-keypoint body skeleton connections.
COCO_SKELETON_CONNECTIONS = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

PERSON_COLORS_BGR = (
    (0, 255, 0),
    (255, 200, 0),
    (0, 165, 255),
    (255, 0, 255),
)


@dataclass(frozen=True)
class PersonDetection:
    """Single detected person with bounding box, diagonal, and centroids."""

    person_index: int
    keypoints: np.ndarray
    scores: np.ndarray
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    torso_centroid: tuple[float, float]
    diagonal: float
    valid_keypoint_count: int
    mean_confidence: float

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass(frozen=True)
class LastValidTrackState:
    """Last confirmed target athlete state, kept separate from lost frames."""

    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    torso_centroid: tuple[float, float]
    height: float
    diagonal: float
    last_seen_frame_idx: int
    reference_height: float | None = None
    reference_diagonal: float | None = None


@dataclass(frozen=True)
class TrackingSummary:
    """Summary metrics produced by frame-by-frame athlete tracking."""

    total_frames: int
    tracked_frames: int
    lost_frames: int
    ordinary_lost_frames: int
    likely_boundary_exit_frames: int
    tracking_percentage: float
    boundary_exit_note: str
    output_path: Path
    waiting_frames: int = 0
    fps: float | None = None
    tracked_detections: tuple[tuple[int, PersonDetection | None], ...] = ()
    processing_time_sec: float = 0.0
    inference_time_sec: float = 0.0
    det_calls: int = 0
    pose_calls: int = 0
    execution_device: str = "cpu"
    execution_provider: str = "CPUExecutionProvider"
    video_codec: str = "mp4v"
    model_reused: bool = False


class AnalysisCancelledError(RuntimeError):
    """Raised when an active video analysis job is cancelled by the caller."""


_ESTIMATOR_LOCK = threading.Lock()
_CACHED_ESTIMATOR: Body | None = None
_CACHED_DEVICE_INFO: dict[str, Any] = {
    "device": "cpu",
    "execution_provider": "CPUExecutionProvider",
    "available_providers": list(ort.get_available_providers()),
    "cuda_available": "CUDAExecutionProvider" in ort.get_available_providers(),
    "fallback_reason": None,
}


def _warmup_estimator(estimator: Any) -> None:
    """Run a lightweight warmup inference so ONNX Runtime arenas initialize once."""
    dummy = np.zeros((128, 128, 3), dtype=np.uint8)
    if hasattr(estimator, "det_model") and hasattr(estimator, "pose_model"):
        _ = estimator.det_model(dummy)
        _ = estimator.pose_model(dummy, bboxes=[[16, 16, 96, 112]])
    else:
        _ = estimator(dummy)


def _init_body_for_device(device: str) -> Body:
    """Initialize RTMLib Body for the specified execution device ('cpu' or 'cuda')."""
    estimator = Body(
        mode="balanced",
        backend="onnxruntime",
        device=device,
    )
    _warmup_estimator(estimator)
    return estimator


def initialize_pose_estimator(device: str | None = None) -> Body:
    """Initialize and return the RTMLib Body pose estimator (GPU with CPU fallback)."""
    requested = (
        device
        if device is not None
        else os.environ.get("MOVEMENT_POSE_DEVICE", "auto")
    ).strip().lower()
    available_providers = list(ort.get_available_providers())
    cuda_in_ort = "CUDAExecutionProvider" in available_providers
    fallback_reason: str | None = None

    if requested in ("auto", "cuda") and cuda_in_ort:
        try:
            estimator = _init_body_for_device("cuda")
            _CACHED_DEVICE_INFO.update(
                {
                    "device": "cuda",
                    "execution_provider": "CUDAExecutionProvider",
                    "available_providers": available_providers,
                    "cuda_available": True,
                    "fallback_reason": None,
                }
            )
            return estimator
        except Exception as exc:
            fallback_reason = (
                f"CUDAExecutionProvider initialization failed ({exc}); "
                "using CPUExecutionProvider."
            )
            print(f"Warning: {fallback_reason}")
    elif requested == "cuda" and not cuda_in_ort:
        fallback_reason = (
            "CUDA requested but onnxruntime does not expose CUDAExecutionProvider "
            f"(available: {available_providers}); using CPUExecutionProvider."
        )
        print(f"Warning: {fallback_reason}")
    elif not cuda_in_ort:
        fallback_reason = (
            "ONNX Runtime CUDAExecutionProvider is not installed; "
            "using CPUExecutionProvider."
        )

    try:
        estimator = _init_body_for_device("cpu")
        _CACHED_DEVICE_INFO.update(
            {
                "device": "cpu",
                "execution_provider": "CPUExecutionProvider",
                "available_providers": available_providers,
                "cuda_available": cuda_in_ort,
                "fallback_reason": fallback_reason,
            }
        )
        return estimator
    except Exception as exc:
        raise RuntimeError(
            "Failed to initialize RTMLib Body pose estimator "
            "(mode='balanced', backend='onnxruntime', device='cpu'). "
            "Ensure 'rtmlib' and 'onnxruntime' are properly installed "
            "and model weights are accessible."
        ) from exc


_ORIGINAL_INITIALIZE_POSE_ESTIMATOR = initialize_pose_estimator


def get_pose_estimator() -> tuple[Any, bool, dict[str, Any]]:
    """Return a cached pose estimator singleton, respecting test mocks.

    Returns (estimator, model_reused, device_info).
    """
    if initialize_pose_estimator is not _ORIGINAL_INITIALIZE_POSE_ESTIMATOR:
        estimator = initialize_pose_estimator()
        return estimator, False, dict(_CACHED_DEVICE_INFO)

    global _CACHED_ESTIMATOR
    with _ESTIMATOR_LOCK:
        if _CACHED_ESTIMATOR is not None:
            return _CACHED_ESTIMATOR, True, dict(_CACHED_DEVICE_INFO)
        _CACHED_ESTIMATOR = initialize_pose_estimator()
        return _CACHED_ESTIMATOR, False, dict(_CACHED_DEVICE_INFO)


def get_runtime_device_info() -> dict[str, Any]:
    """Return current ONNX Runtime provider and active pose device metadata."""
    info = dict(_CACHED_DEVICE_INFO)
    info["model_loaded"] = _CACHED_ESTIMATOR is not None
    return info


def find_first_sample_video(sample_dir: Path) -> Path:
    """Return the first supported video file found inside sample_dir."""
    if not sample_dir.is_dir():
        raise FileNotFoundError(
            f"Sample videos directory not found: {sample_dir}"
        )

    for path in sorted(sample_dir.iterdir()):
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            and not path.stem.endswith("_tracked")
        ):
            return path

    supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
    raise FileNotFoundError(
        f"No supported video file ({supported}) found in: {sample_dir}"
    )


def resolve_input_video(
    video_arg: str | Path | None, sample_dir: Path
) -> Path:
    """Resolve an explicit video path/name or fall back to the first sample."""
    if video_arg is None:
        return find_first_sample_video(sample_dir)

    candidate = Path(video_arg)
    if candidate.is_file():
        return candidate

    in_sample_dir = sample_dir / candidate
    if in_sample_dir.is_file():
        return in_sample_dir

    raise FileNotFoundError(
        f"Specified video not found as path or inside {sample_dir}: {video_arg}"
    )


def _normalize_detections(
    keypoints, scores
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize keypoints to (N, K, 2+) and scores to (N, K)."""
    if keypoints is None or np.asarray(keypoints).size == 0:
        return np.empty((0, 0, 2), dtype=float), np.empty((0, 0), dtype=float)

    kpts = np.asarray(keypoints, dtype=float)
    if kpts.ndim == 2:
        kpts = kpts[np.newaxis, ...]
    elif kpts.ndim != 3 or kpts.shape[0] == 0:
        return np.empty((0, 0, 2), dtype=float), np.empty((0, 0), dtype=float)

    if scores is None or np.asarray(scores).size == 0:
        conf = np.ones(kpts.shape[:2], dtype=float)
    else:
        conf = np.asarray(scores, dtype=float)
        if conf.ndim == 1:
            conf = conf[np.newaxis, :]

    return kpts, conf


def _draw_person_skeleton(
    image: np.ndarray,
    person_kpts: np.ndarray,
    person_conf: np.ndarray,
    line_color: tuple[int, int, int],
    point_color: tuple[int, int, int],
    line_thickness: int,
    point_radius: int,
    confidence_threshold: float,
) -> None:
    """Draw skeleton lines and keypoints for a single person onto image."""
    num_kpts = person_kpts.shape[0]

    def is_valid_point(idx: int) -> bool:
        if idx >= num_kpts or idx >= person_conf.shape[0]:
            return False
        x, y = person_kpts[idx, 0], person_kpts[idx, 1]
        return bool(
            np.isfinite(x)
            and np.isfinite(y)
            and person_conf[idx] >= confidence_threshold
        )

    for start_idx, end_idx in COCO_SKELETON_CONNECTIONS:
        if is_valid_point(start_idx) and is_valid_point(end_idx):
            pt1 = (
                int(round(person_kpts[start_idx, 0])),
                int(round(person_kpts[start_idx, 1])),
            )
            pt2 = (
                int(round(person_kpts[end_idx, 0])),
                int(round(person_kpts[end_idx, 1])),
            )
            cv2.line(
                image, pt1, pt2, line_color, line_thickness, lineType=cv2.LINE_AA
            )

    for kpt_idx in range(num_kpts):
        if is_valid_point(kpt_idx):
            center = (
                int(round(person_kpts[kpt_idx, 0])),
                int(round(person_kpts[kpt_idx, 1])),
            )
            cv2.circle(
                image,
                center,
                point_radius,
                point_color,
                -1,
                lineType=cv2.LINE_AA,
            )


def draw_poses_on_frame(
    frame: np.ndarray,
    keypoints,
    scores,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[np.ndarray, int]:
    """Draw keypoints and skeleton connections for all detected people."""
    annotated = frame.copy()
    kpts, conf = _normalize_detections(keypoints, scores)
    num_people = kpts.shape[0]

    for person_idx in range(num_people):
        person_kpts = kpts[person_idx]
        person_conf = (
            conf[person_idx]
            if person_idx < conf.shape[0]
            else np.ones(person_kpts.shape[0], dtype=float)
        )
        color = PERSON_COLORS_BGR[person_idx % len(PERSON_COLORS_BGR)]
        _draw_person_skeleton(
            annotated,
            person_kpts,
            person_conf,
            line_color=color,
            point_color=(0, 0, 255),
            line_thickness=2,
            point_radius=4,
            confidence_threshold=confidence_threshold,
        )

    return annotated, num_people


def extract_person_detections(
    keypoints,
    scores,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    min_valid_keypoints: int = MIN_VALID_KEYPOINTS,
) -> list[PersonDetection]:
    """Build filtered PersonDetection summaries from raw estimator outputs."""
    kpts, conf = _normalize_detections(keypoints, scores)
    detections: list[PersonDetection] = []

    for person_idx in range(kpts.shape[0]):
        person_kpts = kpts[person_idx]
        person_conf = (
            conf[person_idx]
            if person_idx < conf.shape[0]
            else np.ones(person_kpts.shape[0], dtype=float)
        )
        valid_len = min(person_kpts.shape[0], person_conf.shape[0])
        if valid_len == 0:
            continue

        xy = person_kpts[:valid_len, :2]
        c = person_conf[:valid_len]
        valid_mask = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1]) & (
            c >= confidence_threshold
        )
        valid_count = int(np.sum(valid_mask))
        if valid_count < min_valid_keypoints:
            continue

        valid_xy = xy[valid_mask]
        x_min, y_min = valid_xy.min(axis=0)
        x_max, y_max = valid_xy.max(axis=0)
        width = float(x_max - x_min)
        height = float(y_max - y_min)
        if height < MIN_BBOX_HEIGHT_PX or width < MIN_BBOX_WIDTH_PX:
            continue

        cx, cy = valid_xy.mean(axis=0)
        torso_points: list[np.ndarray] = []
        for idx in TORSO_KEYPOINT_INDICES:
            if idx < valid_len and valid_mask[idx]:
                torso_points.append(xy[idx])
        if len(torso_points) >= MIN_VALID_TORSO_KEYPOINTS:
            torso_arr = np.asarray(torso_points, dtype=float)
            torso_cx, torso_cy = torso_arr.mean(axis=0)
        else:
            torso_cx, torso_cy = cx, cy

        diagonal = math.hypot(width, height)
        detections.append(
            PersonDetection(
                person_index=person_idx,
                keypoints=person_kpts,
                scores=person_conf,
                bbox=(float(x_min), float(y_min), float(x_max), float(y_max)),
                centroid=(float(cx), float(cy)),
                torso_centroid=(float(torso_cx), float(torso_cy)),
                diagonal=float(diagonal),
                valid_keypoint_count=valid_count,
                mean_confidence=float(np.mean(c[valid_mask])),
            )
        )

    return detections


def filter_initial_target_candidates(
    detections: list[PersonDetection],
    min_valid_keypoints: int = INIT_MIN_VALID_KEYPOINTS,
    min_mean_confidence: float = INIT_MIN_MEAN_CONFIDENCE,
) -> list[PersonDetection]:
    """Filter detections for initial target acquisition only."""
    return [
        det
        for det in detections
        if det.valid_keypoint_count >= min_valid_keypoints
        and det.mean_confidence >= min_mean_confidence
    ]


def select_target_athlete(
    detections: list[PersonDetection],
    strategy: str = DEFAULT_SELECTION_STRATEGY,
) -> PersonDetection:
    """Select the target athlete from initial detections by strategy."""
    if strategy not in TARGET_SELECTION_STRATEGIES:
        valid = ", ".join(TARGET_SELECTION_STRATEGIES)
        raise ValueError(
            f"Unsupported selection strategy '{strategy}'. Choose from: {valid}"
        )

    eligible = filter_initial_target_candidates(detections)
    if not eligible:
        raise RuntimeError(
            "No valid athlete detections passed the initial acquisition "
            "quality gate; cannot initialize target tracking."
        )

    if strategy == "largest":
        return max(
            eligible,
            key=lambda det: (
                det.height,
                det.width * det.height,
                det.mean_confidence,
            ),
        )

    max_height = max(det.height for det in eligible)
    prominent = [
        det
        for det in eligible
        if det.height >= PROMINENT_HEIGHT_RATIO * max_height
    ]
    candidates = prominent if prominent else eligible

    if strategy == "rightmost":
        return max(
            candidates,
            key=lambda det: (det.centroid[0], det.height, det.mean_confidence),
        )

    return min(
        candidates,
        key=lambda det: (det.centroid[0], -det.height, -det.mean_confidence),
    )


def try_select_initial_target(
    detections: list[PersonDetection],
    strategy: str = DEFAULT_SELECTION_STRATEGY,
) -> PersonDetection | None:
    """Return initial target athlete if any candidate passes the quality gate."""
    if strategy not in TARGET_SELECTION_STRATEGIES:
        valid = ", ".join(TARGET_SELECTION_STRATEGIES)
        raise ValueError(
            f"Unsupported selection strategy '{strategy}'. Choose from: {valid}"
        )

    eligible = filter_initial_target_candidates(detections)
    if not eligible:
        return None
    return select_target_athlete(eligible, strategy=strategy)


def select_rightmost_prominent_athlete(
    detections: list[PersonDetection],
) -> PersonDetection:
    """Select the rightmost prominent athlete from first-frame detections."""
    return select_target_athlete(detections, strategy="rightmost")


def compute_bbox_iou(
    bbox_a: tuple[float, float, float, float],
    bbox_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Union (IoU) between two (x1, y1, x2, y2) boxes."""
    inter_x1 = max(bbox_a[0], bbox_b[0])
    inter_y1 = max(bbox_a[1], bbox_b[1])
    inter_x2 = min(bbox_a[2], bbox_b[2])
    inter_y2 = min(bbox_a[3], bbox_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1]))
    area_b = max(0.0, (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1]))
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def is_edge_clipped(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
) -> bool:
    """Return True if bbox touches or falls within the frame-edge clip margin."""
    if frame_width <= 0 or frame_height <= 0:
        return False
    margin_x = max(MIN_EDGE_CLIP_MARGIN_PX, frame_width * EDGE_CLIP_MARGIN_RATIO)
    margin_y = max(
        MIN_EDGE_CLIP_MARGIN_PX, frame_height * EDGE_CLIP_MARGIN_RATIO
    )
    x1, y1, x2, y2 = bbox
    return (
        x1 <= margin_x
        or x2 >= frame_width - margin_x
        or y1 <= margin_y
        or y2 >= frame_height - margin_y
    )


def is_reliable_full_body_detection(
    det: PersonDetection,
    frame_width: int,
    frame_height: int,
) -> bool:
    """Return True if det has >= 14 valid keypoints and is not edge-clipped."""
    return (
        det.valid_keypoint_count >= MIN_RELIABLE_SCALE_KEYPOINTS
        and not is_edge_clipped(det.bbox, frame_width, frame_height)
    )


def initialize_track_state(
    target: PersonDetection,
    frame_width: int,
    frame_height: int,
    frame_idx: int = 0,
) -> LastValidTrackState:
    """Initialize confirmed tracking state with optional reference scale."""
    reliable = is_reliable_full_body_detection(
        target, frame_width, frame_height
    )
    return LastValidTrackState(
        bbox=target.bbox,
        centroid=target.centroid,
        torso_centroid=target.torso_centroid,
        height=target.height,
        diagonal=target.diagonal,
        last_seen_frame_idx=frame_idx,
        reference_height=target.height if reliable else None,
        reference_diagonal=target.diagonal if reliable else None,
    )


def update_track_state(
    last_state: LastValidTrackState,
    matched: PersonDetection,
    frame_idx: int,
    frame_width: int,
    frame_height: int,
) -> LastValidTrackState:
    """Update confirmed state while preserving reliable full-body reference scale."""
    reliable = is_reliable_full_body_detection(
        matched, frame_width, frame_height
    )
    ref_height = (
        matched.height if reliable else last_state.reference_height
    )
    ref_diagonal = (
        matched.diagonal if reliable else last_state.reference_diagonal
    )
    return LastValidTrackState(
        bbox=matched.bbox,
        centroid=matched.centroid,
        torso_centroid=matched.torso_centroid,
        height=matched.height,
        diagonal=matched.diagonal,
        last_seen_frame_idx=frame_idx,
        reference_height=ref_height,
        reference_diagonal=ref_diagonal,
    )


def match_target_athlete(
    detections: list[PersonDetection],
    last_state: LastValidTrackState,
    frame_idx: int,
) -> PersonDetection | None:
    """Match the target athlete using gated IoU and torso-centroid proximity.

    Returns None when no candidate satisfies the gates or when candidates are
    ambiguous, preventing silent identity switches to another person.
    """
    frame_gap = frame_idx - last_state.last_seen_frame_idx
    if frame_gap <= 0 or frame_gap > MAX_REACQUIRE_GAP_FRAMES or not detections:
        return None

    is_reacquiring = frame_gap > 1
    active_ref_height = (
        last_state.reference_height
        if last_state.reference_height is not None
        else last_state.height
    )
    active_ref_diagonal = (
        last_state.reference_diagonal
        if last_state.reference_diagonal is not None
        else last_state.diagonal
    )
    ref_height = max(active_ref_height, 1.0)
    ref_scale = max(active_ref_diagonal, ref_height, 1.0)
    scored_candidates: list[tuple[float, PersonDetection]] = []

    for det in detections:
        iou = compute_bbox_iou(last_state.bbox, det.bbox)
        torso_dist = math.hypot(
            det.torso_centroid[0] - last_state.torso_centroid[0],
            det.torso_centroid[1] - last_state.torso_centroid[1],
        )
        norm_dist = torso_dist / ref_scale

        if norm_dist > MAX_HARD_NORM_DIST:
            continue

        scale_ratio = det.height / ref_height
        if scale_ratio > MAX_SCALE_RATIO:
            partial_expansion_valid = (
                last_state.reference_height is None
                and scale_ratio <= MAX_PARTIAL_TO_FULL_SCALE_RATIO
                and det.valid_keypoint_count >= MIN_RELIABLE_SCALE_KEYPOINTS
                and iou >= PARTIAL_EXPANSION_MIN_IOU
                and norm_dist <= PARTIAL_EXPANSION_MAX_NORM_DIST
            )
            if not partial_expansion_valid:
                continue
        if scale_ratio < MIN_SCALE_RATIO:
            posture_exception_valid = (
                scale_ratio >= MIN_POSTURE_SCALE_RATIO
                and iou >= POSTURE_EXCEPTION_MIN_IOU
                and norm_dist <= POSTURE_EXCEPTION_MAX_NORM_DIST
            )
            if not posture_exception_valid:
                continue

        if is_reacquiring:
            if norm_dist > MAX_NORM_DIST_REACQUIRE:
                continue
            standard_reacquire = iou >= MIN_IOU_REACQUIRE
            stationary_reacquire = (
                norm_dist <= MAX_NORM_DIST_REACQUIRE_STATIONARY
                and iou >= MIN_IOU_REACQUIRE_STATIONARY
            )
            if not (standard_reacquire or stationary_reacquire):
                continue
        else:
            if iou < MIN_IOU_CONSECUTIVE and norm_dist > MAX_NORM_DIST_CONSECUTIVE:
                continue

        proximity_score = max(0.0, 1.0 - norm_dist / MAX_HARD_NORM_DIST)
        combined_score = 0.6 * iou + 0.4 * proximity_score
        scored_candidates.append((combined_score, det))

    if not scored_candidates:
        return None

    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    if len(scored_candidates) >= 2:
        best_score = scored_candidates[0][0]
        second_score = scored_candidates[1][0]
        if (best_score - second_score) < AMBIGUITY_SCORE_MARGIN:
            return None

    return scored_candidates[0][1]


def draw_tracking_frame(
    frame: np.ndarray,
    detections: list[PersonDetection],
    target_detection: PersonDetection | None,
    frame_idx: int,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    awaiting_target: bool = False,
    in_place: bool = False,
) -> np.ndarray:
    """Render target athlete in green, others in faint gray, and track status."""
    annotated = frame if in_place else frame.copy()
    target_idx = (
        target_detection.person_index if target_detection is not None else None
    )

    for det in detections:
        if det.person_index == target_idx:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        cv2.rectangle(
            annotated, (x1, y1), (x2, y2), OTHER_PERSON_COLOR_BGR, 1
        )
        _draw_person_skeleton(
            annotated,
            det.keypoints,
            det.scores,
            line_color=OTHER_PERSON_COLOR_BGR,
            point_color=OTHER_PERSON_COLOR_BGR,
            line_thickness=1,
            point_radius=2,
            confidence_threshold=confidence_threshold,
        )

    if target_detection is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in target_detection.bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), TARGET_COLOR_BGR, 2)
        _draw_person_skeleton(
            annotated,
            target_detection.keypoints,
            target_detection.scores,
            line_color=TARGET_COLOR_BGR,
            point_color=TARGET_COLOR_BGR,
            line_thickness=2,
            point_radius=4,
            confidence_threshold=confidence_threshold,
        )
        label_y = max(20, y1 - 8)
        cv2.putText(
            annotated,
            "Target Athlete",
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TARGET_COLOR_BGR,
            2,
            cv2.LINE_AA,
        )
        status_text = f"Frame {frame_idx + 1} | Status: TRACKED"
        status_color = TARGET_COLOR_BGR
    elif awaiting_target:
        status_text = f"Frame {frame_idx + 1} | Status: WAITING FOR ATHLETE"
        status_color = WAITING_STATUS_COLOR_BGR
    else:
        status_text = f"Frame {frame_idx + 1} | Status: TRACKING LOST"
        status_color = LOST_STATUS_COLOR_BGR

    cv2.rectangle(annotated, (8, 8), (520, 42), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        status_text,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )
    return annotated


def analyze_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
):
    """Run RTMLib pose estimation on the first frame and save preview image."""
    resolved_path = Path(video_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved_path}")

    project_root = Path(__file__).resolve().parent.parent
    preview_path = (
        Path(output_path)
        if output_path is not None
        else project_root / "sample_videos" / "pose_detection_preview.jpg"
    )

    estimator = initialize_pose_estimator()
    cap = cv2.VideoCapture(str(resolved_path))

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {resolved_path}")

        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(
                f"Failed to read the first frame from video: {resolved_path}"
            )

        keypoints, scores = estimator(frame)
        annotated_frame, num_people = draw_poses_on_frame(
            frame, keypoints, scores
        )

        preview_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(preview_path), annotated_frame):
            raise RuntimeError(
                f"Failed to save annotated preview image to: {preview_path}"
            )

        if num_people == 0:
            print("No person or keypoints detected in the first frame.")
        else:
            print(f"Keypoints array shape: {np.asarray(keypoints).shape}")
            scores_shape = (
                np.asarray(scores).shape if scores is not None else None
            )
            print(f"Confidence-scores array shape: {scores_shape}")

        print(f"Detected people: {num_people}")
        print(f"Saved annotated preview image: {preview_path}")
        return keypoints, scores
    finally:
        cap.release()


def _resolve_video_fps(cap: cv2.VideoCapture) -> float:
    """Return a valid positive FPS from VideoCapture or fallback to 30.0."""
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(raw_fps) or raw_fps <= 0.0 or raw_fps > 240.0:
        print(
            f"Warning: Invalid video FPS metadata ({raw_fps}); "
            f"falling back to {DEFAULT_FALLBACK_FPS} FPS."
        )
        return DEFAULT_FALLBACK_FPS
    return float(raw_fps)


def classify_boundary_exit(
    last_state: LastValidTrackState,
    prev_confirmed_centroid: tuple[float, float] | None,
    total_frames: int,
    lost_frames: int,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, str]:
    """Separately classify trailing unrecovered loss near a frame boundary.

    Returns (ordinary_lost_frames, likely_boundary_exit_frames, note).
    Only classifies frames as a likely boundary exit when the last confirmed
    bounding box was near a frame edge, remained unrecovered for multiple
    frames, and recent motion was not clearly away from that edge.
    """
    if lost_frames == 0:
        return 0, 0, "No lost frames occurred."

    trailing_lost = (total_frames - 1) - last_state.last_seen_frame_idx
    if trailing_lost <= 0:
        return (
            lost_frames,
            0,
            "All lost frames recovered before video end (ordinary loss).",
        )

    edge_margin_x = max(
        MIN_BOUNDARY_EXIT_MARGIN_PX, frame_width * BOUNDARY_EXIT_MARGIN_RATIO
    )
    edge_margin_y = max(
        MIN_BOUNDARY_EXIT_MARGIN_PX, frame_height * BOUNDARY_EXIT_MARGIN_RATIO
    )
    x1, y1, x2, y2 = last_state.bbox

    near_edges: list[str] = []
    if x1 <= edge_margin_x:
        near_edges.append("left")
    if x2 >= frame_width - edge_margin_x:
        near_edges.append("right")
    if y1 <= edge_margin_y:
        near_edges.append("top")
    if y2 >= frame_height - edge_margin_y:
        near_edges.append("bottom")

    if not near_edges:
        return (
            lost_frames,
            0,
            "Target lost away from frame boundaries (ordinary tracking loss).",
        )

    edge_label = "/".join(near_edges)
    if trailing_lost < MIN_EXIT_UNRECOVERED_FRAMES:
        return (
            lost_frames,
            0,
            f"Inconclusive near {edge_label} edge: only {trailing_lost} "
            "unrecovered frame(s) before video end (insufficient evidence).",
        )

    if prev_confirmed_centroid is not None:
        dx = last_state.centroid[0] - prev_confirmed_centroid[0]
        dy = last_state.centroid[1] - prev_confirmed_centroid[1]
        moving_away = (
            ("right" in near_edges and dx < -5.0)
            or ("left" in near_edges and dx > 5.0)
            or ("bottom" in near_edges and dy < -5.0)
            or ("top" in near_edges and dy > 5.0)
        )
        if moving_away and len(near_edges) == 1:
            return (
                lost_frames,
                0,
                f"Inconclusive near {edge_label} edge: last confirmed motion "
                "was away from the border (counted as ordinary loss).",
            )

    ordinary_lost = max(0, lost_frames - trailing_lost)
    note = (
        f"Likely {edge_label} frame-boundary exit after frame "
        f"{last_state.last_seen_frame_idx} (last confirmed bbox near border; "
        f"unrecovered for {trailing_lost} trailing frame(s))."
    )
    return ordinary_lost, trailing_lost, note


def advance_tracking_state(
    detections: list[PersonDetection],
    last_state: LastValidTrackState | None,
    prev_confirmed_centroid: tuple[float, float] | None,
    frame_idx: int,
    frame_width: int,
    frame_height: int,
    strategy: str = DEFAULT_SELECTION_STRATEGY,
) -> tuple[
    LastValidTrackState | None,
    PersonDetection | None,
    tuple[float, float] | None,
    bool,
]:
    """Advance one frame of target acquisition or tracking.

    Returns (next_last_state, matched_target, next_prev_centroid, awaiting_target).
    """
    if last_state is None:
        target = try_select_initial_target(detections, strategy=strategy)
        if target is None:
            return None, None, prev_confirmed_centroid, True
        next_state = initialize_track_state(
            target, frame_width, frame_height, frame_idx=frame_idx
        )
        return next_state, target, prev_confirmed_centroid, False

    matched = match_target_athlete(detections, last_state, frame_idx)
    if matched is None:
        return last_state, None, prev_confirmed_centroid, False

    next_state = update_track_state(
        last_state, matched, frame_idx, frame_width, frame_height
    )
    return next_state, matched, last_state.centroid, False


def _create_video_writer(
    out_video_path: Path,
    fps: float,
    frame_width: int,
    frame_height: int,
) -> tuple[cv2.VideoWriter, str]:
    """Open a browser-compatible H.264 VideoWriter when available, else mp4v."""
    candidates: list[tuple[int | None, str, str]] = []
    if sys.platform == "win32":
        candidates.append((cv2.CAP_MSMF, "avc1", "avc1 (H.264 / MSMF)"))
    else:
        candidates.append((None, "avc1", "avc1 (H.264)"))
    candidates.append((None, "mp4v", "mp4v (MPEG-4)"))

    for api_pref, fourcc_str, label in candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        if api_pref is not None:
            writer = cv2.VideoWriter(
                str(out_video_path),
                api_pref,
                fourcc,
                fps,
                (frame_width, frame_height),
            )
        else:
            writer = cv2.VideoWriter(
                str(out_video_path),
                fourcc,
                fps,
                (frame_width, frame_height),
            )
        if writer.isOpened():
            return writer, label
        writer.release()

    raise RuntimeError(
        f"Failed to initialize VideoWriter for: {out_video_path}"
    )


def _compute_wait_detect_stride(fps: float) -> int:
    """Choose a conservative empty-frame detection stride (~0.2s) with backtrack."""
    if not math.isfinite(fps) or fps <= 0.0:
        return 4
    return max(2, min(6, int(round(fps / 5.0))))


def _predict_target_roi_bbox(
    last_state: LastValidTrackState,
    vx: float,
    vy: float,
    frame_width: int,
    frame_height: int,
) -> list[float]:
    """Predict a padded ROI bounding box around the tracked target athlete."""
    x1, y1, x2, y2 = last_state.bbox
    bw = max(x2 - x1, 20.0)
    bh = max(y2 - y1, last_state.reference_height or 0.0, 40.0)
    cx = (x1 + x2) * 0.5 + vx
    cy = (y1 + y2) * 0.5 + vy

    pad_x = max(56.0, bw * 0.45) + abs(vx) * 0.5
    pad_y = max(48.0, bh * 0.25) + abs(vy) * 0.5

    return [
        max(0.0, cx - bw * 0.5 - pad_x),
        max(0.0, cy - bh * 0.5 - pad_y),
        min(float(frame_width), cx + bw * 0.5 + pad_x),
        min(float(frame_height), cy + bh * 0.5 + pad_y),
    ]


def _detect_and_pose_two_stage(
    estimator: Any,
    frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Run person detection followed by pose estimation only when people exist."""
    t0 = time.perf_counter()
    bboxes = estimator.det_model(frame)
    if bboxes is None or len(bboxes) == 0:
        return _EMPTY_KEYPOINTS, _EMPTY_SCORES, 0, time.perf_counter() - t0
    kpts, scores = estimator.pose_model(frame, bboxes=bboxes)
    return kpts, scores, len(bboxes), time.perf_counter() - t0


def track_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
    strategy: str = DEFAULT_SELECTION_STRATEGY,
    *,
    progress_callback: Callable[[int, int | None], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> TrackingSummary:
    """Track the selected athlete across all frames of a video."""
    if strategy not in TARGET_SELECTION_STRATEGIES:
        valid = ", ".join(TARGET_SELECTION_STRATEGIES)
        raise ValueError(
            f"Unsupported selection strategy '{strategy}'. Choose from: {valid}"
        )

    resolved_path = Path(video_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved_path}")

    project_root = Path(__file__).resolve().parent.parent
    out_video_path = (
        Path(output_path)
        if output_path is not None
        else project_root / "sample_videos" / f"{resolved_path.stem}_tracked.mp4"
    )

    t_start = time.perf_counter()
    estimator, model_reused, device_info = get_pose_estimator()
    two_stage_capable = (
        hasattr(estimator, "det_model")
        and hasattr(estimator, "pose_model")
        and not getattr(estimator, "one_stage", False)
    )

    cap = cv2.VideoCapture(str(resolved_path))
    writer: cv2.VideoWriter | None = None

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {resolved_path}")

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            raise RuntimeError(
                f"Failed to read the first frame from video: {resolved_path}"
            )

        frame_height, frame_width = first_frame.shape[:2]
        if frame_height <= 0 or frame_width <= 0:
            raise RuntimeError(
                f"Invalid frame dimensions ({frame_width}x{frame_height}) in: "
                f"{resolved_path}"
            )

        fps = _resolve_video_fps(cap)
        raw_frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        expected_frames = (
            int(raw_frame_count)
            if math.isfinite(raw_frame_count) and raw_frame_count > 0
            else 0
        )
        expected_frames_opt = expected_frames if expected_frames > 0 else None

        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer, video_codec = _create_video_writer(
            out_video_path, fps, frame_width, frame_height
        )

        prev_confirmed_centroid: tuple[float, float] | None = None
        last_valid_state: LastValidTrackState | None = None
        tracked_detections: list[tuple[int, PersonDetection | None]] = []
        total_frames = 0
        waiting_frames = 0
        tracked_frames = 0
        lost_frames = 0
        inference_time_sec = 0.0
        det_calls = 0
        pose_calls = 0

        # Tracking-guided inference state (two-stage mode only).
        wait_stride = _compute_wait_detect_stride(fps)
        pending_frames: list[tuple[int, np.ndarray]] = []
        last_was_tracked = False
        roi_steps_since_det = 0
        last_det_people_count = 0
        vx = 0.0
        vy = 0.0
        prev_bbox_center: tuple[float, float] | None = None

        def _check_cancelled() -> None:
            if cancel_check is not None and cancel_check():
                raise AnalysisCancelledError("Analysis cancelled by user.")

        def _finalize_frame(
            f_idx: int,
            frame_img: np.ndarray,
            kpts: Any,
            scores: Any,
        ) -> PersonDetection | None:
            nonlocal last_valid_state, prev_confirmed_centroid
            nonlocal total_frames, waiting_frames, tracked_frames, lost_frames
            nonlocal vx, vy, prev_bbox_center

            detections = extract_person_detections(kpts, scores)
            was_waiting = last_valid_state is None
            (
                last_valid_state,
                active_target,
                prev_confirmed_centroid,
                awaiting_target,
            ) = advance_tracking_state(
                detections=detections,
                last_state=last_valid_state,
                prev_confirmed_centroid=prev_confirmed_centroid,
                frame_idx=f_idx,
                frame_width=frame_width,
                frame_height=frame_height,
                strategy=strategy,
            )

            if awaiting_target:
                waiting_frames += 1
            elif active_target is not None:
                if was_waiting:
                    print(
                        f"Target acquired at frame {f_idx + 1} "
                        f"(0-based {f_idx}, strategy={strategy}): "
                        f"person_index={active_target.person_index}, "
                        f"centroid=({active_target.centroid[0]:.1f}, "
                        f"{active_target.centroid[1]:.1f}), "
                        f"height={active_target.height:.1f}px, "
                        f"kpts={active_target.valid_keypoint_count}, "
                        f"mean_conf={active_target.mean_confidence:.3f}"
                    )
                tracked_frames += 1
                bx = (active_target.bbox[0] + active_target.bbox[2]) * 0.5
                by = (active_target.bbox[1] + active_target.bbox[3]) * 0.5
                if prev_bbox_center is not None:
                    vx = max(
                        -MAX_ROI_VELOCITY_PX,
                        min(MAX_ROI_VELOCITY_PX, bx - prev_bbox_center[0]),
                    )
                    vy = max(
                        -MAX_ROI_VELOCITY_PX,
                        min(MAX_ROI_VELOCITY_PX, by - prev_bbox_center[1]),
                    )
                prev_bbox_center = (bx, by)
            else:
                lost_frames += 1
                vx *= 0.5
                vy *= 0.5

            tracked_detections.append((f_idx, active_target))

            annotated = draw_tracking_frame(
                frame_img,
                detections,
                active_target,
                frame_idx=f_idx,
                awaiting_target=awaiting_target,
                in_place=True,
            )
            writer.write(annotated)
            total_frames += 1
            if progress_callback is not None:
                progress_callback(total_frames, expected_frames_opt)
            return active_target

        frame_idx = 0
        while True:
            _check_cancelled()
            if frame_idx == 0:
                frame = first_frame
            else:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame is None:
                    raise RuntimeError(
                        f"Unreadable frame encountered at index {frame_idx}."
                    )
                if frame.shape[0] != frame_height or frame.shape[1] != frame_width:
                    frame = cv2.resize(frame, (frame_width, frame_height))

            if not two_stage_capable:
                t_inf0 = time.perf_counter()
                kpts, scores = estimator(frame)
                inference_time_sec += time.perf_counter() - t_inf0
                pose_calls += 1
                _finalize_frame(frame_idx, frame, kpts, scores)
                frame_idx += 1
                continue

            if last_was_tracked and last_valid_state is not None:
                refresh_limit = (
                    DET_REFRESH_INTERVAL_MULTI
                    if last_det_people_count > 1
                    else DET_REFRESH_INTERVAL_SINGLE
                )
                if (
                    tracked_frames >= MIN_ROI_TRACKED_FRAMES
                    and roi_steps_since_det < refresh_limit
                ):
                    roi_bbox = _predict_target_roi_bbox(
                        last_valid_state, vx, vy, frame_width, frame_height
                    )
                    t_inf0 = time.perf_counter()
                    roi_kpts, roi_scores = estimator.pose_model(
                        frame, bboxes=[roi_bbox]
                    )
                    inference_time_sec += time.perf_counter() - t_inf0
                    pose_calls += 1

                    roi_dets = extract_person_detections(roi_kpts, roi_scores)
                    roi_match = match_target_athlete(
                        roi_dets, last_valid_state, frame_idx
                    )
                    if (
                        roi_match is not None
                        and roi_match.valid_keypoint_count
                        >= MIN_ROI_VALID_KEYPOINTS
                    ):
                        roi_steps_since_det += 1
                        target = _finalize_frame(
                            frame_idx, frame, roi_kpts, roi_scores
                        )
                        last_was_tracked = target is not None
                        frame_idx += 1
                        continue

                kpts, scores, n_ppl, dt = _detect_and_pose_two_stage(
                    estimator, frame
                )
                inference_time_sec += dt
                det_calls += 1
                if n_ppl > 0:
                    pose_calls += 1
                last_det_people_count = n_ppl
                roi_steps_since_det = 0
                target = _finalize_frame(frame_idx, frame, kpts, scores)
                last_was_tracked = target is not None
                frame_idx += 1
                continue

            # Waiting or lost: probe detector every wait_stride frames and
            # backtrack immediately if a person appears.
            pending_frames.append((frame_idx, frame))
            if len(pending_frames) < wait_stride:
                frame_idx += 1
                continue

            t_det0 = time.perf_counter()
            bboxes = estimator.det_model(frame)
            inference_time_sec += time.perf_counter() - t_det0
            det_calls += 1

            if bboxes is None or len(bboxes) == 0:
                for p_idx, p_frame in pending_frames:
                    _check_cancelled()
                    _finalize_frame(
                        p_idx, p_frame, _EMPTY_KEYPOINTS, _EMPTY_SCORES
                    )
                pending_frames.clear()
                last_was_tracked = False
            else:
                for p_idx, p_frame in pending_frames[:-1]:
                    _check_cancelled()
                    pk, ps, pn, dt = _detect_and_pose_two_stage(
                        estimator, p_frame
                    )
                    inference_time_sec += dt
                    det_calls += 1
                    if pn > 0:
                        pose_calls += 1
                    last_det_people_count = pn
                    t_prev = _finalize_frame(p_idx, p_frame, pk, ps)
                    last_was_tracked = t_prev is not None

                t_pose0 = time.perf_counter()
                kpts, scores = estimator.pose_model(frame, bboxes=bboxes)
                inference_time_sec += time.perf_counter() - t_pose0
                pose_calls += 1
                last_det_people_count = len(bboxes)
                roi_steps_since_det = 0
                t_cur = _finalize_frame(frame_idx, frame, kpts, scores)
                last_was_tracked = t_cur is not None
                pending_frames.clear()

            frame_idx += 1

        # Flush any trailing frames buffered during waiting/lost probing.
        if pending_frames:
            _check_cancelled()
            last_idx, last_frame = pending_frames[-1]
            pk, ps, pn, dt = _detect_and_pose_two_stage(estimator, last_frame)
            inference_time_sec += dt
            det_calls += 1
            if pn == 0:
                for p_idx, p_frame in pending_frames:
                    _check_cancelled()
                    _finalize_frame(
                        p_idx, p_frame, _EMPTY_KEYPOINTS, _EMPTY_SCORES
                    )
            else:
                for p_idx, p_frame in pending_frames[:-1]:
                    _check_cancelled()
                    bk, bs, bn, bdt = _detect_and_pose_two_stage(
                        estimator, p_frame
                    )
                    inference_time_sec += bdt
                    det_calls += 1
                    if bn > 0:
                        pose_calls += 1
                    _finalize_frame(p_idx, p_frame, bk, bs)
                pose_calls += 1
                _finalize_frame(last_idx, last_frame, pk, ps)
            pending_frames.clear()

        if expected_frames > 0 and total_frames < expected_frames:
            print(
                f"Note: Video stream ended at {total_frames} frames "
                f"(container metadata reported {expected_frames})."
            )

        if last_valid_state is None:
            ordinary_lost_frames = 0
            likely_exit_frames = 0
            exit_note = (
                "Target athlete never acquired (no detection passed initial "
                "quality gate)."
            )
        else:
            ordinary_lost_frames, likely_exit_frames, exit_note = (
                classify_boundary_exit(
                    last_state=last_valid_state,
                    prev_confirmed_centroid=prev_confirmed_centroid,
                    total_frames=total_frames,
                    lost_frames=lost_frames,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            )

        # Exclude pre-acquisition waiting frames and confirmed trailing
        # boundary-exit frames so tracking_percentage measures in-frame tracking.
        active_frames = total_frames - waiting_frames - likely_exit_frames
        tracking_percentage = (
            (tracked_frames / active_frames) * 100.0 if active_frames > 0 else 0.0
        )
        processing_time_sec = time.perf_counter() - t_start

        print(f"Total frames: {total_frames}")
        print(f"Waiting frames (pre-acquisition): {waiting_frames}")
        print(f"Tracked frames: {tracked_frames}")
        print(f"Lost frames: {lost_frames}")
        print(f"Ordinary lost frames: {ordinary_lost_frames}")
        print(f"Likely boundary-exit lost frames: {likely_exit_frames}")
        print(f"Tracking percentage (post-acquisition): {tracking_percentage:.2f}%")
        print(f"Boundary-exit assessment: {exit_note}")
        print(
            f"Processing time: {processing_time_sec:.3f}s "
            f"(inference={inference_time_sec:.3f}s, det_calls={det_calls}, "
            f"pose_calls={pose_calls}, device={device_info['execution_provider']}, "
            f"codec={video_codec})"
        )
        print(f"Output video path: {out_video_path}")

        return TrackingSummary(
            total_frames=total_frames,
            tracked_frames=tracked_frames,
            lost_frames=lost_frames,
            ordinary_lost_frames=ordinary_lost_frames,
            likely_boundary_exit_frames=likely_exit_frames,
            tracking_percentage=tracking_percentage,
            boundary_exit_note=exit_note,
            output_path=out_video_path,
            waiting_frames=waiting_frames,
            fps=fps,
            tracked_detections=tuple(tracked_detections),
            processing_time_sec=processing_time_sec,
            inference_time_sec=inference_time_sec,
            det_calls=det_calls,
            pose_calls=pose_calls,
            execution_device=str(device_info["device"]),
            execution_provider=str(device_info["execution_provider"]),
            video_codec=video_codec,
            model_reused=model_reused,
        )
    finally:
        pending_frames.clear()
        cap.release()
        if writer is not None:
            writer.release()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for input video and target selection strategy."""
    parser = argparse.ArgumentParser(
        description=(
            "Track a selected athlete across video frames using RTMLib on CPU."
        )
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=None,
        help=(
            "Optional path or filename inside sample_videos/. "
            "Defaults to the first supported video in sample_videos/."
        ),
    )
    parser.add_argument(
        "--strategy",
        "-s",
        choices=TARGET_SELECTION_STRATEGIES,
        default=DEFAULT_SELECTION_STRATEGY,
        help=(
            "First-frame target selection strategy "
            f"(default: {DEFAULT_SELECTION_STRATEGY})."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output video path (default: sample_videos/<stem>_tracked.mp4).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        args = _parse_args()
        project_root = Path(__file__).resolve().parent.parent
        sample_videos_dir = project_root / "sample_videos"
        selected_video = resolve_input_video(args.video, sample_videos_dir)
        print(
            f"Tracking athlete in video: {selected_video} "
            f"(strategy={args.strategy})"
        )
        track_video(
            selected_video,
            output_path=args.output,
            strategy=args.strategy,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
