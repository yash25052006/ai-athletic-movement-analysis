"""Frame-level and sequence-level running movement angle calculations."""

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD = 0.3
MIN_SEGMENT_LENGTH_PX = 1e-6

# Standard COCO-17 landmark indices used by RTMLib Body.
LEFT_SHOULDER_IDX = 5
RIGHT_SHOULDER_IDX = 6
LEFT_HIP_IDX = 11
RIGHT_HIP_IDX = 12
LEFT_KNEE_IDX = 13
RIGHT_KNEE_IDX = 14
LEFT_ANKLE_IDX = 15
RIGHT_ANKLE_IDX = 16


@dataclass(frozen=True)
class FrameMovementMetrics:
    """Biomechanical angles extracted from a single frame (degrees)."""

    frame_idx: int
    timestamp_sec: float | None
    left_knee_angle_deg: float | None
    right_knee_angle_deg: float | None
    left_hip_angle_deg: float | None
    right_hip_angle_deg: float | None
    trunk_inclination_deg: float | None
    valid_metric_count: int


@dataclass(frozen=True)
class MetricStats:
    """Descriptive statistics over valid (non-None) samples for one metric."""

    valid_count: int
    min_deg: float | None
    max_deg: float | None
    mean_deg: float | None


@dataclass(frozen=True)
class MovementSummary:
    """Aggregate descriptive statistics across a sequence of frame metrics."""

    total_frames: int
    frames_with_any_metric: int
    left_knee_angle_deg: MetricStats
    right_knee_angle_deg: MetricStats
    left_hip_angle_deg: MetricStats
    right_hip_angle_deg: MetricStats
    trunk_inclination_deg: MetricStats


def _empty_frame_metrics(
    frame_idx: int, timestamp_sec: float | None
) -> FrameMovementMetrics:
    return FrameMovementMetrics(
        frame_idx=frame_idx,
        timestamp_sec=timestamp_sec,
        left_knee_angle_deg=None,
        right_knee_angle_deg=None,
        left_hip_angle_deg=None,
        right_hip_angle_deg=None,
        trunk_inclination_deg=None,
        valid_metric_count=0,
    )


def _compute_timestamp(frame_idx: int, fps: float | None) -> float | None:
    if fps is None or not math.isfinite(fps) or fps <= 0.0:
        return None
    return float(frame_idx) / float(fps)


def _get_valid_point(
    keypoints: np.ndarray,
    scores: np.ndarray,
    idx: int,
    confidence_threshold: float,
) -> tuple[float, float] | None:
    """Return (x, y) if keypoint idx exists, is finite, and meets confidence."""
    if idx < 0 or idx >= keypoints.shape[0] or idx >= scores.shape[0]:
        return None
    x = float(keypoints[idx, 0])
    y = float(keypoints[idx, 1])
    score = float(scores[idx])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(score)):
        return None
    if score < confidence_threshold:
        return None
    return (x, y)


def compute_joint_angle(
    point_a: tuple[float, float] | None,
    vertex: tuple[float, float] | None,
    point_c: tuple[float, float] | None,
) -> float | None:
    """Compute the interior 2D angle (degrees in [0, 180]) at vertex."""
    if point_a is None or vertex is None or point_c is None:
        return None

    v1x = point_a[0] - vertex[0]
    v1y = point_a[1] - vertex[1]
    v2x = point_c[0] - vertex[0]
    v2y = point_c[1] - vertex[1]

    norm1 = math.hypot(v1x, v1y)
    norm2 = math.hypot(v2x, v2y)
    if norm1 < MIN_SEGMENT_LENGTH_PX or norm2 < MIN_SEGMENT_LENGTH_PX:
        return None

    cos_theta = (v1x * v2x + v1y * v2y) / (norm1 * norm2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def compute_trunk_inclination(
    shoulder_point: tuple[float, float] | None,
    hip_point: tuple[float, float] | None,
) -> float | None:
    """Compute trunk angle (degrees) relative to upward vertical (0 = upright)."""
    if shoulder_point is None or hip_point is None:
        return None

    dx = shoulder_point[0] - hip_point[0]
    # Image y-axis increases downward, so upward vertical is hip_y - shoulder_y.
    dy_up = hip_point[1] - shoulder_point[1]
    if math.hypot(dx, dy_up) < MIN_SEGMENT_LENGTH_PX:
        return None

    return math.degrees(math.atan2(abs(dx), dy_up))


def _resolve_trunk_endpoints(
    kpts: np.ndarray,
    conf: np.ndarray,
    confidence_threshold: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return bilateral midpoints if all 4 exist, else a valid same-side pair."""
    ls = _get_valid_point(kpts, conf, LEFT_SHOULDER_IDX, confidence_threshold)
    rs = _get_valid_point(kpts, conf, RIGHT_SHOULDER_IDX, confidence_threshold)
    lh = _get_valid_point(kpts, conf, LEFT_HIP_IDX, confidence_threshold)
    rh = _get_valid_point(kpts, conf, RIGHT_HIP_IDX, confidence_threshold)

    if ls is not None and rs is not None and lh is not None and rh is not None:
        shoulder_mid = ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5)
        hip_mid = ((lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5)
        return shoulder_mid, hip_mid

    if ls is not None and lh is not None:
        return ls, lh
    if rs is not None and rh is not None:
        return rs, rh
    return None


def analyze_frame_movement(
    keypoints,
    scores,
    frame_idx: int = 0,
    fps: float | None = None,
    confidence_threshold: float = DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
) -> FrameMovementMetrics:
    """Extract independent joint angles and trunk inclination for one frame."""
    timestamp_sec = _compute_timestamp(frame_idx, fps)
    if keypoints is None or scores is None:
        return _empty_frame_metrics(frame_idx, timestamp_sec)

    kpts = np.asarray(keypoints, dtype=float)
    conf = np.asarray(scores, dtype=float)
    if kpts.ndim != 2 or kpts.shape[1] < 2 or conf.ndim != 1:
        return _empty_frame_metrics(frame_idx, timestamp_sec)

    ls = _get_valid_point(kpts, conf, LEFT_SHOULDER_IDX, confidence_threshold)
    rs = _get_valid_point(kpts, conf, RIGHT_SHOULDER_IDX, confidence_threshold)
    lh = _get_valid_point(kpts, conf, LEFT_HIP_IDX, confidence_threshold)
    rh = _get_valid_point(kpts, conf, RIGHT_HIP_IDX, confidence_threshold)
    lk = _get_valid_point(kpts, conf, LEFT_KNEE_IDX, confidence_threshold)
    rk = _get_valid_point(kpts, conf, RIGHT_KNEE_IDX, confidence_threshold)
    la = _get_valid_point(kpts, conf, LEFT_ANKLE_IDX, confidence_threshold)
    ra = _get_valid_point(kpts, conf, RIGHT_ANKLE_IDX, confidence_threshold)

    left_knee = compute_joint_angle(lh, lk, la)
    right_knee = compute_joint_angle(rh, rk, ra)
    left_hip = compute_joint_angle(ls, lh, lk)
    right_hip = compute_joint_angle(rs, rh, rk)

    trunk_pair = _resolve_trunk_endpoints(kpts, conf, confidence_threshold)
    trunk_inclination = (
        compute_trunk_inclination(trunk_pair[0], trunk_pair[1])
        if trunk_pair is not None
        else None
    )

    metrics = (
        left_knee,
        right_knee,
        left_hip,
        right_hip,
        trunk_inclination,
    )
    valid_count = sum(1 for value in metrics if value is not None)

    return FrameMovementMetrics(
        frame_idx=frame_idx,
        timestamp_sec=timestamp_sec,
        left_knee_angle_deg=left_knee,
        right_knee_angle_deg=right_knee,
        left_hip_angle_deg=left_hip,
        right_hip_angle_deg=right_hip,
        trunk_inclination_deg=trunk_inclination,
        valid_metric_count=valid_count,
    )


def analyze_detection_movement(
    detection,
    frame_idx: int = 0,
    fps: float | None = None,
    confidence_threshold: float = DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
) -> FrameMovementMetrics:
    """Analyze a PersonDetection-like object (or None for lost/waiting frames)."""
    if detection is None:
        return _empty_frame_metrics(frame_idx, _compute_timestamp(frame_idx, fps))
    return analyze_frame_movement(
        keypoints=detection.keypoints,
        scores=detection.scores,
        frame_idx=frame_idx,
        fps=fps,
        confidence_threshold=confidence_threshold,
    )


def _summarize_values(values: list[float | None]) -> MetricStats:
    valid = [v for v in values if v is not None and math.isfinite(v)]
    if not valid:
        return MetricStats(
            valid_count=0, min_deg=None, max_deg=None, mean_deg=None
        )
    return MetricStats(
        valid_count=len(valid),
        min_deg=min(valid),
        max_deg=max(valid),
        mean_deg=sum(valid) / len(valid),
    )


def summarize_movement_sequence(
    frame_metrics: Iterable[FrameMovementMetrics],
) -> MovementSummary:
    """Compute descriptive summary stats across a sequence of frame metrics."""
    frames = list(frame_metrics)
    frames_with_any = sum(1 for item in frames if item.valid_metric_count > 0)

    return MovementSummary(
        total_frames=len(frames),
        frames_with_any_metric=frames_with_any,
        left_knee_angle_deg=_summarize_values(
            [item.left_knee_angle_deg for item in frames]
        ),
        right_knee_angle_deg=_summarize_values(
            [item.right_knee_angle_deg for item in frames]
        ),
        left_hip_angle_deg=_summarize_values(
            [item.left_hip_angle_deg for item in frames]
        ),
        right_hip_angle_deg=_summarize_values(
            [item.right_hip_angle_deg for item in frames]
        ),
        trunk_inclination_deg=_summarize_values(
            [item.trunk_inclination_deg for item in frames]
        ),
    )


def analyze_tracked_sequence(
    frames_data: Iterable[tuple[int, object | None]],
    fps: float | None = None,
    confidence_threshold: float = DEFAULT_KEYPOINT_CONFIDENCE_THRESHOLD,
) -> tuple[list[FrameMovementMetrics], MovementSummary]:
    """Analyze a sequence of (frame_idx, detection_or_none) pairs."""
    per_frame = [
        analyze_detection_movement(
            detection=det,
            frame_idx=idx,
            fps=fps,
            confidence_threshold=confidence_threshold,
        )
        for idx, det in frames_data
    ]
    return per_frame, summarize_movement_sequence(per_frame)
