"""Unit tests for biomechanical angle calculations in backend/movement_analysis.py."""

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import movement_analysis as ma  # noqa: E402


def _make_coco_pose(
    points: dict[int, tuple[float, float, float]],
    num_keypoints: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (K, 2) keypoints and (K,) scores arrays for one person."""
    kpts = np.zeros((num_keypoints, 2), dtype=float)
    scores = np.zeros((num_keypoints,), dtype=float)
    for idx, (x, y, conf) in points.items():
        kpts[idx] = [x, y]
        scores[idx] = conf
    return kpts, scores


@dataclass(frozen=True)
class _FakeDetection:
    keypoints: np.ndarray
    scores: np.ndarray


class MovementAnalysisTests(unittest.TestCase):
    """Tests exercising frame-level angles, confidence gates, and summaries."""

    def test_known_straight_and_right_angles(self) -> None:
        # Left side: vertical trunk (5 at (100,100), 11 at (100,200)),
        # straight hip (180 deg) and right-angle knee (90 deg: ankle at (200,300)).
        # Right side: 45-deg flexed hip (135 deg: shoulder(200,100)->hip(200,200)->knee(300,300)),
        # straight knee along diagonal (ankle at (400,400) -> 180 deg).
        #Wait: bilateral trunk midpoint: shoulders=(150,100), hips=(150,200) -> 0 deg upright.
        kpts, scores = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (200.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_KNEE_IDX: (100.0, 300.0, 0.9),
                ma.RIGHT_KNEE_IDX: (300.0, 300.0, 0.9),
                ma.LEFT_ANKLE_IDX: (200.0, 300.0, 0.9),
                ma.RIGHT_ANKLE_IDX: (400.0, 400.0, 0.9),
            }
        )
        metrics = ma.analyze_frame_movement(kpts, scores, frame_idx=15, fps=30.0)

        self.assertEqual(metrics.frame_idx, 15)
        self.assertAlmostEqual(metrics.timestamp_sec, 0.5)
        self.assertAlmostEqual(metrics.left_knee_angle_deg, 90.0, places=6)
        self.assertAlmostEqual(metrics.right_knee_angle_deg, 180.0, places=6)
        self.assertAlmostEqual(metrics.left_hip_angle_deg, 180.0, places=6)
        self.assertAlmostEqual(metrics.right_hip_angle_deg, 135.0, places=6)
        self.assertAlmostEqual(metrics.trunk_inclination_deg, 0.0, places=6)
        self.assertEqual(metrics.valid_metric_count, 5)

    def test_trunk_inclination_forward_and_backward_symmetry(self) -> None:
        # 45-degree lean to the right: shoulder_mid=(150, 100), hip_mid=(100, 150).
        kpts_right, scores_right = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (150.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (150.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 150.0, 0.9),
                ma.RIGHT_HIP_IDX: (100.0, 150.0, 0.9),
            }
        )
        m_right = ma.analyze_frame_movement(kpts_right, scores_right)
        self.assertAlmostEqual(m_right.trunk_inclination_deg, 45.0, places=6)

        # 45-degree lean to the left: shoulder_mid=(50, 100), hip_mid=(100, 150).
        kpts_left, scores_left = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (50.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (50.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 150.0, 0.9),
                ma.RIGHT_HIP_IDX: (100.0, 150.0, 0.9),
            }
        )
        m_left = ma.analyze_frame_movement(kpts_left, scores_left)
        self.assertAlmostEqual(m_left.trunk_inclination_deg, 45.0, places=6)

        # Horizontal trunk: shoulders and hips at same y=200 -> 90 degrees.
        kpts_horiz, scores_horiz = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (250.0, 200.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (250.0, 200.0, 0.9),
                ma.LEFT_HIP_IDX: (150.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (150.0, 200.0, 0.9),
            }
        )
        m_horiz = ma.analyze_frame_movement(kpts_horiz, scores_horiz)
        self.assertAlmostEqual(m_horiz.trunk_inclination_deg, 90.0, places=6)

    def test_trunk_side_view_fallback_and_cross_side_rejection(self) -> None:
        # Sagittal view: only right side valid -> computes right-side trunk inclination.
        kpts_right_only, scores_right_only = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.1),
                ma.RIGHT_SHOULDER_IDX: (250.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.1),
                ma.RIGHT_HIP_IDX: (200.0, 150.0, 0.9),
            }
        )
        m_side = ma.analyze_frame_movement(kpts_right_only, scores_right_only)
        self.assertAlmostEqual(m_side.trunk_inclination_deg, 45.0, places=6)

        # Mismatched cross-side landmarks (left shoulder + right hip only) -> None.
        kpts_cross, scores_cross = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (250.0, 100.0, 0.1),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.1),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
            }
        )
        m_cross = ma.analyze_frame_movement(kpts_cross, scores_cross)
        self.assertIsNone(m_cross.trunk_inclination_deg)

    def test_low_confidence_invalid_joint_does_not_affect_other_metrics(
        self,
    ) -> None:
        # Right ankle has low confidence (0.2 < 0.3) -> only right_knee is None.
        kpts, scores = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (200.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_KNEE_IDX: (100.0, 300.0, 0.9),
                ma.RIGHT_KNEE_IDX: (200.0, 300.0, 0.9),
                ma.LEFT_ANKLE_IDX: (200.0, 300.0, 0.9),
                ma.RIGHT_ANKLE_IDX: (250.0, 400.0, 0.2),
            }
        )
        metrics = ma.analyze_frame_movement(kpts, scores)
        self.assertIsNone(metrics.right_knee_angle_deg)
        self.assertAlmostEqual(metrics.left_knee_angle_deg, 90.0, places=6)
        self.assertAlmostEqual(metrics.left_hip_angle_deg, 180.0, places=6)
        self.assertAlmostEqual(metrics.right_hip_angle_deg, 180.0, places=6)
        self.assertAlmostEqual(metrics.trunk_inclination_deg, 0.0, places=6)
        self.assertEqual(metrics.valid_metric_count, 4)

    def test_handles_nan_degenerate_and_short_arrays_safely(self) -> None:
        # NaN on left ankle; coincident right knee and right hip -> both knees None.
        kpts, scores = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (200.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_KNEE_IDX: (100.0, 300.0, 0.9),
                ma.RIGHT_KNEE_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_ANKLE_IDX: (float("nan"), 400.0, 0.9),
                ma.RIGHT_ANKLE_IDX: (200.0, 400.0, 0.9),
            }
        )
        metrics = ma.analyze_frame_movement(kpts, scores)
        self.assertIsNone(metrics.left_knee_angle_deg)
        self.assertIsNone(metrics.right_knee_angle_deg)
        self.assertIsNone(metrics.right_hip_angle_deg)
        self.assertAlmostEqual(metrics.left_hip_angle_deg, 180.0, places=6)
        self.assertAlmostEqual(metrics.trunk_inclination_deg, 0.0, places=6)

        # None / empty / short array inputs return empty metrics without error.
        empty = ma.analyze_frame_movement(None, None, frame_idx=3)
        self.assertEqual(empty.valid_metric_count, 0)
        short = ma.analyze_frame_movement(
            np.zeros((4, 2), dtype=float), np.ones((4,), dtype=float)
        )
        self.assertEqual(short.valid_metric_count, 0)

    def test_tracked_sequence_and_summary_statistics(self) -> None:
        # Frame 0: straight left knee (180 deg), trunk 0 deg.
        k0, s0 = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (200.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_KNEE_IDX: (100.0, 300.0, 0.9),
                ma.LEFT_ANKLE_IDX: (100.0, 400.0, 0.9),
            }
        )
        # Frame 1: lost / waiting (None detection).
        # Frame 2: bent left knee (90 deg), trunk 45 deg.
        k2, s2 = _make_coco_pose(
            {
                ma.LEFT_SHOULDER_IDX: (150.0, 150.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (250.0, 150.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_KNEE_IDX: (100.0, 300.0, 0.9),
                ma.LEFT_ANKLE_IDX: (200.0, 300.0, 0.9),
            }
        )

        per_frame, summary = ma.analyze_tracked_sequence(
            [
                (0, _FakeDetection(k0, s0)),
                (1, None),
                (2, _FakeDetection(k2, s2)),
            ],
            fps=30.0,
        )
        self.assertEqual(len(per_frame), 3)
        self.assertEqual(per_frame[1].valid_metric_count, 0)
        self.assertEqual(summary.total_frames, 3)
        self.assertEqual(summary.frames_with_any_metric, 2)

        self.assertEqual(summary.left_knee_angle_deg.valid_count, 2)
        self.assertAlmostEqual(summary.left_knee_angle_deg.min_deg, 90.0)
        self.assertAlmostEqual(summary.left_knee_angle_deg.max_deg, 180.0)
        self.assertAlmostEqual(summary.left_knee_angle_deg.mean_deg, 135.0)

        self.assertEqual(summary.trunk_inclination_deg.valid_count, 2)
        self.assertAlmostEqual(summary.trunk_inclination_deg.min_deg, 0.0)
        self.assertAlmostEqual(summary.trunk_inclination_deg.max_deg, 45.0)
        self.assertAlmostEqual(summary.trunk_inclination_deg.mean_deg, 22.5)

        self.assertEqual(summary.right_knee_angle_deg.valid_count, 0)
        self.assertIsNone(summary.right_knee_angle_deg.mean_deg)


if __name__ == "__main__":
    unittest.main()
