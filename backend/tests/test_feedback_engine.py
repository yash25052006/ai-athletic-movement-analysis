"""Unit tests for measurement-grounded feedback in backend/feedback_engine.py."""

import math
from pathlib import Path
import sys
import unittest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import feedback_engine as fe  # noqa: E402
import movement_analysis as ma  # noqa: E402


def _make_frame(
    frame_idx: int,
    left_knee: float | None = None,
    right_knee: float | None = None,
    left_hip: float | None = None,
    right_hip: float | None = None,
    trunk: float | None = None,
    *,
    timestamp_sec: float | None = None,
    valid_metric_count: int | None = None,
) -> ma.FrameMovementMetrics:
    """Build a real FrameMovementMetrics instance with optional explicit count."""
    values = (left_knee, right_knee, left_hip, right_hip, trunk)
    if valid_metric_count is None:
        valid_metric_count = sum(
            1 for v in values if v is not None and math.isfinite(v)
        )
    return ma.FrameMovementMetrics(
        frame_idx=frame_idx,
        timestamp_sec=(
            float(frame_idx) / 30.0 if timestamp_sec is None else timestamp_sec
        ),
        left_knee_angle_deg=left_knee,
        right_knee_angle_deg=right_knee,
        left_hip_angle_deg=left_hip,
        right_hip_angle_deg=right_hip,
        trunk_inclination_deg=trunk,
        valid_metric_count=valid_metric_count,
    )


class FeedbackEngineTests(unittest.TestCase):
    """Tests covering stats reporting, validation, comparisons, and limitations."""

    def setUp(self) -> None:
        self.engine = fe.FeedbackEngine()

    def test_reports_all_five_metrics_and_bilateral_comparisons(self) -> None:
        frames = [
            _make_frame(0, 100.0, 110.0, 140.0, 150.0, 10.0),
            _make_frame(1, 120.0, 130.0, 150.0, 155.0, 15.0),
            _make_frame(2, 140.0, 120.0, 160.0, 160.0, 20.0),
        ]
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)

        self.assertIsInstance(report, fe.FeedbackReport)
        self.assertEqual(report.total_frames, 3)
        self.assertEqual(report.frames_with_any_metric, 3)
        self.assertEqual(report.min_comparison_samples, 3)

        self.assertEqual(report.left_knee.valid_count, 3)
        self.assertAlmostEqual(report.left_knee.min_deg, 100.0)
        self.assertAlmostEqual(report.left_knee.max_deg, 140.0)
        self.assertAlmostEqual(report.left_knee.mean_deg, 120.0)

        self.assertEqual(report.right_knee.valid_count, 3)
        self.assertAlmostEqual(report.right_knee.min_deg, 110.0)
        self.assertAlmostEqual(report.right_knee.max_deg, 130.0)
        self.assertAlmostEqual(report.right_knee.mean_deg, 120.0)

        self.assertEqual(report.left_hip.valid_count, 3)
        self.assertAlmostEqual(report.left_hip.min_deg, 140.0)
        self.assertAlmostEqual(report.left_hip.max_deg, 160.0)
        self.assertAlmostEqual(report.left_hip.mean_deg, 150.0)

        self.assertEqual(report.right_hip.valid_count, 3)
        self.assertAlmostEqual(report.right_hip.min_deg, 150.0)
        self.assertAlmostEqual(report.right_hip.max_deg, 160.0)
        self.assertAlmostEqual(report.right_hip.mean_deg, 155.0)

        self.assertEqual(report.trunk.valid_count, 3)
        self.assertAlmostEqual(report.trunk.min_deg, 10.0)
        self.assertAlmostEqual(report.trunk.max_deg, 20.0)
        self.assertAlmostEqual(report.trunk.mean_deg, 15.0)

        self.assertTrue(report.knee_comparison.comparable)
        self.assertAlmostEqual(report.knee_comparison.left_mean_deg, 120.0)
        self.assertAlmostEqual(report.knee_comparison.right_mean_deg, 120.0)
        self.assertAlmostEqual(report.knee_comparison.mean_difference_deg, 0.0)
        self.assertAlmostEqual(
            report.knee_comparison.abs_mean_difference_deg, 0.0
        )

        self.assertTrue(report.hip_comparison.comparable)
        self.assertAlmostEqual(report.hip_comparison.left_mean_deg, 150.0)
        self.assertAlmostEqual(report.hip_comparison.right_mean_deg, 155.0)
        self.assertAlmostEqual(report.hip_comparison.mean_difference_deg, -5.0)
        self.assertAlmostEqual(
            report.hip_comparison.abs_mean_difference_deg, 5.0
        )

        self.assertEqual(len(report.metrics()), 5)
        self.assertEqual(len(report.comparisons()), 2)
        as_dict = report.to_dict()
        self.assertEqual(as_dict["total_frames"], 3)
        self.assertIn("limitations", as_dict)

    def test_default_minimum_of_three_gates_bilateral_comparisons(self) -> None:
        # Knee has 3 left and 3 right -> comparable.
        # Hip has 2 left and 3 right -> not comparable under default threshold (3).
        frames = [
            _make_frame(0, 100.0, 105.0, 150.0, 145.0, 12.0),
            _make_frame(1, 110.0, 115.0, 160.0, 155.0, 14.0),
            _make_frame(2, 120.0, 125.0, None, 165.0, 16.0),
        ]
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)

        self.assertTrue(report.knee_comparison.comparable)
        self.assertAlmostEqual(report.knee_comparison.mean_difference_deg, -5.0)

        self.assertFalse(report.hip_comparison.comparable)
        self.assertEqual(report.hip_comparison.left_valid_count, 2)
        self.assertEqual(report.hip_comparison.right_valid_count, 3)
        self.assertEqual(report.hip_comparison.min_samples_required, 3)
        self.assertIsNone(report.hip_comparison.left_mean_deg)
        self.assertIsNone(report.hip_comparison.right_mean_deg)
        self.assertIsNone(report.hip_comparison.mean_difference_deg)
        self.assertIsNone(report.hip_comparison.abs_mean_difference_deg)

    def test_configurable_min_samples_on_engine_and_per_call(self) -> None:
        frames = [
            _make_frame(0, 100.0, 110.0, 140.0, 150.0, 10.0),
            _make_frame(1, 120.0, 130.0, 160.0, 170.0, 12.0),
        ]
        summary = ma.summarize_movement_sequence(frames)

        # Default threshold 3 disables comparisons when only 2 samples exist.
        default_report = self.engine.generate_feedback(summary, frames)
        self.assertFalse(default_report.knee_comparison.comparable)
        self.assertFalse(default_report.hip_comparison.comparable)

        # Configuring min_samples=2 on FeedbackEngine enables comparisons.
        engine_min2 = fe.FeedbackEngine(min_samples=2)
        report_min2 = engine_min2.generate_feedback(summary, frames)
        self.assertEqual(report_min2.min_comparison_samples, 2)
        self.assertTrue(report_min2.knee_comparison.comparable)
        self.assertTrue(report_min2.hip_comparison.comparable)
        self.assertAlmostEqual(
            report_min2.knee_comparison.mean_difference_deg, -10.0
        )

        # Per-call override can raise or lower threshold independently.
        report_override = engine_min2.generate_feedback(
            summary, frames, min_samples=4
        )
        self.assertEqual(report_override.min_comparison_samples, 4)
        self.assertFalse(report_override.knee_comparison.comparable)
        self.assertFalse(report_override.hip_comparison.comparable)

        with self.assertRaises(ValueError):
            fe.FeedbackEngine(min_samples=0)
        with self.assertRaises(ValueError):
            fe.FeedbackEngine(min_samples=-2)
        with self.assertRaises(TypeError):
            fe.FeedbackEngine(min_samples=True)
        with self.assertRaises(TypeError):
            self.engine.generate_feedback(summary, frames, min_samples="2")  # type: ignore[arg-type]

    def test_handles_empty_sequence_safely(self) -> None:
        frames: list[ma.FrameMovementMetrics] = []
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)

        self.assertEqual(report.total_frames, 0)
        self.assertEqual(report.frames_with_any_metric, 0)
        for metric in report.metrics():
            self.assertEqual(metric.valid_count, 0)
            self.assertIsNone(metric.min_deg)
            self.assertIsNone(metric.max_deg)
            self.assertIsNone(metric.mean_deg)
        self.assertFalse(report.knee_comparison.comparable)
        self.assertFalse(report.hip_comparison.comparable)
        self.assertIn("0 of 0", report.format_text())

    def test_handles_missing_nan_and_infinity_values_safely(self) -> None:
        frames = [
            _make_frame(
                0,
                float("nan"),
                120.0,
                None,
                float("inf"),
                10.0,
            ),
            _make_frame(
                1,
                100.0,
                float("-inf"),
                150.0,
                float("nan"),
                float("nan"),
            ),
            _make_frame(
                2,
                float("inf"),
                None,
                float("-inf"),
                None,
                20.0,
            ),
        ]
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)

        self.assertEqual(report.total_frames, 3)
        self.assertEqual(report.frames_with_any_metric, 3)

        self.assertEqual(report.left_knee.valid_count, 1)
        self.assertAlmostEqual(report.left_knee.mean_deg, 100.0)
        self.assertEqual(report.right_knee.valid_count, 1)
        self.assertAlmostEqual(report.right_knee.mean_deg, 120.0)
        self.assertEqual(report.left_hip.valid_count, 1)
        self.assertAlmostEqual(report.left_hip.mean_deg, 150.0)
        self.assertEqual(report.right_hip.valid_count, 0)
        self.assertIsNone(report.right_hip.mean_deg)
        self.assertEqual(report.trunk.valid_count, 2)
        self.assertAlmostEqual(report.trunk.mean_deg, 15.0)

        self.assertFalse(report.knee_comparison.comparable)
        self.assertFalse(report.hip_comparison.comparable)

    def test_handles_all_invalid_non_empty_sequence(self) -> None:
        frames = [
            _make_frame(0, None, float("nan"), float("inf"), float("-inf"), None),
            _make_frame(1, None, None, None, None, None),
        ]
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)

        self.assertEqual(report.total_frames, 2)
        self.assertEqual(report.frames_with_any_metric, 0)
        for metric in report.metrics():
            self.assertEqual(metric.valid_count, 0)
            self.assertIsNone(metric.mean_deg)

    def test_rejects_invalid_types_and_inconsistent_summary(self) -> None:
        frames = [
            _make_frame(0, 100.0, 110.0, 140.0, 150.0, 10.0),
            _make_frame(1, 120.0, 130.0, 160.0, 170.0, 20.0),
        ]
        valid_summary = ma.summarize_movement_sequence(frames)

        # Invalid container / object types.
        with self.assertRaises(TypeError):
            self.engine.generate_feedback("invalid", frames)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.engine.generate_feedback(None, frames)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.engine.generate_feedback(valid_summary, "not-a-sequence")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.engine.generate_feedback(
                valid_summary, [frames[0], "bad-frame"]  # type: ignore[list-item]
            )

        # Mismatched total_frames.
        wrong_total = ma.MovementSummary(
            total_frames=3,
            frames_with_any_metric=valid_summary.frames_with_any_metric,
            left_knee_angle_deg=valid_summary.left_knee_angle_deg,
            right_knee_angle_deg=valid_summary.right_knee_angle_deg,
            left_hip_angle_deg=valid_summary.left_hip_angle_deg,
            right_hip_angle_deg=valid_summary.right_hip_angle_deg,
            trunk_inclination_deg=valid_summary.trunk_inclination_deg,
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(wrong_total, frames)

        # Mismatched frames_with_any_metric.
        wrong_active = ma.MovementSummary(
            total_frames=2,
            frames_with_any_metric=1,
            left_knee_angle_deg=valid_summary.left_knee_angle_deg,
            right_knee_angle_deg=valid_summary.right_knee_angle_deg,
            left_hip_angle_deg=valid_summary.left_hip_angle_deg,
            right_hip_angle_deg=valid_summary.right_hip_angle_deg,
            trunk_inclination_deg=valid_summary.trunk_inclination_deg,
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(wrong_active, frames)

        # Tampered mean_deg in summary.
        wrong_mean = ma.MovementSummary(
            total_frames=2,
            frames_with_any_metric=2,
            left_knee_angle_deg=ma.MetricStats(
                valid_count=2, min_deg=100.0, max_deg=120.0, mean_deg=115.0
            ),
            right_knee_angle_deg=valid_summary.right_knee_angle_deg,
            left_hip_angle_deg=valid_summary.left_hip_angle_deg,
            right_hip_angle_deg=valid_summary.right_hip_angle_deg,
            trunk_inclination_deg=valid_summary.trunk_inclination_deg,
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(wrong_mean, frames)

        # Tampered valid_count in summary.
        wrong_count = ma.MovementSummary(
            total_frames=2,
            frames_with_any_metric=2,
            left_knee_angle_deg=valid_summary.left_knee_angle_deg,
            right_knee_angle_deg=valid_summary.right_knee_angle_deg,
            left_hip_angle_deg=valid_summary.left_hip_angle_deg,
            right_hip_angle_deg=valid_summary.right_hip_angle_deg,
            trunk_inclination_deg=ma.MetricStats(
                valid_count=1, min_deg=10.0, max_deg=20.0, mean_deg=15.0
            ),
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(wrong_count, frames)

        # Non-finite value in MetricStats.
        nan_stat_summary = ma.MovementSummary(
            total_frames=2,
            frames_with_any_metric=2,
            left_knee_angle_deg=ma.MetricStats(
                valid_count=2,
                min_deg=100.0,
                max_deg=120.0,
                mean_deg=float("nan"),
            ),
            right_knee_angle_deg=valid_summary.right_knee_angle_deg,
            left_hip_angle_deg=valid_summary.left_hip_angle_deg,
            right_hip_angle_deg=valid_summary.right_hip_angle_deg,
            trunk_inclination_deg=valid_summary.trunk_inclination_deg,
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(nan_stat_summary, frames)

        # Inconsistent per-frame valid_metric_count.
        bad_frame = _make_frame(
            0, 100.0, None, None, None, None, valid_metric_count=3
        )
        bad_summary = ma.summarize_movement_sequence([bad_frame])
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(bad_summary, [bad_frame])

        # Non-None stats when valid_count == 0.
        empty_bad_summary = ma.MovementSummary(
            total_frames=0,
            frames_with_any_metric=0,
            left_knee_angle_deg=ma.MetricStats(
                valid_count=0, min_deg=0.0, max_deg=None, mean_deg=None
            ),
            right_knee_angle_deg=ma.MetricStats(0, None, None, None),
            left_hip_angle_deg=ma.MetricStats(0, None, None, None),
            right_hip_angle_deg=ma.MetricStats(0, None, None, None),
            trunk_inclination_deg=ma.MetricStats(0, None, None, None),
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(empty_bad_summary, [])

        # min_deg > max_deg in summary.
        inverted_bounds = ma.MovementSummary(
            total_frames=2,
            frames_with_any_metric=2,
            left_knee_angle_deg=ma.MetricStats(
                valid_count=2, min_deg=130.0, max_deg=110.0, mean_deg=120.0
            ),
            right_knee_angle_deg=valid_summary.right_knee_angle_deg,
            left_hip_angle_deg=valid_summary.left_hip_angle_deg,
            right_hip_angle_deg=valid_summary.right_hip_angle_deg,
            trunk_inclination_deg=valid_summary.trunk_inclination_deg,
        )
        with self.assertRaises(ValueError):
            self.engine.generate_feedback(inverted_bounds, frames)

        # Negative frame_idx and bool metric values rejected clearly.
        neg_idx_frame = _make_frame(-1, 100.0, None, None, None, None)
        with self.assertRaises(ValueError):
            self.engine.recompute_summary([neg_idx_frame])

        bool_metric_frame = _make_frame(
            0, True, None, None, None, None, valid_metric_count=1  # type: ignore[arg-type]
        )
        with self.assertRaises(TypeError):
            self.engine.recompute_summary([bool_metric_frame])

    def test_integration_with_analyze_frame_movement_pipeline(self) -> None:
        # Build 3 synthetic COCO-17 frames via movement_analysis.analyze_frame_movement.
        def make_pose(ankle_x: float) -> tuple[list[list[float]], list[float]]:
            kpts = [[0.0, 0.0] for _ in range(17)]
            scores = [0.0 for _ in range(17)]
            points = {
                ma.LEFT_SHOULDER_IDX: (100.0, 100.0, 0.9),
                ma.RIGHT_SHOULDER_IDX: (200.0, 100.0, 0.9),
                ma.LEFT_HIP_IDX: (100.0, 200.0, 0.9),
                ma.RIGHT_HIP_IDX: (200.0, 200.0, 0.9),
                ma.LEFT_KNEE_IDX: (100.0, 300.0, 0.9),
                ma.RIGHT_KNEE_IDX: (200.0, 300.0, 0.9),
                ma.LEFT_ANKLE_IDX: (ankle_x, 300.0, 0.9),
                ma.RIGHT_ANKLE_IDX: (200.0, 400.0, 0.9),
            }
            for idx, (x, y, conf) in points.items():
                kpts[idx] = [x, y]
                scores[idx] = conf
            return kpts, scores

        k0, s0 = make_pose(200.0)  # left knee = 90 deg
        k1, s1 = make_pose(200.0)  # left knee = 90 deg
        k2, s2 = make_pose(200.0)  # left knee = 90 deg

        frames = [
            ma.analyze_frame_movement(k0, s0, frame_idx=0, fps=30.0),
            ma.analyze_frame_movement(k1, s1, frame_idx=1, fps=30.0),
            ma.analyze_frame_movement(k2, s2, frame_idx=2, fps=30.0),
        ]
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)

        self.assertAlmostEqual(report.left_knee.mean_deg, 90.0, places=6)
        self.assertAlmostEqual(report.right_knee.mean_deg, 180.0, places=6)
        self.assertAlmostEqual(report.trunk.mean_deg, 0.0, places=6)
        self.assertTrue(report.knee_comparison.comparable)
        self.assertAlmostEqual(
            report.knee_comparison.mean_difference_deg, -90.0, places=6
        )
        self.assertTrue(report.hip_comparison.comparable)
        self.assertAlmostEqual(
            report.hip_comparison.mean_difference_deg, 0.0, places=6
        )

    def test_neutral_language_and_required_limitations(self) -> None:
        frames = [
            _make_frame(0, 95.0, 100.0, 130.0, 135.0, 12.0),
            _make_frame(1, 105.0, 110.0, 140.0, 145.0, 14.0),
            _make_frame(2, 115.0, 120.0, 150.0, 155.0, 16.0),
            _make_frame(3, None, None, None, None, None),
        ]
        summary = ma.summarize_movement_sequence(frames)
        report = self.engine.generate_feedback(summary, frames)
        full_text = report.format_text().lower()

        # Verify all three required limitation areas are explained.
        self.assertIn("2d", report.limitations.camera_angle_2d.lower())
        self.assertIn("camera", report.limitations.camera_angle_2d.lower())
        self.assertIn("phase", report.limitations.movement_phase.lower())
        self.assertIn("visibility", report.limitations.visibility.lower())
        self.assertIn("3 of 4", report.limitations.visibility)

        # Verify strictly neutral descriptions (no ideal ranges, pass/fail, medical claims).
        disallowed_terms = (
            "ideal",
            "optimal",
            "normal range",
            "abnormal",
            "pass",
            "fail",
            "injury",
            "diagnos",
            "medical",
            "healthy",
            "unhealthy",
            "poor",
            "excellent",
            "correct",
            "incorrect",
        )
        for term in disallowed_terms:
            self.assertNotIn(term, full_text)


if __name__ == "__main__":
    unittest.main()
