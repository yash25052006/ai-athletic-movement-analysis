"""Unit tests for posture-aware athlete tracking in backend/pose_detection.py."""

import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import movement_analysis as ma  # noqa: E402
import pose_detection as pd  # noqa: E402


def _make_pose_arrays(
    points: dict[int, tuple[float, float, float]],
    num_keypoints: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (1, K, 2) keypoints and (1, K) confidence arrays from a sparse map."""
    kpts = np.zeros((1, num_keypoints, 2), dtype=float)
    scores = np.zeros((1, num_keypoints), dtype=float)
    for idx, (x, y, conf) in points.items():
        kpts[0, idx] = [x, y]
        scores[0, idx] = conf
    return kpts, scores


def _state_from_detection(
    det: pd.PersonDetection, frame_idx: int = 0
) -> pd.LastValidTrackState:
    """Create a LastValidTrackState directly from a PersonDetection."""
    return pd.LastValidTrackState(
        bbox=det.bbox,
        centroid=det.centroid,
        torso_centroid=det.torso_centroid,
        height=det.height,
        diagonal=det.diagonal,
        last_seen_frame_idx=frame_idx,
    )


class PoseDetectionTrackingTests(unittest.TestCase):
    """Tests exercising extract_person_detections and match_target_athlete."""

    def setUp(self) -> None:
        # Standing athlete: x in [160, 240] (w=80), y in [100, 500] (h=400).
        # Torso keypoints (5, 6, 11, 12) centered at (200, 280).
        standing_kpts, standing_scores = _make_pose_arrays(
            {
                0: (200.0, 100.0, 0.9),
                5: (180.0, 220.0, 0.9),
                6: (220.0, 220.0, 0.9),
                7: (160.0, 280.0, 0.9),
                8: (240.0, 280.0, 0.9),
                11: (185.0, 340.0, 0.9),
                12: (215.0, 340.0, 0.9),
                15: (190.0, 500.0, 0.9),
                16: (210.0, 500.0, 0.9),
            }
        )
        dets = pd.extract_person_detections(standing_kpts, standing_scores)
        self.assertEqual(len(dets), 1)
        self.baseline = dets[0]
        self.last_state = _state_from_detection(self.baseline, frame_idx=0)

    def test_torso_centroid_and_diagonal_stored(self) -> None:
        self.assertAlmostEqual(self.baseline.torso_centroid[0], 200.0)
        self.assertAlmostEqual(self.baseline.torso_centroid[1], 280.0)
        self.assertAlmostEqual(
            self.baseline.diagonal, math.hypot(80.0, 400.0)
        )
        self.assertEqual(
            self.last_state.torso_centroid, self.baseline.torso_centroid
        )
        self.assertEqual(self.last_state.diagonal, self.baseline.diagonal)

    def test_fallback_to_all_keypoint_centroid_when_torso_insufficient(
        self,
    ) -> None:
        # Only 1 valid torso keypoint (index 5); indices 6, 11, 12 below threshold.
        kpts, scores = _make_pose_arrays(
            {
                0: (200.0, 100.0, 0.9),
                5: (180.0, 220.0, 0.9),
                6: (220.0, 220.0, 0.1),
                11: (185.0, 340.0, 0.2),
                12: (215.0, 340.0, 0.05),
                15: (190.0, 460.0, 0.9),
                16: (210.0, 460.0, 0.9),
            }
        )
        dets = pd.extract_person_detections(kpts, scores)
        self.assertEqual(len(dets), 1)
        det = dets[0]
        self.assertEqual(det.torso_centroid, det.centroid)

        # With 2 valid torso keypoints, torso_centroid separates from peripheral limbs.
        kpts_two, scores_two = _make_pose_arrays(
            {
                5: (180.0, 220.0, 0.9),
                6: (220.0, 220.0, 0.9),
                9: (400.0, 240.0, 0.9),
                15: (190.0, 460.0, 0.9),
                16: (210.0, 460.0, 0.9),
            }
        )
        dets_two = pd.extract_person_detections(kpts_two, scores_two)
        self.assertEqual(len(dets_two), 1)
        self.assertAlmostEqual(dets_two[0].torso_centroid[0], 200.0)
        self.assertAlmostEqual(dets_two[0].torso_centroid[1], 220.0)
        self.assertNotAlmostEqual(
            dets_two[0].centroid[0], dets_two[0].torso_centroid[0]
        )

    def test_backward_lean_posture_compression_matches(self) -> None:
        # Athlete leans backward: x spans [150, 250] (w=100), y spans [200, 384]
        # (h=184 -> scale_ratio=0.46 < 0.55 but >= 0.40), torso still near (205, 290).
        lean_kpts, lean_scores = _make_pose_arrays(
            {
                0: (150.0, 200.0, 0.9),
                5: (175.0, 250.0, 0.9),
                6: (215.0, 250.0, 0.9),
                11: (205.0, 330.0, 0.9),
                12: (225.0, 330.0, 0.9),
                15: (240.0, 384.0, 0.9),
                16: (250.0, 384.0, 0.9),
            }
        )
        dets = pd.extract_person_detections(lean_kpts, lean_scores)
        self.assertEqual(len(dets), 1)
        lean_det = dets[0]

        iou = pd.compute_bbox_iou(self.last_state.bbox, lean_det.bbox)
        scale_ratio = lean_det.height / self.last_state.height
        self.assertGreaterEqual(iou, 0.30)
        self.assertGreaterEqual(scale_ratio, 0.40)
        self.assertLess(scale_ratio, 0.55)

        matched = pd.match_target_athlete(dets, self.last_state, frame_idx=1)
        self.assertIsNotNone(matched)
        self.assertEqual(matched.person_index, lean_det.person_index)

        # Below 0.40 height ratio must still be rejected even with overlap.
        too_short_kpts, too_short_scores = _make_pose_arrays(
            {
                5: (175.0, 220.0, 0.9),
                6: (215.0, 220.0, 0.9),
                11: (185.0, 360.0, 0.9),
                12: (215.0, 360.0, 0.9),
            }
        )
        short_dets = pd.extract_person_detections(
            too_short_kpts, too_short_scores
        )
        self.assertEqual(len(short_dets), 1)
        self.assertLess(short_dets[0].height / self.last_state.height, 0.40)
        self.assertIsNone(
            pd.match_target_athlete(short_dets, self.last_state, frame_idx=1)
        )

    def test_rejects_different_athlete_low_overlap_or_excessive_displacement(
        self,
    ) -> None:
        # Compressed height (0.46x) shifted horizontally so IoU < 0.30 -> rejected.
        shifted_kpts, shifted_scores = _make_pose_arrays(
            {
                0: (260.0, 200.0, 0.9),
                5: (270.0, 250.0, 0.9),
                6: (310.0, 250.0, 0.9),
                11: (280.0, 330.0, 0.9),
                12: (310.0, 330.0, 0.9),
                15: (290.0, 384.0, 0.9),
            }
        )
        shifted_dets = pd.extract_person_detections(
            shifted_kpts, shifted_scores
        )
        self.assertEqual(len(shifted_dets), 1)
        self.assertLess(
            pd.compute_bbox_iou(self.last_state.bbox, shifted_dets[0].bbox),
            0.30,
        )
        self.assertIsNone(
            pd.match_target_athlete(shifted_dets, self.last_state, frame_idx=1)
        )

        # Normal-height athlete far away (excessive displacement, zero overlap).
        far_kpts, far_scores = _make_pose_arrays(
            {
                0: (500.0, 100.0, 0.9),
                5: (480.0, 220.0, 0.9),
                6: (520.0, 220.0, 0.9),
                11: (485.0, 340.0, 0.9),
                12: (515.0, 340.0, 0.9),
                15: (490.0, 500.0, 0.9),
            }
        )
        far_dets = pd.extract_person_detections(far_kpts, far_scores)
        self.assertIsNone(
            pd.match_target_athlete(far_dets, self.last_state, frame_idx=1)
        )

    def test_brief_posture_dropout_and_reacquisition_rules(self) -> None:
        # Stationary posture dropout: gap=3 (<=15), IoU between 0.10 and 0.25,
        # and torso norm_dist <= 0.20 -> reacquires cleanly.
        kpts_reacq, scores_reacq = _make_pose_arrays(
            {
                0: (220.0, 160.0, 0.9),
                5: (215.0, 230.0, 0.9),
                6: (250.0, 230.0, 0.9),
                11: (215.0, 340.0, 0.9),
                12: (250.0, 340.0, 0.9),
                15: (220.0, 460.0, 0.9),
                16: (295.0, 460.0, 0.9),
            }
        )
        reacq_dets = pd.extract_person_detections(kpts_reacq, scores_reacq)
        self.assertEqual(len(reacq_dets), 1)
        det = reacq_dets[0]
        iou = pd.compute_bbox_iou(self.last_state.bbox, det.bbox)
        norm_dist = math.hypot(
            det.torso_centroid[0] - self.last_state.torso_centroid[0],
            det.torso_centroid[1] - self.last_state.torso_centroid[1],
        ) / self.last_state.diagonal
        self.assertGreaterEqual(iou, 0.10)
        self.assertLess(iou, 0.25)
        self.assertLessEqual(norm_dist, 0.20)

        matched = pd.match_target_athlete(
            reacq_dets, self.last_state, frame_idx=3
        )
        self.assertIsNotNone(matched)

        # Past MAX_REACQUIRE_GAP_FRAMES (15) must fail.
        self.assertIsNone(
            pd.match_target_athlete(reacq_dets, self.last_state, frame_idx=16)
        )

        # Proximity alone (IoU == 0.0) during reacquisition must be rejected.
        zero_iou_kpts, zero_iou_scores = _make_pose_arrays(
            {
                5: (245.0, 230.0, 0.9),
                6: (275.0, 230.0, 0.9),
                11: (245.0, 340.0, 0.9),
                12: (275.0, 340.0, 0.9),
                15: (250.0, 480.0, 0.9),
            }
        )
        zero_iou_dets = pd.extract_person_detections(
            zero_iou_kpts, zero_iou_scores
        )
        self.assertEqual(len(zero_iou_dets), 1)
        zero_det = zero_iou_dets[0]
        self.assertEqual(
            pd.compute_bbox_iou(self.last_state.bbox, zero_det.bbox), 0.0
        )
        zero_norm_dist = math.hypot(
            zero_det.torso_centroid[0] - self.last_state.torso_centroid[0],
            zero_det.torso_centroid[1] - self.last_state.torso_centroid[1],
        ) / self.last_state.diagonal
        self.assertLessEqual(zero_norm_dist, 0.20)
        self.assertIsNone(
            pd.match_target_athlete(zero_iou_dets, self.last_state, frame_idx=3)
        )

    def test_ambiguous_candidates_are_rejected(self) -> None:
        # Two nearly symmetric candidates around baseline -> score difference < 0.12.
        cand_a_kpts, cand_a_scores = _make_pose_arrays(
            {
                0: (192.0, 100.0, 0.9),
                5: (172.0, 220.0, 0.9),
                6: (212.0, 220.0, 0.9),
                11: (177.0, 340.0, 0.9),
                12: (207.0, 340.0, 0.9),
                15: (182.0, 500.0, 0.9),
            }
        )
        cand_b_kpts, cand_b_scores = _make_pose_arrays(
            {
                0: (209.0, 100.0, 0.9),
                5: (189.0, 220.0, 0.9),
                6: (229.0, 220.0, 0.9),
                11: (194.0, 340.0, 0.9),
                12: (224.0, 340.0, 0.9),
                15: (199.0, 500.0, 0.9),
            }
        )
        kpts = np.concatenate([cand_a_kpts, cand_b_kpts], axis=0)
        scores = np.concatenate([cand_a_scores, cand_b_scores], axis=0)
        dets = pd.extract_person_detections(kpts, scores)
        self.assertEqual(len(dets), 2)

        self.assertIsNone(
            pd.match_target_athlete(dets, self.last_state, frame_idx=1)
        )

    def _make_full_body_detection(
        self,
        x_center: float,
        y_top: float,
        height: float,
        width: float = 80.0,
        valid_count: int = 17,
        keypoint_conf: float = 0.9,
    ) -> pd.PersonDetection:
        half_w = width / 2.0
        points: dict[int, tuple[float, float, float]] = {
            0: (x_center, y_top, keypoint_conf),
            1: (x_center - 5.0, y_top + 5.0, keypoint_conf),
            2: (x_center + 5.0, y_top + 5.0, keypoint_conf),
            3: (x_center - 10.0, y_top + 10.0, keypoint_conf),
            4: (x_center + 10.0, y_top + 10.0, keypoint_conf),
            5: (x_center - half_w * 0.5, y_top + height * 0.25, keypoint_conf),
            6: (x_center + half_w * 0.5, y_top + height * 0.25, keypoint_conf),
            7: (x_center - half_w, y_top + height * 0.40, keypoint_conf),
            8: (x_center + half_w, y_top + height * 0.40, keypoint_conf),
            9: (x_center - half_w, y_top + height * 0.55, keypoint_conf),
            10: (x_center + half_w, y_top + height * 0.55, keypoint_conf),
            11: (x_center - half_w * 0.4, y_top + height * 0.55, keypoint_conf),
            12: (x_center + half_w * 0.4, y_top + height * 0.55, keypoint_conf),
            13: (x_center - 15.0, y_top + height * 0.78, keypoint_conf),
            14: (x_center + 15.0, y_top + height * 0.78, keypoint_conf),
            15: (x_center - 15.0, y_top + height, keypoint_conf),
            16: (x_center + 15.0, y_top + height, keypoint_conf),
        }
        # Zero out non-torso keypoints first if fewer than 17 requested.
        drop_order = [1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16, 0]
        to_drop = max(0, 17 - valid_count)
        for idx in drop_order[:to_drop]:
            x, y, _ = points[idx]
            points[idx] = (x, y, 0.1)

        kpts, scores = _make_pose_arrays(points)
        dets = pd.extract_person_detections(kpts, scores)
        self.assertEqual(len(dets), 1)
        return dets[0]

    def test_normal_full_body_detection_updates_reference_scale(self) -> None:
        det0 = self._make_full_body_detection(
            x_center=400.0, y_top=400.0, height=400.0, valid_count=17
        )
        state0 = pd.initialize_track_state(
            det0, frame_width=1080, frame_height=1920, frame_idx=0
        )
        self.assertAlmostEqual(state0.reference_height, 400.0)
        self.assertAlmostEqual(state0.reference_diagonal, det0.diagonal)

        det1 = self._make_full_body_detection(
            x_center=410.0, y_top=400.0, height=430.0, valid_count=15
        )
        state1 = pd.update_track_state(
            state0, det1, frame_idx=1, frame_width=1080, frame_height=1920
        )
        self.assertAlmostEqual(state1.reference_height, 430.0)
        self.assertAlmostEqual(state1.reference_diagonal, det1.diagonal)
        self.assertEqual(state1.last_seen_frame_idx, 1)

    def test_edge_clipped_detection_preserves_reference_scale_and_updates_pose(
        self,
    ) -> None:
        det0 = self._make_full_body_detection(
            x_center=200.0, y_top=400.0, height=400.0, valid_count=17
        )
        state0 = pd.initialize_track_state(
            det0, frame_width=1080, frame_height=1920, frame_idx=0
        )
        # x_center=45 with width=80 puts x_min=5.0 <= 16.2 (1.5% of 1080).
        clipped = self._make_full_body_detection(
            x_center=45.0, y_top=400.0, height=260.0, valid_count=17
        )
        self.assertTrue(
            pd.is_edge_clipped(clipped.bbox, frame_width=1080, frame_height=1920)
        )

        state1 = pd.update_track_state(
            state0, clipped, frame_idx=5, frame_width=1080, frame_height=1920
        )
        self.assertAlmostEqual(state1.reference_height, 400.0)
        self.assertAlmostEqual(state1.reference_diagonal, det0.diagonal)
        self.assertEqual(state1.bbox, clipped.bbox)
        self.assertEqual(state1.torso_centroid, clipped.torso_centroid)
        self.assertEqual(state1.last_seen_frame_idx, 5)

    def test_low_keypoint_detection_preserves_reference_scale_and_updates_pose(
        self,
    ) -> None:
        det0 = self._make_full_body_detection(
            x_center=400.0, y_top=400.0, height=400.0, valid_count=17
        )
        state0 = pd.initialize_track_state(
            det0, frame_width=1080, frame_height=1920, frame_idx=0
        )
        # 12 valid keypoints (< 14), unclipped in center of frame.
        low_kpt = self._make_full_body_detection(
            x_center=408.0, y_top=430.0, height=220.0, valid_count=12
        )
        self.assertFalse(
            pd.is_edge_clipped(low_kpt.bbox, frame_width=1080, frame_height=1920)
        )
        self.assertLess(low_kpt.valid_keypoint_count, 14)

        state1 = pd.update_track_state(
            state0, low_kpt, frame_idx=2, frame_width=1080, frame_height=1920
        )
        self.assertAlmostEqual(state1.reference_height, 400.0)
        self.assertAlmostEqual(state1.reference_diagonal, det0.diagonal)
        self.assertEqual(state1.bbox, low_kpt.bbox)
        self.assertEqual(state1.torso_centroid, low_kpt.torso_centroid)
        self.assertEqual(state1.last_seen_frame_idx, 2)

        # Next frame full-body (400px) must match against preserved 400px ref
        # (400/220=1.82 would have failed >1.75 without reference preservation).
        recovered = self._make_full_body_detection(
            x_center=410.0, y_top=400.0, height=400.0, valid_count=17
        )
        self.assertIsNotNone(
            pd.match_target_athlete([recovered], state1, frame_idx=3)
        )

    def test_missing_reference_scale_initialization_and_recovery(self) -> None:
        # Frame 0 starts with < 14 valid keypoints -> no reference scale yet.
        partial0 = self._make_full_body_detection(
            x_center=400.0, y_top=400.0, height=300.0, valid_count=10
        )
        state0 = pd.initialize_track_state(
            partial0, frame_width=1080, frame_height=1920, frame_idx=0
        )
        self.assertIsNone(state0.reference_height)
        self.assertIsNone(state0.reference_diagonal)

        # Matching still works by falling back to height/diagonal.
        partial1 = self._make_full_body_detection(
            x_center=405.0, y_top=400.0, height=310.0, valid_count=11
        )
        matched1 = pd.match_target_athlete([partial1], state0, frame_idx=1)
        self.assertIsNotNone(matched1)
        state1 = pd.update_track_state(
            state0, matched1, frame_idx=1, frame_width=1080, frame_height=1920
        )
        self.assertIsNone(state1.reference_height)
        self.assertIsNone(state1.reference_diagonal)

        # Once a reliable >=14-keypoint unclipped detection appears, ref is set.
        full2 = self._make_full_body_detection(
            x_center=408.0, y_top=380.0, height=400.0, valid_count=16
        )
        matched2 = pd.match_target_athlete([full2], state1, frame_idx=2)
        self.assertIsNotNone(matched2)
        state2 = pd.update_track_state(
            state1, matched2, frame_idx=2, frame_width=1080, frame_height=1920
        )
        self.assertAlmostEqual(state2.reference_height, 400.0)
        self.assertAlmostEqual(state2.reference_diagonal, full2.diagonal)

    def test_rejects_low_confidence_or_low_keypoint_background_false_positive(
        self,
    ) -> None:
        # 5 keypoints, mean confidence 0.33 (similar to bleacher false positive).
        ghost_few_kpts = self._make_full_body_detection(
            x_center=600.0,
            y_top=300.0,
            height=190.0,
            valid_count=5,
            keypoint_conf=0.33,
        )
        # 12 keypoints but low mean confidence (< 0.45).
        ghost_low_conf = self._make_full_body_detection(
            x_center=700.0,
            y_top=300.0,
            height=220.0,
            valid_count=12,
            keypoint_conf=0.38,
        )
        self.assertIsNone(
            pd.try_select_initial_target(
                [ghost_few_kpts, ghost_low_conf], strategy="rightmost"
            )
        )
        with self.assertRaises(RuntimeError):
            pd.select_target_athlete(
                [ghost_few_kpts, ghost_low_conf], strategy="rightmost"
            )

    def test_waiting_when_no_athlete_present(self) -> None:
        state, active_target, prev_c, awaiting = pd.advance_tracking_state(
            detections=[],
            last_state=None,
            prev_confirmed_centroid=None,
            frame_idx=0,
            frame_width=1080,
            frame_height=1920,
            strategy="rightmost",
        )
        self.assertIsNone(state)
        self.assertIsNone(active_target)
        self.assertIsNone(prev_c)
        self.assertTrue(awaiting)

        frame = np.zeros((240, 640, 3), dtype=np.uint8)
        annotated = pd.draw_tracking_frame(
            frame, [], None, frame_idx=0, awaiting_target=True
        )
        self.assertEqual(annotated.shape, frame.shape)

    def test_delayed_acquisition_and_post_acquisition_tracking_preserved(
        self,
    ) -> None:
        ghost = self._make_full_body_detection(
            x_center=800.0,
            y_top=300.0,
            height=180.0,
            valid_count=5,
            keypoint_conf=0.34,
        )
        athlete_f2 = self._make_full_body_detection(
            x_center=300.0,
            y_top=300.0,
            height=400.0,
            valid_count=15,
            keypoint_conf=0.75,
        )
        # Post-acquisition frame: athlete drops to 6 keypoints & 0.36 confidence;
        # normal frame-to-frame matching must still track them (gate is init-only).
        athlete_f3_low = self._make_full_body_detection(
            x_center=310.0,
            y_top=305.0,
            height=380.0,
            valid_count=6,
            keypoint_conf=0.36,
        )

        # Frame 0: only ghost -> waiting.
        state, target, prev_c, awaiting = pd.advance_tracking_state(
            [ghost], None, None, 0, 1080, 1920, "rightmost"
        )
        self.assertTrue(awaiting)
        self.assertIsNone(state)

        # Frame 1: empty -> still waiting.
        state, target, prev_c, awaiting = pd.advance_tracking_state(
            [], state, prev_c, 1, 1080, 1920, "rightmost"
        )
        self.assertTrue(awaiting)
        self.assertIsNone(state)

        # Frame 2: real athlete enters -> acquired (ghost ignored).
        state, target, prev_c, awaiting = pd.advance_tracking_state(
            [ghost, athlete_f2], state, prev_c, 2, 1080, 1920, "rightmost"
        )
        self.assertFalse(awaiting)
        self.assertIsNotNone(state)
        self.assertIsNotNone(target)
        self.assertEqual(state.last_seen_frame_idx, 2)
        self.assertAlmostEqual(state.reference_height, 400.0)

        # Frame 3: normal matching tracks even with <8 kpts and <0.45 confidence.
        state, target, prev_c, awaiting = pd.advance_tracking_state(
            [athlete_f3_low], state, prev_c, 3, 1080, 1920, "rightmost"
        )
        self.assertFalse(awaiting)
        self.assertIsNotNone(target)
        self.assertEqual(state.last_seen_frame_idx, 3)

        # Frame 4: disappearance after acquisition is lost, not waiting.
        state, target, prev_c, awaiting = pd.advance_tracking_state(
            [], state, prev_c, 4, 1080, 1920, "rightmost"
        )
        self.assertFalse(awaiting)
        self.assertIsNone(target)
        self.assertEqual(state.last_seen_frame_idx, 3)

    def test_track_video_counts_waiting_separately_from_lost(self) -> None:
        ghost_kpts, ghost_scores = _make_pose_arrays(
            {
                0: (500.0, 100.0, 0.33),
                5: (490.0, 140.0, 0.34),
                6: (510.0, 140.0, 0.32),
                11: (495.0, 200.0, 0.33),
                12: (505.0, 200.0, 0.35),
            }
        )
        athlete_f2_det = self._make_full_body_detection(
            x_center=250.0, y_top=120.0, height=260.0, valid_count=15
        )
        athlete_f3_det = self._make_full_body_detection(
            x_center=265.0, y_top=120.0, height=260.0, valid_count=15
        )
        empty_kpts = np.empty((0, 17, 2), dtype=float)
        empty_scores = np.empty((0, 17), dtype=float)

        frame_outputs = [
            (ghost_kpts, ghost_scores),  # Frame 0: ghost rejected -> waiting
            (empty_kpts, empty_scores),  # Frame 1: empty -> waiting
            (
                athlete_f2_det.keypoints[np.newaxis, ...],
                athlete_f2_det.scores[np.newaxis, ...],
            ),  # Frame 2: acquired & tracked
            (
                athlete_f3_det.keypoints[np.newaxis, ...],
                athlete_f3_det.scores[np.newaxis, ...],
            ),  # Frame 3: tracked
            (empty_kpts, empty_scores),  # Frame 4: lost
        ]

        call_counter = {"idx": 0}

        def fake_estimator(_frame):
            idx = call_counter["idx"]
            call_counter["idx"] += 1
            return frame_outputs[idx]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_video = tmp_path / "delayed_demo.mp4"
            out_video = tmp_path / "delayed_demo_tracked.mp4"

            writer = cv2.VideoWriter(
                str(in_video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(len(frame_outputs)):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()

            with mock.patch.object(
                pd, "initialize_pose_estimator", return_value=fake_estimator
            ):
                summary = pd.track_video(
                    in_video, output_path=out_video, strategy="rightmost"
                )

            self.assertEqual(summary.total_frames, 5)
            self.assertEqual(summary.waiting_frames, 2)
            self.assertEqual(summary.tracked_frames, 2)
            self.assertEqual(summary.lost_frames, 1)
            self.assertAlmostEqual(summary.tracking_percentage, (2 / 3) * 100.0)
            self.assertAlmostEqual(summary.fps, 30.0)
            self.assertEqual(len(summary.tracked_detections), 5)
            self.assertIsNone(summary.tracked_detections[0][1])
            self.assertIsNone(summary.tracked_detections[1][1])
            self.assertIsNotNone(summary.tracked_detections[2][1])
            self.assertIsNotNone(summary.tracked_detections[3][1])
            self.assertIsNone(summary.tracked_detections[4][1])

            per_frame, move_summary = ma.analyze_tracked_sequence(
                summary.tracked_detections, fps=summary.fps
            )
            self.assertEqual(len(per_frame), 5)
            self.assertEqual(move_summary.total_frames, 5)
            self.assertEqual(move_summary.frames_with_any_metric, 2)
            self.assertTrue(out_video.is_file())

    def test_partial_to_full_body_expansion_matches_without_reference_scale(
        self,
    ) -> None:
        # Partial upper-body entry near left border (h=448, w=200, 11 kpts -> ref=None).
        partial_kpts, partial_scores = _make_pose_arrays(
            {
                0: (100.0, 330.0, 0.7),
                1: (95.0, 335.0, 0.6),
                2: (105.0, 335.0, 0.6),
                5: (80.0, 440.0, 0.7),
                6: (120.0, 440.0, 0.7),
                7: (20.0, 560.0, 0.6),
                8: (200.0, 560.0, 0.6),
                9: (25.0, 660.0, 0.6),
                10: (220.0, 660.0, 0.6),
                11: (85.0, 778.0, 0.7),
                12: (115.0, 778.0, 0.7),
            }
        )
        partial_dets = pd.extract_person_detections(partial_kpts, partial_scores)
        self.assertEqual(len(partial_dets), 1)
        partial_det = partial_dets[0]
        state_no_ref = pd.initialize_track_state(
            partial_det, frame_width=3840, frame_height=2160, frame_idx=0
        )
        self.assertIsNone(state_no_ref.reference_height)

        # Full body becomes visible on next frame (h=975, sr ~2.18, 17 kpts).
        full_det = self._make_full_body_detection(
            x_center=130.0,
            y_top=320.0,
            height=975.0,
            width=260.0,
            valid_count=17,
            keypoint_conf=0.75,
        )
        iou = pd.compute_bbox_iou(state_no_ref.bbox, full_det.bbox)
        nd = math.hypot(
            full_det.torso_centroid[0] - state_no_ref.torso_centroid[0],
            full_det.torso_centroid[1] - state_no_ref.torso_centroid[1],
        ) / max(state_no_ref.diagonal, state_no_ref.height, 1.0)
        sr = full_det.height / state_no_ref.height
        self.assertGreaterEqual(iou, 0.25)
        self.assertLessEqual(nd, 0.25)
        self.assertGreater(sr, 1.75)
        self.assertLessEqual(sr, 3.0)

        matched = pd.match_target_athlete([full_det], state_no_ref, frame_idx=1)
        self.assertIsNotNone(matched)

        # Must NOT match if a reliable reference_height was already established.
        state_with_ref = pd.LastValidTrackState(
            bbox=state_no_ref.bbox,
            centroid=state_no_ref.centroid,
            torso_centroid=state_no_ref.torso_centroid,
            height=state_no_ref.height,
            diagonal=state_no_ref.diagonal,
            last_seen_frame_idx=0,
            reference_height=state_no_ref.height,
            reference_diagonal=state_no_ref.diagonal,
        )
        self.assertIsNone(
            pd.match_target_athlete([full_det], state_with_ref, frame_idx=1)
        )

    def test_partial_to_full_body_expansion_rejects_failed_safety_conditions(
        self,
    ) -> None:
        partial_det = self._make_full_body_detection(
            x_center=200.0,
            y_top=300.0,
            height=400.0,
            width=160.0,
            valid_count=11,
            keypoint_conf=0.7,
        )
        state_no_ref = pd.initialize_track_state(
            partial_det, frame_width=3840, frame_height=2160, frame_idx=0
        )
        self.assertIsNone(state_no_ref.reference_height)

        # 1. Fails valid_keypoint_count >= 14 (13 kpts -> rejected).
        few_kpts = self._make_full_body_detection(
            x_center=205.0,
            y_top=300.0,
            height=900.0,
            width=220.0,
            valid_count=13,
            keypoint_conf=0.75,
        )
        self.assertGreaterEqual(
            pd.compute_bbox_iou(state_no_ref.bbox, few_kpts.bbox), 0.25
        )
        self.assertIsNone(
            pd.match_target_athlete([few_kpts], state_no_ref, frame_idx=1)
        )

        # 2. Fails IoU >= 0.25 (shifted so IoU < 0.25 -> rejected).
        low_iou = self._make_full_body_detection(
            x_center=380.0,
            y_top=300.0,
            height=900.0,
            width=220.0,
            valid_count=17,
            keypoint_conf=0.75,
        )
        self.assertLess(
            pd.compute_bbox_iou(state_no_ref.bbox, low_iou.bbox), 0.25
        )
        self.assertIsNone(
            pd.match_target_athlete([low_iou], state_no_ref, frame_idx=1)
        )

        # 3. Fails normalized torso displacement <= 0.25 while IoU >= 0.25 and sr > 1.75 -> rejected.
        far_torso = self._make_full_body_detection(
            x_center=205.0,
            y_top=410.0,
            height=760.0,
            width=160.0,
            valid_count=17,
            keypoint_conf=0.75,
        )
        far_iou = pd.compute_bbox_iou(state_no_ref.bbox, far_torso.bbox)
        far_nd = math.hypot(
            far_torso.torso_centroid[0] - state_no_ref.torso_centroid[0],
            far_torso.torso_centroid[1] - state_no_ref.torso_centroid[1],
        ) / state_no_ref.diagonal
        self.assertGreater(far_torso.height / state_no_ref.height, 1.75)
        self.assertLessEqual(far_torso.height / state_no_ref.height, 3.0)
        self.assertGreaterEqual(far_iou, 0.25)
        self.assertGreater(far_nd, 0.25)
        self.assertIsNone(
            pd.match_target_athlete([far_torso], state_no_ref, frame_idx=1)
        )

        # 4. Fails scale_ratio <= 3.0 (sr > 3.0) while IoU >= 0.25 and nd <= 0.25 -> rejected.
        short_partial = self._make_full_body_detection(
            x_center=200.0,
            y_top=300.0,
            height=300.0,
            width=160.0,
            valid_count=11,
            keypoint_conf=0.7,
        )
        short_state = pd.initialize_track_state(
            short_partial, frame_width=3840, frame_height=2160, frame_idx=0
        )
        too_tall = self._make_full_body_detection(
            x_center=200.0,
            y_top=120.0,
            height=960.0,
            width=160.0,
            valid_count=17,
            keypoint_conf=0.75,
        )
        tall_iou = pd.compute_bbox_iou(short_state.bbox, too_tall.bbox)
        tall_nd = math.hypot(
            too_tall.torso_centroid[0] - short_state.torso_centroid[0],
            too_tall.torso_centroid[1] - short_state.torso_centroid[1],
        ) / short_state.diagonal
        self.assertGreaterEqual(tall_iou, 0.25)
        self.assertLessEqual(tall_nd, 0.25)
        self.assertGreater(too_tall.height / short_state.height, 3.0)
        self.assertIsNone(
            pd.match_target_athlete([too_tall], short_state, frame_idx=1)
        )

    def test_track_video_excludes_boundary_exit_frames_from_tracking_percentage(
        self,
    ) -> None:
        empty_kpts = np.empty((0, 17, 2), dtype=float)
        empty_scores = np.empty((0, 17), dtype=float)

        # Frame 0-1: waiting; Frame 2-4: athlete moves rightward to right edge;
        # Frame 5-8: athlete exits right boundary (4 trailing lost frames >= 3).
        det_f2 = self._make_full_body_detection(
            x_center=490.0, y_top=120.0, height=260.0, width=70.0, valid_count=15
        )
        det_f3 = self._make_full_body_detection(
            x_center=545.0, y_top=120.0, height=260.0, width=70.0, valid_count=15
        )
        det_f4 = self._make_full_body_detection(
            x_center=595.0, y_top=120.0, height=260.0, width=70.0, valid_count=15
        )

        frame_outputs = [
            (empty_kpts, empty_scores),
            (empty_kpts, empty_scores),
            (
                det_f2.keypoints[np.newaxis, ...],
                det_f2.scores[np.newaxis, ...],
            ),
            (
                det_f3.keypoints[np.newaxis, ...],
                det_f3.scores[np.newaxis, ...],
            ),
            (
                det_f4.keypoints[np.newaxis, ...],
                det_f4.scores[np.newaxis, ...],
            ),
            (empty_kpts, empty_scores),
            (empty_kpts, empty_scores),
            (empty_kpts, empty_scores),
            (empty_kpts, empty_scores),
        ]

        call_counter = {"idx": 0}

        def fake_estimator(_frame):
            idx = call_counter["idx"]
            call_counter["idx"] += 1
            return frame_outputs[idx]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_video = tmp_path / "exit_demo.mp4"
            out_video = tmp_path / "exit_demo_tracked.mp4"

            writer = cv2.VideoWriter(
                str(in_video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(len(frame_outputs)):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()

            with mock.patch.object(
                pd, "initialize_pose_estimator", return_value=fake_estimator
            ):
                summary = pd.track_video(
                    in_video, output_path=out_video, strategy="rightmost"
                )

            self.assertEqual(summary.total_frames, 9)
            self.assertEqual(summary.waiting_frames, 2)
            self.assertEqual(summary.tracked_frames, 3)
            self.assertEqual(summary.lost_frames, 4)
            self.assertEqual(summary.ordinary_lost_frames, 0)
            self.assertEqual(summary.likely_boundary_exit_frames, 4)
            self.assertAlmostEqual(summary.tracking_percentage, 100.0)
            self.assertIn("Likely right frame-boundary exit", summary.boundary_exit_note)

    def test_two_stage_tracking_skips_empty_pose_and_uses_roi(self) -> None:
        det_a = self._make_full_body_detection(
            x_center=220.0, y_top=120.0, height=260.0, width=70.0, valid_count=15
        )
        det_b = self._make_full_body_detection(
            x_center=235.0, y_top=120.0, height=260.0, width=70.0, valid_count=15
        )

        class FakeTwoStageEstimator:
            one_stage = False

            def __init__(self, empty: bool = False) -> None:
                self.empty = empty
                self.det_calls = 0
                self.pose_calls = 0

            def det_model(self, _frame):
                self.det_calls += 1
                if self.empty:
                    return np.empty((0, 4), dtype=float)
                return np.array([[180.0, 110.0, 270.0, 385.0]], dtype=float)

            def pose_model(self, _frame, bboxes=()):
                self.pose_calls += 1
                det = det_a if self.pose_calls % 2 == 1 else det_b
                return det.keypoints[np.newaxis, ...], det.scores[np.newaxis, ...]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_video = tmp_path / "two_stage.mp4"
            out_video_tracked = tmp_path / "two_stage_tracked.mp4"
            out_video_empty = tmp_path / "two_stage_empty.mp4"
            writer = cv2.VideoWriter(
                str(in_video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 480)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()

            # 1. Active tracking uses ROI pose estimation and skips periodic det calls.
            fake_tracked = FakeTwoStageEstimator(empty=False)
            seen_progress: list[tuple[int, int | None]] = []
            with mock.patch.object(
                pd, "initialize_pose_estimator", return_value=fake_tracked
            ):
                summary = pd.track_video(
                    in_video,
                    output_path=out_video_tracked,
                    strategy="rightmost",
                    progress_callback=lambda cur, tot: seen_progress.append((cur, tot)),
                )

            self.assertEqual(summary.total_frames, 12)
            self.assertEqual(summary.tracked_frames, 12)
            self.assertEqual(len(seen_progress), 12)
            self.assertLess(fake_tracked.det_calls, 12)
            self.assertEqual(fake_tracked.pose_calls, 12)

            # 2. Empty video skips pose_model completely and probes with wait stride.
            fake_empty = FakeTwoStageEstimator(empty=True)
            with mock.patch.object(
                pd, "initialize_pose_estimator", return_value=fake_empty
            ):
                empty_summary = pd.track_video(
                    in_video,
                    output_path=out_video_empty,
                    strategy="rightmost",
                )

            self.assertEqual(empty_summary.total_frames, 12)
            self.assertEqual(empty_summary.waiting_frames, 12)
            self.assertEqual(fake_empty.pose_calls, 0)
            self.assertLess(fake_empty.det_calls, 12)

    def test_cuda_fallback_to_cpu_when_unavailable(self) -> None:
        with mock.patch.object(
            pd.ort,
            "get_available_providers",
            return_value=["CPUExecutionProvider"],
        ), mock.patch.object(
            pd,
            "_init_body_for_device",
            return_value=lambda _f: (np.zeros((0, 17, 2)), np.zeros((0, 17))),
        ) as init_mock:
            pd.initialize_pose_estimator(device="cuda")
            init_mock.assert_called_once_with("cpu")
            info = pd.get_runtime_device_info()
            self.assertEqual(info["device"], "cpu")
            self.assertEqual(info["execution_provider"], "CPUExecutionProvider")
            self.assertIn("CUDAExecutionProvider", info["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
