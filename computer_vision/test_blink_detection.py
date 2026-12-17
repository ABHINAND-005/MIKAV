"""Unit tests for EAR-based blink detection."""

from types import SimpleNamespace
import unittest

from computer_vision.blink_detection import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    BlinkDetector,
    compute_eye_aspect_ratio,
)


def _build_landmarks_with_eye_gap(vertical_gap: float) -> list[SimpleNamespace]:
    """Create a 478-landmark list with both eyes set to the requested vertical gap."""
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def _set_eye(indices, x_offset: float):
        p1, p2, p3, p4, p5, p6 = indices
        landmarks[p1] = SimpleNamespace(x=x_offset + 0.00, y=0.50, z=0.0)
        landmarks[p4] = SimpleNamespace(x=x_offset + 0.10, y=0.50, z=0.0)
        landmarks[p2] = SimpleNamespace(x=x_offset + 0.03, y=0.50 - vertical_gap / 2, z=0.0)
        landmarks[p6] = SimpleNamespace(x=x_offset + 0.03, y=0.50 + vertical_gap / 2, z=0.0)
        landmarks[p3] = SimpleNamespace(x=x_offset + 0.07, y=0.50 - vertical_gap / 2, z=0.0)
        landmarks[p5] = SimpleNamespace(x=x_offset + 0.07, y=0.50 + vertical_gap / 2, z=0.0)

    _set_eye(RIGHT_EYE_INDICES, 0.25)
    _set_eye(LEFT_EYE_INDICES, 0.65)
    return landmarks


class TestBlinkDetection(unittest.TestCase):
    def test_ear_open_vs_closed(self):
        open_landmarks = _build_landmarks_with_eye_gap(0.035)
        closed_landmarks = _build_landmarks_with_eye_gap(0.005)

        open_ear = compute_eye_aspect_ratio(open_landmarks, LEFT_EYE_INDICES)
        closed_ear = compute_eye_aspect_ratio(closed_landmarks, LEFT_EYE_INDICES)

        self.assertAlmostEqual(open_ear, 0.35, places=3)
        self.assertAlmostEqual(closed_ear, 0.05, places=3)

    def test_blink_counted_once_on_reopen(self):
        detector = BlinkDetector(ear_threshold=0.20, consecutive_frames=2)
        open_lm = _build_landmarks_with_eye_gap(0.035)
        closed_lm = _build_landmarks_with_eye_gap(0.005)

        # Open -> Closed (2 frames) -> Reopen -> Open
        r1 = detector.update(open_lm, timestamp_s=0.0)
        r2 = detector.update(closed_lm, timestamp_s=0.1)
        r3 = detector.update(closed_lm, timestamp_s=0.2)
        r4 = detector.update(open_lm, timestamp_s=0.3)
        r5 = detector.update(open_lm, timestamp_s=10.0)

        self.assertFalse(r1.blink_detected)
        self.assertFalse(r2.blink_detected)
        self.assertTrue(r2.is_eye_closed)
        self.assertFalse(r3.blink_detected)
        self.assertTrue(r4.blink_detected)
        self.assertEqual(r4.blink_count, 1)
        self.assertFalse(r5.blink_detected)
        self.assertEqual(r5.blink_count, 1)
        # 1 blink over 10 seconds = 6.0 blinks/min
        self.assertAlmostEqual(r5.blinks_per_minute, 6.0, places=2)

        summary = detector.get_summary()
        self.assertEqual(summary["total_blinks"], 1)
        self.assertAlmostEqual(summary["average_closure_duration_ms"], 200.0, places=1)

    def test_single_closed_frame_noise_not_counted(self):
        detector = BlinkDetector(ear_threshold=0.20, consecutive_frames=2)
        open_lm = _build_landmarks_with_eye_gap(0.035)
        closed_lm = _build_landmarks_with_eye_gap(0.005)

        detector.update(open_lm, timestamp_s=0.0)
        detector.update(closed_lm, timestamp_s=0.1)
        res = detector.update(open_lm, timestamp_s=0.2)

        self.assertFalse(res.blink_detected)
        self.assertEqual(res.blink_count, 0)

    def test_unusable_frame_resets_closed_state(self):
        detector = BlinkDetector(ear_threshold=0.20, consecutive_frames=2)
        open_lm = _build_landmarks_with_eye_gap(0.035)
        closed_lm = _build_landmarks_with_eye_gap(0.005)

        detector.update(closed_lm, timestamp_s=0.0)
        detector.update(None, timestamp_s=0.1, face_usable=False)
        res = detector.update(open_lm, timestamp_s=0.2)

        self.assertEqual(res.blink_count, 0)
        self.assertFalse(res.blink_detected)

    def test_calibrate_adjusts_threshold(self):
        detector = BlinkDetector(ear_threshold=0.21)
        new_threshold = detector.calibrate([0.32, 0.34, 0.30], ratio=0.75)
        self.assertAlmostEqual(new_threshold, 0.24, places=3)
        self.assertEqual(detector.ear_threshold, new_threshold)


if __name__ == "__main__":
    unittest.main()
