"""Unit and model smoke tests for MIKAV Computer Vision Stage 1 modules."""

from types import SimpleNamespace
import unittest

import numpy as np

from computer_vision.face_visibility import (
    FaceVisibilityStatus,
    analyze_face_visibility,
)
from computer_vision.landmarker import (
    DEFAULT_MODEL_PATH,
    FaceLandmarkerService,
    RunningMode,
    bgr_to_mp_image,
)


def _make_box_landmarks(min_x: float, min_y: float, max_x: float, max_y: float):
    """Build synthetic normalized landmarks spanning the requested bounding box."""
    return [
        SimpleNamespace(x=min_x, y=min_y, z=0.0),
        SimpleNamespace(x=max_x, y=min_y, z=0.0),
        SimpleNamespace(x=min_x, y=max_y, z=0.0),
        SimpleNamespace(x=max_x, y=max_y, z=0.0),
    ]


class TestFaceVisibility(unittest.TestCase):
    def test_no_face_detected(self):
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        res = analyze_face_visibility([], frame_bgr=frame)
        self.assertFalse(res.face_detected)
        self.assertEqual(res.face_count, 0)
        self.assertEqual(res.face_visibility, FaceVisibilityStatus.NOT_DETECTED)
        self.assertFalse(res.usable_for_analysis)

    def test_multiple_faces_detected(self):
        face1 = _make_box_landmarks(0.2, 0.2, 0.45, 0.6)
        face2 = _make_box_landmarks(0.55, 0.2, 0.8, 0.6)
        res = analyze_face_visibility([face1, face2])
        self.assertTrue(res.face_detected)
        self.assertEqual(res.face_count, 2)
        self.assertEqual(res.face_visibility, FaceVisibilityStatus.MULTIPLE_FACES)
        self.assertFalse(res.usable_for_analysis)

    def test_partially_visible_face(self):
        face = _make_box_landmarks(0.005, 0.2, 0.35, 0.65)
        res = analyze_face_visibility([face])
        self.assertEqual(res.face_visibility, FaceVisibilityStatus.PARTIALLY_VISIBLE)
        self.assertFalse(res.usable_for_analysis)

    def test_face_too_far(self):
        face = _make_box_landmarks(0.45, 0.45, 0.55, 0.55)
        res = analyze_face_visibility([face])
        self.assertEqual(res.face_visibility, FaceVisibilityStatus.TOO_FAR)
        self.assertAlmostEqual(res.face_size_ratio, 0.1, places=3)
        self.assertFalse(res.usable_for_analysis)

    def test_face_too_close(self):
        face = _make_box_landmarks(0.1, 0.05, 0.9, 0.95)
        res = analyze_face_visibility([face])
        self.assertEqual(res.face_visibility, FaceVisibilityStatus.TOO_CLOSE)
        self.assertFalse(res.usable_for_analysis)

    def test_good_face_and_lighting_warnings(self):
        face = _make_box_landmarks(0.35, 0.25, 0.65, 0.7)
        dark_frame = np.full((240, 320, 3), 20, dtype=np.uint8)
        dark_res = analyze_face_visibility([face], frame_bgr=dark_frame)
        self.assertEqual(dark_res.face_visibility, FaceVisibilityStatus.GOOD)
        self.assertTrue(dark_res.usable_for_analysis)
        self.assertEqual(dark_res.face_center, {"x": 0.5, "y": 0.475})
        self.assertAlmostEqual(dark_res.face_size_ratio, 0.45, places=3)
        self.assertTrue(any("Low lighting" in w for w in dark_res.warnings))

        bright_frame = np.full((240, 320, 3), 240, dtype=np.uint8)
        bright_res = analyze_face_visibility([face], frame_bgr=bright_frame)
        self.assertTrue(any("Very bright lighting" in w for w in bright_res.warnings))


class TestFaceLandmarkerService(unittest.TestCase):
    def test_bgr_to_mp_image_rejects_invalid_frames(self):
        with self.assertRaises(ValueError):
            bgr_to_mp_image(None)
        with self.assertRaises(ValueError):
            bgr_to_mp_image(np.zeros((10, 10), dtype=np.uint8))

    def test_model_bundle_loads_and_runs_on_blank_frame(self):
        self.assertTrue(
            DEFAULT_MODEL_PATH.is_file(),
            f"Expected model at {DEFAULT_MODEL_PATH}",
        )
        blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with FaceLandmarkerService(running_mode=RunningMode.IMAGE) as service:
            detection = service.detect_frame(blank_frame)
        self.assertEqual(detection.face_landmarks, [])
        visibility = analyze_face_visibility(detection.face_landmarks, frame_bgr=blank_frame)
        self.assertEqual(visibility.face_visibility, FaceVisibilityStatus.NOT_DETECTED)


if __name__ == "__main__":
    unittest.main()
