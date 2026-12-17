"""Unit and FastAPI integration tests for SessionVisualTracker and /visual API."""

from types import SimpleNamespace
import unittest
from uuid import uuid4

import cv2
from fastapi.testclient import TestClient
import numpy as np

from backend.main import app
from computer_vision.blink_detection import LEFT_EYE_INDICES, RIGHT_EYE_INDICES
from computer_vision.gaze_estimation import (
    LEFT_EYE_GAZE_INDICES,
    RIGHT_EYE_GAZE_INDICES,
)
from computer_vision.head_pose import HEAD_POSE_LANDMARK_INDICES, MODEL_POINTS_3D
from computer_vision.landmarker import LandmarkerDetection
from computer_vision.session_tracker import (
    SessionSummaryConfig,
    SessionVisualTracker,
)
from computer_vision.visual_api import visual_engine


def _make_frontal_landmarks(iris_gx: float = 0.5, eye_gap: float = 0.035):
    """Build 478 synthetic landmarks with frontal head pose, open eyes, and centered iris."""
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    width, height = 640, 480
    camera_matrix = np.array(
        [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(
        MODEL_POINTS_3D,
        np.zeros((3, 1), dtype=np.float64),
        np.array([[0.0], [0.0], [1000.0]], dtype=np.float64),
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
    )
    for idx, pt in zip(HEAD_POSE_LANDMARK_INDICES, projected.reshape(-1, 2)):
        landmarks[idx] = SimpleNamespace(x=float(pt[0] / width), y=float(pt[1] / height), z=0.0)

    def _set_eye(blink_idx, gaze_idx, corner_idx: int, direction: int):
        anchor = landmarks[corner_idx]
        x0 = anchor.x if direction > 0 else anchor.x - 0.10
        y0 = anchor.y
        p1, p2, p3, p4, p5, p6 = blink_idx
        landmarks[p1] = SimpleNamespace(x=x0 + 0.00, y=y0, z=0.0)
        landmarks[p4] = SimpleNamespace(x=x0 + 0.10, y=y0, z=0.0)
        landmarks[p2] = SimpleNamespace(x=x0 + 0.03, y=y0 - eye_gap / 2, z=0.0)
        landmarks[p6] = SimpleNamespace(x=x0 + 0.03, y=y0 + eye_gap / 2, z=0.0)
        landmarks[p3] = SimpleNamespace(x=x0 + 0.07, y=y0 - eye_gap / 2, z=0.0)
        landmarks[p5] = SimpleNamespace(x=x0 + 0.07, y=y0 + eye_gap / 2, z=0.0)
        landmarks[gaze_idx["iris_center"]] = SimpleNamespace(
            x=x0 + iris_gx * 0.10, y=y0, z=0.0
        )

    _set_eye(RIGHT_EYE_INDICES, RIGHT_EYE_GAZE_INDICES, 33, 1)
    _set_eye(LEFT_EYE_INDICES, LEFT_EYE_GAZE_INDICES, 263, -1)
    return landmarks


class TestSessionVisualTracker(unittest.TestCase):
    def test_aggregation_and_db_record_mapping(self):
        tracker = SessionVisualTracker(
            "MIKAV_001",
            config=SessionSummaryConfig(gaze_calibration_frames=2),
        )
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        good_lm = _make_frontal_landmarks()
        good_det = LandmarkerDetection([good_lm], [], [])
        empty_det = LandmarkerDetection([], [], [])

        tracker.process_detection(frame, good_det, timestamp_s=0.0)
        tracker.process_detection(frame, good_det, timestamp_s=1.0)
        # Missing face frame should reduce valid_frames_percentage, NOT gaze percentage
        tracker.process_detection(frame, empty_det, timestamp_s=2.0)

        summary = tracker.get_summary()
        vis = summary["visual_analysis"]
        self.assertEqual(vis["face_visibility"]["total_frames"], 3)
        self.assertEqual(vis["face_visibility"]["valid_frames"], 2)
        self.assertAlmostEqual(vis["face_visibility"]["valid_frames_percentage"], 66.67, places=2)
        self.assertAlmostEqual(vis["gaze_analysis"]["approx_camera_gaze_percentage"], 100.0, places=2)

        record = summary["behaviour_metrics_record"]
        self.assertEqual(record["session_id"], "MIKAV_001")
        self.assertEqual(record["eye_contact_score"], 100.0)
        self.assertAlmostEqual(record["face_visibility"], 66.67, places=2)
        self.assertLessEqual(len(record["head_pose"]), 50)
        self.assertIn("blink_rate", record)


class TestVisualApiEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        visual_engine.clear_sessions()

    def test_full_visual_session_lifecycle(self):
        session_id = str(uuid4())
        start_res = self.client.post("/visual/start", json={"session_id": session_id})
        self.assertEqual(start_res.status_code, 201)
        self.assertEqual(start_res.json()["status"], "started")

        blank = np.full((240, 320, 3), 120, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank)
        self.assertTrue(ok)

        frame_res = self.client.post(
            "/visual/frame",
            data={"session_id": session_id, "timestamp_s": "1.5"},
            files={"file": ("frame.png", encoded.tobytes(), "image/png")},
        )
        self.assertEqual(frame_res.status_code, 200)
        frame_data = frame_res.json()
        self.assertEqual(frame_data["frame_index"], 1)
        self.assertFalse(frame_data["face_visibility"]["face_detected"])

        status_res = self.client.get(f"/visual/status/{session_id}")
        self.assertEqual(status_res.status_code, 200)
        self.assertTrue(status_res.json()["is_active"])

        end_res = self.client.post(f"/visual/end/{session_id}")
        self.assertEqual(end_res.status_code, 200)
        end_data = end_res.json()
        self.assertFalse(end_data["is_active"])
        self.assertIn("behaviour_metrics_record", end_data)

    def test_visual_endpoints_handle_errors(self):
        unknown_id = str(uuid4())
        self.assertEqual(self.client.get(f"/visual/status/{unknown_id}").status_code, 404)
        self.assertEqual(self.client.post(f"/visual/end/{unknown_id}").status_code, 404)

        self.client.post("/visual/start", json={"session_id": unknown_id})
        bad_img_res = self.client.post(
            "/visual/frame",
            data={"session_id": unknown_id},
            files={"file": ("bad.png", b"not-an-image", "image/png")},
        )
        self.assertEqual(bad_img_res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
