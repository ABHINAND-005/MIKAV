"""Unit tests for head pose estimation and approximate gaze estimation."""

from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from computer_vision.gaze_estimation import (
    LEFT_EYE_GAZE_INDICES,
    RIGHT_EYE_GAZE_INDICES,
    GazeTracker,
    estimate_gaze,
)
from computer_vision.head_pose import (
    HEAD_POSE_LANDMARK_INDICES,
    MODEL_POINTS_3D,
    HeadPoseResult,
    classify_head_orientation,
    estimate_head_pose,
)


def _project_pose_to_landmarks(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    image_size: tuple[int, int] = (640, 480),
) -> list[SimpleNamespace]:
    """Project MODEL_POINTS_3D with known Euler angles into normalized 2D landmarks."""
    width, height = image_size
    # Build rotation matrix using ZYX / XYZ matching RQDecomp3x3 convention:
    rx = np.deg2rad(pitch_deg)
    ry = np.deg2rad(yaw_deg)
    rz = np.deg2rad(roll_deg)

    mat_x = np.array(
        [[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]],
        dtype=np.float64,
    )
    mat_y = np.array(
        [[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]],
        dtype=np.float64,
    )
    mat_z = np.array(
        [[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]],
        dtype=np.float64,
    )
    # R = Rz * Ry * Rx corresponds to RQDecomp3x3 decomposition order
    rot_mat = mat_z @ mat_y @ mat_x
    rvec, _ = cv2.Rodrigues(rot_mat)
    tvec = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)

    camera_matrix = np.array(
        [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(
        MODEL_POINTS_3D, rvec, tvec, camera_matrix, np.zeros((4, 1), dtype=np.float64)
    )

    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    for idx, pt in zip(HEAD_POSE_LANDMARK_INDICES, projected.reshape(-1, 2)):
        landmarks[idx] = SimpleNamespace(
            x=float(pt[0] / width),
            y=float(pt[1] / height),
            z=0.0,
        )
    return landmarks


def _build_gaze_landmarks(iris_gx: float, iris_gy: float) -> list[SimpleNamespace]:
    """Create 478 landmarks with both irises placed at (iris_gx, iris_gy) in [0, 1]."""
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def _set_eye(indices, x0: float, y0: float):
        landmarks[indices["left_corner"]] = SimpleNamespace(x=x0, y=y0, z=0.0)
        landmarks[indices["right_corner"]] = SimpleNamespace(x=x0 + 0.10, y=y0, z=0.0)
        landmarks[indices["iris_center"]] = SimpleNamespace(
            x=x0 + iris_gx * 0.10,
            y=y0 + iris_gy * 0.10,
            z=0.0,
        )

    _set_eye(RIGHT_EYE_GAZE_INDICES, 0.25, 0.45)
    _set_eye(LEFT_EYE_GAZE_INDICES, 0.65, 0.45)
    return landmarks


class TestHeadPoseEstimation(unittest.TestCase):
    def test_frontal_pose_is_near_zero_and_forward(self):
        lm = _project_pose_to_landmarks(0.0, 0.0, 0.0)
        pose = estimate_head_pose(lm, (640, 480))
        self.assertAlmostEqual(pose.pitch, 0.0, delta=1.5)
        self.assertAlmostEqual(pose.yaw, 0.0, delta=1.5)
        self.assertAlmostEqual(pose.roll, 0.0, delta=1.5)
        self.assertEqual(pose.orientation_label, "forward")
        self.assertTrue(pose.is_forward)

    def test_yaw_left_and_right_classification(self):
        # In camera coordinates, +28 deg moves nose image-right (candidate looking left)
        lm_left = _project_pose_to_landmarks(0.0, 28.0, 0.0)
        pose_left = estimate_head_pose(lm_left, (640, 480))
        self.assertLess(pose_left.yaw, -20.0)
        self.assertEqual(pose_left.orientation_label, "looking_left")
        self.assertFalse(pose_left.is_forward)

        # -28 deg in camera coordinates moves nose image-left (candidate looking right)
        lm_right = _project_pose_to_landmarks(0.0, -28.0, 0.0)
        pose_right = estimate_head_pose(lm_right, (640, 480))
        self.assertGreater(pose_right.yaw, 20.0)
        self.assertEqual(pose_right.orientation_label, "looking_right")
        self.assertFalse(pose_right.is_forward)

    def test_pitch_down_classification(self):
        lm_down = _project_pose_to_landmarks(-22.0, 0.0, 0.0)
        pose_down = estimate_head_pose(lm_down, (640, 480))
        self.assertLess(pose_down.pitch, -15.0)
        self.assertEqual(pose_down.orientation_label, "looking_down")
        self.assertFalse(pose_down.is_forward)

    def test_classify_head_orientation_helper(self):
        self.assertEqual(classify_head_orientation(2.0, -3.0), ("forward", True))


class TestGazeEstimation(unittest.TestCase):
    def test_center_gaze_with_forward_head(self):
        lm = _build_gaze_landmarks(0.5, 0.0)
        forward_pose = HeadPoseResult(0.0, 0.0, 0.0, "forward", True)
        gaze = estimate_gaze(lm, head_pose=forward_pose)
        self.assertEqual(gaze.gaze_direction, "center")
        self.assertTrue(gaze.approx_camera_gaze)

    def test_looking_away_directions(self):
        # On unflipped camera image: smaller gx = candidate right, larger gx = candidate left
        self.assertEqual(estimate_gaze(_build_gaze_landmarks(0.3, 0.0)).gaze_direction, "right")
        self.assertEqual(estimate_gaze(_build_gaze_landmarks(0.7, 0.0)).gaze_direction, "left")
        self.assertEqual(estimate_gaze(_build_gaze_landmarks(0.5, -0.15)).gaze_direction, "up")
        self.assertEqual(estimate_gaze(_build_gaze_landmarks(0.5, 0.15)).gaze_direction, "down")

    def test_head_turned_disables_approx_camera_gaze(self):
        lm = _build_gaze_landmarks(0.5, 0.0)
        turned_pose = HeadPoseResult(0.0, 32.0, 0.0, "looking_right", False)
        gaze = estimate_gaze(lm, head_pose=turned_pose)
        self.assertEqual(gaze.gaze_direction, "center")
        self.assertFalse(gaze.approx_camera_gaze)

    def test_calibrated_baseline_shifts_center(self):
        lm = _build_gaze_landmarks(0.5, 0.12)
        gaze = estimate_gaze(lm, baseline_horizontal=0.5, baseline_vertical=0.12)
        self.assertEqual(gaze.gaze_direction, "center")
        self.assertTrue(gaze.approx_camera_gaze)

    def test_gaze_tracker_auto_calibrates_and_gates_blinks(self):
        tracker = GazeTracker(calibration_frames=3, smoothing_alpha=1.0)
        forward_pose = HeadPoseResult(0.0, 0.0, 0.0, "forward", True)
        neutral_lm = _build_gaze_landmarks(0.52, 0.06)

        for _ in range(3):
            res = tracker.update(neutral_lm, head_pose=forward_pose)

        self.assertTrue(tracker.is_calibrated)
        self.assertEqual(res.gaze_direction, "center")
        self.assertTrue(res.approx_camera_gaze)

        # During a blink, GazeTracker holds the previous valid gaze instead of jumping
        blink_lm = _build_gaze_landmarks(0.2, 0.3)
        held = tracker.update(blink_lm, head_pose=forward_pose, is_eye_closed=True)
        self.assertEqual(held.gaze_direction, "center")
        self.assertTrue(held.approx_camera_gaze)


if __name__ == "__main__":
    unittest.main()
