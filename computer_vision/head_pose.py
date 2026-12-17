"""Head pose estimation (pitch, yaw, roll) using OpenCV solvePnP and MediaPipe landmarks."""

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import cv2
import numpy as np

# MediaPipe 478-point Face Landmarker indices for 6 rigid facial anchor points:
# Nose tip (1), Chin (152), Left-image eye corner (33), Right-image eye corner (263),
# Left-image mouth corner (61), Right-image mouth corner (291).
HEAD_POSE_LANDMARK_INDICES: tuple[int, ...] = (1, 152, 33, 263, 61, 291)

# Generic 3D face model coordinates (arbitrary consistent units) aligned with
# OpenCV image axes (+X right, +Y down, +Z away from camera).
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, 330.0, -65.0),      # Chin
        (-225.0, -170.0, -135.0), # Left-image eye outer corner
        (225.0, -170.0, -135.0),  # Right-image eye outer corner
        (-150.0, 150.0, -125.0),  # Left-image mouth corner
        (150.0, 150.0, -125.0),   # Right-image mouth corner
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class HeadPoseResult:
    """Estimated 3D head orientation in degrees."""

    pitch: float
    yaw: float
    roll: float
    orientation_label: str
    is_forward: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize head pose result to JSON-compatible dictionary."""
        return asdict(self)


def _normalize_angle_deg(angle: float) -> float:
    """Wrap an angle into [-180, 180] degrees."""
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return float(wrapped)


def classify_head_orientation(
    pitch: float,
    yaw: float,
    *,
    yaw_threshold: float = 20.0,
    pitch_threshold: float = 15.0,
) -> tuple[str, bool]:
    """Return a human-readable orientation label and whether head faces forward."""
    if yaw < -yaw_threshold:
        return "looking_left", False
    if yaw > yaw_threshold:
        return "looking_right", False
    if pitch > pitch_threshold:
        return "looking_up", False
    if pitch < -pitch_threshold:
        return "looking_down", False
    return "forward", True


def estimate_head_pose(
    landmarks: Sequence[Any],
    image_size: tuple[int, int],
    *,
    yaw_threshold: float = 20.0,
    pitch_threshold: float = 15.0,
) -> HeadPoseResult:
    """Estimate pitch, yaw, and roll from MediaPipe facial landmarks using solvePnP."""
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size width and height must be positive")
    max_index = max(HEAD_POSE_LANDMARK_INDICES)
    if len(landmarks) <= max_index:
        raise ValueError(
            f"Landmarks sequence length ({len(landmarks)}) is smaller than required index {max_index}"
        )

    image_points_2d = np.array(
        [
            (landmarks[idx].x * width, landmarks[idx].y * height)
            for idx in HEAD_POSE_LANDMARK_INDICES
        ],
        dtype=np.float64,
    )

    focal_length = float(width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _translation_vector = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("cv2.solvePnP failed to converge on head pose")

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _mtx_r, _mtx_q, _q_x, _q_y, _q_z = cv2.RQDecomp3x3(rotation_matrix)

    # Convert from camera-image axes to candidate-centric axes:
    # - Pitch: +up, -down
    # - Yaw:   +candidate_right (nose moves image-left), -candidate_left (nose moves image-right)
    pitch = round(_normalize_angle_deg(float(angles[0])), 2)
    yaw = round(-_normalize_angle_deg(float(angles[1])), 2)
    roll = round(_normalize_angle_deg(float(angles[2])), 2)

    label, is_forward = classify_head_orientation(
        pitch,
        yaw,
        yaw_threshold=yaw_threshold,
        pitch_threshold=pitch_threshold,
    )
    return HeadPoseResult(
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        orientation_label=label,
        is_forward=is_forward,
    )
