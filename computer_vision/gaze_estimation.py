"""Approximate gaze and camera eye-contact estimation using iris landmarks."""

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from computer_vision.head_pose import HeadPoseResult

# MediaPipe 478-point Face Landmarker indices:
# Left-of-image eye (subject's right): corners (33, 133), iris center (468)
# Right-of-image eye (subject's left): corners (362, 263), iris center (473)
RIGHT_EYE_GAZE_INDICES = {
    "left_corner": 33,
    "right_corner": 133,
    "iris_center": 468,
}
LEFT_EYE_GAZE_INDICES = {
    "left_corner": 362,
    "right_corner": 263,
    "iris_center": 473,
}


@dataclass(frozen=True)
class GazeResult:
    """Approximate gaze direction and camera-gaze classification."""

    gaze_direction: str
    approx_camera_gaze: bool
    horizontal_ratio: float
    vertical_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize gaze result to JSON-compatible dictionary."""
        return asdict(self)


def _single_eye_ratios(
    landmarks: Sequence[Any],
    indices: dict[str, int],
) -> tuple[float, float]:
    """Compute horizontal iris ratio and eye-width-normalized vertical offset.

    Horizontal ratio is in [0, 1] (~0.5 when centered).
    Vertical offset is normalized by eye width instead of eyelid height so
    blinking or squinting does not cause large vertical spikes.
    """
    left_c = landmarks[indices["left_corner"]]
    right_c = landmarks[indices["right_corner"]]
    iris = landmarks[indices["iris_center"]]

    eye_width = float(right_c.x - left_c.x)
    if abs(eye_width) < 1e-6:
        return 0.5, 0.0

    eye_mid_y = float((left_c.y + right_c.y) / 2.0)
    gx = float((iris.x - left_c.x) / eye_width)
    gy = float((iris.y - eye_mid_y) / eye_width)

    return float(np.clip(gx, 0.0, 1.0)), float(np.clip(gy, -0.5, 0.5))


def estimate_gaze(
    landmarks: Sequence[Any],
    *,
    head_pose: HeadPoseResult | None = None,
    baseline_horizontal: float = 0.5,
    baseline_vertical: float = 0.0,
    horizontal_tolerance: float = 0.08,
    vertical_tolerance: float = 0.035,
) -> GazeResult:
    """Estimate candidate-centric gaze direction from iris landmarks.

    On a standard unflipped webcam image:
    - Candidate looking to their RIGHT moves iris toward image-left (smaller gx).
    - Candidate looking to their LEFT moves iris toward image-right (larger gx).
    """
    required_max = max(
        max(RIGHT_EYE_GAZE_INDICES.values()),
        max(LEFT_EYE_GAZE_INDICES.values()),
    )
    if len(landmarks) <= required_max:
        raise ValueError(
            f"Landmarks sequence length ({len(landmarks)}) does not include iris landmarks (need > {required_max})"
        )

    r_gx, r_gy = _single_eye_ratios(landmarks, RIGHT_EYE_GAZE_INDICES)
    l_gx, l_gy = _single_eye_ratios(landmarks, LEFT_EYE_GAZE_INDICES)

    avg_gx = round((r_gx + l_gx) / 2.0, 4)
    avg_gy = round((r_gy + l_gy) / 2.0, 4)

    dx = avg_gx - baseline_horizontal
    dy = avg_gy - baseline_vertical

    if dx < -horizontal_tolerance:
        direction = "right"
    elif dx > horizontal_tolerance:
        direction = "left"
    elif dy < -vertical_tolerance:
        direction = "up"
    elif dy > vertical_tolerance:
        direction = "down"
    else:
        direction = "center"

    head_aligned = True if head_pose is None else head_pose.is_forward
    approx_camera_gaze = (direction == "center") and head_aligned

    return GazeResult(
        gaze_direction=direction,
        approx_camera_gaze=approx_camera_gaze,
        horizontal_ratio=avg_gx,
        vertical_ratio=avg_gy,
    )


class GazeTracker:
    """Stateful gaze tracker with EMA smoothing, auto-calibration, and blink gating."""

    def __init__(
        self,
        *,
        smoothing_alpha: float = 0.35,
        horizontal_tolerance: float = 0.08,
        vertical_tolerance: float = 0.035,
        calibration_frames: int = 15,
    ) -> None:
        self.smoothing_alpha = smoothing_alpha
        self.horizontal_tolerance = horizontal_tolerance
        self.vertical_tolerance = vertical_tolerance
        self.calibration_frames = calibration_frames

        self.baseline_horizontal: float = 0.5
        self.baseline_vertical: float = 0.0
        self._calib_gx: list[float] = []
        self._calib_gy: list[float] = []
        self._calibrated: bool = calibration_frames <= 0

        self._smooth_gx: float | None = None
        self._smooth_gy: float | None = None
        self._last_result: GazeResult = GazeResult(
            gaze_direction="center",
            approx_camera_gaze=False,
            horizontal_ratio=0.5,
            vertical_ratio=0.0,
        )

        self.valid_frames = 0
        self.camera_gaze_frames = 0

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def calibrate(self, horizontal_samples: Sequence[float], vertical_samples: Sequence[float]) -> None:
        """Manually set neutral gaze baseline from calibration samples."""
        if horizontal_samples and vertical_samples:
            self.baseline_horizontal = round(float(np.mean(horizontal_samples)), 4)
            self.baseline_vertical = round(float(np.mean(vertical_samples)), 4)
            self._calibrated = True

    def update(
        self,
        landmarks: Sequence[Any] | None,
        *,
        head_pose: HeadPoseResult | None = None,
        face_usable: bool = True,
        is_eye_closed: bool = False,
    ) -> GazeResult:
        """Update smoothed gaze estimate for one frame."""
        if not face_usable or not landmarks:
            return GazeResult(
                gaze_direction="unknown",
                approx_camera_gaze=False,
                horizontal_ratio=self._last_result.horizontal_ratio,
                vertical_ratio=self._last_result.vertical_ratio,
            )

        if is_eye_closed:
            # Hold previous gaze state during blinks to avoid eyelid-induced spikes.
            return self._last_result

        r_gx, r_gy = _single_eye_ratios(landmarks, RIGHT_EYE_GAZE_INDICES)
        l_gx, l_gy = _single_eye_ratios(landmarks, LEFT_EYE_GAZE_INDICES)
        raw_gx = (r_gx + l_gx) / 2.0
        raw_gy = (r_gy + l_gy) / 2.0

        if not self._calibrated and (head_pose is None or head_pose.is_forward):
            self._calib_gx.append(raw_gx)
            self._calib_gy.append(raw_gy)
            if len(self._calib_gx) >= self.calibration_frames:
                self.calibrate(self._calib_gx, self._calib_gy)

        if self._smooth_gx is None or self._smooth_gy is None:
            self._smooth_gx = raw_gx
            self._smooth_gy = raw_gy
        else:
            a = self.smoothing_alpha
            self._smooth_gx = a * raw_gx + (1.0 - a) * self._smooth_gx
            self._smooth_gy = a * raw_gy + (1.0 - a) * self._smooth_gy

        gx = round(self._smooth_gx, 4)
        gy = round(self._smooth_gy, 4)
        dx = gx - self.baseline_horizontal
        dy = gy - self.baseline_vertical

        if dx < -self.horizontal_tolerance:
            direction = "right"
        elif dx > self.horizontal_tolerance:
            direction = "left"
        elif dy < -self.vertical_tolerance:
            direction = "up"
        elif dy > self.vertical_tolerance:
            direction = "down"
        else:
            direction = "center"

        head_aligned = True if head_pose is None else head_pose.is_forward
        approx_camera_gaze = (direction == "center") and head_aligned

        self.valid_frames += 1
        if approx_camera_gaze:
            self.camera_gaze_frames += 1

        self._last_result = GazeResult(
            gaze_direction=direction,
            approx_camera_gaze=approx_camera_gaze,
            horizontal_ratio=gx,
            vertical_ratio=gy,
        )
        return self._last_result

    def get_summary(self) -> dict[str, Any]:
        """Return session-level gaze summary."""
        pct = (
            round((self.camera_gaze_frames / self.valid_frames) * 100.0, 2)
            if self.valid_frames > 0
            else 0.0
        )
        return {
            "approx_camera_gaze_percentage": pct,
            "camera_gaze_frames": self.camera_gaze_frames,
            "valid_frames": self.valid_frames,
            "calibrated": self._calibrated,
            "baseline_horizontal": self.baseline_horizontal,
            "baseline_vertical": self.baseline_vertical,
        }
