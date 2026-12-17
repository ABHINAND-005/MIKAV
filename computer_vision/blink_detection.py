"""Eye Aspect Ratio (EAR) blink detection for MIKAV's Computer Vision module."""

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

# MediaPipe 478-point Face Landmarker indices: [P1, P2, P3, P4, P5, P6]
# P1 & P4 are horizontal eye corners; (P2, P6) and (P3, P5) are vertical pairs.
RIGHT_EYE_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class BlinkFrameResult:
    """Per-frame blink analysis output."""

    left_ear: float
    right_ear: float
    average_ear: float
    is_eye_closed: bool
    blink_detected: bool
    blink_count: int
    blinks_per_minute: float
    average_eye_aspect_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame result to JSON-compatible dictionary."""
        return asdict(self)


def _landmark_to_point(
    landmark: Any,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray:
    if image_size is not None:
        width, height = image_size
        return np.array([landmark.x * width, landmark.y * height], dtype=np.float32)
    return np.array([landmark.x, landmark.y], dtype=np.float32)


def compute_eye_aspect_ratio(
    landmarks: Sequence[Any],
    eye_indices: Sequence[int],
    image_size: tuple[int, int] | None = None,
) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmarks.

    EAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||)
    """
    if len(eye_indices) != 6:
        raise ValueError("eye_indices must contain exactly 6 landmark indices")
    max_index = max(eye_indices)
    if len(landmarks) <= max_index:
        raise ValueError(
            f"Landmarks sequence length ({len(landmarks)}) is smaller than required index {max_index}"
        )

    p1, p2, p3, p4, p5, p6 = (
        _landmark_to_point(landmarks[idx], image_size) for idx in eye_indices
    )
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal < 1e-6:
        return 0.0

    vertical_1 = float(np.linalg.norm(p2 - p6))
    vertical_2 = float(np.linalg.norm(p3 - p5))
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


class BlinkDetector:
    """Stateful EAR-based blink counter and session metric aggregator."""

    def __init__(
        self,
        ear_threshold: float = 0.21,
        consecutive_frames: int = 2,
    ) -> None:
        if ear_threshold <= 0:
            raise ValueError("ear_threshold must be positive")
        if consecutive_frames < 1:
            raise ValueError("consecutive_frames must be at least 1")

        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames

        self.blink_count = 0
        self._closed_frames = 0
        self._valid_frames = 0
        self._ear_sum = 0.0
        self._start_time_s: float | None = None
        self._last_time_s: float | None = None
        self._blink_start_time_s: float | None = None
        self._closure_durations_s: list[float] = []

    def calibrate(
        self,
        open_ear_samples: Sequence[float],
        ratio: float = 0.75,
    ) -> float:
        """Adjust EAR threshold from neutral open-eye calibration samples."""
        valid_samples = [float(v) for v in open_ear_samples if v > 0]
        if not valid_samples:
            return self.ear_threshold
        baseline = float(np.mean(valid_samples))
        calibrated = baseline * ratio
        self.ear_threshold = round(max(0.12, min(0.30, calibrated)), 4)
        return self.ear_threshold

    def blinks_per_minute(self) -> float:
        """Calculate blink rate over observed elapsed time."""
        if self._start_time_s is None or self._last_time_s is None:
            return 0.0
        elapsed = self._last_time_s - self._start_time_s
        if elapsed < 1.0:
            return 0.0
        return round((self.blink_count / elapsed) * 60.0, 2)

    def average_eye_aspect_ratio(self) -> float:
        """Return mean EAR across all valid frames."""
        if self._valid_frames == 0:
            return 0.0
        return round(self._ear_sum / self._valid_frames, 4)

    def update(
        self,
        landmarks: Sequence[Any] | None,
        *,
        timestamp_s: float | None = None,
        image_size: tuple[int, int] | None = None,
        face_usable: bool = True,
    ) -> BlinkFrameResult:
        """Process one frame's facial landmarks and update blink state."""
        if not face_usable or not landmarks:
            self._closed_frames = 0
            self._blink_start_time_s = None
            return BlinkFrameResult(
                left_ear=0.0,
                right_ear=0.0,
                average_ear=0.0,
                is_eye_closed=False,
                blink_detected=False,
                blink_count=self.blink_count,
                blinks_per_minute=self.blinks_per_minute(),
                average_eye_aspect_ratio=self.average_eye_aspect_ratio(),
            )

        left_ear = compute_eye_aspect_ratio(landmarks, LEFT_EYE_INDICES, image_size)
        right_ear = compute_eye_aspect_ratio(landmarks, RIGHT_EYE_INDICES, image_size)
        avg_ear = (left_ear + right_ear) / 2.0

        self._valid_frames += 1
        self._ear_sum += avg_ear

        if timestamp_s is not None:
            if self._start_time_s is None:
                self._start_time_s = timestamp_s
            self._last_time_s = max(self._start_time_s, timestamp_s)

        is_closed = avg_ear < self.ear_threshold
        blink_detected = False

        if is_closed:
            self._closed_frames += 1
            if self._blink_start_time_s is None and timestamp_s is not None:
                self._blink_start_time_s = timestamp_s
        else:
            if self._closed_frames >= self.consecutive_frames:
                self.blink_count += 1
                blink_detected = True
                if self._blink_start_time_s is not None and timestamp_s is not None:
                    self._closure_durations_s.append(
                        max(0.0, timestamp_s - self._blink_start_time_s)
                    )
            self._closed_frames = 0
            self._blink_start_time_s = None

        return BlinkFrameResult(
            left_ear=round(left_ear, 4),
            right_ear=round(right_ear, 4),
            average_ear=round(avg_ear, 4),
            is_eye_closed=is_closed,
            blink_detected=blink_detected,
            blink_count=self.blink_count,
            blinks_per_minute=self.blinks_per_minute(),
            average_eye_aspect_ratio=self.average_eye_aspect_ratio(),
        )

    def get_summary(self) -> dict[str, Any]:
        """Return aggregated blink metrics for session reporting."""
        avg_closure_ms = (
            round(float(np.mean(self._closure_durations_s)) * 1000.0, 2)
            if self._closure_durations_s
            else 0.0
        )
        return {
            "total_blinks": self.blink_count,
            "blinks_per_minute": self.blinks_per_minute(),
            "average_eye_aspect_ratio": self.average_eye_aspect_ratio(),
            "average_closure_duration_ms": avg_closure_ms,
            "ear_threshold": self.ear_threshold,
            "valid_frames": self._valid_frames,
        }
