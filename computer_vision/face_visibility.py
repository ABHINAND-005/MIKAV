"""Face detection and frame-visibility checks using MediaPipe facial landmarks."""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Sequence

import cv2
import numpy as np


class FaceVisibilityStatus(str, Enum):
    """Visibility classification for a processed video frame."""

    GOOD = "good"
    NOT_DETECTED = "not_detected"
    MULTIPLE_FACES = "multiple_faces"
    PARTIALLY_VISIBLE = "partially_visible"
    TOO_FAR = "too_far"
    TOO_CLOSE = "too_close"


@dataclass(frozen=True)
class FaceVisibilityResult:
    """Structured face visibility metrics for a single frame."""

    face_detected: bool
    face_count: int
    face_visibility: FaceVisibilityStatus
    usable_for_analysis: bool
    face_center: dict[str, float] | None = None
    face_size_ratio: float = 0.0
    bounding_box: dict[str, float] | None = None
    brightness: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize result into JSON-compatible primitives."""
        payload = asdict(self)
        payload["face_visibility"] = self.face_visibility.value
        return payload


def estimate_frame_brightness(frame_bgr: np.ndarray) -> float:
    """Return mean grayscale intensity (0-255) for lighting diagnostics."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("Frame must be a non-empty numpy.ndarray")
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def analyze_face_visibility(
    face_landmarks_list: Sequence[Sequence[Any]],
    frame_bgr: np.ndarray | None = None,
    *,
    edge_margin: float = 0.02,
    min_face_size_ratio: float = 0.18,
    max_face_size_ratio: float = 0.85,
    low_brightness_threshold: float = 45.0,
    high_brightness_threshold: float = 220.0,
) -> FaceVisibilityResult:
    """Evaluate face visibility, framing, and lighting from detected landmarks.

    Parameters
    ----------
    face_landmarks_list:
        Sequence of per-face landmark sequences returned by MediaPipe.
    frame_bgr:
        Optional BGR image used to estimate lighting brightness.
    edge_margin:
        Normalized border margin [0, 0.5) below which a face is treated as
        partially cropped out of frame.
    min_face_size_ratio / max_face_size_ratio:
        Acceptable normalized vertical face span relative to frame height.
    """
    warnings: list[str] = []
    brightness = 0.0
    if frame_bgr is not None:
        brightness = round(estimate_frame_brightness(frame_bgr), 2)
        if brightness < low_brightness_threshold:
            warnings.append("Low lighting detected; face tracking may be unreliable.")
        elif brightness > high_brightness_threshold:
            warnings.append("Very bright lighting detected; overexposure may affect landmarks.")

    face_count = len(face_landmarks_list)
    if face_count == 0:
        warnings.append("No face detected in frame.")
        return FaceVisibilityResult(
            face_detected=False,
            face_count=0,
            face_visibility=FaceVisibilityStatus.NOT_DETECTED,
            usable_for_analysis=False,
            brightness=brightness,
            warnings=warnings,
        )

    if face_count > 1:
        warnings.append("Multiple faces detected; ensure only the candidate is in frame.")
        return FaceVisibilityResult(
            face_detected=True,
            face_count=face_count,
            face_visibility=FaceVisibilityStatus.MULTIPLE_FACES,
            usable_for_analysis=False,
            brightness=brightness,
            warnings=warnings,
        )

    primary_landmarks = face_landmarks_list[0]
    if not primary_landmarks:
        warnings.append("Face landmarks list was empty.")
        return FaceVisibilityResult(
            face_detected=False,
            face_count=0,
            face_visibility=FaceVisibilityStatus.NOT_DETECTED,
            usable_for_analysis=False,
            brightness=brightness,
            warnings=warnings,
        )

    xs = np.array([lm.x for lm in primary_landmarks], dtype=np.float32)
    ys = np.array([lm.y for lm in primary_landmarks], dtype=np.float32)

    min_x = float(np.min(xs))
    max_x = float(np.max(xs))
    min_y = float(np.min(ys))
    max_y = float(np.max(ys))

    center_x = round((min_x + max_x) / 2.0, 4)
    center_y = round((min_y + max_y) / 2.0, 4)
    # Vertical span is used as face_size_ratio so thresholds stay consistent across 4:3 and 16:9 cameras.
    face_size_ratio = round(max(0.0, max_y - min_y), 4)

    bounding_box = {
        "min_x": round(min_x, 4),
        "min_y": round(min_y, 4),
        "max_x": round(max_x, 4),
        "max_y": round(max_y, 4),
    }
    face_center = {"x": center_x, "y": center_y}

    if (
        min_x < edge_margin
        or max_x > 1.0 - edge_margin
        or min_y < edge_margin
        or max_y > 1.0 - edge_margin
    ):
        status = FaceVisibilityStatus.PARTIALLY_VISIBLE
        usable = False
        warnings.append("Face is partially outside the camera frame.")
    elif face_size_ratio < min_face_size_ratio:
        status = FaceVisibilityStatus.TOO_FAR
        usable = False
        warnings.append("Candidate is too far from the camera.")
    elif face_size_ratio > max_face_size_ratio:
        status = FaceVisibilityStatus.TOO_CLOSE
        usable = False
        warnings.append("Candidate is too close to the camera.")
    else:
        status = FaceVisibilityStatus.GOOD
        usable = True

    return FaceVisibilityResult(
        face_detected=True,
        face_count=face_count,
        face_visibility=status,
        usable_for_analysis=usable,
        face_center=face_center,
        face_size_ratio=face_size_ratio,
        bounding_box=bounding_box,
        brightness=brightness,
        warnings=warnings,
    )
