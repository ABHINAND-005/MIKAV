"""MediaPipe Face Landmarker wrapper for MIKAV's Computer Vision module."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
)

RunningMode = mp.tasks.vision.RunningMode


@dataclass(frozen=True)
class LandmarkerDetection:
    """Container for MediaPipe Face Landmarker inference results on a single frame."""

    face_landmarks: list[list[Any]]
    face_blendshapes: list[list[Any]]
    facial_transformation_matrixes: list[np.ndarray]


def bgr_to_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    """Validate an OpenCV BGR image and convert it into a MediaPipe SRGB image."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
        raise ValueError("Frame must be a valid numpy.ndarray")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.size == 0:
        raise ValueError("Frame must be a non-empty 3-channel BGR image")

    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)


class FaceLandmarkerService:
    """Manages the MediaPipe Face Landmarker lifecycle and frame inference."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        running_mode: RunningMode = RunningMode.IMAGE,
        num_faces: int = 2,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Face Landmarker model file not found at '{resolved_path}'. "
                "Download face_landmarker.task into the models/ directory."
            )

        self.running_mode = running_mode
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=running_mode,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> LandmarkerDetection:
        """Run Face Landmarker on a single BGR frame."""
        mp_image = bgr_to_mp_image(frame_bgr)

        if self.running_mode == RunningMode.VIDEO:
            if timestamp_ms is None:
                raise ValueError("timestamp_ms is required when running_mode is VIDEO")
            # MediaPipe VIDEO mode raises if timestamps are not strictly increasing.
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        elif self.running_mode == RunningMode.IMAGE:
            result = self._landmarker.detect(mp_image)
        else:
            raise ValueError(f"Unsupported running mode for synchronous detect: {self.running_mode}")

        return LandmarkerDetection(
            face_landmarks=list(result.face_landmarks),
            face_blendshapes=list(result.face_blendshapes),
            facial_transformation_matrixes=list(result.facial_transformation_matrixes),
        )

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarkerService":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
