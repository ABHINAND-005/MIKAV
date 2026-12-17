"""Session-level visual metrics aggregation and processing engine for MIKAV."""

from dataclasses import dataclass
import threading
import time
from typing import Any
from uuid import UUID

import cv2
import numpy as np

from computer_vision.blink_detection import BlinkDetector
from computer_vision.face_visibility import (
    FaceVisibilityStatus,
    analyze_face_visibility,
)
from computer_vision.gaze_estimation import GazeTracker
from computer_vision.head_pose import (
    classify_head_orientation,
    estimate_head_pose,
)
from computer_vision.landmarker import (
    FaceLandmarkerService,
    LandmarkerDetection,
    RunningMode,
)


@dataclass(frozen=True)
class SessionSummaryConfig:
    """Configuration thresholds for session-level visual tracking."""

    ear_threshold: float = 0.21
    blink_consecutive_frames: int = 2
    gaze_calibration_frames: int = 15


class SessionVisualTracker:
    """Maintains per-session visual state and aggregates interview metrics."""

    def __init__(
        self,
        session_id: str | UUID,
        config: SessionSummaryConfig | None = None,
    ) -> None:
        self.session_id = str(session_id)
        self.config = config or SessionSummaryConfig()
        self.started_at = time.monotonic()
        self.ended_at: float | None = None

        self.blink_detector = BlinkDetector(
            ear_threshold=self.config.ear_threshold,
            consecutive_frames=self.config.blink_consecutive_frames,
        )
        self.gaze_tracker = GazeTracker(
            calibration_frames=self.config.gaze_calibration_frames,
        )

        self.total_frames = 0
        self.detected_frames = 0
        self.valid_frames = 0

        self._pitch_sum = 0.0
        self._yaw_sum = 0.0
        self._roll_sum = 0.0
        self._forward_head_frames = 0
        self._pose_frames = 0

    def process_detection(
        self,
        frame_bgr: np.ndarray,
        detection: LandmarkerDetection,
        *,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        """Process one frame's landmarks and update session accumulators."""
        if timestamp_s is None:
            timestamp_s = time.monotonic()

        self.total_frames += 1
        visibility = analyze_face_visibility(
            detection.face_landmarks,
            frame_bgr=frame_bgr,
        )
        if visibility.face_detected:
            self.detected_frames += 1
        if visibility.usable_for_analysis:
            self.valid_frames += 1

        primary_landmarks = (
            detection.face_landmarks[0] if detection.face_landmarks else None
        )
        image_size = (frame_bgr.shape[1], frame_bgr.shape[0])

        blink_result = self.blink_detector.update(
            primary_landmarks,
            timestamp_s=timestamp_s,
            image_size=image_size,
            face_usable=visibility.usable_for_analysis,
        )

        head_pose = None
        if visibility.usable_for_analysis and primary_landmarks is not None:
            head_pose = estimate_head_pose(primary_landmarks, image_size)
            self._pose_frames += 1
            self._pitch_sum += head_pose.pitch
            self._yaw_sum += head_pose.yaw
            self._roll_sum += head_pose.roll
            if head_pose.is_forward:
                self._forward_head_frames += 1

        gaze_result = self.gaze_tracker.update(
            primary_landmarks,
            head_pose=head_pose,
            face_usable=visibility.usable_for_analysis,
            is_eye_closed=blink_result.is_eye_closed,
        )

        return {
            "session_id": self.session_id,
            "frame_index": self.total_frames,
            "face_visibility": visibility.to_dict(),
            "blink": blink_result.to_dict(),
            "head_pose": head_pose.to_dict() if head_pose is not None else None,
            "gaze": gaze_result.to_dict(),
            "gaze_calibrated": self.gaze_tracker.is_calibrated,
        }

    def mark_ended(self) -> None:
        """Record session completion timestamp."""
        if self.ended_at is None:
            self.ended_at = time.monotonic()

    def get_summary(self) -> dict[str, Any]:
        """Return aggregated session summary and DB-aligned behaviour record."""
        valid_pct = (
            round((self.valid_frames / self.total_frames) * 100.0, 2)
            if self.total_frames > 0
            else 0.0
        )
        detected_pct = (
            round((self.detected_frames / self.total_frames) * 100.0, 2)
            if self.total_frames > 0
            else 0.0
        )

        avg_pitch = (
            round(self._pitch_sum / self._pose_frames, 2)
            if self._pose_frames > 0
            else 0.0
        )
        avg_yaw = (
            round(self._yaw_sum / self._pose_frames, 2)
            if self._pose_frames > 0
            else 0.0
        )
        avg_roll = (
            round(self._roll_sum / self._pose_frames, 2)
            if self._pose_frames > 0
            else 0.0
        )
        forward_pct = (
            round((self._forward_head_frames / self._pose_frames) * 100.0, 2)
            if self._pose_frames > 0
            else 0.0
        )
        dominant_label, _ = classify_head_orientation(avg_pitch, avg_yaw)

        gaze_summary = self.gaze_tracker.get_summary()
        blink_summary = self.blink_detector.get_summary()

        # Keep head_pose string within VARCHAR(50) for Table 4.6.5 (Behaviour Metrics).
        db_head_pose = f"{dominant_label} (P:{avg_pitch:+.1f} Y:{avg_yaw:+.1f} R:{avg_roll:+.1f})"
        if len(db_head_pose) > 50:
            db_head_pose = dominant_label[:50]

        return {
            "session_id": self.session_id,
            "is_active": self.ended_at is None,
            "visual_analysis": {
                "face_visibility": {
                    "total_frames": self.total_frames,
                    "detected_frames": self.detected_frames,
                    "detected_frames_percentage": detected_pct,
                    "valid_frames": self.valid_frames,
                    "valid_frames_percentage": valid_pct,
                },
                "gaze_analysis": gaze_summary,
                "head_pose": {
                    "average_pitch": avg_pitch,
                    "average_yaw": avg_yaw,
                    "average_roll": avg_roll,
                    "forward_head_percentage": forward_pct,
                    "dominant_orientation": dominant_label,
                },
                "blink_analysis": blink_summary,
            },
            "behaviour_metrics_record": {
                "session_id": self.session_id,
                "eye_contact_score": gaze_summary["approx_camera_gaze_percentage"],
                "face_visibility": valid_pct,
                "head_pose": db_head_pose,
                "blink_rate": blink_summary["blinks_per_minute"],
            },
        }


class VisualAnalysisEngine:
    """Thread-safe coordinator managing active visual analysis sessions."""

    def __init__(self, landmarker: FaceLandmarkerService | None = None) -> None:
        self._landmarker = landmarker
        self._sessions: dict[str, SessionVisualTracker] = {}
        self._lock = threading.Lock()

    def _get_landmarker(self) -> FaceLandmarkerService:
        if self._landmarker is None:
            self._landmarker = FaceLandmarkerService(running_mode=RunningMode.IMAGE)
        return self._landmarker

    def start_session(self, session_id: str | UUID) -> dict[str, Any]:
        """Create or reset visual tracking for a session."""
        key = str(session_id)
        with self._lock:
            tracker = SessionVisualTracker(key)
            self._sessions[key] = tracker
            return {
                "session_id": key,
                "status": "started",
                "message": "Visual analysis session initialized",
            }

    def process_image_bytes(
        self,
        session_id: str | UUID,
        image_bytes: bytes,
        *,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        """Decode uploaded image bytes and run the full visual pipeline."""
        if not image_bytes:
            raise ValueError("Empty image payload")

        array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Invalid or unsupported image format")

        key = str(session_id)
        with self._lock:
            tracker = self._sessions.get(key)
            if tracker is None:
                raise KeyError(f"Visual session '{key}' not found")
            landmarker = self._get_landmarker()
            detection = landmarker.detect_frame(frame_bgr)
            return tracker.process_detection(
                frame_bgr,
                detection,
                timestamp_s=timestamp_s,
            )

    def get_status(self, session_id: str | UUID) -> dict[str, Any]:
        """Return current aggregated metrics for an active or completed session."""
        key = str(session_id)
        with self._lock:
            tracker = self._sessions.get(key)
            if tracker is None:
                raise KeyError(f"Visual session '{key}' not found")
            return tracker.get_summary()

    def end_session(self, session_id: str | UUID) -> dict[str, Any]:
        """Finalize a visual session and return its summary report."""
        key = str(session_id)
        with self._lock:
            tracker = self._sessions.get(key)
            if tracker is None:
                raise KeyError(f"Visual session '{key}' not found")
            tracker.mark_ended()
            return tracker.get_summary()

    def clear_sessions(self) -> None:
        """Clear all stored visual sessions (useful for testing)."""
        with self._lock:
            self._sessions.clear()
