"""Local webcam milestone script for visualizing landmarks and face visibility.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -m computer_vision.webcam_demo
"""

import time

import cv2

from computer_vision.face_visibility import (
    FaceVisibilityStatus,
    analyze_face_visibility,
)
from computer_vision.landmarker import FaceLandmarkerService, RunningMode


def draw_overlay(frame_bgr, detection, visibility, fps: float) -> None:
    """Draw facial landmarks, bounding box, and visibility telemetry on a frame."""
    height, width = frame_bgr.shape[:2]

    if visibility.face_visibility == FaceVisibilityStatus.GOOD:
        color = (0, 200, 0)
    elif visibility.face_detected:
        color = (0, 180, 255)
    else:
        color = (0, 0, 220)

    for face_landmarks in detection.face_landmarks:
        for lm in face_landmarks:
            x = int(lm.x * width)
            y = int(lm.y * height)
            cv2.circle(frame_bgr, (x, y), 1, (0, 255, 0), -1)

    if visibility.bounding_box is not None:
        bbox = visibility.bounding_box
        pt1 = (int(bbox["min_x"] * width), int(bbox["min_y"] * height))
        pt2 = (int(bbox["max_x"] * width), int(bbox["max_y"] * height))
        cv2.rectangle(frame_bgr, pt1, pt2, color, 2)

    lines = [
        f"Visibility: {visibility.face_visibility.value} | Faces: {visibility.face_count}",
        f"Size Ratio: {visibility.face_size_ratio:.2f} | Brightness: {visibility.brightness:.1f}",
        f"FPS: {fps:.1f} | Press 'q' to quit",
    ]
    for idx, text in enumerate(lines):
        cv2.putText(
            frame_bgr,
            text,
            (12, 28 + idx * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    for idx, warning in enumerate(visibility.warnings[:2]):
        cv2.putText(
            frame_bgr,
            f"! {warning}",
            (12, height - 18 - idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )


def run_webcam_demo(camera_index: int = 0) -> None:
    """Open the local webcam and display real-time Face Landmarker visibility checks."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    prev_time = time.monotonic()
    try:
        with FaceLandmarkerService(running_mode=RunningMode.VIDEO) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                now = time.monotonic()
                timestamp_ms = int(now * 1000)
                detection = landmarker.detect_frame(frame, timestamp_ms=timestamp_ms)
                visibility = analyze_face_visibility(
                    detection.face_landmarks,
                    frame_bgr=frame,
                )

                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                draw_overlay(frame, detection, visibility, fps)

                cv2.imshow("MIKAV - Stage 1 Face Landmarker & Visibility", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_demo()
