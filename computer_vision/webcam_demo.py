"""Local webcam milestone script for visualizing landmarks and face visibility.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe -m computer_vision.webcam_demo
"""

import time

import cv2

from computer_vision.blink_detection import BlinkDetector
from computer_vision.face_visibility import (
    FaceVisibilityStatus,
    analyze_face_visibility,
)
from computer_vision.gaze_estimation import GazeTracker
from computer_vision.head_pose import estimate_head_pose
from computer_vision.landmarker import FaceLandmarkerService, RunningMode


def draw_overlay(
    frame_bgr,
    detection,
    visibility,
    blink_result,
    head_pose,
    gaze,
    gaze_calibrated: bool,
    fps: float,
) -> None:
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

    # Mirror the camera view like a natural selfie preview before drawing readable text.
    frame_bgr[:] = cv2.flip(frame_bgr, 1)

    pose_text = (
        f"Pose: {head_pose.orientation_label} (P:{head_pose.pitch:+.1f} Y:{head_pose.yaw:+.1f} R:{head_pose.roll:+.1f})"
        if head_pose is not None
        else "Pose: N/A"
    )
    calib_tag = "OK" if gaze_calibrated else "calibrating..."
    gaze_text = (
        f"Gaze: {gaze.gaze_direction} | CamEyeContact: {gaze.approx_camera_gaze} [{calib_tag}]"
        if gaze is not None
        else "Gaze: N/A"
    )
    lines = [
        f"Visibility: {visibility.face_visibility.value} | Faces: {visibility.face_count}",
        f"Size Ratio: {visibility.face_size_ratio:.2f} | Brightness: {visibility.brightness:.1f}",
        f"EAR: {blink_result.average_ear:.3f} | Blinks: {blink_result.blink_count} ({blink_result.blinks_per_minute:.1f}/min)",
        pose_text,
        gaze_text,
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
    blink_detector = BlinkDetector()
    gaze_tracker = GazeTracker()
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
                primary_landmarks = (
                    detection.face_landmarks[0] if detection.face_landmarks else None
                )
                image_size = (frame.shape[1], frame.shape[0])
                blink_result = blink_detector.update(
                    primary_landmarks,
                    timestamp_s=now,
                    image_size=image_size,
                    face_usable=visibility.usable_for_analysis,
                )
                head_pose = None
                if visibility.usable_for_analysis and primary_landmarks is not None:
                    head_pose = estimate_head_pose(primary_landmarks, image_size)
                gaze = gaze_tracker.update(
                    primary_landmarks,
                    head_pose=head_pose,
                    face_usable=visibility.usable_for_analysis,
                    is_eye_closed=blink_result.is_eye_closed,
                )

                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                draw_overlay(
                    frame,
                    detection,
                    visibility,
                    blink_result,
                    head_pose,
                    gaze,
                    gaze_tracker.is_calibrated,
                    fps,
                )

                cv2.imshow("MIKAV - Stage 3 Visual Analysis Demo", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_demo()
