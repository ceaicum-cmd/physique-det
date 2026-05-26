#!/usr/bin/env python3
"""
Example: Real-time physique analysis using MediaPipe + Physique Detector.

Requirements:
    pip install mediapipe opencv-python
"""

import cv2
import mediapipe as mp
from physique_detector import compute_physique_metrics

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Change this to your real measured height for cm values
KNOWN_HEIGHT_CM = 172.0


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as pose_detector:

        print("Press 'q' to quit")

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_detector.process(rgb)

            if results.pose_world_landmarks:
                landmarks = results.pose_world_landmarks.landmark

                metrics = compute_physique_metrics(landmarks, known_height_cm=KNOWN_HEIGHT_CM)

                # Draw basic info on frame
                y = 30
                cv2.putText(frame, f"Mode: {metrics['mode']}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y += 30

                if metrics["mode"] == "anchored_cm":
                    m = metrics["measurements"]
                    cv2.putText(frame, f"Shoulder: {m.get('shoulder_width_cm')} cm", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    y += 25
                    cv2.putText(frame, f"Hip:      {m.get('hip_width_cm')} cm", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    y += 25
                    cv2.putText(frame, f"Leg:      {m.get('leg_length_cm')} cm", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    y += 30

                props = metrics["proportions"]
                cv2.putText(frame, f"Shoulder/Hip: {props['shoulder_to_hip_ratio']}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)
                y += 25
                cv2.putText(frame, f"Leg/Torso:    {props['leg_to_torso_ratio']}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)
                y += 30

                posture = metrics["posture"]
                cv2.putText(frame, f"Posture dev: {posture['torso_vertical_deviation_deg']} deg", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                y += 25
                cv2.putText(frame, f"Symmetry:    {metrics['symmetry']['symmetry_score']}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

                # Draw pose on frame
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(0, 128, 255), thickness=2),
                )

            cv2.imshow("Physique Detector - MediaPipe Demo", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
