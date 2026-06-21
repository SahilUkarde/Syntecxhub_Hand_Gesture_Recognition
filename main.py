"""
main.py
-------
Real-time hand gesture recognition demo. Detects a hand on the webcam feed,
classifies the gesture, and triggers a mapped media/volume action.

Run:
    python main.py

Controls:
    q  -  quit

Note: on first run, this downloads a small MediaPipe hand-landmark model
file (a few MB) into this folder, so an internet connection is required
the first time you run it.
"""

import time
import cv2

from gesture_detector import GestureDetector
from actions import ActionController

GESTURE_LABELS = {
    "open_palm": "Open Palm",
    "fist": "Fist",
    "thumbs_up": "Thumbs Up",
    "thumbs_down": "Thumbs Down",
    "peace": "Peace",
    "unknown": "...",
}


def main(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check the camera index/connection.")

    detector = GestureDetector(max_hands=1)
    controller = ActionController()

    prev_time = time.time()
    last_action_text = ""
    last_action_display_until = 0.0

    print("Hand Gesture Recognition demo started. Press 'q' to quit.")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)  # mirror for a natural selfie view
            frame, result = detector.find_hands(frame)

            gesture_text = "No hand detected"

            if result.hand_landmarks and result.handedness:
                hand_landmarks = result.hand_landmarks[0]
                handedness_label = result.handedness[0][0].category_name

                gesture = detector.classify_gesture(hand_landmarks, handedness_label)
                gesture_text = GESTURE_LABELS.get(gesture, gesture)

                action = controller.trigger(gesture)
                if action:
                    last_action_text = f"Action: {action}"
                    last_action_display_until = time.time() + 1.5

            now = time.time()
            fps = 1 / (now - prev_time) if now != prev_time else 0
            prev_time = now

            cv2.putText(frame, f"Gesture: {gesture_text}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
            cv2.putText(frame, f"FPS: {int(fps)}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if time.time() < last_action_display_until:
                cv2.putText(frame, last_action_text, (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            cv2.imshow("Hand Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()
