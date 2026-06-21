"""
gesture_detector.py
--------------------
Hand landmark detection (MediaPipe Tasks: HandLandmarker) and simple
rule-based gesture classification: open_palm, fist, thumbs_up,
thumbs_down, peace.

Uses the current MediaPipe Tasks API (HandLandmarker), which replaced the
older `mp.solutions.hands` API. On first run it will automatically download
the small hand-landmark model file into this folder.
"""

import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Standard 21-point hand skeleton connections, used for drawing.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (0, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # palm
]


def ensure_model(model_path=MODEL_PATH):
    """Download the hand landmark model on first run if it isn't present yet."""
    if not os.path.exists(model_path):
        print("Downloading hand landmark model (one-time, a few MB)...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print(f"Model saved to {model_path}")
    return model_path


class GestureDetector:
    """Detects hand landmarks in a video frame and classifies the hand pose."""

    # Landmark indices for each fingertip
    TIP_IDS = [4, 8, 12, 16, 20]

    def __init__(self, max_hands=1, detection_confidence=0.6, tracking_confidence=0.6,
                 model_path=None):
        model_path = model_path or ensure_model()
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._frame_index = 0

    def find_hands(self, frame, draw=True):
        """
        Run hand detection on a BGR frame (as returned by cv2.VideoCapture).
        Returns (frame_with_drawing, HandLandmarkerResult).
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # VIDEO mode requires monotonically increasing timestamps in ms.
        timestamp_ms = self._frame_index * 33
        self._frame_index += 1
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if draw and result.hand_landmarks:
            h, w = frame.shape[:2]
            for hand_landmarks in result.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                for start, end in HAND_CONNECTIONS:
                    cv2.line(frame, points[start], points[end], (255, 255, 255), 2)
                for x, y in points:
                    cv2.circle(frame, (x, y), 4, (0, 200, 255), -1)

        return frame, result

    def fingers_up(self, hand_landmarks, handedness_label):
        """
        `hand_landmarks` is a list of 21 landmark points (each with .x, .y)
        for a single detected hand. Returns a list of 5 values
        (thumb, index, middle, ring, pinky), each 1 if extended, else 0.
        """
        lm = hand_landmarks
        fingers = []

        # Thumb: compare x-position of tip vs the joint below it.
        # Direction depends on which hand (left/right) is shown.
        if handedness_label == "Right":
            fingers.append(1 if lm[self.TIP_IDS[0]].x < lm[self.TIP_IDS[0] - 1].x else 0)
        else:
            fingers.append(1 if lm[self.TIP_IDS[0]].x > lm[self.TIP_IDS[0] - 1].x else 0)

        # Other four fingers: tip above its PIP joint (smaller y) means extended
        for i in range(1, 5):
            tip = self.TIP_IDS[i]
            pip = tip - 2
            fingers.append(1 if lm[tip].y < lm[pip].y else 0)

        return fingers

    def classify_gesture(self, hand_landmarks, handedness_label):
        """
        Classify the hand pose into one of:
        'open_palm', 'fist', 'thumbs_up', 'thumbs_down', 'peace', 'unknown'
        """
        fingers = self.fingers_up(hand_landmarks, handedness_label)
        _, index, middle, ring, pinky = fingers
        lm = hand_landmarks
        other_fingers_curled = index == 0 and middle == 0 and ring == 0 and pinky == 0

        # Check thumb orientation first (independent of the x-based thumb
        # "extended" flag, since a vertical thumbs-up/down doesn't reliably
        # displace the tip sideways the way an open palm does).
        if other_fingers_curled:
            thumb_tip_y = lm[4].y
            thumb_mcp_y = lm[2].y
            wrist_y = lm[0].y
            if thumb_tip_y < thumb_mcp_y and thumb_tip_y < wrist_y:
                return "thumbs_up"
            if thumb_tip_y > thumb_mcp_y and thumb_tip_y > wrist_y:
                return "thumbs_down"

        if sum(fingers) == 5:
            return "open_palm"

        if sum(fingers) == 0:
            return "fist"

        if index == 1 and middle == 1 and ring == 0 and pinky == 0:
            return "peace"

        return "unknown"

    def close(self):
        self.landmarker.close()
