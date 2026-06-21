"""
actions.py
----------
Maps recognized gestures to system actions (media control / volume control).
Uses pyautogui, which sends standard multimedia key presses and works across
Windows, macOS, and Linux without extra platform-specific dependencies.
"""

import time
import pyautogui

pyautogui.FAILSAFE = False

# Minimum seconds between two triggers of the SAME gesture, so holding a
# gesture in front of the camera doesn't spam the action every frame.
ACTION_COOLDOWN = 1.0

GESTURE_ACTIONS = {
    "open_palm": "Play / Pause",
    "fist": "Stop",
    "thumbs_up": "Volume Up",
    "thumbs_down": "Volume Down",
    "peace": "Next Track",
}


class ActionController:
    def __init__(self, cooldown=ACTION_COOLDOWN):
        self.cooldown = cooldown
        self._last_gesture = None
        self._last_trigger_time = 0.0

    def trigger(self, gesture):
        """
        Trigger the action mapped to `gesture` if enough time has passed
        since the last trigger of the same gesture.

        Returns the human-readable action label that fired, or None.
        """
        if gesture not in GESTURE_ACTIONS:
            self._last_gesture = gesture
            return None

        now = time.time()
        same_gesture_held = gesture == self._last_gesture
        cooled_down = (now - self._last_trigger_time) > self.cooldown

        if not same_gesture_held or cooled_down:
            self._run_action(gesture)
            self._last_trigger_time = now

        self._last_gesture = gesture
        return GESTURE_ACTIONS[gesture]

    @staticmethod
    def _run_action(gesture):
        if gesture == "open_palm":
            pyautogui.press("playpause")
        elif gesture == "fist":
            pyautogui.press("stop")
        elif gesture == "thumbs_up":
            pyautogui.press("volumeup")
        elif gesture == "thumbs_down":
            pyautogui.press("volumedown")
        elif gesture == "peace":
            pyautogui.press("nexttrack")
