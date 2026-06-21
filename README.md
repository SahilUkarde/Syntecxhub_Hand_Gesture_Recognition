# Hand Gesture Recognition

A real-time hand gesture recognition demo built with **MediaPipe** and **OpenCV**.
It detects hand landmarks from a webcam feed, classifies simple gestures, and
maps each gesture to a system action (media play/pause, volume control, etc).

## Features

- Real-time hand landmark detection using MediaPipe Hands
- Rule-based classification of simple gestures (no training required)
- Gesture-to-action mapping with debounced triggering
- Single-file demo script that runs directly on webcam input

## Supported Gestures

| Gesture          | Action          |
|-------------------|-----------------|
| ✋ Open Palm       | Play / Pause    |
| ✊ Fist            | Stop            |
| 👍 Thumbs Up       | Volume Up       |
| 👎 Thumbs Down     | Volume Down     |
| ✌️ Peace           | Next Track      |

Actions are sent as standard multimedia key presses via `pyautogui`, so they
work with whatever media player or volume mixer is active on your system.

## Project Structure

```
hand-gesture-recognition/
├── main.py                # Webcam demo entry point
├── gesture_detector.py    # MediaPipe HandLandmarker detection + gesture classification
├── actions.py             # Gesture -> system action mapping
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

On first run, `gesture_detector.py` automatically downloads the small
MediaPipe `hand_landmarker.task` model file (a few MB) into this folder, so
you'll need an internet connection the first time you run the demo. The
model file is git-ignored so it won't bloat the repo.

## How It Works

1. **Landmark detection** — `gesture_detector.py` runs MediaPipe's
   `HandLandmarker` (the current MediaPipe Tasks API) on each webcam frame to
   get 21 hand landmarks per detected hand.
2. **Finger-state extraction** — for each finger, the tip position is compared
   to its lower joint to decide if it's extended ("up") or curled ("down").
3. **Gesture classification** — the pattern of extended fingers (plus thumb
   orientation) is matched against simple rules to label the pose as
   `open_palm`, `fist`, `thumbs_up`, `thumbs_down`, or `peace`.
4. **Action mapping** — `actions.py` triggers the corresponding system action,
   with a 1-second cooldown per gesture so holding a pose doesn't spam it.

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/hand-gesture-recognition.git
cd hand-gesture-recognition

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Run the Demo

```bash
python main.py
```

A window will open showing your webcam feed with hand landmarks drawn on top,
along with the currently detected gesture and any triggered action. Press
**q** to quit.

## Notes

- Works best with one hand clearly visible and good, even lighting.
- Multimedia key behavior can vary slightly by OS — on some Linux setups you
  may need a desktop environment that listens for media keys for play/pause
  and track-skip to take effect; volume keys work broadly out of the box.
- To use a different camera, change `camera_index` in `main()` inside
  `main.py` (e.g. `main(camera_index=1)`).

## Possible Extensions

- Add more gestures (OK sign, rock sign, swipe gestures) for additional
  controls like mute or app switching.
- Replace the rule-based classifier with a trained ML model (e.g. a small
  classifier on landmark coordinates) for more robust recognition.
- Support two-hand gestures or gesture sequences.

## License

MIT — see [LICENSE](LICENSE).
