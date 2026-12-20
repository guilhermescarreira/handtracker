# Handtracker
Real-time hand tracking from a laptop webcam, using OpenCV and MediaPipe's Hand Landmarker, with gesture detection and air drawing.

## Features
- 21-point hand skeleton for up to two hands
- Left/right hand label
- Finger counting (which fingers are up)
- Pinch detection between thumb and index finger
- Air drawing: pinch to draw on the screen, make a fist to clear
- Palm-facing detection (palm or back of the hand towards the camera)
- Hunger Games salute gesture that plays a sound (Windows only)
- Adaptive smoothing: steady when the hand is still, responsive when it moves
- On-screen legend showing which features are on

## Requirements
- Python 3.11
- A webcam
- Windows, for the salute sound only as it uses the built-in `winsound` module. Everything else is cross-platform.

## Installation
```bash
git clone https://github.com/guilhermescarreira/handtracker.git
cd handtracker
conda create -n cv python=3.11
conda activate cv
python -m pip install -r requirements.txt
```

The hand model (`utils/hand_landmarker.task`) is included in the repo.

## Usage
Full tracker with all features:

```bash
python handtracker.py
```

Air drawing only:

```bash
python air_drawing.py
```

Finger-up visualiser (shows the two distances behind each finger's up/down decision):

```bash
python fingersup.py
```

Keys only work while the video window is focused.

### handtracker.py controls

| Key | Action |
|-----|--------|
| `s` | Toggle skeleton |
| `l` | Toggle hand label |
| `p` | Toggle pinch indicator |
| `d` | Toggle air drawing |
| `k` | Toggle salute |
| `c` | Clear drawing |
| `z` | Toggle legend |
| `q` | Quit |

### air_drawing.py controls

| Gesture / Key | Action |
|---------------|--------|
| Pinch | Draw |
| Fist | Clear canvas |
| `q` | Quit |

### fingersup.py controls

| Key | Action |
|-----|--------|
| `1`–`5` | Select index, middle, ring, pinky, thumb |
| `q` | Quit |

### Salute sound

The sound file isn't included. To use the salute, put a `.wav` file named `hg_whistle.wav` in the `utils` folder. Without it, the salute is detected but no sound plays.

## How it works
- **Scale-free gestures:** distances are divided by the hand's size in the image, so pinch and finger detection work at any distance from the camera.
- **Hysteresis:** pinch and palm-facing switch state only past two separate thresholds, so they don't flicker near the boundary.
- **Palm facing:** the sign of the 2D cross product of wrist to index knuckle and wrist to pinky knuckle, combined with handedness, shows which side of the hand faces the camera.
- **Adaptive smoothing:** each landmark gets its own exponential moving average whose strength depends on how fast that landmark is moving (a simplified One Euro Filter).

## Project structure
```
handtrack/
├── config.py     # colours, landmark groups, thresholds
├── geometry.py   # coordinate conversion, hand size, pinch point
├── gestures.py   # finger states, pinch ratio, palm cross product, hysteresis
├── smoothing.py  # adaptive smoothing and per-hand state (HandState)
├── drawing.py    # skeleton, labels, overlay, legend
└── tracker.py    # Tracker: camera + MediaPipe + smoothing in one class
utils/
└── hand_landmarker.task   # MediaPipe hand model
handtracker.py    # full app
air_drawing.py    # air drawing app
fingersup.py      # finger-up visualiser
```

## Credits
Hand model: [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) by Google, licensed under Apache 2.0.