# Tubi Gesture App

A real-time hand gesture recognition app that overlays a custom character on your webcam feed based on your hand gesture.

## Demo

Show your hand to the camera and the character reacts:

| Gesture | Character |
|---|---|
| ✊ Fist | Wow / surprised |
| ✌️ Peace sign | Happy |
| 👍 Thumbs up | Thumbs up |
| 🖐 Open hand | Hi / scared |

## Requirements

- Python 3.x
- conda

## Setup

**1. Create the conda environment**

```bash
conda create --name tubi python=3.10
conda activate tubi
pip install mediapipe==0.10.33 opencv-python "numpy<2"
```

**2. Download the hand landmark model**

```bash
curl -o hand_pose.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

**3. Character images**

The character images in `images/` are original illustrations drawn by the author. All rights reserved.

## Run

```bash
conda activate tubi
python tubi.py            # auto-select camera
python tubi.py -c 0       # specify camera index
python tubi.py --list     # list available cameras
```

Press `Q` to quit.

## How it works

- Webcam frames are processed by [MediaPipe HandLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) to detect 21 hand landmarks
- Finger extension is determined by comparing tip vs. PIP joint positions
- Fist vs. thumbs-up is distinguished using cosine similarity between the thumb direction vector and the average finger direction vector
- The character image is alpha-composited onto the top-left corner of the webcam frame
