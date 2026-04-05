import sys
import os
import argparse
import random
import cv2
import numpy as np

# MediaPipe Tasks API
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# ── Constants ─────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GESTURE_MAP = {
    "angry":     os.path.join(BASE_DIR, "images", "wow.png"),
    "peace":     os.path.join(BASE_DIR, "images", "peace.png"),
    "scared":    os.path.join(BASE_DIR, "images", "hi.png"),
    "thumbs_up": os.path.join(BASE_DIR, "images", "thumbsup.png"),
}

MODEL_PATH     = os.path.join(BASE_DIR, "hand_pose.task")
OVERLAY_H      = 200
WEBCAM_W       = 640
WEBCAM_H       = 480
DEBOUNCE_N     = 5
TRANSITION_N   = 10


# ── Image loading ──────────────────────────────────────────────────────────────

def load_tubi_images():
    imgs = {}
    for name, path in GESTURE_MAP.items():
        if isinstance(path, list):
            loaded = []
            for p in path:
                img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                if img is None:
                    sys.exit(f"[ERROR] Image not found: {p}")
                h, w = img.shape[:2]
                new_w = int(w * OVERLAY_H / h)
                loaded.append(cv2.resize(img, (new_w, OVERLAY_H)))
            imgs[name] = loaded
        else:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                sys.exit(f"[ERROR] Image not found: {path}")
            h, w = img.shape[:2]
            new_w = int(w * OVERLAY_H / h)
            imgs[name] = cv2.resize(img, (new_w, OVERLAY_H))
    return imgs


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model():
    if not os.path.exists(MODEL_PATH):
        sys.exit(
            f"[ERROR] Model file not found: {MODEL_PATH}\n"
            "Download it with:\n"
            "  curl -o hand_pose.task https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


# ── Gesture detection ──────────────────────────────────────────────────────────

# MediaPipe 21 landmark indices
TIP_IDS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips
PIP_IDS = [2, 6, 10, 14, 18]   # second joint of each finger (thumb uses MCP)


def get_finger_states(landmarks):
    """Return extension state for all 5 fingers: [thumb, index, middle, ring, pinky]"""
    states = []
    for tip_id, pip_id in zip(TIP_IDS, PIP_IDS):
        tip = landmarks[tip_id]
        pip = landmarks[pip_id]
        states.append(tip.y < pip.y)
    return states  # [bool x 5]


def is_thumb_really_up(landmarks):
    """True if thumb points in a clearly different direction from the other (curled) fingers.

    Computes the cosine similarity between the thumb vector (MCP→TIP, landmarks 2→4)
    and the average direction of the four curled fingers (MCP→TIP for each).
    - Thumbs-up: thumb points up, fingers curl down  → cosine < 0 (opposite directions)
    - Fist:      thumb folds alongside fingers        → cosine > 0 (same direction)
    """
    thumb_vec = np.array([
        landmarks[4].x - landmarks[2].x,
        landmarks[4].y - landmarks[2].y,
    ])

    finger_pairs = [(5, 8), (9, 12), (13, 16), (17, 20)]
    avg_finger_vec = np.mean([
        [landmarks[tip].x - landmarks[mcp].x,
         landmarks[tip].y - landmarks[mcp].y]
        for mcp, tip in finger_pairs
    ], axis=0)

    cos_sim = np.dot(thumb_vec, avg_finger_vec) / (
        np.linalg.norm(thumb_vec) * np.linalg.norm(avg_finger_vec) + 1e-6
    )
    return cos_sim < 0.0


def classify_gesture(finger_states, landmarks):
    thumb, index, middle, ring, pinky = finger_states

    if thumb and index and middle and ring and pinky:
        return "scared"     # open hand

    # Thumbs-up: 4 fingers closed + thumb points opposite direction to fingers
    if not index and not middle and not ring and not pinky:
        if is_thumb_really_up(landmarks):
            return "thumbs_up"
        else:
            return "angry"  # fist

    if index and middle and not ring and not pinky:
        return "peace"      # peace sign

    return None             # unrecognized gesture — keep previous state


# ── Drawing utils ──────────────────────────────────────────────────────────────

def draw_skeleton(frame, landmarks, frame_w, frame_h):
    """Draw MediaPipe hand skeleton on frame."""
    connections = [
        (0,1),(1,2),(2,3),(3,4),          # thumb
        (0,5),(5,6),(6,7),(7,8),           # index
        (0,9),(9,10),(10,11),(11,12),      # middle
        (0,13),(13,14),(14,15),(15,16),    # ring
        (0,17),(17,18),(18,19),(19,20),    # pinky
        (5,9),(9,13),(13,17),              # palm
    ]
    pts = [
        (int(lm.x * frame_w), int(lm.y * frame_h))
        for lm in landmarks
    ]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (0, 230, 100), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)
        cv2.circle(frame, pt, 4, (0, 180, 80), 1)


def draw_label(frame, text):
    """Draw gesture label with semi-transparent background."""
    font      = cv2.FONT_HERSHEY_SIMPLEX
    scale     = 0.9
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 10
    x, y = 12, WEBCAM_H - 18
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad),
        (30, 30, 30),
        -1,
    )
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, text, (x, y), font, scale, (240, 240, 240), thickness, cv2.LINE_AA)


def blend_tubi(old_img, new_img, alpha):
    """Blend two BGRA images at the given alpha ratio."""
    if old_img.shape != new_img.shape:
        old_img = cv2.resize(old_img, (new_img.shape[1], new_img.shape[0]))
    return cv2.addWeighted(old_img, alpha, new_img, 1.0 - alpha, 0)


def overlay_tubi_on_frame(frame, tubi_rgba, position="bottom-right", margin=16):
    """Alpha-composite a BGRA tubi image onto a BGR webcam frame."""
    out = frame.copy()
    fh, fw = out.shape[:2]
    hh, hw = tubi_rgba.shape[:2]

    if position == "bottom-right":
        x1, y1 = fw - hw - margin, fh - hh - margin
    elif position == "bottom-left":
        x1, y1 = margin, fh - hh - margin
    elif position == "top-right":
        x1, y1 = fw - hw - margin, margin
    else:  # top-left
        x1, y1 = margin, margin

    x2, y2 = x1 + hw, y1 + hh
    x1c, y1c = max(x1, 0), max(y1, 0)
    x2c, y2c = min(x2, fw), min(y2, fh)
    if x1c >= x2c or y1c >= y2c:
        return out

    hx1, hy1 = x1c - x1, y1c - y1
    hx2, hy2 = hx1 + (x2c - x1c), hy1 + (y2c - y1c)
    tubi_crop = tubi_rgba[hy1:hy2, hx1:hx2]
    bgr = tubi_crop[:, :, :3].astype(np.float32)
    alpha = tubi_crop[:, :, 3:4].astype(np.float32) / 255.0

    roi = out[y1c:y2c, x1c:x2c].astype(np.float32)
    out[y1c:y2c, x1c:x2c] = (alpha * bgr + (1.0 - alpha) * roi).astype(np.uint8)
    return out


# ── Main loop ──────────────────────────────────────────────────────────────────

def list_cameras():
    """Print available camera indices."""
    print("Available cameras:")
    found = False
    for idx in range(5):
        c = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if c.isOpened():
            ret, _ = c.read()
            if ret:
                print(f"  [{idx}] Camera index {idx}")
                found = True
        c.release()
    if not found:
        print("  No cameras found.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--camera", type=int, default=None,
                        help="Camera index (e.g. -c 0 or -c 1)")
    parser.add_argument("--list", action="store_true",
                        help="List available cameras")
    args = parser.parse_args()

    if args.list:
        list_cameras()
        return

    tubi_imgs = load_tubi_images()
    detector  = load_model()

    # Open webcam (macOS: require AVFoundation backend)
    cap = None
    indices = [args.camera] if args.camera is not None else range(5)
    for idx in indices:
        c = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if c.isOpened():
            ret, test = c.read()
            if ret and test is not None:
                cap = c
                print(f"Using camera index {idx}")
                break
            c.release()
    if cap is None:
        sys.exit("[ERROR] Could not open webcam.\n"
                 "  Run: python tubi.py --list  to see available cameras.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WEBCAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_H)

    # State
    current_gesture  = "scared"
    pending_gesture  = None
    debounce_counter = 0
    curr_tubi_img    = tubi_imgs["scared"].copy()

    print("Tubi gesture app started! Press 'Q' to quit.")
    print("  fist       → angry tubi")
    print("  peace sign → peace tubi")
    print("  thumbs up  → thumbs up tubi")
    print("  open hand  → scared tubi")

    with detector:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Mirror mode
            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]

            # MediaPipe inference
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result    = detector.detect(mp_image)

            detected_gesture = None
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                draw_skeleton(frame, landmarks, frame_w, frame_h)
                finger_states    = get_finger_states(landmarks)
                detected_gesture = classify_gesture(finger_states, landmarks)
                # Debug: print finger states to terminal
                names = ["thumb", "index", "middle", "ring", "pinky"]
                state_str = " ".join(f"{n}:{'O' if s else 'X'}" for n, s in zip(names, finger_states))
                print(f"\r{state_str}  → {detected_gesture or '?':<12}", end="", flush=True)

            # Debounce: switch gesture after DEBOUNCE_N consecutive matching frames
            if detected_gesture is not None:
                if detected_gesture == pending_gesture:
                    debounce_counter += 1
                else:
                    pending_gesture  = detected_gesture
                    debounce_counter = 1

                if debounce_counter >= DEBOUNCE_N and detected_gesture != current_gesture:
                    current_gesture = detected_gesture
                    target = tubi_imgs[current_gesture]
                    if isinstance(target, list):
                        curr_tubi_img = random.choice(target).copy()
                    else:
                        curr_tubi_img = target.copy()

            # Composite and display
            display = overlay_tubi_on_frame(frame, curr_tubi_img, position="top-left")
            cv2.imshow("Tubi Gesture", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
