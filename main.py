# gesture_popup_fast.py
import os
import time
import math
import cv2
import numpy as np
import mediapipe as mp
import subprocess
import platform

# -------- USER SETTINGS --------
CAM_INDEX = 0
MIRROR = True

FINGER_IMG = "finger.png"   # <-- change
TONGUE_IMG = "happy.png"   # <-- change

POPUP_SECONDS = 1.2
USE_MAC_PREVIEW = False       # True = open in Preview.app (very smooth, but you close it manually or let mac handle focus)
TRIGGER_COOLDOWN = 2.0

# AI speed knobs
PROCESS_SIZE = (320, 240)     # AI runs on downscaled frames (width, height)
RUN_FACE_EVERY = 2            # run face every N frames (2 = every other frame)
RUN_HANDS_EVERY = 2           # run hands every N frames

# Tongue detection tuning
SUSTAIN_FRAMES_TONGUE = 5
MOUTH_OPEN_THRESHOLD = 0.14   # stricter than before to reduce false triggers
TONGUE_SAT_THRESHOLD = 45
TONGUE_VAL_MIN, TONGUE_VAL_MAX = 60, 230

# Finger detection tuning
SUSTAIN_FRAMES_FINGER = 4
# --------------------------------

# Lower logging noise from MediaPipe (optional)
os.environ.setdefault("GLOG_minloglevel", "2")           # reduce glog
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")       # reduce TF logs

mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

def euclid(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def one_finger_up(hand_landmarks, W, H):
    lm = hand_landmarks.landmark
    def P(i): return (lm[i].x * W, lm[i].y * H)
    idx_tip_y = P(8)[1];  idx_pip_y = P(6)[1]
    mid_tip_y = P(12)[1]; mid_pip_y = P(10)[1]
    ring_tip_y = P(16)[1]; ring_pip_y = P(14)[1]
    pink_tip_y = P(20)[1]; pink_pip_y = P(18)[1]
    index_up = idx_tip_y < idx_pip_y - 6
    middle_folded = mid_tip_y > mid_pip_y - 2
    ring_folded   = ring_tip_y > ring_pip_y - 2
    pink_folded   = pink_tip_y > pink_pip_y - 2
    return index_up and middle_folded and ring_folded and pink_folded

def detect_tongue_out(face_landmarks, frame_small):
    H, W = frame_small.shape[:2]
    lm = face_landmarks
    idxs = [61, 291, 13, 14, 33, 263]
    pts = {}
    for i in idxs:
        p = lm.landmark[i]
        pts[i] = (p.x * W, p.y * H)

    left_mouth = pts[61]; right_mouth = pts[291]
    upper_lip  = pts[13]; lower_lip   = pts[14]
    left_eye   = pts[33]; right_eye   = pts[263]

    mouth_w = euclid(left_mouth, right_mouth)
    mouth_h = euclid(upper_lip,  lower_lip)
    face_w  = euclid(left_eye,    right_eye)
    norm_h  = mouth_h / max(1.0, face_w)

    # sample between lips on the SMALL frame
    cx = int((upper_lip[0] + lower_lip[0]) / 2)
    cy = int((upper_lip[1] + lower_lip[1]) / 2)
    box_w = max(4, int(mouth_w * 0.18))
    box_h = max(4, int(mouth_h * 0.5))
    x1 = max(0, cx - box_w // 2); y1 = max(0, cy - box_h // 2)
    x2 = min(W, x1 + box_w);      y2 = min(H, y1 + box_h)
    patch = frame_small[y1:y2, x1:x2]

    tongue_like = False
    if patch.size > 0:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[..., 1].mean())
        val_mean = float(hsv[..., 2].mean())
        tongue_like = (sat_mean > TONGUE_SAT_THRESHOLD) and (TONGUE_VAL_MIN <= val_mean <= TONGUE_VAL_MAX)

    return (norm_h > MOUTH_OPEN_THRESHOLD) and tongue_like

def show_popup_cv(img, seconds=1.2):
    win = "POPUP"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    # Fit to screen-ish: limit max height
    max_h = 900
    h, w = img.shape[:2]
    if h > max_h:
        scale = max_h / h
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    cv2.imshow(win, img)
    t0 = time.time()
    while time.time() - t0 < seconds:
        if cv2.waitKey(10) != -1:
            break
    cv2.destroyWindow(win)

def show_popup_macos(img_path):
    if platform.system() == "Darwin":
        subprocess.Popen(["open", img_path])

def main():
    # Preload images (so we don’t read from disk each trigger)
    finger_img = cv2.imread(FINGER_IMG, cv2.IMREAD_UNCHANGED)
    tongue_img = cv2.imread(TONGUE_IMG, cv2.IMREAD_UNCHANGED)
    if finger_img is None: raise FileNotFoundError(f"Cannot load {FINGER_IMG}")
    if tongue_img is None: raise FileNotFoundError(f"Cannot load {TONGUE_IMG}")

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Try the other index (0/1) and close other camera apps.")

    # Ask camera for a modest resolution (helps performance)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    # Lightweight, faster settings
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=False,   # <- no iris refine = faster
        min_detection_confidence=0.6, min_tracking_confidence=0.6
    )
    hands = mp_hands.Hands(
        static_image_mode=False, max_num_hands=1, model_complexity=0,       # <- 1 hand + lightweight model
        min_detection_confidence=0.6, min_tracking_confidence=0.6
    )

    last_tongue_time = 0.0
    last_finger_time = 0.0
    tongue_sustain = 0
    finger_sustain = 0
    frame_i = 0

    print("Running. Press 'q' in the (optional) camera window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break

        if MIRROR:
            frame = cv2.flip(frame, 1)

        # Build small frame for AI
        frame_small = cv2.resize(frame, PROCESS_SIZE, interpolation=cv2.INTER_AREA)
        rgb_small = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

        # Alternate work across frames to cut latency
        run_face  = (frame_i % RUN_FACE_EVERY  == 0)
        run_hands = (frame_i % RUN_HANDS_EVERY == 0)

        tongue_now = None
        finger_now = None

        if run_face:
            face_res = face_mesh.process(rgb_small)
            tongue_now = False
            if face_res.multi_face_landmarks:
                tongue_now = detect_tongue_out(face_res.multi_face_landmarks[0], frame_small)

        if run_hands:
            hand_res = hands.process(rgb_small)
            finger_now = False
            if hand_res.multi_hand_landmarks:
                # hands landmarks are in the small frame’s coordinate system
                W, H = PROCESS_SIZE
                for hlm in hand_res.multi_hand_landmarks:
                    if one_finger_up(hlm, W, H):
                        finger_now = True
                        break

        # Update sustain with “None means keep previous”
        if tongue_now is not None:
            tongue_sustain = tongue_sustain + 1 if tongue_now else max(0, tongue_sustain - 2)
        if finger_now is not None:
            finger_sustain = finger_sustain + 1 if finger_now else max(0, finger_sustain - 2)

        now = time.time()
        # Triggers
        if tongue_sustain >= SUSTAIN_FRAMES_TONGUE and (now - last_tongue_time) > TRIGGER_COOLDOWN:
            last_tongue_time = now
            if USE_MAC_PREVIEW:
                show_popup_macos(TONGUE_IMG)  # smooth, uses Preview; no auto-close
            else:
                show_popup_cv(tongue_img, POPUP_SECONDS)

        if finger_sustain >= SUSTAIN_FRAMES_FINGER and (now - last_finger_time) > TRIGGER_COOLDOWN:
            last_finger_time = now
            if USE_MAC_PREVIEW:
                show_popup_macos(FINGER_IMG)
            else:
                show_popup_cv(finger_img, POPUP_SECONDS)

        # Optional preview for debugging
        if SHOW_CAMERA:
            status = f"tongue:{tongue_sustain} finger:{finger_sustain}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.imshow("Detector (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_i += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
