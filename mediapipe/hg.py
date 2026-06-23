#!/usr/bin/env python3

import cv2
import mediapipe as mp
import numpy as np
import time
import sys
import math


# -----------------------------
# Settings
# -----------------------------
CAMERA_INDEX = None       # None = auto-find camera. Or set to 0, 1, 2, ...
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS = 30

PERSON_BOX_MARGIN = 0.25  # expand person crop box by 25%
CROP_UPSCALE = 2.0        # upscale person crop before hand detection

MIN_POSE_VISIBILITY = 0.35
MIN_HAND_DETECTION = 0.35
MIN_HAND_TRACKING = 0.35


# -----------------------------
# Camera finder
# -----------------------------
def find_camera(max_index=10):
    for i in range(max_index):
        print("Trying camera index:", i)
        cap = cv2.VideoCapture(i)

        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print("[OK] Using camera index:", i)
                return cap, i

        cap.release()

    return None, None


# -----------------------------
# Utility functions
# -----------------------------
def distance(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def resize_to_height(img, target_h):
    h, w = img.shape[:2]
    if h == 0:
        return img

    scale = float(target_h) / float(h)
    new_w = int(w * scale)
    return cv2.resize(img, (new_w, target_h))


def draw_text_box(img, text, org, color=(0, 255, 0)):
    x, y = org
    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )


def get_person_bbox_from_pose(pose_landmarks, frame_w, frame_h):
    xs = []
    ys = []

    for lm in pose_landmarks.landmark:
        if lm.visibility >= MIN_POSE_VISIBILITY:
            xs.append(lm.x)
            ys.append(lm.y)

    if len(xs) < 5:
        return None

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    box_w = x_max - x_min
    box_h = y_max - y_min

    x_min -= box_w * PERSON_BOX_MARGIN
    x_max += box_w * PERSON_BOX_MARGIN
    y_min -= box_h * PERSON_BOX_MARGIN
    y_max += box_h * PERSON_BOX_MARGIN

    x1 = int(max(0, x_min * frame_w))
    y1 = int(max(0, y_min * frame_h))
    x2 = int(min(frame_w - 1, x_max * frame_w))
    y2 = int(min(frame_h - 1, y_max * frame_h))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


# -----------------------------
# Finger state detection
# -----------------------------
def get_finger_states(hand_landmarks):
    lm = hand_landmarks.landmark

    fingers = {
        "thumb": False,
        "index": False,
        "middle": False,
        "ring": False,
        "pinky": False
    }

    # Four fingers: tip should be above PIP joint
    fingers["index"] = lm[8].y < lm[6].y
    fingers["middle"] = lm[12].y < lm[10].y
    fingers["ring"] = lm[16].y < lm[14].y
    fingers["pinky"] = lm[20].y < lm[18].y

    # Thumb: use distance from wrist as a simple orientation-independent rule
    wrist = lm[0]
    thumb_tip = lm[4]
    thumb_ip = lm[3]

    fingers["thumb"] = distance(wrist, thumb_tip) > distance(wrist, thumb_ip) * 1.15

    return fingers


def classify_gesture(fingers):
    thumb = fingers["thumb"]
    index = fingers["index"]
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]

    total_up = sum([thumb, index, middle, ring, pinky])

    if total_up == 5:
        return "OPEN_HAND"

    if total_up == 0:
        return "FIST"

    if index and not middle and not ring and not pinky:
        return "POINTING"

    if index and middle and not ring and not pinky:
        return "PEACE"

    if thumb and not index and not middle and not ring and not pinky:
        return "THUMBS_UP"

    return "UNKNOWN"


def hand_bbox_on_image(hand_landmarks, img_w, img_h):
    xs = []
    ys = []

    for lm in hand_landmarks.landmark:
        xs.append(int(lm.x * img_w))
        ys.append(int(lm.y * img_h))

    x1 = max(0, min(xs))
    y1 = max(0, min(ys))
    x2 = min(img_w - 1, max(xs))
    y2 = min(img_h - 1, max(ys))

    return x1, y1, x2, y2


# -----------------------------
# Start camera
# -----------------------------
if CAMERA_INDEX is None:
    cap, cam_index = find_camera()
else:
    cam_index = CAMERA_INDEX
    cap = cv2.VideoCapture(cam_index)

if cap is None or not cap.isOpened():
    print("[ERROR] Could not open camera.")
    print("Check with:")
    print("  ls /dev/video*")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FRAME_FPS)


# -----------------------------
# MediaPipe setup
# -----------------------------
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=MIN_HAND_DETECTION,
    min_tracking_confidence=MIN_HAND_TRACKING
)

print("Running person crop + hand gesture recognition.")
print("Press q to quit.")

prev_time = time.time()


# -----------------------------
# Main loop
# -----------------------------
while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("[WARNING] Failed to read frame.")
        continue

    # Mirror view
    frame = cv2.flip(frame, 1)

    full_view = frame.copy()
    frame_h, frame_w = frame.shape[:2]

    rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -----------------------------
    # Stage 1: Detect human/person using MediaPipe Pose
    # -----------------------------
    pose_results = pose.process(rgb_full)

    person_bbox = None
    crop_view = np.zeros_like(frame)
    crop_view[:] = (20, 20, 20)

    detected_gestures = []

    if pose_results.pose_landmarks:
        person_bbox = get_person_bbox_from_pose(
            pose_results.pose_landmarks,
            frame_w,
            frame_h
        )

        mp_drawing.draw_landmarks(
            full_view,
            pose_results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    if person_bbox is not None:
        x1, y1, x2, y2 = person_bbox

        cv2.rectangle(full_view, (x1, y1), (x2, y2), (0, 255, 255), 2)
        draw_text_box(full_view, "PERSON / HUMAN CROP", (x1, max(25, y1 - 10)), (0, 255, 255))

        person_crop = frame[y1:y2, x1:x2].copy()

        if person_crop.size > 0:
            # Upscale crop so MediaPipe Hands sees the hands larger
            crop_for_hands = cv2.resize(
                person_crop,
                None,
                fx=CROP_UPSCALE,
                fy=CROP_UPSCALE,
                interpolation=cv2.INTER_LINEAR
            )

            crop_view = crop_for_hands.copy()
            crop_h, crop_w = crop_view.shape[:2]

            rgb_crop = cv2.cvtColor(crop_for_hands, cv2.COLOR_BGR2RGB)

            # -----------------------------
            # Stage 2: Run hand recognition on cropped human box
            # -----------------------------
            hand_results = hands.process(rgb_crop)

            if hand_results.multi_hand_landmarks:
                for hand_id, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    fingers = get_finger_states(hand_landmarks)
                    gesture = classify_gesture(fingers)
                    detected_gestures.append(gesture)

                    # Draw on crop image
                    mp_drawing.draw_landmarks(
                        crop_view,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    hx1, hy1, hx2, hy2 = hand_bbox_on_image(
                        hand_landmarks,
                        crop_w,
                        crop_h
                    )

                    cv2.rectangle(crop_view, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)

                    label = "Hand {}: {}".format(hand_id + 1, gesture)
                    draw_text_box(crop_view, label, (hx1, max(25, hy1 - 10)), (0, 255, 0))

                    # Project hand bbox back to original full image
                    full_hx1 = int(x1 + hx1 / CROP_UPSCALE)
                    full_hy1 = int(y1 + hy1 / CROP_UPSCALE)
                    full_hx2 = int(x1 + hx2 / CROP_UPSCALE)
                    full_hy2 = int(y1 + hy2 / CROP_UPSCALE)

                    cv2.rectangle(
                        full_view,
                        (full_hx1, full_hy1),
                        (full_hx2, full_hy2),
                        (0, 255, 0),
                        2
                    )

                    draw_text_box(
                        full_view,
                        label,
                        (full_hx1, max(25, full_hy1 - 10)),
                        (0, 255, 0)
                    )

            else:
                draw_text_box(crop_view, "NO HAND DETECTED IN PERSON CROP", (20, 40), (0, 0, 255))

    else:
        draw_text_box(full_view, "NO PERSON DETECTED BY POSE", (20, 40), (0, 0, 255))
        draw_text_box(crop_view, "NO PERSON CROP", (20, 40), (0, 0, 255))


    # -----------------------------
    # FPS + display info
    # -----------------------------
    current_time = time.time()
    fps = 1.0 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    if len(detected_gestures) > 0:
        gesture_text = "Gestures: " + ", ".join(detected_gestures)
    else:
        gesture_text = "Gestures: NONE"

    draw_text_box(full_view, "FPS: {:.1f}".format(fps), (20, frame_h - 20), (255, 0, 0))
    draw_text_box(full_view, gesture_text, (20, frame_h - 55), (0, 255, 0))

    draw_text_box(full_view, "Original + Person Detection", (20, 25), (255, 255, 255))
    draw_text_box(crop_view, "Person Crop + Hand Gesture Detection", (20, 25), (255, 255, 255))

    # Side-by-side display
    display_h = 480
    left_panel = resize_to_height(full_view, display_h)
    right_panel = resize_to_height(crop_view, display_h)

    side_by_side = cv2.hconcat([left_panel, right_panel])

    cv2.imshow("Person Crop Hand Gesture Recognition", side_by_side)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
pose.close()
hands.close()

print("Done.")
