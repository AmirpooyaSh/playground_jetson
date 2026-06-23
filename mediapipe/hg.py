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
CAMERA_INDEX = 1          # your working camera from the log
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS = 30

CROP_UPSCALE = 2.5        # increase to 3.0 if hands are still too small
MIN_FACE_CONF = 0.45
MIN_HAND_DETECTION = 0.35
MIN_HAND_TRACKING = 0.35


# -----------------------------
# Utilities
# -----------------------------
def distance(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def resize_to_height(img, target_h):
    h, w = img.shape[:2]
    if h <= 0:
        return img

    scale = float(target_h) / float(h)
    new_w = int(w * scale)
    return cv2.resize(img, (new_w, target_h))


def draw_text(img, text, pos, color=(0, 255, 0), scale=0.7):
    cv2.putText(
        img,
        text,
        pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2
    )


def get_face_bbox(detection, img_w, img_h):
    bbox = detection.location_data.relative_bounding_box

    x1 = int(bbox.xmin * img_w)
    y1 = int(bbox.ymin * img_h)
    w = int(bbox.width * img_w)
    h = int(bbox.height * img_h)

    x2 = x1 + w
    y2 = y1 + h

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w - 1, x2)
    y2 = min(img_h - 1, y2)

    return x1, y1, x2, y2


def make_person_crop_from_face(face_box, img_w, img_h):
    """
    MediaPipe 0.8.9 does not have a simple built-in person detector.
    So this uses the face box as proof that a human is present,
    then expands around the face to include upper body and hands.
    """

    fx1, fy1, fx2, fy2 = face_box

    face_w = fx2 - fx1
    face_h = fy2 - fy1

    if face_w <= 0 or face_h <= 0:
        return None

    cx = int((fx1 + fx2) / 2)
    cy = int((fy1 + fy2) / 2)

    # Large upper-body crop around the face
    crop_w = int(face_w * 7.0)
    crop_h = int(face_h * 8.5)

    x1 = cx - crop_w // 2
    x2 = cx + crop_w // 2

    # Start a bit above the face, go far below it
    y1 = cy - int(face_h * 2.0)
    y2 = cy + int(face_h * 6.5)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w - 1, x2)
    y2 = min(img_h - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def get_finger_states(hand_landmarks):
    lm = hand_landmarks.landmark

    fingers = {
        "thumb": False,
        "index": False,
        "middle": False,
        "ring": False,
        "pinky": False
    }

    # Four fingers: tip higher than PIP joint
    fingers["index"] = lm[8].y < lm[6].y
    fingers["middle"] = lm[12].y < lm[10].y
    fingers["ring"] = lm[16].y < lm[14].y
    fingers["pinky"] = lm[20].y < lm[18].y

    # Thumb: orientation-independent simple distance check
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
# Camera
# -----------------------------
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("[ERROR] Could not open camera index:", CAMERA_INDEX)
    print("Try changing CAMERA_INDEX to 0, 1, or 2.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FRAME_FPS)


# -----------------------------
# MediaPipe setup
# -----------------------------
mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

face_detector = mp_face.FaceDetection(
    model_selection=1,  # 1 = better for farther faces
    min_detection_confidence=MIN_FACE_CONF
)

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=MIN_HAND_DETECTION,
    min_tracking_confidence=MIN_HAND_TRACKING
)

print("Running face/person crop + two-hand gesture recognition.")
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

    frame = cv2.flip(frame, 1)

    full_view = frame.copy()
    frame_h, frame_w = frame.shape[:2]

    crop_view = np.zeros_like(frame)
    crop_view[:] = (25, 25, 25)

    detected_gestures = []

    # -----------------------------
    # Stage 1: face detection
    # -----------------------------
    rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_results = face_detector.process(rgb_full)

    person_crop_box = None

    if face_results.detections:
        # Use the highest-confidence face
        best_detection = max(
            face_results.detections,
            key=lambda d: d.score[0]
        )

        face_box = get_face_bbox(best_detection, frame_w, frame_h)
        fx1, fy1, fx2, fy2 = face_box

        cv2.rectangle(full_view, (fx1, fy1), (fx2, fy2), (255, 255, 0), 2)
        draw_text(full_view, "FACE / HUMAN PRESENT", (fx1, max(25, fy1 - 10)), (255, 255, 0))

        person_crop_box = make_person_crop_from_face(face_box, frame_w, frame_h)

    # -----------------------------
    # Stage 2: crop around person and run hands
    # -----------------------------
    if person_crop_box is not None:
        x1, y1, x2, y2 = person_crop_box

        cv2.rectangle(full_view, (x1, y1), (x2, y2), (0, 255, 255), 2)
        draw_text(full_view, "PERSON CROP", (x1, max(50, y1 - 10)), (0, 255, 255))

        person_crop = frame[y1:y2, x1:x2].copy()

        if person_crop.size > 0:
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
            hand_results = hands.process(rgb_crop)

            if hand_results.multi_hand_landmarks:
                for hand_id, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    fingers = get_finger_states(hand_landmarks)
                    gesture = classify_gesture(fingers)
                    detected_gestures.append(gesture)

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

                    label = "Hand {}: {}".format(hand_id + 1, gesture)

                    cv2.rectangle(crop_view, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)
                    draw_text(crop_view, label, (hx1, max(25, hy1 - 10)), (0, 255, 0))

                    # Project hand box back to original frame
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

                    draw_text(
                        full_view,
                        label,
                        (full_hx1, max(25, full_hy1 - 10)),
                        (0, 255, 0)
                    )

                    print(label, fingers)

            else:
                draw_text(crop_view, "HUMAN FOUND - NO HAND DETECTED", (20, 40), (0, 0, 255))

    else:
        draw_text(full_view, "NO FACE / HUMAN DETECTED", (20, 40), (0, 0, 255))
        draw_text(crop_view, "NO PERSON CROP", (20, 40), (0, 0, 255))

    # -----------------------------
    # FPS and side-by-side display
    # -----------------------------
    current_time = time.time()
    fps = 1.0 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    if len(detected_gestures) > 0:
        gesture_text = "Gestures: " + ", ".join(detected_gestures)
    else:
        gesture_text = "Gestures: NONE"

    draw_text(full_view, "Original + Human Detection", (20, 25), (255, 255, 255))
    draw_text(crop_view, "Cropped Person + Hands", (20, 25), (255, 255, 255))

    draw_text(full_view, "FPS: {:.1f}".format(fps), (20, frame_h - 20), (255, 0, 0))
    draw_text(full_view, gesture_text, (20, frame_h - 55), (0, 255, 0))

    left_panel = resize_to_height(full_view, 480)
    right_panel = resize_to_height(crop_view, 480)

    side_by_side = cv2.hconcat([left_panel, right_panel])

    cv2.imshow("Human Crop + MediaPipe Hand Gesture", side_by_side)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
face_detector.close()
hands.close()

print("Done.")
