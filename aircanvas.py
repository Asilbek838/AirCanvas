# aircanvas.py
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import math

# ---------- Settings ----------
CAMERA_INDEX = 0
PINCH_THRESHOLD = 40          # increase this if drawing flickers
BRUSH_THICKNESS = 8
ERASER_THICKNESS = 28

# BGR colors
PALETTE = {
    "1": (255, 0, 0),     # Blue
    "2": (0, 255, 0),     # Green
    "3": (0, 0, 255),     # Red
    "4": (0, 255, 255),   # Yellow
}

current_color_key = "2"
current_color = PALETTE[current_color_key]

# ---------- MediaPipe ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8,
)

# ---------- Camera ----------
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

ret, frame = cap.read()
if not ret:
    raise RuntimeError("Could not read from webcam.")

frame = cv2.flip(frame, 1)
h, w, _ = frame.shape

# Persistent canvas
canvas = np.zeros_like(frame)

# Previous point for line drawing
prev_point = None

# ---------- Helpers ----------
def dist(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def landmark_to_pixel(lm, width, height):
    return int(lm.x * width), int(lm.y * height)

# ---------- Main loop ----------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    pinch = False
    thumb_tip = None
    index_tip = None

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]

        # Thumb tip = 4, Index tip = 8
        thumb_tip = landmark_to_pixel(hand_landmarks.landmark[4], w, h)
        index_tip = landmark_to_pixel(hand_landmarks.landmark[8], w, h)

        # Draw hand skeleton for feedback
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Detect pinch
        d = dist(thumb_tip, index_tip)
        pinch = d < PINCH_THRESHOLD

        # Show fingertip markers
        cv2.circle(frame, thumb_tip, 8, (255, 255, 255), -1)
        cv2.circle(frame, index_tip, 8, (255, 255, 255), -1)

        if pinch:
            # Draw at the index fingertip
            if prev_point is not None:
                cv2.line(canvas, prev_point, index_tip, current_color, BRUSH_THICKNESS)
            prev_point = index_tip
            cv2.circle(frame, index_tip, 12, current_color, -1)
        else:
            prev_point = None
    else:
        prev_point = None

    # Merge canvas and live feed
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    # UI text
    cv2.rectangle(frame, (10, 10), (460, 120), (0, 0, 0), -1)
    cv2.putText(frame, "AirCanvas", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(frame, "Pinch thumb + index to draw", (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
    cv2.putText(frame, f"Color: {current_color_key}   |   c = clear   |   q = quit", (25, 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, current_color, 2)

    # Small color palette
    x0 = 500
    for key, color in PALETTE.items():
        cv2.rectangle(frame, (x0, 20), (x0 + 35, 55), color, -1)
        if key == current_color_key:
            cv2.rectangle(frame, (x0 - 2, 18), (x0 + 37, 57), (255, 255, 255), 2)
        cv2.putText(frame, key, (x0 + 12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        x0 += 50

    cv2.imshow("AirCanvas", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("c"):
        canvas = np.zeros_like(frame)
        prev_point = None
    elif chr(key) in PALETTE:
        current_color_key = chr(key)
        current_color = PALETTE[current_color_key]

cap.release()
cv2.destroyAllWindows()
hands.close()