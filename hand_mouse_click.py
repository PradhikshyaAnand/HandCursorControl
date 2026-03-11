import cv2
import mediapipe as mp
import pyautogui
import math
import time

# Screen size
screen_w, screen_h = pyautogui.size()

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Cursor smoothing
smoothening = 5
prev_x, prev_y = 0, 0

# Drag state
dragging = False

# Click cooldown
last_click = 0
click_delay = 0.4


def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])


while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape

            landmarks = []

            for id, lm in enumerate(hand.landmark):
                cx, cy = int(lm.x*w), int(lm.y*h)
                landmarks.append((cx, cy))

            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            thumb_tip = landmarks[4]

            # Convert to screen coordinates
            screen_x = screen_w * index_tip[0] / w
            screen_y = screen_h * index_tip[1] / h

            # Cursor smoothing
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)

            prev_x, prev_y = curr_x, curr_y

            # Distances
            d_thumb_index = distance(thumb_tip, index_tip)
            d_thumb_middle = distance(thumb_tip, middle_tip)

            current_time = time.time()

            # LEFT CLICK (thumb + index pinch)
            if d_thumb_index < 30 and (current_time - last_click) > click_delay and not dragging:
                pyautogui.click()
                last_click = current_time

            # RIGHT CLICK (thumb + middle pinch)
            if d_thumb_middle < 30 and (current_time - last_click) > click_delay:
                pyautogui.rightClick()
                last_click = current_time

            # DRAG (hold thumb + index)
            if d_thumb_index < 25 and not dragging:
                pyautogui.mouseDown()
                dragging = True

            # DROP (release thumb + index)
            if d_thumb_index > 40 and dragging:
                pyautogui.mouseUp()
                dragging = False

    cv2.imshow("Hand Mouse Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()