import cv2
import mediapipe as mp
import pyautogui

# Screen size
screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # index finger tip landmark
            index_tip = hand.landmark[8]

            x = int(index_tip.x * frame_w)
            y = int(index_tip.y * frame_h)

            # convert to screen coordinates
            screen_x = screen_w * index_tip.x
            screen_y = screen_h * index_tip.y

            pyautogui.moveTo(screen_x, screen_y)

            cv2.circle(frame, (x, y), 10, (0,255,0), -1)

    cv2.imshow("Hand Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()