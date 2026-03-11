import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker, HandLandmarkerOptions
import cv2

# Screen size
screen_width, screen_height = pyautogui.size()

# Create hand landmarker
options = HandLandmarkerOptions(
    model_asset_path=hand_landmarker.HandLandmarkerOptions.DEFAULT_MODEL,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(options)

# Open camera using OpenCV only for display
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Cannot open camera. Please check permissions.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame
    frame = cv2.flip(frame, 1)

    # Run hand landmark detection
    mp_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detection_result = landmarker.detect(mp_frame)

    if detection_result.hand_landmarks:
        hand = detection_result.hand_landmarks[0]

        # Index finger tip landmark
        index_tip = hand[8]  # landmark 8
        x_norm = index_tip.x
        y_norm = index_tip.y

        cursor_x = int(x_norm * screen_width)
        cursor_y = int(y_norm * screen_height)
        pyautogui.moveTo(cursor_x, cursor_y)

        # Draw landmarks
        for landmark in hand:
            cx, cy = int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0])
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    cv2.imshow("Hand Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
