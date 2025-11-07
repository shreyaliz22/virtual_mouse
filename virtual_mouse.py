import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initialize
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
screen_w, screen_h = pyautogui.size()

# Smooth movement settings
smoothening = 6
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

# Initialize hand tracking
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
cap = cv2.VideoCapture(0)

while True:
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    h, w, _ = image.shape
    rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_img)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            index_x, index_y = int(lm[8].x * w), int(lm[8].y * h)
            middle_x, middle_y = int(lm[12].x * w), int(lm[12].y * h)
            thumb_x, thumb_y = int(lm[4].x * w), int(lm[4].y * h)

            # Map coordinates to screen size
            screen_x = np.interp(index_x, (100, w - 100), (0, screen_w))
            screen_y = np.interp(index_y, (100, h - 100), (0, screen_h))

            # Smooth cursor movement
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Measure distances
            thumb_dist = np.hypot(index_x - thumb_x, index_y - thumb_y)
            mid_dist = np.hypot(index_x - middle_x, index_y - middle_y)

            # Left Click (Thumb + Index close)
            if thumb_dist < 30:
                pyautogui.click()
                cv2.putText(image, "Left Click", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Scroll Up (Index + Middle close)
            elif mid_dist < 30:
                pyautogui.scroll(40)
                cv2.putText(image, "Scrolling Up", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Scroll Down (Middle higher than Index)
            elif middle_y < index_y - 30:
                pyautogui.scroll(-40)
                cv2.putText(image, "Scrolling Down", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Draw hand landmarks
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Virtual Mouse (Click + Scroll)", image)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
