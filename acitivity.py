import cv2
import numpy as np
import pyautogui
import time
SCROLL_SPEED = 300
SCROLL_DELAY = 1
CAM_WIDTH, CAM_HEIGHT = 640, 480
last_scroll = 0
p_time = 0
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

print("Gesture Scroll Control Active")
print("Open palm: Scroll Up")
print("Fist: Scroll Down")
print("Press 'q' to exit")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    roi = frame.copy()
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=4)
    mask = cv2.GaussianBlur(mask, (5, 5), 100)
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )
    gesture = "none"
    hand_label = "Unknown"
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) > 5000:
            hull = cv2.convexHull(contour, returnPoints=False)
            defects_count = 0
            if hull is not None and len(hull) > 3:
                defects = cv2.convexityDefects(contour, hull)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = tuple(contour[s][0])
                        end = tuple(contour[e][0])
                        far = tuple(contour[f][0])
                        a = np.linalg.norm(np.array(end) - np.array(start))
                        b = np.linalg.norm(np.array(far) - np.array(start))
                        c = np.linalg.norm(np.array(end) - np.array(far))
                        angle = np.arccos(
                            (b**2 + c**2 - a**2) /
                            (2 * b * c + 1e-10)
                        )
                        if angle <= np.pi / 2:
                            defects_count += 1
                            cv2.circle(frame, far, 5, (0, 0, 255), -1)
            if defects_count >= 4:
                gesture = "scroll_up"
            elif defects_count == 0:
                gesture = "scroll_down"

            if (time.time() - last_scroll) > SCROLL_DELAY:
                if gesture == "scroll_up":
                    pyautogui.scroll(SCROLL_SPEED)
                    last_scroll = time.time()

                elif gesture == "scroll_down":
                    pyautogui.scroll(-SCROLL_SPEED)
                    last_scroll = time.time()

            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

    current_time = time.time()
    fps = 1 / (current_time - p_time) if p_time else 0
    p_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)} | Hand: {hand_label} | Gesture: {gesture}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.imshow("Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()