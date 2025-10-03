import cv2
import numpy as np

cap = cv2.VideoCapture(0)  # ou "video.mp4"

# Variables globales
lower = None
upper = None
roi_size = 40

def learn_color(frame):
    """Apprend la couleur dans la zone centrale et retourne les seuils HSV"""
    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2
    roi = frame[cy-roi_size:cy+roi_size, cx-roi_size:cx+roi_size]

    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    avg_hsv = cv2.mean(hsv_roi)[:3]
    h_val, s_val, v_val = avg_hsv

    h_tol, s_tol, v_tol = 20, 60, 60
    lower = np.array([
        max(0, h_val - h_tol),
        max(50, s_val - s_tol),
        max(50, v_val - v_tol)
    ], dtype=np.uint8)

    upper = np.array([
        min(179, h_val + h_tol),
        min(255, s_val + s_tol),
        min(255, v_val + v_tol)
    ], dtype=np.uint8)

    print("✅ Nouvelle couleur apprise")
    print("HSV moyen:", avg_hsv)
    print("Plage HSV:", lower, upper)

    return lower, upper

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2

    # Dessiner la zone de ROI
    cv2.rectangle(frame, (cx-roi_size, cy-roi_size), (cx+roi_size, cy+roi_size), (255, 0, 0), 2)

    if lower is not None and upper is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            (cx,cy), radius = cv2.minEnclosingCircle(c)
            if radius > 30:
                center = (int(cx), int(cy))
                radius = int(radius)
                cv2.circle(frame, center, radius, (255,0,255), 2)
                cv2.circle(frame, center, 5, (0,0,255), -1)
                # Draw a bounding rectangle
                x,y,w,h = cv2.boundingRect(c)
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            #(x, y), r = cv2.minEnclosingCircle(c)
            #
            #    cv2.circle(frame, (int(x), int(y)), int(r), (0, 255, 0), 2)
            #    cv2.circle(frame, (int(x), int(y)), 2, (0, 0, 255), -1)

        cv2.imshow("Mask", mask)

    cv2.imshow("Tracking", frame)

    key = cv2.waitKey(30) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('r'):  # réapprentissage
        lower, upper = learn_color(frame)

cap.release()
cv2.destroyAllWindows()
