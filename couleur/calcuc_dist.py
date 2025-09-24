import cv2
import numpy as np

# === Fonctions issues de ton interpolation ===
def Z_lin(s):
    """Distance estimée avec interpolation linéaire"""
    return -0.010424 * s + 1.342580

def Z_poly(s):
    """Distance estimée avec interpolation quadratique"""
    return 1.8936e-04 * s**2 - 3.4191e-02 * s + 1.747239


# === Paramètres pour détection couleur (exemple balle rouge) ===
lower = np.array([145, 80, 50])    # à ajuster selon ta balle
upper = np.array([170, 255, 255])  # à ajuster selon ta balle

cap = cv2.VideoCapture(0)  # 0 = webcam, sinon mets ton fichier vidéo

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Conversion en HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)

    # Détection des contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(c)
        reto, corners = cv2.findChessboardCorners(frame, (9,7), None)
        if radius > 5:  # éviter le bruit
            s = 2 * radius  # diamètre apparent en px

            # Estimations de distance
            Z1 = Z_lin(s)
            Z2 = Z_poly(s)

            # Dessin sur l'image
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
            cv2.putText(frame, f"s = {s:.1f}px", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, f"Z lin = {Z1:.2f} m", (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Z poly = {reto} m", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 128, 255), 2)

    cv2.imshow("Mask", mask)
    cv2.imshow("Distance estimation", frame)

    if cv2.waitKey(30) & 0xFF == 27:  # ESC pour quitter
        break

cap.release()
cv2.destroyAllWindows()
