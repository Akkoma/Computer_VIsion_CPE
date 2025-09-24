import cv2

cap = cv2.VideoCapture(0)  # 0 = webcam, sinon mets ton fichier vidéo
ret, frame = cap.read()


while True:
    
    if not ret:
        break

    # Conversion en HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    

    reto, corners = cv2.findChessboardCorners(frame, (9,7), None)

    cv2.putText(frame, f"Z poly = {reto} m", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 128, 255), 2)
    cv2.imshow('img', gray)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()