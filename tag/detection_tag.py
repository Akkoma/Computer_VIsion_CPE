import cv2
import cv2.aruco as aruco

# Exemple avec ArUco
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
parameters =  cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, parameters)


cap = cv2.VideoCapture(0)
#dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
#parameters = aruco.DetectorParameters()

while True:
    ret, frame = cap.read()
    markerCorners, markerIds, rejectedCandidates = detector.detectMarkers(frame)
    #corners, ids, rejected = aruco.detectMarkers(frame, dictionary, parameters=parameters)
    
    if markerIds is not None:
        aruco.drawDetectedMarkers(frame, markerCorners, markerIds)
    
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
