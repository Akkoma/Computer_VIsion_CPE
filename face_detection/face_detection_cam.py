
import cv2
import sys
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Get user supplied values
cascPath = sys.argv[1]
logging.info(f"Cascade path: {cascPath}")

# https://www.geeksforgeeks.org/python/face-detection-using-python-and-opencv-with-webcam/

# Create the haar cascade
faceCascade = cv2.CascadeClassifier(cascPath)
if faceCascade.empty():
    logging.error("Failed to load cascade classifier.")
    sys.exit(1)
else:
    logging.info("Cascade classifier loaded successfully.")



logging.info("Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    logging.error("Error: Could not open webcam.")
    exit()
else:
    logging.info("Webcam opened successfully.")

frame_count = 0
while True:
    ret, frame = cap.read()
    frame_count += 1
    if not ret:
        logging.error("Error: Could not read frame from webcam.")
        break

    logging.info(f"Processing frame {frame_count}")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    logging.info(f"Detected {len(faces)} face(s) in frame {frame_count}")
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow('Face Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        logging.info("'q' pressed. Exiting loop.")
        break
cap.release()
cv2.destroyAllWindows()
logging.info("Released webcam and destroyed all windows.")