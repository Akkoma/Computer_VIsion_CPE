import cv2
import sys
import logging
import time
import os
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Create output directory for face screenshots
output_dir = "face_detections"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    logging.info(f"Created output directory: {output_dir}")

# Get user supplied values
cascPath = sys.argv[1]
logging.info(f"Cascade path: {cascPath}")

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
    
    # If faces are detected, save individual face screenshots
    if len(faces) > 0:
        current_time = datetime.now()
        date_string = current_time.strftime("%Y%m%d_%H%M")
        
        for idx, (x, y, w, h) in enumerate(faces, 1):
            # Draw rectangle on the main frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract face ROI (Region of Interest)
            face_roi = frame[y:y+h, x:x+w]
            
            # Generate filename with date, time and face number
            filename = f"detection_{date_string}_{idx}.jpg"
            filepath = os.path.join(output_dir, filename)
            
            # Save the face screenshot
            cv2.imwrite(filepath, face_roi)
            logging.info(f"Saved face detection: {filename}")

    cv2.imshow('Face Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        logging.info("'q' pressed. Exiting loop.")
        break
cap.release()
cv2.destroyAllWindows()
logging.info("Released webcam and destroyed all windows.")