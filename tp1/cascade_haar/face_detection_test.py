
import cv2
import sys
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# Get user supplied values
imagePath = sys.argv[1]
cascPath = sys.argv[2]
logging.info(f"Image path: {imagePath}")
logging.info(f"Cascade path: {cascPath}")



# Create the haar cascade
faceCascade = cv2.CascadeClassifier(cascPath)
if faceCascade.empty():
    logging.error("Failed to load cascade classifier.")
    sys.exit(1)
else:
    logging.info("Cascade classifier loaded successfully.")



# Read the image
image = cv2.imread(imagePath)
if image is None:
    logging.error(f"Failed to read image: {imagePath}")
    sys.exit(1)
else:
    logging.info("Image loaded successfully.")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)



# Detect faces in the image
logging.info("Detecting faces...")
st = time.time()
faces = faceCascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30),
)
et = time.time()
logging.info(f"Found {len(faces)} faces in {et -st} seconds.")
i = 0
# Draw a rectangle around the faces
for (x, y, w, h) in faces:
    i += 1
    logging.info(f"Drawing rectangle for face {i}: x={x}, y={y}, w={w}, h={h}")
    cv2.rectangle(image, (x, y), (x+w, y+h), (27*i%256, 255-27*i%256, 27*i%256), 2)


cv2.namedWindow("Faces found", cv2.WINDOW_NORMAL)
cv2.imshow("Faces found", image)
cv2.waitKey(0)


