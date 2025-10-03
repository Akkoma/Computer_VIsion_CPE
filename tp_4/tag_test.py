import cv2 as cv
#from cv2 import aruco
import argparse
import sys
import os.path
import numpy as np
import logging  # Ajout du module logging

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)

parser = argparse.ArgumentParser(description='Augmented Reality using Aruco markers in OpenCV')
parser.add_argument('--image', help='Path to image file.')
parser.add_argument('--video', help='Path to video file.')
args = parser.parse_args()

im_src = cv.imread("../tag_image/robot.jpeg")

if (args.image):
    # Open the image file
    if not os.path.isfile(args.image):
        logging.error(f"Input image file {args.image} doesn't exist")
        sys.exit(1)
    cap = cv.VideoCapture(args.image)
elif (args.video):
    # Open the video file
    if not os.path.isfile(args.video):
        logging.error(f"Input video file {args.video} doesn't exist")
        sys.exit(1)
    cap = cv.VideoCapture(args.video)
    logging.info(f"Processing video: {args.video}")
else:
    # Webcam input
    cap = cv.VideoCapture(0)
    logging.info("Using webcam as input.")


while True:
    # get frame from the video
    ret, frame = cap.read()
    # Stop the program if reached end of video
    if not ret:
        logging.info("Done processing !!!")
        cv.waitKey(3000)
        break

    #Load the dictionary that was used to generate the markers.
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    
    # Initialize the detector parameters using default values
    parameters =  cv.aruco.DetectorParameters()
    
    detector = cv.aruco.ArucoDetector(dictionary, parameters)
    
    # Detect the markers in the image
    try:
        markerCorners, markerIds, rejectedCandidates = detector.detectMarkers(frame)
        cv.aruco.drawDetectedMarkers(frame, markerCorners, markerIds)

        logging.info(f"Marker detection results: {markerIds}")
        if markerIds is not None:
            logging.info(f"Detected {len(markerIds)} marker(s): {markerIds.flatten().tolist()}")
            for corners in markerCorners:
                corners = corners.astype(int).reshape(-1, 2)
                cv.polylines(frame, [corners], isClosed=True, color=(0, 255, 0), thickness=2)
        else:
            logging.debug("No markers detected in this frame.")

        # On stocke les coins des marqueurs spécifiques
        marker_positions = {}

        if markerIds is not None:
            for idx, marker_id in enumerate(markerIds.flatten()):
                if marker_id == 1:
                    # On prend le coin supérieur gauche de chaque marker (ou moyenne des 4 coins)
                    corners = markerCorners[idx].reshape(4, 2)
                    top_left = corners[0]  # par convention, 0 = coin supérieur gauche
                    marker_positions[marker_id] = top_left
                elif marker_id == 4:
                    # On prend le coin supérieur gauche de chaque marker (ou moyenne des 4 coins)
                    corners = markerCorners[idx].reshape(4, 2)
                    top_right = corners[1]  # par convention, 1 = coin supérieur droit
                    marker_positions[marker_id] = top_right
                elif marker_id == 9:
                    # On prend le coin inférieur droit de chaque marker (ou moyenne des 4 coins)
                    corners = markerCorners[idx].reshape(4, 2)
                    bottom_right = corners[3]  # par convention, 3 = coin inférieur droit
                    marker_positions[marker_id] = bottom_right
                elif marker_id == 12:
                    # On prend le coin inférieur gauche de chaque marker (ou moyenne des 4 coins)
                    corners = markerCorners[idx].reshape(4, 2)
                    bottom_left = corners[2]  # par convention, 4 = coin inférieur gauche
                    marker_positions[marker_id] = bottom_left

        # Vérifie qu'on a bien les 4 marqueurs
        if len(marker_positions) == 4:
            # On définit l'ordre des coins de destination pour l'image source
            dst_pts = np.array([
                marker_positions[1],  # coin supérieur gauche
                marker_positions[4],  # coin supérieur droit
                marker_positions[12],  # coin inférieur droit
                marker_positions[9]  # coin inférieur gauche
            ], dtype=np.float32)

            # Source points = coins de l'image
            h, w = im_src.shape[:2]
            src_pts = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)

            # Calcul de la transformation perspective
            M = cv.getPerspectiveTransform(src_pts, dst_pts)

            # Warp l'image source pour qu'elle colle aux 4 markers
            warped = cv.warpPerspective(im_src, M, (frame.shape[1], frame.shape[0]))
            cv.imshow("AR",warped)
            # Crée un masque pour ne remplacer que la zone de l'image
            mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
            cv.fillConvexPoly(mask, dst_pts.astype(int), 255)
            mask_inv = cv.bitwise_not(mask)

            # Masque le background
            frame_bg = cv.bitwise_and(frame, frame, mask=mask_inv)
            warped_fg = cv.bitwise_and(warped, warped, mask=mask)

            # Fusion finale
            frame[:] = cv.add(frame_bg, warped_fg)
    except Exception as e:
        logging.error(f"Error during marker detection or image insertion: {e}")

    cv.imshow("AR using Aruco markers",frame)
    key = cv.waitKey(30) & 0xFF
    if key == 27:  # ESC
        break

cap.release()
cv.destroyAllWindows()
