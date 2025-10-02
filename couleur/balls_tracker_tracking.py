#!/usr/bin/env python

'''
Track a green ball using OpenCV.

    Copyright (C) 2015 Conan Zhao and Simon D. Levy

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as 
    published by the Free Software Foundation, either version 3 of the 
    License, or (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

 You should have received a copy of the GNU Lesser General Public License 
 along with this program.  If not, see <http://www.gnu.org/licenses/>.
'''

import cv2
import numpy as np
import argparse
import logging

WINDOW_NAME = 'BallTracker' 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def track(image, color, contouring_type):
    logger.info(f"Processing frame with color: {color}, contouring type: {contouring_type}")
    logger.info('Blurring the image to reduce noise')
    blur = cv2.GaussianBlur(image, (5,5),0)

    logger.info('Converting BGR image to HSV')
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    hsv_values = {"yellow" : {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
                    "blue"   : {"lower": np.array([100, 180, 100]), "upper": np.array([130,255,255])},
                    "green"  : {"lower": np.array([40, 100, 100]), "upper": np.array([80, 200, 200])},
                    "pink" : {"lower" : np.array([145, 80, 50]), "upper" : np.array([170, 255, 255])}}

    
    logger.info(f"Using color values for: {color}")
    mask = cv2.inRange(hsv, hsv_values[color]["lower"], hsv_values[color]["upper"])
    
    element = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    mask = cv2.erode(mask, element, iterations=1)
    mask = cv2.dilate(mask, element, iterations=2)
    mask = cv2.erode(mask, element, iterations=1)
    # Blurs to smoothen frame
    mask = cv2.GaussianBlur(mask, (9,9), 2)
    mask = cv2.medianBlur(mask, 5)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = []
    areas = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 300:
            areas.append(area)
            valid_contours.append(cnt)
    
    logger.info(f"Found {len(valid_contours)} valid contours")
    ctr = (-1, -1)
    
    if len(areas) > 0:
        if contouring_type == 'first':
            logger.info("Using 'first' contouring method")
            # Keep track of last center between frames
            if not hasattr(track, "last_center") or track.last_center is None or len(valid_contours) == 0:
                largest_contour = valid_contours[0]
                max_area = areas[0]
                (x, y), _ = cv2.minEnclosingCircle(largest_contour)
                track.last_center = (x, y)
            else:
                last_center = track.last_center
                min_dist = float('inf')
                closest_idx = 0
                for i, cnt in enumerate(valid_contours):
                    (x, y), _ = cv2.minEnclosingCircle(cnt)
                    dist = np.hypot(x - last_center[0], y - last_center[1])
                    if dist < min_dist:
                        min_dist = dist
                        closest_idx = i
                largest_contour = valid_contours[closest_idx]
                max_area = areas[closest_idx]
                (x, y), _ = cv2.minEnclosingCircle(largest_contour)
                track.last_center = (x, y)
        else:
            logger.info("Using 'largest' contouring method")
            max_area = max(areas)
            max_index = areas.index(max_area)
            largest_contour = valid_contours[max_index]
            logger.info(f"Largest contour area: {max_area}")
       
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius)
        ctr = center
        logger.info(f"Ball detected at position: {center}, radius: {radius}")
        cv2.circle(image, center, radius, (255,0,255), 2)
        cv2.circle(image, center, 5, (0,0,255), -1)

    cv2.imshow(WINDOW_NAME, image)

    if cv2.waitKey(1) & 0xFF == 27:
        logger.info("ESC key pressed, exiting")
        ctr = None
    return ctr

if __name__ == '__main__':
    logger.info("Starting ball tracking application")
    parser = argparse.ArgumentParser(description='Track a colored ball using the camera.')
    parser.add_argument('video', type=str, nargs='?', default='0', help='Webcam or vidéo')
    parser.add_argument('color', type=str, nargs='?', default='green', choices=['green', 'blue', 'pink', 'yellow'], help='Color to track')
    parser.add_argument('contouring_type', type=str, nargs='?', default='largest', choices=['largest', 'first'], help='What contouring method to use')
    args = parser.parse_args()

    video = args.video
    if video == '0':
        video = 0
        logger.info("Using webcam as video source")
    else:
        logger.info(f"Using video file as source: {video}")
    
    color = args.color
    logger.info(f"Tracking color: {color}")
    capture = cv2.VideoCapture(video)

    while True:
        okay, image = capture.read()
        if okay:
            if not track(image, color, args.contouring_type):
                logger.info("Tracking stopped")
                break
            if cv2.waitKey(1) & 0xFF == 27:
                logger.info("ESC key pressed, exiting")
                break
        else:
            logger.error('Capture failed')
            break

    logger.info("Cleaning up resources")
    capture.release()
    cv2.destroyAllWindows()
