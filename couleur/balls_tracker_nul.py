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
import sys
import logging
# For OpenCV2 image display
WINDOW_NAME = 'GreenBallTracker' 

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# For OpenCV2 image display
WINDOW_NAME = 'GreenBallTracker' 

def track(image, color, selector):

    '''Accepts BGR image as Numpy array
       Returns: (x,y) coordinates of centroid if found
                (-1,-1) if no centroid was found
                None if user hit ESC
    '''


    logging.info('Blurring the image to reduce noise')
    blur = cv2.GaussianBlur(image, (5,5),0)

    logging.info('Converting BGR image to HSV')
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    hsv_values = {"yellow" : {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
                    "blue"   : {"lower": np.array([100, 180, 100]), "upper": np.array([130,255,255])},
                    "green"  : {"lower": np.array([40, 100, 100]), "upper": np.array([80, 200, 200])},
                    "pink" : {"lower" : np.array([145, 80, 50]), "upper" : np.array([170, 255, 255])}}


    mask = cv2.inRange(hsv, hsv_values[color]["lower"], hsv_values[color]["upper"])
				
    element = cv2.getStructuringElement(cv2.MORPH_RECT,(1,1))
    mask = cv2.erode(mask,element, iterations=1)
    mask = cv2.dilate(mask,element, iterations=1)
    mask = cv2.erode(mask,element)
    
    # Blurs to smoothen frame
    mask = cv2.GaussianBlur(mask,(9,9),2,2)
    mask = cv2.medianBlur(mask,5)
    # Find Contours
    
    
    areas = [] # The areas of the contours
    showingCNTs = [] # Contours that are visible

    logging.info('Selecting contours based on selector: {}'.format(selector))
    contours, hierarchy = cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

    # Find Specific contours
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 300:
            areas.append(area)
            showingCNTs.append(cnt)

    #cnt = None
    if len(areas) > 0:
        if selector == 'first':
            # Keep track of last center between frames
            if not hasattr(track, "last_center") or track.last_center is None or len(showingCNTs) == 0:
                cnt = showingCNTs[0]
                (x, y), _ = cv2.minEnclosingCircle(cnt)
                track.last_center = (x, y)
            else:
                last_center = track.last_center
                min_dist = float('inf')
                closest_idx = 0
                for i, cnt in enumerate(showingCNTs):
                    (x, y), _ = cv2.minEnclosingCircle(cnt)
                    dist = np.hypot(x - last_center[0], y - last_center[1])
                    if dist < min_dist:
                        min_dist = dist
                        closest_idx = i
                cnt = showingCNTs[closest_idx]
                (x, y), _ = cv2.minEnclosingCircle(cnt)
                track.last_center = (x, y)
        else:
            m = max(areas)  # Find the largest area
            maxIndex = 0
            for i in range(0, len(areas)):
                if areas[i] == m:
                    maxIndex = i  # Index of the largest contour
            cnt = showingCNTs[maxIndex]  # Select the largest contour

        (xc,yc), radius = cv2.minEnclosingCircle(cnt)
        center = (int(xc), int(yc))
        radius = int(radius)
        cv2.circle(image, center, radius, (255,0,255), 2)
        cv2.circle(image, center, 5, (0,0,255), -1)
        # Draw a bounding rectangle
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)    


    ctr = (-1,-1)

    cv2.imshow(WINDOW_NAME, image)

    if cv2.waitKey(1) & 0xFF == 27:
        logging.info('ESC key pressed, exiting track function')
        ctr = None
    return ctr

# Test with input from camera
if __name__ == '__main__':

    video = sys.argv[1]
    color = sys.argv[2]
    selector = sys.argv[3]
    logging.info('Starting video capture from ball.mp4')
    logging.info(f'Video source: {video}')
    #capture = cv2.VideoCapture(video)

    capture = cv2.VideoCapture(0)
    
    while True:
        logging.info('Capturing frame')
        okay, image = capture.read()
        if okay:
            logging.info('Frame captured successfully')
            if not track(image,color,selector):
                logging.info('Track function returned None or ESC pressed, breaking loop')
                break
            if cv2.waitKey(1) & 0xFF == 27:
                logging.info('ESC key pressed in main loop, breaking loop')
                break
        else:
            logging.info('Capture failed')
            break

    capture.release()
    cv2.destroyAllWindows()