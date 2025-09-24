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

def track(image, color, tracked_ball):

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



    #mask = cv2.inRange(hsv, hsv_values[color]["lower"], hsv_values[color]["upper"])
    logging.info('Blurring the mask')
    #bmask = cv2.GaussianBlur(mask, (5,5),0)

    frameThreshold = cv2.inRange(hsv, hsv_values[color]["lower"], hsv_values[color]["upper"])
				
    element = cv2.getStructuringElement(cv2.MORPH_RECT,(1,1))
    frameThreshold = cv2.erode(frameThreshold,element, iterations=1)
    frameThreshold = cv2.dilate(frameThreshold,element, iterations=1)
    frameThreshold = cv2.erode(frameThreshold,element)
    
    # Blurs to smoothen frame
    frameThreshold = cv2.GaussianBlur(frameThreshold,(9,9),2,2)
    frameThreshold = cv2.medianBlur(frameThreshold,5)
    # Find Contours
    
    
    areas = [] # The areas of the contours
    showingCNTs = [] # Contours that are visible

    contours, hierarchy = cv2.findContours(frameThreshold,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

    ## Find Specific contours
    #for cnt in contours:
    #    area = cv2.contourArea(cnt)
    #    if area > 300:
    #        areas.append(area)
    #        showingCNTs.append(cnt)

    #tracked_ball = None  # (x, y, r)
    max_distance = 100   # pixels, threshold for "same ball"
    logging.info(f'{tracked_ball} tracking ball')
    candidates = []
    for cnt in contours:
        (x, y), r = cv2.minEnclosingCircle(cnt)
        if r > 10:  # ignore small noise
            candidates.append((int(x), int(y), int(r)))

    if tracked_ball is None:
        # Lock onto the first detected ball
        if candidates:
            tracked_ball = candidates[0]
    else:
        # Find the candidate closest to last known position
        (tx, ty, tr) = tracked_ball
        best = None
        best_dist = float("inf")

        for (x, y, r) in candidates:
            dist = np.hypot(tx - x, ty - y)
            if dist < best_dist:
                best_dist = dist
                best = (x, y, r)

        if best is not None and best_dist < max_distance:
            # Update tracked ball
            tracked_ball = best
        # else: keep the old position until a new one appears nearby

    # Draw tracked ball
    if tracked_ball is not None:
        (x, y, r) = tracked_ball
        cv2.circle(image, (x, y), r, (0, 255, 0), 2)
        cv2.circle(image, (x, y), 2, (0, 0, 255), -1)

        
    # if len(areas) > 0:
    #     if selector == "largest":
    #         m = max(areas)  # Find the largest area
    #         maxIndex = 0
    #         for i in range(0, len(areas)):
    #             if areas[i] == m:
    #                 maxIndex = i  # Index of the largest contour
    #         cnt = showingCNTs[maxIndex]  # Select the largest contour
    #     elif selector == "first":
    #         cnt = showingCNTs[0]  # Select the first contour found 


    
    

    # Highlight the Object Red
    #cv2.drawContours(image,[cnt],0,(0,0,255),-1)
    
    #if cnt ==  None:
    # (xc,yc), radius = cv2.minEnclosingCircle(cnt)
    # center = (int(xc), int(yc))
    # radius = int(radius)
    # cv2.circle(image, center, radius, (255,0,255), 2)
    # cv2.circle(image, center, 5, (0,0,255), -1)
    # # Draw a bounding rectangle
    # x,y,w,h = cv2.boundingRect(cnt)
    # cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)

        


    ctr = (-1,-1)

        #if centroid_x is not None and centroid_y is not None:
        #    ctr = (xc,yc)
        #    logging.info(f'Centroid found at: {ctr}')
        #    cv2.circle(image, ctr, radius, (0,0,125), -1)
        #else:
        #    logging.info('No centroid found')


    cv2.imshow(WINDOW_NAME, image)


    if cv2.waitKey(1) & 0xFF == 27:
        logging.info('ESC key pressed, exiting track function')
        ctr = None
    return ctr

# Test with input from camera
if __name__ == '__main__':

    video = sys.argv[1]
    color = sys.argv[2]
    #selector = sys.argv[3]
    logging.info('Starting video capture from ball.mp4')
    logging.info(f'Video source: {video}')
    capture = cv2.VideoCapture(video)
    tracked_ball = None  # (x, y, r)

    
    while True:
        logging.info('Capturing frame')
        okay, image = capture.read()
        if okay:
            logging.info('Frame captured successfully')
            if not track(image,color,tracked_ball):
                logging.info('Track function returned None or ESC pressed, breaking loop')
                break
            if cv2.waitKey(1) & 0xFF == 27:
                logging.info('ESC key pressed in main loop, breaking loop')
                break
        else:
            logging.info('Capture failed')
            break

