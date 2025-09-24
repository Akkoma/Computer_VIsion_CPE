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

def track(image, color):

    '''Accepts BGR image as Numpy array
       Returns: (x,y) coordinates of centroid if found
                (-1,-1) if no centroid was found
                None if user hit ESC
    '''


    logging.info('Blurring the image to reduce noise')
    blur = cv2.GaussianBlur(image, (5,5),0)

    logging.info('Converting BGR image to HSV')
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # define range of blue color in HSV
    #lower_blue = np.array([336,7,98])
    #upper_blue = np.array([336,95,85])
    ## Threshold the HSV image to get only blue colors
    #mask = cv2.inRange(hsv, lower_blue, upper_blue)

    hsv_values = {"yellow" : {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
                    "blue"   : {"lower": np.array([100, 180, 100]), "upper": np.array([130,255,255])},
                    "green"  : {"lower": np.array([40, 130, 100]), "upper": np.array([80, 200, 200])},
                    "pink" : {"lower" : np.array([145, 50, 50]), "upper" : np.array([170, 255, 255])}}


    #logging.info('Thresholding the HSV image for green colors')
    #lower = np.array([20, 100, 100])
    #upper = np.array([30, 255, 255])


    print(hsv_values[color]["lower"])

    mask = cv2.inRange(hsv, hsv_values[color]["lower"], hsv_values[color]["upper"])
    logging.info('Blurring the mask')
    bmask = cv2.GaussianBlur(mask, (5,5),0)


    logging.info('Calculating moments to find centroid')
    moments = cv2.moments(bmask)
    m00 = moments['m00']
    centroid_x, centroid_y = None, None
    if m00 != 0:
        centroid_x = int(moments['m10']/m00)
        centroid_y = int(moments['m01']/m00)


    ctr = (-1,-1)

    if centroid_x is not None and centroid_y is not None:
        ctr = (centroid_x, centroid_y)
        logging.info(f'Centroid found at: {ctr}')
        cv2.circle(image, ctr, 10, (0,0,125), -1)
    else:
        logging.info('No centroid found')


    cv2.imshow(WINDOW_NAME, image)


    if cv2.waitKey(1) & 0xFF == 27:
        logging.info('ESC key pressed, exiting track function')
        ctr = None
    return ctr

# Test with input from camera
if __name__ == '__main__':

    OPENCV_VIDEOIO_DEBUG=1
    video = sys.argv[1]
    color = sys.argv[2]
    logging.info('Starting video capture from ball.mp4')
    logging.info(f'Video source: {video}')
    capture = cv2.VideoCapture(video)
    
    while True:
        logging.info('Capturing frame')
        okay, image = capture.read()
        if okay:
            logging.info('Frame captured successfully')
            if not track(image,color):
                logging.info('Track function returned None or ESC pressed, breaking loop')
                break
            if cv2.waitKey(1) & 0xFF == 27:
                logging.info('ESC key pressed in main loop, breaking loop')
                break
        else:
            logging.info('Capture failed')
            break

