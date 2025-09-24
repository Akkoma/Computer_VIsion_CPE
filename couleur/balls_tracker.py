import cv2
import numpy as np
import argparse

WINDOW_NAME = 'GreenBallTracker' 

def track(image, color, contouring_type):
    blur = cv2.GaussianBlur(image, (5,5),0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    color_ranges = {
        "green": (np.array([40,70,70]), np.array([80,200,200])),
        "blue": (np.array([100,180,100]), np.array([140,255,255])),
        "pink": (np.array([14,100,50]), np.array([170,255,255])),
        "yellow": (np.array([20,100,100]), np.array([30,255,255]))
    }

    chosen_color = color.lower() if color and color.lower() in color_ranges else "green"
    lower_color, upper_color = color_ranges.get(chosen_color, color_ranges["green"])

    mask = cv2.inRange(hsv, lower_color, upper_color)
    element = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    mask = cv2.erode(mask, element, iterations=1)
    mask = cv2.dilate(mask, element, iterations=2)
    mask = cv2.erode(mask, element, iterations=1)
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
    ctr = (-1, -1)
    
    if len(areas) > 0:
        if contouring_type == 'first':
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
            max_area = max(areas)
            max_index = areas.index(max_area)
            largest_contour = valid_contours[max_index]
       
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius)
        ctr = center
        x_rect, y_rect, w, h = cv2.boundingRect(largest_contour)

    
        cv2.rectangle(image, (x_rect, y_rect), (x_rect + w, y_rect + h), (0, 255, 0), 2)
        cv2.circle(image, center, radius, (255, 0, 255), 2)
        cv2.circle(image, center, 5, (0, 0, 255), -1)
        #cv2.putText(image, f"Area: {int(max_area)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        #cv2.putText(image, f"Center: ({center[0]}, {center[1]})", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        #cv2.putText(image, f"Color: {chosen_color.upper()}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW_NAME, image)
    if cv2.waitKey(1) & 0xFF == 27:
        ctr = None
    return ctr

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Track a colored ball using the camera.')
    parser.add_argument('color', type=str, nargs='?', default='green', choices=['green', 'blue', 'pink', 'yellow'], help='Color to track')
    parser.add_argument('contouring_type', type=str, nargs='?', default='largest', choices=['largest', 'first'], help='What contouring method to use')
    args = parser.parse_args()

    color = args.color
    capture = cv2.VideoCapture(0)  # Use camera (device 0)

    while True:
        okay, image = capture.read()
        if okay:
            if not track(image, color, args.contouring_type):
                break
            if cv2.waitKey(1) & 0xFF == 27:
                break
        else:
            print('Capture failed')
            break

    capture.release()
    cv2.destroyAllWindows()
