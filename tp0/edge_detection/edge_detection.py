import cv2
import numpy as np
 
# Load image in grayscale
img = cv2.imread('palet.webp', cv2.IMREAD_GRAYSCALE)
cv2.imshow("Starting image", img)
 
cv2.waitKey(5000)
cv2.destroyAllWindows()
 
# Apply Sobel operator
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
 
# Compute gradient magnitude
gradient_magnitude = cv2.magnitude(sobelx, sobely)
 
# Convert to uint8
gradient_magnitude = cv2.convertScaleAbs(gradient_magnitude)
 
# Display result
cv2.imshow("Sobel Edge Detection", gradient_magnitude)
 
cv2.waitKey(5000)
cv2.destroyAllWindows()

# Load image in grayscale
img = cv2.imread('palet.webp', cv2.IMREAD_GRAYSCALE)
 
# Apply Laplacian operator
laplacian = cv2.Laplacian(img, cv2.CV_64F)
 
# Convert to uint8
laplacian_abs = cv2.convertScaleAbs(laplacian)
 
# Display result
cv2.imshow("Laplacian Edge Detection", laplacian_abs)
 
cv2.waitKey(5000)
cv2.destroyAllWindows()

# Load image in grayscale
img = cv2.imread("palet.webp", cv2.IMREAD_GRAYSCALE)
 
# Apply Gaussian Blur to reduce noise
blur = cv2.GaussianBlur(img, (5, 5), 1.4)
 
# Apply Canny Edge Detector
edges = cv2.Canny(blur, threshold1=100, threshold2=200)
 
# Display result
cv2.imshow("Canny Edge Detection", edges)
 
cv2.waitKey(5000)
cv2.destroyAllWindows()