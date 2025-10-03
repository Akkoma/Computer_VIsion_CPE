import argparse
import cv2
import numpy as np

# Classes (Remplacez-les par celles que vous voulez utiliser)
#CLASSES = [
#    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
#    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
#    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
#    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
#    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
#    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
#    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
#    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
#    'hair drier', 'toothbrush'
#]
CLASSES = ['bottle of water','carrot','chocolat','cupcake','tigre']
colors = np.random.uniform(0, 255, size=(len(CLASSES), 3))


def draw_bounding_box(img, class_id, confidence, x, y, x_plus_w, y_plus_h):
    """
    Draws bounding boxes on the input image based on the provided arguments.
    """
    label = f'{CLASSES[class_id]} ({confidence:.2f})'
    color = colors[class_id]
    cv2.rectangle(img, (x, y), (x_plus_w, y_plus_h), color, 2)
    cv2.putText(img, label, (x - 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)



def run_inference(model, input_image):
    """
    Run inference on a single image and draw bounding boxes.
    """
    original_image = input_image.copy()
    height, width = original_image.shape[:2]
    # Prepare a square image for inference
    length = max(height, width)
    image = np.zeros((length, length, 3), np.uint8)
    image[0:height, 0:width] = original_image
    # Preprocess the image and prepare blob for model
    blob = cv2.dnn.blobFromImage(image, scalefactor=1/255, size=(640, 640), swapRB=True)
    model.setInput(blob)
    # Set confidence threshold (default 0.25, can be changed via argument)
    confidence_threshold = getattr(model, 'confidence_threshold', 0.25)

    # Perform inference
    outputs = model.forward()
    # Reshape output
    outputs = np.array([cv2.transpose(outputs[0])])
    rows = outputs.shape[1]
    boxes = []
    scores = []
    class_ids = []
    # Iterate through output to collect bounding boxes, confidence scores, and class IDs
    for i in range(rows):
        class_scores = outputs[0][i][4:]
        max_score = max(class_scores)
        max_class_id = np.argmax(class_scores)
        if max_score >= 0.25:
            box = [
                outputs[0][i][0] - (0.5 * outputs[0][i][2]), 
                outputs[0][i][1] - (0.5 * outputs[0][i][3]), 
                outputs[0][i][2], outputs[0][i][3]
            ]
            boxes.append(box)
            scores.append(max_score)
            class_ids.append(max_class_id)
    # Apply Non-Maximum Suppression to keep only the best box per object
    indices = cv2.dnn.NMSBoxes(
        [ [float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxes ],
        scores,
        score_threshold=0.5,
        nms_threshold=0.45
    )
    # Draw only the best boxes
    if len(indices) > 0:
        for idx in indices:
            i = idx[0] if isinstance(idx, (list, tuple, np.ndarray)) else idx
            box = boxes[i]
            draw_bounding_box(
                original_image, class_ids[i], scores[i],
                round(box[0]), round(box[1]),
                round(box[0] + box[2]), round(box[1] + box[3])
            )
    return original_image

def main(onnx_model, input_image=None, use_webcam=False):
    """
    Main function to load ONNX model, perform inference, draw bounding boxes, and display the output image or webcam stream.
    """
    # Load the ONNX model
    model = cv2.dnn.readNetFromONNX(onnx_model)

    if use_webcam:
        # Webcam mode
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from webcam.")
                break
            result_img = run_inference(model, frame)
            cv2.imshow('Webcam Detection', result_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        # Image mode
        original_image = cv2.imread(input_image)
        if original_image is None:
            print(f"Error: Could not read image {input_image}")
            return
        result_img = run_inference(model, original_image)
        cv2.imshow('image', result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='model.onnx', help='Input your ONNX model.')
    parser.add_argument('--img', default='dog.jpg', help='Path to input image.')
    parser.add_argument('--webcam', action='store_true', help='Use webcam instead of image.')
    args = parser.parse_args()
    main(args.model, input_image=args.img, use_webcam=args.webcam)
