

import cv2
import numpy as np
import sys
import argparse
import json

# Load the YOLOv3 model with OpenCV
net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")

# Load the COCO class labels

parser = argparse.ArgumentParser(description='YOLO COCO')
parser.add_argument('--classes', type=str, default=None, help='Liste des classes à afficher, séparées par des virgules (ex: person,dog)')
parser.add_argument('--webcam', action='store_true', help='Utiliser la webcam au lieu d\'une image')
parser.add_argument('--image', type=str, default="eagle.jpg", help='Chemin de l\'image à analyser')
parser.add_argument('--json_output', type=str, default=None, help='Chemin du fichier JSON de sortie pour les résultats')
parser.add_argument('--bbox_dir', type=str, default=None, help='Dossier où sauvegarder les crops des bounding boxes (JPEG)')
parser.add_argument('--mosaic_output', type=str, default=None, help='Chemin du fichier JPEG de la mosaïque à générer à partir des crops')
args = parser.parse_args()

# Chargement des labels COCO
with open("coco.names", "r") as f:
    classes_list = f.read().strip().split("\n")

# Filtrage des classes si demandé
if args.classes:
    wanted_class = [c.strip() for c in args.classes.split(",") if c.strip() in classes_list]
    classes = wanted_class
else:
    classes = classes_list


# Fonction de détection sur une image
import os
def detect_and_display(image, source_name=None, json_results=None, bbox_dir=None, bbox_counter=None, bbox_paths=None):
    height, width = image.shape[:2]
    # Prétraitement de l'image
    blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    layer_names = net.getUnconnectedOutLayersNames()
    outs = net.forward(layer_names)

    class_ids = []
    confidences = []
    boxes = []
    conf_threshold = 0.2
    detections = []  # Pour le JSON

    # Parcours des détections
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            # On ne garde que les classes voulues
            if confidence > conf_threshold and classes_list[class_id] in classes:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                class_ids.append(class_id)
                confidences.append(float(confidence))
                boxes.append([x, y, w, h])

    # Suppression des doublons (NMS)
    nms_threshold = 0.4
    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

    # Affichage des résultats et collecte pour JSON
    for i in indices:
        if isinstance(i, (list, tuple, np.ndarray)):
            i = i[0]
        x, y, w, h = boxes[i]
        label = str(classes_list[class_ids[i]])
        confidence = confidences[i]
        color = (0, 255, 0)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.putText(image, f"{label} {confidence:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        # Ajout au JSON
        if json_results is not None:
            detections.append({
                "class": label,
                "confidence": float(confidence),
                "bbox": [int(x), int(y), int(w), int(h)]
            })
        # Sauvegarde du crop de la bounding box si demandé
        if bbox_dir is not None and bbox_counter is not None and bbox_paths is not None:
            crop = image[max(0, y):max(0, y)+h, max(0, x):max(0, x)+w]
            if crop.size > 0:
                bbox_filename = f"bbox_{bbox_counter[0]:06d}_{label}.jpg"
                bbox_path = os.path.join(bbox_dir, bbox_filename)
                cv2.imwrite(bbox_path, crop)
                bbox_paths.append(bbox_path)
                bbox_counter[0] += 1
    cv2.imshow("Object Detection", image)
    # Ajout au JSON global
    if json_results is not None and source_name is not None:
        json_results.append({
            "source": source_name,
            "detections": detections
        })

# Mode webcam ou image


# --- JSON results container ---
json_results = [] if args.json_output else None

# --- Bounding box crops ---
bbox_dir = args.bbox_dir
bbox_counter = [0] if bbox_dir else None  # Use list for mutability
bbox_paths = [] if bbox_dir else None
if bbox_dir:
    os.makedirs(bbox_dir, exist_ok=True)


if args.webcam:
    # --- Mode webcam ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erreur: Impossible d'ouvrir la webcam.")
        sys.exit(1)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erreur lors de la lecture de la frame webcam.")
            break
        # Ajout du nom de la source (webcam + numéro de frame)
        detect_and_display(frame, source_name=f"webcam_frame_{frame_idx}", json_results=json_results, bbox_dir=bbox_dir, bbox_counter=bbox_counter, bbox_paths=bbox_paths)
        frame_idx += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    # Sauvegarde du JSON si demandé
    if args.json_output:
        with open(args.json_output, 'w') as jf:
            json.dump(json_results, jf, indent=2)
else:
    # --- Mode image ---
    image = cv2.imread(args.image)
    if image is None:
        print(f"Erreur: Impossible de charger l'image {args.image}")
        sys.exit(1)
    detect_and_display(image, source_name=args.image, json_results=json_results, bbox_dir=bbox_dir, bbox_counter=bbox_counter, bbox_paths=bbox_paths)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    # Sauvegarde du JSON si demandé
    if args.json_output:
        with open(args.json_output, 'w') as jf:
            json.dump(json_results, jf, indent=2)

# --- Génération de la mosaïque à partir des crops ---
if args.mosaic_output and bbox_paths and len(bbox_paths) > 0:
    import math
    from PIL import Image
    # Charger tous les crops
    crops = [Image.open(p) for p in bbox_paths if os.path.exists(p)]
    if crops:
        # Déterminer la taille de la mosaïque (carré ou rectangulaire)
        n = len(crops)
        grid_cols = math.ceil(math.sqrt(n))
        grid_rows = math.ceil(n / grid_cols)
        # Redimensionner tous les crops à la même taille (min de tous)
        min_w = min(im.width for im in crops)
        min_h = min(im.height for im in crops)
        crops = [im.resize((min_w, min_h)) for im in crops]
        # Créer l'image mosaïque
        mosaic = Image.new('RGB', (grid_cols * min_w, grid_rows * min_h), color=(255,255,255))
        for idx, crop in enumerate(crops):
            row = idx // grid_cols
            col = idx % grid_cols
            mosaic.paste(crop, (col * min_w, row * min_h))
        mosaic.save(args.mosaic_output)
        print(f"Mosaïque sauvegardée dans {args.mosaic_output}")

# ---
# Utilisation :
#   python test_opencv_dnn_yolo_coco.py --classes person,dog --image horses.jpg
#   python test_opencv_dnn_yolo_coco.py --webcam --classes person
# Appuyez sur 'q' pour quitter le mode webcam.

