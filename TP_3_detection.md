# G5_DEGIRONDE_ALIX  

## Partie 1 : Prise en main de YOLO dans le module DNN d'OpenCV  

### Question 1.1 — Les classes  
Les classes reconnues par le réseau sont contenues dans le fichier `coco.names`.  
Exemple :  

- dog  
- person  
- cell phone  
- mouse  
- etc.  

---

### Question 1.2 — Les deux seuils : `conf_threshold` et `nms_threshold`  
Dans le fichier `webcam_opencv_dnn_yolo_coco.py`, on retrouve deux seuils importants :  

- **Confidence threshold** : seuil minimal de confiance pour accepter une détection.  
  Exemple : si YOLO détecte une “carotte” avec 40% de confiance, et que le seuil est à 0.5 (50%), cette détection sera ignorée.  

- **Non-Maximum Suppression (NMS) threshold** : intervient après. Si plusieurs boîtes se chevauchent sur le même objet, l’algorithme conserve uniquement la boîte la plus confiante et supprime les autres lorsque leur **IoU (Intersection over Union)** dépasse le seuil défini.  

---

### Question 1.3 — Fichiers principaux du modèle YOLO  
On retrouve deux fichiers essentiels (pour la version *tiny*, mais valable aussi pour la version standard) :  

- **`yolov3-tiny.cfg`** : fichier texte qui définit l’architecture du réseau (couches, filtres, taille d’entrée, etc.).  
- **`yolov3-tiny.weights`** : fichier binaire contenant les poids appris lors de l'entraînement, c’est-à-dire la “mémoire” du réseau.  

---

### Question 1.4 — Réseau utilisé  
YOLOv3 utilise **Darknet-53** : un réseau convolutif de 53 couches (avec connexions résiduelles).  
La version **YOLOv3-Tiny** est fortement simplifiée, avec seulement **13 couches convolutives**, ce qui la rend plus rapide mais moins précise.  

---

### Question 1.5 — Architecture de YOLOv3 et YOLOv3-Tiny  

- **YOLOv3** : basé sur Darknet-53 (53 couches convolutives avec connexions résiduelles). Détection à **3 échelles** (13×13, 26×26, 52×52). Très précis mais coûteux en calcul.  
- **YOLOv3-Tiny** : version allégée avec **13 couches convolutives** et détection à **2 échelles** (13×13, 26×26). Moins précis mais rapide, adapté aux systèmes embarqués.  

**Couches principales :**  
- Convolution + BatchNorm + Leaky ReLU : extraction de caractéristiques  
- Pooling / Stride : réduction de dimension  
- Upsampling (YOLOv3 uniquement) : fusion multi-niveaux  
- YOLO layers : prédiction des boîtes, score d’objet et classes  

**Dépendance au nombre de classes :**  
Seules les couches de détection finales dépendent du nombre de classes.  
Dans le fichier `.cfg` :  

\[
\text{filters} = (classes + 5) \times 3
\]  

Exemple :  
- Pour **80 classes (COCO)** → filters = 255  
- Pour **2 classes** → filters = 21  

---

## Partie 2 : Interfaçage Python  

### Question 2.1 — Exécution des scripts  

- Exécuter sur une image (`eagle.jpg`) :

```bash
python test_opencv_dnn_yolo_coco.py
```

Choisir l'image :

```bash
python test_opencv_dnn_yolo_coco.py --image image.png
```

- Exécuter uniquement sur certaines classes (chien et personne) :

```bash
python test_opencv_dnn_yolo_coco.py --classes dog,person
```  

- Exécuter en mode webcam :

```bash
python test_opencv_dnn_yolo_coco.py --webcam
```  

- Combiner webcam + filtrage sur classes :

```bash
python test_opencv_dnn_yolo_coco.py --classes dog,person --webcam
```  

*(Code d’exemple ajouté dans le script pour gérer `--classes` et `--webcam`)*  

---

### Question 2.2 — Export en JSON  

Le script permet également de sauvegarder les détections au format **JSON** :

```bash
python test_opencv_dnn_yolo_coco.py --json_output /chemin/json
```  

Exemple de sortie :

```json
{
  "class": "horse",
  "confidence": 0.27,
  "bbox": [-18, 192, 181, 102]
}
```  

---

### Question 2.3 — Extraction des boîtes et mosaïque

- Les **crops des boîtes** peuvent être enregistrés automatiquement :

```bash
python test_opencv_dnn_yolo_coco.py --bbox_dir /chemin/bbox_dir
```

  ![mouse box](/tp3/Captures_d_ecran/bbox_000138_mouse.jpg)  

- Possibilité de générer une **mosaïque des détections** :

```bash
python test_opencv_dnn_yolo_coco.py --mosaic_output /chemin/mosaic
```

  ![mosaic mouse](/tp3/Captures_d_ecran/mosaic_mouse.jpg)  

---

## Partie 3 : Préparation à l’entraînement de notre propre classificateur  

### Question 3.1 — Choix des classes  
`CLASSES = ['bottle of water','carrot','chocolate','cupcake','tiger']`  

Nous avons pris de nombreuses photos de ces 5 objets, puis les avons importées dans **Roboflow** pour les annoter (boîtes englobantes).  

Jeu de données divisé en :  
- 70% entraînement  
- 20% validation  
- 10% test  

---

### Question 3.2 — Résultats d’entraînement  
- Entraînement sur Roboflow :  

  ![Robotflow](/tp3/Captures_d_ecran/robotflow.png)  

- Entraînement sur Ultralytics :  

  ![Ultralytics](/tp3/Captures_d_ecran/Ultralytics.png)  

---

### Question 3.3 — Utilisation de notre modèle personnalisé  
Après export en **format YOLOv5 ONNX**, nous avons adapté légèrement le script `opencv_onxx_example.py` en redéfinissant les classes.  

Résultat :  

![notre modèle](/tp3/Captures_d_ecran/model.gif)  
