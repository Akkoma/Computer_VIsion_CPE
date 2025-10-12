# TP 3 : Détection par Deep Learning - Mise en œuvre de YOLO

## Compte rendu de TP - Vision par Ordinateur

**Auteur** : Alix Degironde  
**Date** : Octobre 2025  
**Sujet** : Implémentation et utilisation des réseaux YOLO pour la détection d'objets

---

## Objectifs du TP

Ce TP vise à :

1. Comprendre et utiliser les réseaux de détection YOLO avec OpenCV
2. Implémenter des fonctionnalités avancées (filtrage, export JSON, extraction de crops)
3. Entraîner un modèle personnalisé avec Roboflow et Ultralytics
4. Comparer les performances entre différentes architectures

---

## Structure du projet

```plaintext
tp3/
├── test_open_cv_dnn/          # Partie 1 & 2 : Implémentation OpenCV
│   ├── test_opencv_dnn_yolo_coco.py    # Script principal avec toutes les fonctionnalités
│   ├── webcam_opencv_dnn_yolo_coco.py  # Version webcam simplifiée
│   ├── opencv_onxx_example.py          # Script pour modèle ONNX personnalisé
│   ├── yolov3-tiny.cfg                 # Configuration YOLOv3-tiny
│   ├── yolov3-tiny.weights             # Poids pré-entraînés
│   ├── coco.names                      # Liste des 80 classes COCO
│   ├── results.json                    # Résultats d'analyse au format JSON
│   ├── model.onnx                      # Modèle personnalisé entraîné
│   ├── yolov5nu.onnx                   # Modèle YOLOv5 exporté
│   └── bboxes/                         # Crops des objets détectés (167 images)
├── Webcam/                    # Captures d'écran de tests webcam
├── Captures_d_ecran/          # Documentation visuelle des résultats
└── README.md                  # Ce fichier
```

---

## Partie 1 : Prise en main de YOLO dans OpenCV

### Question 1.1 : Classes reconnues et tests

**Classes COCO détectées** : Le réseau YOLO pré-entraîné reconnaît 80 classes d'objets du dataset COCO, contenues dans le fichier `coco.names` :

- **Personnes** : person
- **Véhicules** : bicycle, car, motorbike, bus, train, truck, boat, aeroplane
- **Animaux** : bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
- **Objets du quotidien** : bottle, cup, chair, laptop, mouse, cell phone, book, etc.

**Tests effectués** : Plus d'une vingtaine d'images testées

- Images statiques : horses.jpg, eagle.jpg, person.jpg, dog.jpg, giraffe.jpg, kite.jpg, pomme-anaglo.jpg
- Tests comparatifs entre YOLOv3 et YOLOv3-tiny
- Tests en temps réel avec webcam
- Validation sur objets divers et scènes complexes

**Résultats observés** :

- **YOLOv3-tiny** : Plus rapide mais moins précis (adapté au temps réel)
- **YOLOv3 standard** : Plus lent mais meilleure précision (recommandé pour l'analyse)
- Excellentes détections sur chevaux, personnes, animaux
- Bonnes performances sur objets électroniques (mouse, cell phone)

### Question 1.2 : Rôle des seuils (thresholds)

**Deux seuils principaux utilisés dans `webcam_opencv_dnn_yolo_coco.py`** :

1. **Seuil de confiance (conf_threshold = 0.2)** :
   - **Définition** : Seuil minimal de confiance pour accepter une détection
   - **Exemple pratique** : Si YOLO détecte une "carotte" avec 40% de confiance et que le seuil est à 0.5 (50%), cette détection sera ignorée
   - **Impact** : Valeur basse = plus de détections mais plus de bruit (faux positifs)

2. **Seuil NMS - Non-Maximum Suppression (nms_threshold = 0.4)** :
   - **Définition** : Intervient après la détection pour éliminer les doublons
   - **Fonctionnement** : Si plusieurs boîtes se chevauchent sur le même objet, l'algorithme conserve uniquement la boîte la plus confiante et supprime les autres lorsque leur **IoU (Intersection over Union)** dépasse le seuil défini
   - **Impact** : Valeur basse = suppression plus agressive des détections redondantes

### Question 1.3 : Fichiers du réseau de neurones

**Fichiers utilisés** (exemple avec la version tiny, mais valable aussi pour la version standard) :

- **`yolov3-tiny.cfg`** : Fichier texte qui définit l'architecture du réseau
  - Structure des couches convolutionnelles
  - Paramètres des filtres
  - Taille d'entrée et configuration des ancres
  - Hyperparamètres d'entraînement

- **`yolov3-tiny.weights`** : Fichier binaire contenant les poids appris lors de l'entraînement
  - Paramètres des neurones (poids et biais)
  - "Mémoire" du réseau acquise pendant l'apprentissage
  - Données essentielles pour la phase d'inférence

- **`coco.names`** : Liste ordonnée des 80 classes d'objets détectables
  - Correspondance entre indices de classe et noms d'objets
  - Utilisé pour l'affichage des résultats

### Question 1.4 : Architecture des réseaux

**YOLOv3** :

- **Architecture** : Basé sur Darknet-53 (53 couches convolutives avec connexions résiduelles)
- **Détection multi-échelle** : 3 échelles (13×13, 26×26, 52×52)
- **Caractéristiques** : Très précis mais coûteux en calcul
- **Paramètres** : ~62M paramètres

**YOLOv3-Tiny** :

- **Architecture** : Version allégée avec 13 couches convolutionnelles
- **Détection multi-échelle** : 2 échelles (13×13, 26×26)
- **Caractéristiques** : Moins précis mais rapide, adapté aux systèmes embarqués
- **Paramètres** : ~8.9M paramètres

**Couches principales** :

- **Convolution + BatchNorm + Leaky ReLU** : Extraction de caractéristiques
- **Pooling / Stride** : Réduction de dimension
- **Upsampling** (YOLOv3 uniquement) : Fusion multi-niveaux
- **YOLO layers** : Prédiction des boîtes, score d'objet et classes

**Dépendance au nombre de classes** :

Seules les couches de détection finales dépendent du nombre de classes. Dans le fichier `.cfg` :

```text
filters = (classes + 5) × 3
```

**Exemples** :

- Pour **80 classes (COCO)** → filters = 255
- Pour **2 classes** → filters = 21

### Question 1.5 : Autres modèles testés

**Modèles disponibles** :

- YOLOv4, YOLOv5, YOLOv8
- SSD MobileNet
- RCNN variants
- Modèles personnalisés via ONNX

---

## Partie 2 : Interfaçage Python

### Question 2.1 : Fonctionnalités avancées implémentées

**Script principal** : `test_opencv_dnn_yolo_coco.py`

**Fonctionnalités développées** :

```bash
# Exécution sur une image spécifique (eagle.jpg par défaut)
python test_opencv_dnn_yolo_coco.py

# Choix d'une image personnalisée
python test_opencv_dnn_yolo_coco.py --image image.png

# Filtrage par classes spécifiques
python test_opencv_dnn_yolo_coco.py --classes dog,person

# Mode webcam
python test_opencv_dnn_yolo_coco.py --webcam

# Combinaison webcam + filtrage sur classes
python test_opencv_dnn_yolo_coco.py --classes dog,person --webcam

# Export JSON + extraction crops
python test_opencv_dnn_yolo_coco.py --json_output /chemin/json --bbox_dir /chemin/bbox_dir
```

**Code commenté disponible** dans le script avec gestion :

- Arguments en ligne de commande
- Détection multi-échelle
- Affichage temps réel

### Question 2.2 : Export JSON

**Utilisation** :

```bash
python test_opencv_dnn_yolo_coco.py --json_output /chemin/json
```

**Format de sortie JSON généré** :

```json
{
  "class": "horse",
  "confidence": 0.27,
  "bbox": [-18, 192, 181, 102]
}
```

**Informations incluses** :

- Source (fichier image ou frame webcam)
- Liste des détections avec classe, confiance et coordonnées bbox
- Format standardisé pour post-traitement

### Question 2.3 : Extraction et mosaïques

**Extraction des boîtes** :

```bash
# Les crops des boîtes peuvent être enregistrés automatiquement
python test_opencv_dnn_yolo_coco.py --bbox_dir /chemin/bbox_dir
```

**Crops sauvegardés** : 167+ images dans `/bboxes/`

- Format de nommage : `bbox_XXXXXX_classname.jpg`
- Extraction automatique de chaque objet détecté
- Préservation des ratios d'aspect
- Exemple : `bbox_000138_mouse.jpg`

![mouse box](/tp3/Captures_d_ecran/bbox_000138_mouse.jpg)

**Génération de mosaïques** :

```bash
# Possibilité de générer une mosaïque des détections
python test_opencv_dnn_yolo_coco.py --mosaic_output /chemin/mosaic
```

**Mosaïques générées** :

- `mosaic_mouse.jpg` : Compilation des souris détectées
- `mosaic_phone.jpg` : Compilation des téléphones détectés  
- Disposition en grille automatique

![mosaic mouse](/tp3/Captures_d_ecran/mosaic_mouse.jpg)

---

## Partie 3 : Modèle personnalisé

### Question 3.1 : Dataset Roboflow

**Objets sélectionnés** (5 classes spécifiques) :

```text
CLASSES = ['bottle of water','carrot','chocolate','cupcake','tiger']
```

- **Bouteille d'eau** (bottle of water)
- **Carotte** (carrot)  
- **Chocolat** (chocolate)
- **Cupcake** (cupcake)
- **Tigre** - (tiger)

**Processus de création du dataset** :

1. **Collecte** : Prises de nombreuses photos de ces 5 objets
2. **Import** : Upload des images dans Roboflow pour annotation
3. **Annotation** : Création manuelle des boîtes englobantes (bounding boxes)
4. **Division** : Séparation du jeu de données :
   - 70% entraînement
   - 20% validation  
   - 10% test
5. **Entraînement** : Lancement de l'apprentissage sur Roboflow

![Robotflow](/tp3/Captures_d_ecran/robotflow.png)

**Résultats** : Modèle fonctionnel pour la reconnaissance des objets ciblés, mais présentant quelques faux positifs malgré l'ajustement des seuils de confiance

### Question 3.2 : Entraînement Ultralytics

**Processus Ultralytics Hub** :

1. **Export du dataset** : Au format ultralytics Hub (download dataset puis format ultralytics hub)
2. **Entraînement** : Lancement sous Google Colab en utilisant le format **YOLOv5nu**
3. **Export ONNX** : Conversion au format ONNX pour déploiement

![Ultralytics](/tp3/Captures_d_ecran/Ultralytics.png)

**Résultats** : Modèle fonctionnel avec bonnes performances sur objets spécifiques et sans les faux positifs de Robotflow

**Comparaison des plateformes** :

- **Roboflow** : Interface plus simple, entraînement rapide, bon pour prototypage
- **Ultralytics** : Plus de contrôle sur l'entraînement, meilleurs résultats, format ONNX optimisé

### Question 3.3 : Intégration du modèle ONNX

**Script adapté** : `opencv_onxx_example.py`

**Modifications effectuées pour utiliser notre réseau ONNX** :

```python
# Classes personnalisées au lieu de COCO (redéfinition des classes)
CLASSES = ['bottle of water','carrot','chocolat','cupcake','tigre']

# Chargement modèle ONNX personnalisé
model = cv2.dnn.readNetFromONNX('model.onnx')

# Adaptation du preprocessing pour YOLOv5
blob = cv2.dnn.blobFromImage(image, scalefactor=1/255, size=(640, 640), swapRB=True)
```

**Fonctionnalités implémentées** :

- Support webcam et images statiques
- Détection spécialisée sur les 5 classes personnalisées
- Interface utilisateur similaire au script COCO
- Export des résultats et visualisation en temps réel

**Résultat final** :

![notre modèle](/tp3/Captures_d_ecran/model.gif)

Le modèle personnalisé fonctionne correctement et détecte efficacement les objets pour lesquels il a été entraîné.

Cependant, le code présente des limitations en termes d'optimisation et les performances temps réel restent insuffisantes avec un débit d'environ 1 image toutes les 3-4 secondes.

---

## Résultats et performances

### Comparaison des modèles

| Modèle | Classes | Vitesse | Précision | Taille |
|--------|---------|---------|-----------|--------|
| YOLOv3-tiny | 80 (COCO) | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 35MB |
| YOLOv3 | 80 (COCO) | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 248MB |
| Modèle ONNX | 5 (custom) | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 12MB |

### Observations

**Points forts** :

- Détection temps réel efficace
- Bonne généralisation sur objets courants
- Pipeline d'entraînement accessible via plateformes cloud

**Points d'amélioration** :

- Sensibilité aux conditions d'éclairage
- Difficultés sur objets très petits ou partiellement occultés
- Nécessité de datasets équilibrés pour modèles personnalisés

---

## Conclusion

Ce TP a permis de :

1. **Maîtriser** l'utilisation de YOLO avec OpenCV DNN
2. **Développer** des fonctionnalités complètes (JSON, crops, mosaïques)
3. **Créer** un pipeline d'entraînement personnalisé
4. **Comparer** différentes approches et architectures

Les outils modernes (Roboflow, Ultralytics) rendent l'entraînement de modèles personnalisés accessible, ouvrant des perspectives intéressantes pour des applications spécialisées.

---

## Fichiers et ressources

- **Code source** : Scripts Python commentés et fonctionnels
- **Modèles** : Poids pré-entraînés et modèle ONNX personnalisé
- **Données** : Images de test, crops extraits, résultats JSON
- **Documentation** : Captures d'écran et mosaïques des résultats

**Utilisation** :

```bash
# Installation des dépendances
pip install -r requirements.txt

# Test modèle COCO
python test_opencv_dnn_yolo_coco.py --image horses.jpg

# Test modèle personnalisé  
python opencv_onxx_example.py --model model.onnx --img test_image.jpg
```
