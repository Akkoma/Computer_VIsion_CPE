# TP 0 : Introduction à la Vision par Ordinateur

## Compte rendu de TP - Applications pratiques d'OpenCV

**Auteur** : Alix Degironde  
**Date** : Octobre 2025  
**Sujet** : Mise en œuvre de techniques de vision par ordinateur avec OpenCV et Python

---

## Objectifs du TP

Ce TP d'introduction vise à :

1. Prendre en main OpenCV et les outils de traitement d'images
2. Implémenter des techniques fondamentales de vision par ordinateur
3. Explorer différents domaines d'application : détection de contours, analyse posturale, reconnaissance d'émotions, OCR
4. Développer des applications temps réel utilisant webcam et vidéos

---

## Structure du projet

```plaintext
tp0/
├── body_posture/                   # Analyse posturale avec MediaPipe
│   ├── human_posture_analysis_video.py    # Script principal d'analyse
│   ├── input.mp4                          # Vidéo d'entrée pour test
│   ├── body_posture.gif                   # Démonstration visuelle
│   ├── requirements.txt                   # Dépendances
│   └── README.md                          # Documentation
├── edge_detection/                 # Détection de contours
│   ├── edge_detection.py                  # Implémentation Sobel, Laplacian, Canny
│   ├── palet.webp                         # Image de test
│   ├── exampleimage.jpg                   # Autre image de test
│   ├── edge_example.gif                   # Résultats visuels
│   ├── edge_palet.gif                     # Résultats sur palet
│   └── requirements.txt                   # Dépendances
├── Facial-Emotion-Recognition/     # Reconnaissance d'émotions faciales
│   ├── expression_ssd_detect.py           # Script principal avec SSD + ONNX
│   ├── emotion-ferplus-8.onnx             # Modèle ONNX pré-entraîné
│   ├── video1.mp4, video2.mp4, video3.mp4 # Vidéos de test
│   ├── infer2-test.avi                    # Vidéo de sortie
│   ├── emotion_recognition.gif            # Démonstration
│   ├── RFB-320/                           # Modèle de détection de visages
│   │   ├── RFB-320.caffemodel
│   │   └── RFB-320.prototxt
│   └── requirements.txt                   # Dépendances
├── OCR/                           # Reconnaissance optique de caractères
│   ├── text_detection.py                 # OCR avec boîtes englobantes
│   ├── ocr.py                            # OCR en temps réel (webcam)
│   ├── ocr2.py                           # Version simplifiée OCR webcam
│   └── requirements.txt                  # Dépendances
└── README.md                      # Ce fichier
```

---

## Applications développées

### 1. Analyse posturale avec MediaPipe

**Objectif** : Développer un système de détection de mauvaise posture en temps réel

**Technologies utilisées** :

- MediaPipe Pose pour la détection des points clés du corps
- OpenCV pour le traitement vidéo
- Calculs géométriques pour l'analyse des angles

**Fonctionnalités implémentées** :

- **Détection des landmarks corporels** : épaules, hanches, oreilles
- **Calcul d'angles** : inclinaison du cou et du torse
- **Analyse posturale** : classification bonne/mauvaise posture
- **Système d'alerte** : notification après 3 minutes de mauvaise posture
- **Visualisation temps réel** : affichage des angles et du temps

**Algorithme de détection** :

```python
# Critères de posture
if neck_inclination < 40 and torso_inclination < 10:
    # Bonne posture (vert)
    good_frames += 1
else:
    # Mauvaise posture (rouge)
    bad_frames += 1
```

**Résultats** :

- Détection précise des postures incorrectes
- Interface visuelle claire avec code couleur
- Suivi temporel des habitudes posturales
- Génération de vidéo annotée

### 2. Détection de contours

**Objectif** : Comparer différents algorithmes de détection de contours

**Techniques implémentées** :

1. **Opérateur de Sobel** :
   - Détection des gradients horizontaux et verticaux
   - Calcul de la magnitude du gradient
   - Bon pour les contours directionnels

2. **Opérateur Laplacien** :
   - Dérivée seconde pour la détection de contours
   - Sensible au bruit
   - Détection fine des détails

3. **Détecteur de Canny** :
   - Algorithme multi-étapes optimal
   - Suppression des non-maxima
   - Hysteresis pour les contours fins

**Code principal** :

```python
# Sobel
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
gradient_magnitude = cv2.magnitude(sobelx, sobely)

# Laplacian
laplacian = cv2.Laplacian(img, cv2.CV_64F)

# Canny
blur = cv2.GaussianBlur(img, (5, 5), 1.4)
edges = cv2.Canny(blur, threshold1=100, threshold2=200)
```

**Observations** :

- **Canny** : Meilleurs résultats, contours nets et précis
- **Sobel** : Bon compromis vitesse/qualité
- **Laplacien** : Plus sensible au bruit, nécessite preprocessing

### 3. Reconnaissance d'émotions faciales

**Objectif** : Système de reconnaissance d'émotions en temps réel

**Architecture du système** :

1. **Détection de visages** : Modèle SSD RFB-320 (Caffe)
2. **Classification d'émotions** : Modèle ONNX emotion-ferplus-8
3. **Pipeline temps réel** : Traitement webcam/vidéo

**Émotions détectées** :

- Neutre (neutral)
- Bonheur (happiness)
- Surprise (surprise)
- Tristesse (sadness)
- Colère (anger)
- Dégoût (disgust)
- Peur (fear)

**Implémentation technique** :

```python
# Détection de visages
net.setInput(dnn.blobFromImage(rect, 1/image_std, (width, height), 127))
boxes, scores = net.forward(["boxes", "scores"])

# Classification d'émotions
resize_frame = cv2.resize(gray[y1:y1+h, x1:x1+w], (64, 64))
model.setInput(resize_frame.reshape(1, 1, 64, 64))
output = model.forward()
pred = emotion_dict[list(output[0]).index(max(output[0]))]
```

**Performances** :

- Détection temps réel (~10 FPS)
- Précision correcte sur visages bien éclairés
- Enregistrement automatique des résultats

### 4. Reconnaissance optique de caractères (OCR)

**Objectif** : Extraire et localiser du texte dans les images

**Technologies utilisées** :

- **Tesseract OCR** : Moteur de reconnaissance
- **OpenCV** : Préprocessing d'images
- **Python** : Interface et traitement

**Applications développées** :

1. **OCR statique** (`text_detection.py`) :
   - Extraction de texte depuis images
   - Localisation avec boîtes englobantes
   - Visualisation avec matplotlib

2. **OCR temps réel** (`ocr.py`, `ocr2.py`) :
   - Traitement webcam en continu
   - Préprocessing automatique (seuillage)
   - Affichage du texte détecté

**Préprocessing pour améliorer la précision** :

```python
# Conversion en niveaux de gris
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Seuillage pour améliorer le contraste
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

# OCR avec Tesseract
text = pytesseract.image_to_string(thresh, lang="eng")
```

**Résultats** :

- Bonne reconnaissance sur texte imprimé contrasté
- Difficultés avec l'écriture manuscrite
- Performance temps réel acceptable

---

## Technologies et outils utilisés

### Bibliothèques principales

| Bibliothèque | Version | Usage |
|--------------|---------|--------|
| OpenCV | 4.9.0+ | Traitement d'images, vision par ordinateur |
| MediaPipe | Latest | Détection de poses corporelles |
| Tesseract | 0.3.13+ | Reconnaissance optique de caractères |
| NumPy | Included | Calculs matriciels et traitement numérique |
| Matplotlib | 3.10.6+ | Visualisation des résultats |

### Modèles pré-entraînés

- **emotion-ferplus-8.onnx** : Modèle ONNX pour reconnaissance d'émotions
- **RFB-320** : Détecteur de visages SSD léger et efficace
- **MediaPipe Pose** : Modèle de détection de poses humaines

---

## Installation et utilisation

### Prérequis système

```bash
# Installation de Tesseract (Windows)
# Télécharger depuis: https://github.com/UB-Mannheim/tesseract/wiki

# Installation des dépendances Python
pip install opencv-python mediapipe pytesseract matplotlib
```

### Exécution des applications

```bash
# 1. Analyse posturale
cd body_posture
pip install -r requirements.txt
python human_posture_analysis_video.py

# 2. Détection de contours
cd edge_detection
pip install -r requirements.txt
python edge_detection.py

# 3. Reconnaissance d'émotions
cd Facial-Emotion-Recognition
pip install -r requirements.txt
python expression_ssd_detect.py

# 4. OCR temps réel
cd OCR
pip install -r requirements.txt
python ocr2.py  # Webcam
python text_detection.py  # Image statique
```

---

## Résultats et observations

### Points forts

**Applications fonctionnelles** :

- ✅ Systèmes temps réel performants
- ✅ Interface utilisateur intuitive
- ✅ Code bien structuré et commenté
- ✅ Utilisation de modèles state-of-the-art

**Techniques maîtrisées** :

- Traitement d'images avec OpenCV
- Intégration de modèles pré-entraînés
- Pipeline de vision par ordinateur complet
- Gestion des flux vidéo temps réel

### Défis et limitations

**Contraintes techniques** :

- Dépendance à la qualité d'éclairage
- Performance variable selon le matériel
- Précision limitée sur certains cas d'usage

**Améliorations possibles** :

- Optimisation des performances (GPU)
- Enrichissement des datasets d'entraînement
- Interface graphique plus avancée
- Déploiement sur mobile/embarqué

---

## Analyse comparative

### Performance des différentes approches

| Application | Vitesse | Précision | Complexité | Usage |
|-------------|---------|-----------|------------|--------|
| Analyse posturale | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | Santé, ergonomie |
| Détection contours | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | Préprocessing, analyse |
| Émotions faciales | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | HCI, surveillance |
| OCR | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ | Numérisation, accessibilité |

### Recommandations d'usage

- **Analyse posturale** : Excellente pour applications de santé au travail
- **Détection contours** : Fondamental pour le preprocessing en vision
- **Reconnaissance émotions** : Prometteur pour interfaces intelligentes
- **OCR** : Efficace sur documents structurés

---

## Conclusion

Ce TP d'introduction a permis de :

1. **Explorer** les domaines fondamentaux de la vision par ordinateur
2. **Maîtriser** les outils essentiels (OpenCV, MediaPipe, Tesseract)
3. **Développer** des applications concrètes et fonctionnelles
4. **Comprendre** les défis et limitations de chaque approche

Les techniques implémentées constituent une base solide pour des projets plus avancés en vision par ordinateur et intelligence artificielle.

---

## Ressources et références

### Documentation technique

- [OpenCV Documentation](https://docs.opencv.org/)
- [MediaPipe Solutions](https://mediapipe.dev/)
- [Tesseract OCR](https://tesseract-ocr.github.io/)

### Modèles et datasets

- [ONNX Model Zoo](https://github.com/onnx/models)
- [MediaPipe Models](https://mediapipe.dev/solutions/models)
- [Face Detection Models](https://github.com/yeephycho/RFB_SSD)

### Exemples d'usage

- Applications de télémédecine et d'ergonomie
- Systèmes de surveillance intelligente
- Interfaces homme-machine adaptatives
- Outils d'accessibilité numérique