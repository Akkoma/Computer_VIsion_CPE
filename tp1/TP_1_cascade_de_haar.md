# TP 1 : Détection de visages avec les cascades de Haar

## Compte rendu de TP - Vision par Ordinateur

**Auteur** : Alix Degironde
**Date** : Octobre 2025  
**Sujet** : Prise en main d'OpenCV et détection de visages par cascades de Haar

---

## Objectifs du TP

Ce TP vise à :

1. **Comprendre** le principe des cascades de Haar pour la détection d'objets
2. **Prendre en main** OpenCV et ses outils de détection
3. **Analyser** l'impact des paramètres sur la qualité de détection
4. **Implémenter** un système de détection temps réel avec webcam
5. **Développer** un système de sauvegarde automatique des détections

---

## Structure du projet

```plaintext
tp1/
├── cascade_haar/                   # Détection sur images statiques
│   ├── face_detection_test.py          # Script principal de détection
│   ├── ABBA.png                        # Image de test
│   ├── requirements.txt                # Dépendances
│   └── README.md                       # Documentation
├── face_detection/                 # Détection temps réel
│   ├── face_detection_cam.py            # Script webcam avec sauvegarde
│   ├── face_detections/                 # Visages détectés sauvegardés
│   │   ├── detection_20251003_2137_1.jpg
│   │   ├── detection_20251003_2138_1.jpg
│   │   └── detection_20251003_2139_1.jpg
│   └── README.md                       # Documentation
├── image/                         # Images de test diverses
│   ├── famille.png, famille2.jpg       # Photos de groupe
│   ├── casquette_lunette.png           # Tests avec accessoires
│   ├── dessin.jpg, croquis*.webp       # Dessins et croquis
│   └── angle_visage.webp, van*.jpeg    # Tests d'angles et paréidolies
├── image_gif_readme/              # Résultats visuels et comparaisons
│   ├── family*.png                     # Tests de paramètres sur photo famille
│   ├── face_detection*.png/gif         # Démonstrations webcam
│   └── *.png                           # Exemples de détections variées
├── xml/                           # Classifieur Haar
│   └── face.xml                        # Cascade pré-entraînée pour visages
└── README.md                      # Ce fichier
```

---

## Partie 1 : Principe des cascades de Haar

### Théorie des cascades de Haar

Les **cascades de Haar** sont une méthode de détection d'objets développée par Paul Viola et Michael Jones en 2001.

**Principe fondamental** :

1. **Haar features** : Motifs rectangulaires simples représentant des contrastes entre zones claires et sombres
2. **Image intégrale** : Technique permettant le calcul ultra-rapide des features (temps constant)
3. **Cascade de classifieurs** : Série de classifieurs faibles organisés en étapes successives
4. **Rejet précoce** : Élimination rapide des zones non prometteuses

**Avantages** :

- Détection très rapide (temps réel possible)
- Faible complexité computationnelle
- Robuste aux variations d'échelle

**Limitations** :

- Sensible aux variations d'éclairage
- Performance dégradée sur les profils
- Nombreux faux positifs dans certaines conditions
- Remplacé aujourd'hui par les réseaux de neurones

### Architecture de la cascade

```plaintext
Image → Étape 1 → Étape 2 → ... → Étape N → Visage détecté
         ↓          ↓                ↓
      Rejeté    Rejeté           Rejeté
```

Chaque étape filtre les régions candidates, ne gardant que les plus prometteuses pour l'étape suivante.

---

## Partie 2 : Analyse du code de base

### Script de détection sur images statiques

**Code principal** (`face_detection_test.py`) :

```python
# Chargement du classifieur Haar
faceCascade = cv2.CascadeClassifier(cascPath)
if faceCascade.empty():
    logging.error("Failed to load cascade classifier.")
    sys.exit(1)

# Conversion en niveaux de gris
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Détection des visages
faces = faceCascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30),
)
```

**Fonctionnalités implémentées** :

1. **Logging détaillé** : Suivi complet du processus de détection
2. **Gestion d'erreurs** : Vérification du chargement des fichiers
3. **Mesure de performance** : Temps d'exécution de la détection
4. **Visualisation** : Rectangles colorés autour des visages détectés

**Utilisation** :

```bash
cd cascade_haar
python face_detection_test.py ABBA.png ../xml/face.xml
```

### Fichier de configuration (face.xml)

Le fichier `face.xml` contient :

- **Structure de la cascade** : Nombre d'étapes et de features par étape
- **Seuils de décision** : Valeurs optimisées lors de l'entraînement
- **Features de Haar** : Positions et poids des motifs rectangulaires
- **Paramètres de normalisation** : Pour la robustesse aux variations d'éclairage

---

## Partie 3 : Analyse expérimentale des paramètres

### Impact du paramètre `minSize`

**Problème identifié** : Sur la photo de famille, détection de nombreux faux positifs.

**Cause** : Taille minimale trop petite (30×30) permettant la détection de motifs ressemblant à des visages.

**Solution** : Augmentation de `minSize` à (300,300)

| Paramètre | Résultat | Observation |
|-----------|----------|-------------|
| `minSize=(30,30)` | ![famille](/tp1/image_gif_readme/family.png) | Nombreux faux positifs (10 visages) |
| `minSize=(300,300)` | ![famille corrigée](/tp1/image_gif_readme/family_min_size_300.png) | Détection correcte (7 visages) |

**Conclusion** : `minSize` doit être adapté à la taille attendue des visages dans l'image.

### Impact du paramètre `scaleFactor`

**Rôle** : Facteur de réduction de l'image à chaque itération de la détection.

**Trade-off** : Précision vs vitesse d'exécution

| `scaleFactor` | Visages détectés | Temps d'exécution | Image |
|---------------|------------------|-------------------|--------|
| 1.01 | 45 | 21 secondes | ![scale 1.01](/tp1/image_gif_readme/family_scale_1_01.png) |
| 1.5 | 5 | 0.6 secondes | ![scale 1.5](/tp1/image_gif_readme/family_scale_1_5.png) |
| 1.99 | 1 | < 0.1 seconde | ![scale 1.99](/tp1/image_gif_readme/family_scale_1_99.png) |

**Observations** :

- Valeur faible (1.01) : Très précis mais lent, risque de sur-détection
- Valeur élevée (1.99) : Rapide mais peut manquer des visages
- Valeur optimale : 1.1-1.3 selon le cas d'usage

### Impact du paramètre `minNeighbors`

**Rôle** : Nombre minimum de rectangles voisins requis pour valider une détection.

**Objectif** : Réduire les faux positifs en exigeant un consensus local.

| `minNeighbors` | Visages détectés | Image |
|----------------|------------------|--------|
| 2 | 16 | ![neighbors 2](/tp1/image_gif_readme/family_min_nei_2.png) |
| 7 | 9 | ![neighbors 7](/tp1/image_gif_readme/family_min_nei_7.png) |
| 50 | 1 | ![neighbors 50](/tp1/image_gif_readme/family_min_nei_50.png) |

**Conclusion** : Valeur optimale entre 3-7 selon la tolérance aux faux positifs/négatifs.

---

## Partie 4 : Tests sur images diverses

### Tests de robustesse

**1. Variations d'angle et de pose** :

| Test | Image | Résultat |
|------|-------|----------|
| Face frontale | ![frontal](/tp1/image_gif_readme/1_a.png) | ✅ Détection correcte |
| Rotation légère (dessin) | ![rotation](/tp1/image_gif_readme/1_b.png) | ✅ Détection maintenue |
| Visage déforme (image générée par IA) | ![profil](/tp1/image_gif_readme/1_c.png) | ❌ Non détecté |

**2. Accessoires et occlusions** :

| Test | Image | Résultat |
|------|-------|----------|
| Lunettes + casquette | ![accessoires](/tp1/image_gif_readme/3_a.png) | ❌ Non détecté |
| Zoom sur lunettes | ![lunettes zoom](/tp1/image_gif_readme/3_b.png) | ❌ Non détecté |

**3. Dessins et représentations** :

| Test | Image | Résultat |
|------|-------|----------|
| Croquis simple | ![croquis](/tp1/image_gif_readme/2_a.png) | ❌ Non détecté |
| Dessin détaillé | ![dessin](/tp1/image_gif_readme/2_b.png) | ❌ Non détecté |

**4. Paréidolies (objets ressemblant à des visages)** :

| Test | Image | Résultat |
|------|-------|----------|
| Objets divers | ![paréidolie 1](/tp1/image_gif_readme/2_c.png) | ❌ Non détecté |
| Motifs | ![paréidolie 2](/tp1/image_gif_readme/2_d.png) | ❌ Non détecté |

### Limitations identifiées

1. **Sensibilité à l'orientation** : Mauvaise performance sur les profils
2. **Occlusions** : Difficultés avec accessoires couvrants
3. **Conditions d'éclairage** : Performance dégradée en faible luminosité

---

## Partie 5 : Détection temps réel avec webcam

### Implémentation webcam

**Script principal** (`face_detection_cam.py`) :

```python
# Initialisation webcam
cap = cv2.VideoCapture(0)

# Boucle de détection temps réel
while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    # Traitement des détections...
```

**Fonctionnalités avancées** :

1. **Logging frame par frame** : Suivi détaillé du nombre de détections
2. **Gestion des erreurs** : Robustesse aux problèmes de capture
3. **Interface utilisateur** : Sortie propre avec 'q'

**Utilisation** :

```bash
cd face_detection
python face_detection_cam.py ../xml/face.xml
```

### Système de sauvegarde automatique

**Fonctionnalité développée** : Sauvegarde automatique des visages détectés

**Format de nommage** : `detection_YYYYMMDD_HHMM_N.jpg`

- `YYYYMMDD_HHMM` : Date et heure de détection
- `N` : Numéro de visage (1 à N si plusieurs détectés)

**Code de sauvegarde** :

```python
if len(faces) > 0:
    current_time = datetime.now()
    date_string = current_time.strftime("%Y%m%d_%H%M")
    
    for idx, (x, y, w, h) in enumerate(faces, 1):
        # Extraction de la région d'intérêt (ROI)
        face_roi = frame[y:y+h, x:x+w]
        
        # Génération du nom de fichier
        filename = f"detection_{date_string}_{idx}.jpg"
        filepath = os.path.join(output_dir, filename)
        
        # Sauvegarde
        cv2.imwrite(filepath, face_roi)
        logging.info(f"Saved face detection: {filename}")
```

**Exemples de sauvegardes** :

- `detection_20251003_2137_1.jpg`
- `detection_20251003_2138_1.jpg`  
- `detection_20251003_2139_1.jpg`

### Tests en conditions réelles

**Démonstrations visuelles** :

![Détection webcam statique](/tp1/image_gif_readme/face_detection.png)

![Détection webcam dynamique](/tp1/image_gif_readme/face_detection_with_julien.gif)

**Observations** :

- **Performance temps réel** : ~15-30 FPS selon la résolution
- **Stabilité** : Détection cohérente sur visages frontaux bien éclairés
- **Réactivité** : Adaptation rapide aux mouvements
- **Limites** : Perte de tracking sur rotations importantes

---

## Technologies et outils utilisés

### Bibliothèques principales

| Bibliothèque | Version | Usage |
|--------------|---------|--------|
| **OpenCV** | 4.x | Traitement d'images, cascades de Haar |
| **NumPy** | Latest | Support matriciel pour OpenCV |
| **Python logging** | Built-in | Debugging et suivi d'exécution |
| **datetime** | Built-in | Horodatage des sauvegardes |

### Classifieur utilisé

- **Fichier** : `face.xml`
- **Type** : Cascade de Haar pré-entraînée
- **Objet détecté** : Visages humains frontaux
- **Source** : Distribution OpenCV standard

### Paramètres optimaux identifiés

Après expérimentation, les paramètres recommandés sont :

```python
faces = faceCascade.detectMultiScale(
    gray,
    scaleFactor=1.1,      # Bon compromis vitesse/précision
    minNeighbors=5,       # Réduction des faux positifs
    minSize=(50, 50),     # Évite détections parasites
)
```

---

## Installation et utilisation

### Prérequis

```bash
pip install opencv-python numpy
```

### Exécution des scripts

**1. Détection sur image statique** :

```bash
cd cascade_haar
python face_detection_test.py ABBA.png ../xml/face.xml
```

**2. Détection temps réel webcam** :

```bash
cd face_detection
python face_detection_cam.py ../xml/face.xml
# Appuyer sur 'q' pour quitter
```

### Gestion de multiples caméras

Pour choisir une caméra spécifique :

```python
cap = cv2.VideoCapture(0)  # Caméra par défaut
cap = cv2.VideoCapture(1)  # Deuxième caméra si disponible
```

---

## Résultats et performances

### Évaluation qualitative

| Critère | Performance | Commentaire |
|---------|-------------|-------------|
| **Visages frontaux** | ⭐⭐⭐⭐⭐ | Excellente détection |
| **Visages de profil** | ⭐ | Très limitée |
| **Conditions d'éclairage** | ⭐⭐⭐ | Sensible aux variations |
| **Vitesse d'exécution** | ⭐⭐⭐⭐⭐ | Temps réel fluide |
| **Faux positifs** | ⭐⭐⭐ | Dépendant des paramètres |

### Comparaison des configurations

| Configuration | Usage recommandé | Avantages | Inconvénients |
|---------------|------------------|-----------|---------------|
| **scaleFactor=1.1, minNeighbors=5** | Usage général | Équilibré | Quelques faux positifs |
| **scaleFactor=1.3, minNeighbors=3** | Détection rapide | Très rapide | Plus de faux positifs |
| **scaleFactor=1.05, minNeighbors=7** | Précision maximale | Très précis | Plus lent |

### Limitations et perspectives

**Limitations actuelles** :

- Sensibilité aux variations de pose (profil)
- Performance dégradée en faible éclairage
- Faux positifs sur objets ressemblant à des visages
- Pas d'identification des personnes

**Perspectives d'amélioration** :

- Combinaison de plusieurs cascades (face + profil)
- Préprocessing adaptatif de l'image
- Post-processing pour filtrer les faux positifs
- Migration vers des approches Deep Learning (MTCNN, YOLO-Face)

---

## Applications pratiques

### Cas d'usage démontrés

1. **Surveillance automatique** : Détection de présence humaine
2. **Interface homme-machine** : Suivi de visage pour commandes gestuelles
3. **Photographie automatique** : Déclenchement sur détection de visage
4. **Analyse de foule** : Comptage automatique de personnes

### Extensions possibles

1. **Détection multi-objets** : Utilisation d'autres cascades (yeux, sourires)
2. **Tracking temporel** : Suivi de visages entre frames successives
3. **Reconnaissance faciale** : Ajout d'identification après détection
4. **Analyse comportementale** : Détection d'expressions ou d'émotions

---

## Conclusion

Ce TP a permis de :

### ✅ **Acquérir les compétences fondamentales**

1. **Maîtriser** le principe des cascades de Haar
2. **Comprendre** l'impact des paramètres sur la détection
3. **Implémenter** un système de détection temps réel
4. **Développer** des fonctionnalités avancées (sauvegarde automatique)

### ✅ **Analyser les performances**

- **Points forts** : Rapidité, simplicité d'implémentation
- **Limitations** : Sensibilité aux variations de pose et d'éclairage
- **Paramétrage optimal** : Identification des configurations recommandées

### ✅ **Perspectives d'évolution**

Les cascades de Haar, bien qu'obsolètes pour les applications de pointe, restent **excellentes pour l'apprentissage** des concepts fondamentaux de la vision par ordinateur. Elles constituent une base solide pour comprendre :

- Les défis de la détection d'objets
- L'importance du paramétrage
- Les compromis vitesse/précision
- Les techniques de validation expérimentale

**Évolution naturelle** : Ce TP prépare l'transition vers les méthodes modernes basées sur les réseaux de neurones (YOLO, SSD, MTCNN) qui résolvent de nombreuses limitations identifiées.

---

## Ressources et références

### Documentation technique

- [OpenCV Face Detection Tutorial](https://docs.opencv.org/3.1.0/d7/d8b/tutorial_py_face_detection.html)
- [Real Python Face Recognition Guide](https://realpython.com/blog/python/face-recognition-with-python/)
- [Haar Cascade Training Guide](https://coding-robin.de/2013/07/22/train-your-own-opencv-haar-classifier.html)

### Cascades pré-entraînées

- [OpenCV Haar Cascades](https://github.com/opencv/opencv/tree/master/data/haarcascades)
- [Community Haar Classifiers](https://github.com/mrnugget/opencv-haar-classifier-training/tree/master/trained_classifiers)

### Références académiques

- Viola, P., & Jones, M. (2001). "Rapid object detection using a boosted cascade of simple features"
- Lienhart, R., & Maydt, J. (2002). "An extended set of Haar-like features for rapid object detection"

### Outils complémentaires

- **ChatGPT** : [Session de questions sur les cascades de Haar](https://chatgpt.com/share/68d1499b-0e94-8007-b6a9-03859c1eb036)
