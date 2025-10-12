# TP 2 : Tracking de balles colorées et estimation de distance

## Compte rendu de TP - Vision par Ordinateur

**Auteur** : Alix Degironde  
**Date** : Octobre 2025  
**Sujet** : Développement d'un système de tracking de balles colorées pour applications de contrôle de drones

---

## Objectifs du TP

Ce TP vise à développer les technologies nécessaires au contrôle d'un drone suivant une balle colorée :

1. **Détection et suivi** de balles de différentes couleurs (vert, bleu, rose, jaune)
2. **Gestion de scenarios complexes** (multiples balles, changement de cible)
3. **Apprentissage automatique** de nouvelles couleurs
4. **Estimation de distance** par interpolation et calibration caméra
5. **Intégration** dans un système de contrôle de drone

Le projet s'inspire du comportement démontré dans [cette vidéo](https://www.youtube.com/watch?v=_3697dtyOz4).

---

## Structure du projet

```plaintext
tp2/
├── couleur/                        # Scripts de tracking et apprentissage
│   ├── balls_tracker_tracking.py       # Script principal multi-couleurs
│   ├── apprentissage.py                # Apprentissage automatique de couleurs
│   ├── calcuc_dist.py                  # Estimation de distance en temps réel
│   ├── greenball_tracker.py            # Version originale (balle verte)
│   ├── autopylot_agent.py              # Logique de contrôle drone
│   ├── ball.mp4, ball2.mp4, ball3.mp4  # Vidéos de test
│   ├── ball4.mp4, ball5.webm, ball6.webm
│   └── requirements.txt                # Dépendances
├── chess_board/                    # Calibration caméra
│   ├── track.py                        # Script de calibration
│   ├── chess1.jpg ... chess12.jpg      # Images d'échiquier
│   ├── calibresult.png                 # Résultat de calibration
│   └── WIN_*.jpg                       # Photos de test
├── balle_distance/                 # Mesures pour interpolation
│   ├── 40cm.jpg, 50cm.jpg, 60cm.jpg    # Photos à distances connues
│   ├── 70cm.jpg, 82cm.jpg, 100cm.jpg
├── gif/                           # Démonstrations visuelles
│   ├── color_ball_*.gif               # Tracking par couleur
│   ├── learning_color.gif              # Apprentissage automatique
│   ├── calcul_distance.gif             # Estimation de distance
│   └── graph_calcul.png                # Graphique d'interpolation
└── README.md                      # Ce fichier
```

---

## Développements réalisés

### Question 1 : Analyse du code de base

**Objectif du code `balls_tracker.py`** :

- Détecter une balle verte dans une vidéo
- Suivre son mouvement en temps réel
- Afficher un point au centre de la balle détectée

**Technique utilisée** :

1. Flou gaussien pour réduire le bruit
2. Conversion BGR → HSV pour faciliter la détection couleur
3. Seuillage HSV avec bornes prédéfinies
4. Calcul du centroïde par moments d'image
5. Affichage du résultat avec OpenCV

### Question 2 : Tracking multi-couleurs

**Extension développée** : Support de 4 couleurs (vert, bleu, rose, jaune)

**Bornes HSV optimisées** :

```python
hsv_values = {
    "yellow": {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
    "blue":   {"lower": np.array([100, 180, 100]), "upper": np.array([130, 255, 255])},
    "green":  {"lower": np.array([40, 100, 100]), "upper": np.array([80, 200, 200])},
    "pink":   {"lower": np.array([145, 80, 50]),  "upper": np.array([170, 255, 255])}
}
```

**Utilisation** :

```bash
python balls_tracker_tracking.py ball3.mp4 pink    # Balle rose
python balls_tracker_tracking.py ball3.mp4 yellow  # Balle jaune
python balls_tracker_tracking.py 0 blue            # Webcam, balle bleue
```

**Résultats visuels** :

![Tracking balle jaune](/tp2/gif/color_ball_yellow.gif)
![Tracking balle bleue](/tp2/gif/color_ball_blue.gif)
![Tracking balle rose](/tp2/gif/color_ball_pink.gif)
![Tracking balle verte](/tp2/gif/color_ball_green.gif)

### Question 3 : Analyse du système de contrôle drone

**Architecture du système** :

1. **`greenball_tracker.py`** : Détection de balle verte
   - Retourne les coordonnées (x,y) du centroïde
   - Normalise la position relative au centre de l'image

2. **`autopylot_agent.py`** : Logique de contrôle drone
   - Implémente un contrôleur PID
   - Calcule les commandes de déplacement
   - Maintient le drone centré sur la cible

**Gestion de la distance** :

- Distance relative calculée entre position balle et centre image
- Normalisation entre -1 et 1 (0 = centré)
- Utilisation comme consigne pour les mouvements correctifs

### Question 4 : Problème des multiples balles

**Problème identifié** : Avec deux balles de même couleur, le tracking se fait sur le **barycentre** entre les deux balles, pas sur une balle spécifique.

**Conséquence** : Le drone suivrait un point abstrait entre les balles, comportement non pertinent.

**Solution proposée** : Tracker uniquement la **plus grosse balle détectée**.

### Question 5 : Implémentation du tracking "plus grosse balle"

**Algorithme développé** :

```python
if len(areas) > 0:
    max_area = max(areas)
    max_index = areas.index(max_area)
    largest_contour = valid_contours[max_index]
    # Utiliser largest_contour pour le tracking
```

**Avantages** :

- Suivi cohérent d'une balle spécifique
- Robuste aux variations mineures de taille
- Simple à implémenter

### Question 6 : Tests sur vidéos multi-balles

**Mise en œuvre** :

```bash
python balls_tracker_tracking.py ball6.webm pink largest
python balls_tracker_tracking.py 0 yellow largest
```

![Tracking plus grosse balle](/tp2/gif/largest.gif)

**Validation** : Le système suit effectivement la plus grosse balle, même en présence de multiples cibles.

### Question 8 : Problème de continuité

**Limitation identifiée** : Le tracking "plus grosse balle" manque de continuité temporelle.

**Problème** : Si une autre balle passe temporairement devant (apparaissant plus grosse), le système change brusquement de cible.

**Solution retenue** : Tracking de la **première balle rencontrée** avec mémorisation de position.

### Question 9 : Tracking avec continuité temporelle

**Algorithme de continuité** :

```python
if contouring_type == 'first':
    if not hasattr(track, "last_center") or track.last_center is None:
        # Première détection
        track.last_center = (x, y)
    else:
        # Chercher le contour le plus proche du dernier centre
        min_dist = float('inf')
        for i, cnt in enumerate(valid_contours):
            (x, y), _ = cv2.minEnclosingCircle(cnt)
            dist = np.hypot(x - last_center[0], y - last_center[1])
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        # Utiliser le contour le plus proche
```

**Utilisation** :

```bash
python balls_tracker_tracking.py ball6.webm pink first
python balls_tracker_tracking.py 0 pink first
```

![Tracking première balle](/tp2/gif/first_yellow_ball.gif)

**Avantages** :

- Continuité temporelle assurée
- Moins de "sauts" entre cibles
- Comportement plus prévisible pour le contrôle drone

### Question 10 : Apprentissage automatique de couleurs

**Fonctionnalité développée** : Apprentissage dynamique de nouvelles couleurs

**Méthode** :

1. Définition d'une zone ROI au centre de l'image
2. Sur pression de 'r', calcul de la couleur HSV moyenne dans la ROI
3. Génération automatique de bornes avec tolérances
4. Application immédiate pour le tracking

**Code d'apprentissage** :

```python
def learn_color(frame):
    # Extraction ROI centrale
    roi = frame[cy-roi_size:cy+roi_size, cx-roi_size:cx+roi_size]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    avg_hsv = cv2.mean(hsv_roi)[:3]
    
    # Génération bornes avec tolérances
    h_tol, s_tol, v_tol = 20, 60, 60
    lower = np.array([max(0, h_val - h_tol), max(50, s_val - s_tol), max(50, v_val - v_tol)])
    upper = np.array([min(179, h_val + h_tol), min(255, s_val + s_tol), min(255, v_val + v_tol)])
```

**Utilisation** :

```bash
python apprentissage.py
# Placer la balle dans la zone centrale
# Appuyer sur 'r' pour apprendre la couleur
```

![Apprentissage couleur](/tp2/gif/learning_color.gif)

**Avantages** :

- Adaptation automatique à de nouvelles couleurs
- Pas besoin de calibrer manuellement les bornes HSV
- Interface utilisateur simple

### Question 11 : Estimation de distance par interpolation

**Méthodologie** :

1. **Collecte de données** : Photos de balle à distances connues (40cm à 100cm)
2. **Mesures** : Diamètre apparent en pixels pour chaque distance
3. **Modélisation** : Relations mathématiques entre taille apparente et distance

**Données collectées** :

| Distance (cm) | Diamètre (px) |
|---------------|---------------|
| 40 | 96 |
| 50 | 78 |
| 60 | 67 |
| 70 | 56 |
| 82 | 51 |
| 100 | 40 |

**Modèles développés** :

**Modèles développés** :

1. **Linéaire** : $$Z(s) = -0.010424 \times s + 1.342580$$
2. **Quadratique** : $$Z(s) = 1.5337 \times 10^{-4} \times s^2 - 0.031313 \times s + 1.9982$$

**Principe physique** : Relation inverse entre taille apparente et distance

$$s = \frac{f \times S}{Z}$$

où :

- s = diamètre apparent (pixels)
- f = focale (pixels)  
- S = diamètre réel (4 cm)
- Z = distance caméra-objet

![Graphique interpolation](/tp2/gif/graph_calcul.png)

**Implémentation temps réel** :

```bash
python calcuc_dist.py
```

![Calcul distance](/tp2/gif/calcul_distance.gif)

**Résultats** :

- Modèle quadratique plus précis que linéaire
- Erreurs dues aux mouvements caméra et imprécisions de mesure
- Validation sur distances inconnues concluante

### Question 12 : Estimation par calibration caméra

**Approche par calibration** :

1. **Calibration avec échiquier** : 12 images d'échiquier 8×6
2. **Extraction paramètres intrinsèques** : matrice caméra et coefficients de distorsion
3. **Correction de distorsion** : `cv2.undistort()`
4. **Calcul direct** : Utilisation de la formule du modèle pinhole

**Code de calibration** :

```python
# Détection des coins d'échiquier
ret, corners = cv2.findChessboardCorners(gray, (8,6), None)

# Calibration caméra
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

# Correction de distorsion
dst = cv2.undistort(image, mtx, dist, None, newcameramtx)
```

**Paramètres extraits** :

- **Matrice intrinsèque** : focale fx, fy et centre optique cx, cy
- **Coefficients de distorsion** : k1, k2, k3 (radiale) + p1, p2 (tangentielle)

**Calcul direct de distance** :

$$Z = \frac{f \times S}{s}$$

où f est la focale extraite de la calibration.

**Comparaison avec Question 11** :

| Aspect | Interpolation (Q11) | Calibration (Q12) |
|--------|--------------------|--------------------|
| **Principe** | Empirique | Théorique |
| **Précision** | Dépendante des mesures | Plus robuste |
| **Robustesse** | Limitée aux conditions de mesure | Généralisable |
| **Complexité** | Simple | Plus complexe |

---

## Technologies et outils utilisés

### Bibliothèques principales

| Bibliothèque | Usage |
|--------------|--------|
| **OpenCV** | Traitement d'images, calibration caméra, détection contours |
| **NumPy** | Calculs matriciels, manipulation arrays |
| **argparse** | Interface ligne de commande |
| **logging** | Debugging et suivi d'exécution |
| **glob** | Recherche de fichiers pour calibration |

### Espaces colorimétriques

- **BGR** : Format natif OpenCV pour affichage
- **HSV** : Optimal pour détection couleur (Hue-Saturation-Value)
- **Avantages HSV** : Séparation teinte/luminosité, robustesse aux variations d'éclairage

### Techniques de traitement d'image

1. **Préprocessing** :
   - Flou gaussien (`cv2.GaussianBlur`)
   - Opérations morphologiques (érosion, dilatation)
   - Filtre médian (`cv2.medianBlur`)

2. **Détection** :
   - Seuillage HSV (`cv2.inRange`)
   - Détection de contours (`cv2.findContours`)
   - Calcul d'aires (`cv2.contourArea`)

3. **Tracking** :
   - Cercle englobant minimal (`cv2.minEnclosingCircle`)
   - Calcul de centroïdes
   - Suivi temporel par proximité

---

## Installation et utilisation

### Prérequis

```bash
pip install opencv-python numpy matplotlib
```

### Scripts principaux

- **Tracking multi-couleurs** :

```bash
# Webcam, balle rose, plus grosse balle
python balls_tracker_tracking.py 0 pink largest

# Vidéo, balle jaune, première balle
python balls_tracker_tracking.py ball3.mp4 yellow first
```

- **Apprentissage automatique** :

```bash
python apprentissage.py
# Placer balle au centre et appuyer sur 'r'
```

- **Estimation de distance** :

```bash
python calcuc_dist.py
# Affichage temps réel des distances estimées
```

- **Calibration caméra** :

```bash
cd chess_board
python track.py
# Génère calibresult.png avec correction distorsion
```

### Arguments disponibles

**balls_tracker_tracking.py** :

- `video` : Source vidéo (fichier ou "0" pour webcam)
- `color` : Couleur à tracker (green, blue, pink, yellow)
- `contouring_type` : Méthode de tracking (largest, first)

---

## Résultats et performances

### Évaluation du tracking

| Méthode | Précision | Continuité | Robustesse | Usage recommandé |
|---------|-----------|------------|------------|------------------|
| **Plus grosse balle** | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | Scènes simples |
| **Première balle** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Contrôle drone |
| **Apprentissage auto** | ⭐⭐⭐⭐ | N/A | ⭐⭐⭐⭐⭐ | Nouvelles couleurs |

### Estimation de distance

| Méthode | Précision | Facilité | Généralisation |
|---------|-----------|----------|----------------|
| **Interpolation** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| **Calibration** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

### Limitations identifiées

1. **Sensibilité à l'éclairage** : Variations HSV selon conditions lumineuses
2. **Occlusions partielles** : Difficultés si balle partiellement cachée
3. **Objets similaires** : Confusion possible avec objets de couleur proche
4. **Distance de mesure** : Précision dégradée aux grandes distances

---

## Applications pratiques

### Contrôle de drone

**Intégration avec autopylot_agent.py** :

1. Détection balle → coordonnées (x,y)
2. Calcul erreur par rapport au centre
3. Application contrôleur PID
4. Génération commandes de vol
5. Maintien automatique de la cible au centre

### Extensions possibles

1. **Multi-tracking** : Suivi simultané de plusieurs balles
2. **Prédiction de trajectoire** : Filtre de Kalman pour anticipation
3. **Reconnaissance de formes** : Extension au-delà des balles
4. **Interface graphique** : GUI pour paramétrage en temps réel

---

## Perspectives d'amélioration

### Algorithmes avancés

1. **Tracking robuste** :
   - Trackers OpenCV (CSRT, KCF, MOSSE)
   - Réseaux de neurones (YOLO, SSD)
   - Filtres particulaires

2. **Estimation de distance** :
   - Vision stéréoscopique
   - Structure from Motion
   - Deep learning pour estimation de profondeur

### Optimisations techniques

1. **Performance** :
   - Parallélisation GPU
   - Optimisation algorithmes
   - Réduction résolution pour temps réel

2. **Robustesse** :
   - Adaptation automatique des seuils
   - Gestion des variations d'éclairage
   - Détection d'occlusions

---

## Conclusion

Ce TP a permis de développer un système complet de tracking de balles colorées avec les fonctionnalités suivantes :

### ✅ **Réalisations accomplies**

1. **Tracking multi-couleurs** avec sélection dynamique
2. **Gestion de scenarios complexes** (multiples balles, continuité)
3. **Apprentissage automatique** de nouvelles couleurs
4. **Estimation de distance** par deux approches complémentaires
5. **Calibration caméra** pour corrections géométriques

### ✅ **Compétences acquises**

- Maîtrise des espaces colorimétriques (BGR, HSV)
- Techniques de traitement d'image avec OpenCV
- Algorithmes de tracking et de suivi d'objets
- Calibration caméra et géométrie projective
- Intégration dans un système de contrôle

### ✅ **Applications pratiques**

Le système développé constitue une base solide pour :

- Contrôle automatique de drones
- Systèmes de surveillance intelligente
- Applications de réalité augmentée
- Interfaces homme-machine gestuelles

Les techniques implémentées sont directement transférables vers des applications industrielles et de recherche en vision par ordinateur.

---

## Ressources et références

### Documentation technique

- [OpenCV Color Spaces](https://docs.opencv.org/3.2.0/df/d9d/tutorial_py_colorspaces.html)
- [HSV Values for OpenCV](https://stackoverflow.com/questions/10948589/choosing-correct-hsv-values-for-opencv-thresholding-with-inranges)
- [Camera Calibration with OpenCV](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)

### Projets connexes

- [ARDrone AutoPylot](https://github.com/fabricejumel/ARDroneAutoPylot)
- [Color Tracking ARDrone](https://github.com/JJLewis/ColorTracking-ARDrone2.0-Python)
- [OpenCV Hacks](https://github.com/fabricejumel/OpenCV-Python-Hacks)

### Ressources pédagogiques

- [Représentation des couleurs (Vidéo)](https://www.youtube.com/embed/CF4wuPLBaAA)
- [Drone Ball Tracking Demo](https://www.youtube.com/watch?v=_3697dtyOz4)
