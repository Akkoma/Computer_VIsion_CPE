# G5_DEGIRONDE_ALIX

Exécution du script :  
```bash
python .\balls_tracker_tracking.py ball.mp4
```

## TP Couleur

### Question 1

L’objectif du code `balls_tracker.py` est de détecter une balle d’une couleur définie dans le script. Plus précisément, une balle **verte** dans la vidéo `ball.mp4`.  
Une fois la balle détectée, un point est dessiné en son centre, et le script continue de suivre son mouvement en actualisant ce point au fil du temps.

---

### Question 2

En cherchant les codes HSV des couleurs sur Internet, on obtient une première approximation des bornes.  
En ajustant ensuite manuellement les valeurs selon la teinte, la saturation et la luminosité de la vidéo, nous obtenons :  

```python
hsv_values = {
    "yellow": {"lower": np.array([20, 100, 100]), "upper": np.array([30, 255, 255])},
    "blue":   {"lower": np.array([100, 180, 100]), "upper": np.array([130, 255, 255])},
    "green":  {"lower": np.array([40, 100, 100]), "upper": np.array([80, 200, 200])},
    "pink":   {"lower": np.array([145, 80, 50]),  "upper": np.array([170, 255, 255])}
}
```

Pour changer la couleur suivie, il suffit de passer le nom de la couleur en argument :  

```bash
python .\balls_tracker_tracking.py ball3.mp4 pink
```

Le code récupérera automatiquement les bonnes bornes HSV dans le dictionnaire.  

Exemples :  
- `python .\balls_tracker_tracking.py ball3.mp4 yellow`  
  ![Tracking balle jaune](/tp2/gif/color_ball_yellow.gif)  

- `python .\balls_tracker_tracking.py ball3.mp4 blue`  
  ![Tracking balle bleue](/tp2/gif/color_ball_blue.gif)  

- `python .\balls_tracker_tracking.py ball3.mp4 pink`  
  ![Tracking balle rose](/tp2/gif/color_ball_pink.gif)  

- `python .\balls_tracker_tracking.py ball3.mp4 green`  
  ![Tracking balle verte](/tp2/gif/color_ball_green.gif)  

---

### Question 3

- `greenball_tracker.py`: ce script permet la détection d'une balle verte
- `autopylot_agent.py` : ce script assure la gestion du pilotage du drone. Il met en œuvre différentes logiques de contrôle, comme un PID (Proportionnel–Intégral–Dérivé), et s’appuie sur une fonction principale action() qui reçoit en entrée la position de l’objet détecté. Sur cette base, il calcule et envoie les commandes de déplacement adaptées pour maintenir le drone centré sur la cible.

Le code greenball_tracker.py permet de détecter une balle verte dans l’image. Une fois la balle localisée, une distance relative entre la position de la balle et le centre de l’image est calculée. Cette valeur est normalisée entre -1 et 1, avec 0 correspondant au centre de l’image.
C’est cette distance qui sert de consigne pour induire le déplacement horizontal ou vertical du drone : une valeur négative ou positive indiquant la direction et l’intensité du mouvement correctif.

Le script utilise le même procédé que nous pour la détection :

- Application d’un flou gaussien pour réduire le bruit.
- Conversion de l’image en espace HSV.
- Filtrage à l’aide des seuils HSV de la couleur verte.
- Calcul du centroïde de la balle détectée.
- Récupération des coordonnées (𝑥,𝑦)

---

### Question 4

Dans la vidéo avec deux balles bleues, on observe que le point de suivi n’est pas placé au centre d’une balle précise mais entre les deux.  
Cela s’explique par le fait que le script détecte les deux balles et calcule le barycentre, ce qui amène le point au milieu.  
Dans ce cas, le drone ne suivrait pas une balle spécifique mais un point abstrait entre elles, ce qui n’est pas pertinent.  

Une solution courante consiste à suivre uniquement **la plus grosse balle détectée**, comme proposé dans [ce projet](https://github.com/JJLewis/ColorTracking-ARDrone2.0-Python/blob/master/Code/track.py).

---

### Question 5

Dans `greenball_tracker.py`, la solution implémentée consiste à sélectionner **la plus grande aire détectée** :  

```python
if len(areas) > 0:
    m = max(areas)
    maxIndex = 0
    for i in range(len(areas)):
        if areas[i] == m:
            maxIndex = i
    cnt = showingCNTs[maxIndex]
```

Ainsi, à chaque nouvelle itération, le script choisit la plus grande aire et suit cette balle, garantissant un suivi cohérent.

---

### Question 6

La différence de taille entre deux balles peut être subtile.  
Nous avons donc testé le script avec une autre vidéo contenant deux balles jaunes :  

- Tracking de la plus grosse balle rose via vidéo :  
  ```bash
  python .\balls_tracker_tracking.py ball6.webm pink largest
  ```

- Tracking de la plus grosse balle jaune via webcam :  
  ```bash
  python .\balls_tracker_tracking.py 0 yellow largest
  ```

![Tracking première balle jaune](/tp2/gif/largest.gif)

---

### Question 8

Le suivi basé uniquement sur la plus grosse balle manque de **continuité**.  
Par exemple, si une autre balle de la même couleur passe devant, l’algorithme change brusquement de cible.  

La solution retenue consiste à :  
- mémoriser le premier contour détecté (centre),  
- comparer ce centre aux contours de l’image suivante,  
- choisir le contour le plus proche,  
- mettre à jour le centre.  

✅ Avantage : simple à implémenter.  
⚠️ Inconvénient : si deux balles sont très proches, le suivi peut “sauter”.  

Une autre solution plus robuste serait d’utiliser les **trackers OpenCV** :  
- `cv2.TrackerCSRT_create()`  
- `cv2.TrackerKCF_create()`  

---

### Question 9

Code de la solution (tracking de la première balle rencontrée) :  

```python
if contouring_type == 'first':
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
```

- Tracking de la première balle rose via vidéo :

  ```bash
  python .\balls_tracker_tracking.py ball6.webm pink first
  ```

- Tracking de la première balle rose via webcam :  

  ```bash
  python .\balls_tracker_tracking.py 0 pink first
  ```

- Exemples :

![Video about tracking largest ball](/tp2/gif/first_yellow_ball.gif)

---

### Question 10

Au lieu de définir manuellement les bornes HSV d’une couleur précise, nous avons modifié le script pour qu’il attende un événement clavier (pression de la touche `r`).
Lorsque l’événement est détecté, le programme calcule la valeur moyenne HSV dans une zone centrale de l’image (où se trouve la balle à apprendre) et génère automatiquement des bornes :

```python
lower = np.array([
        max(0, h_val - h_tol),
        max(50, s_val - s_tol),
        max(50, v_val - v_tol)
    ], dtype=np.uint8)

    upper = np.array([
        min(179, h_val + h_tol),
        min(255, s_val + s_tol),
        min(255, v_val + v_tol)
    ], dtype=np.uint8)
```

La suite du code est classique, avec la detection de la balle de couleur apprise.
Petite nouveauté, l'affichage du masque pour mettre en valeur la detection de la couleur apprise.
Apprentissage automatique de la couleur d’une balle (via webcam) :  

```bash
python apprentissage.py
```

![Apprentissage couleur](/tp2/gif/learning_color.gif)

---

### Question 11

Pour estimer la distance de la balle par interpolation :  

- nous avons pris des photos à différentes distances connues,  
- mesuré le diamètre apparent en pixels,  
- établi la relation empirique :  
  \[ s = \frac{f \cdot S}{Z} \]

où :

- \(S\) = diamètre réel de la balle,  
- \(Z\) = distance caméra-balle,  
- \(f\) = focale en pixels,  
- \(s\) = diamètre apparent (px).  

Exemple de données :

- S = 4 cm  
- Z = 40 cm → s = 96 px  
- Z = 50 cm → s = 78 px  
- Z = 60 cm → s = 67 px  
- Z = 70 cm → s = 56 px  
- Z = 100 cm → s = 40 px  

Grâce à ces mesures et à ChatGPT qui a fait la régression, nous avons obtenu deux équations :  

- **Linéaire** :  
  \[ Z(s) = -0.010424 \cdot s + 1.342580 \]

- **Quadratique** :  
  \[ Z(s) = 1.5337 \times 10^{-4} \cdot s^2 - 0.031313 \cdot s + 1.9982 \]

![image](/tp2/gif/graph_calcul.png)

![Calcul distance](/tp2/gif/calcul_distance.gif)

Le modèle quadratique est plus précis, tandis que le modèle linéaire reste limité par les mouvements de caméra et les imprécisions de mesure du diamètre.

---

### Question 12

Dans cette question, nous avons utilisé la **calibration caméra** avec OpenCV.  
À l’aide d’un motif d’échiquier, nous avons estimé :

- la **matrice intrinsèque** (focale, centre optique),  
- les **coefficients de distorsion** (radiale et tangentielle).  

Grâce à `cv2.undistort()`, nous avons corrigé la déformation de l’image.  
Nous pouvons alors mesurer plus précisément le diamètre de la balle en pixels et utiliser directement la formule du modèle pinhole :  

\[ Z = \frac{f \cdot S}{s} \]

où \(f\) est la focale extraite de la calibration.  

Ainsi, contrairement à la question 11 où nous avons interpolé expérimentalement, ici la distance est calculée automatiquement à partir des paramètres réels de la caméra, ce qui est **plus robuste et plus précis**.

---
