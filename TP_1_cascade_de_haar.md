# TP1

## Cascade de Haar: prise en main

```bash
cd cascade_haar
python .\face_detection_test.py .\ABBA.png ..\xml\face.xml
```

### Cascade de haar

Les cascades de Haar sont une méthode de détection d’objets (ex. visages).
Elles utilisent des Haar features (contrastes entre zones claires et sombres) pour caractériser un objet.
Grâce à l’image intégrale, ces features sont calculées très rapidement.
Une cascade de classifieurs est ensuite appliquée : chaque étape filtre les zones négatives, ne gardant que les régions prometteuses.
Cela rend la détection rapide mais sensible aux variations d’éclairage, de pose ou d’occlusion.
Aujourd’hui, elles sont surtout d’intérêt pédagogique, remplacées par des méthodes basées sur les réseaux de neurones.

### Code et configuration

```python
# Create the haar cascade
faceCascade = cv2.CascadeClassifier(cascPath)
if faceCascade.empty():
    logging.error("Failed to load cascade classifier.")
    sys.exit(1)
else:
    logging.info("Cascade classifier loaded successfully.")
```

On importe le classifieur `face.xml`, ce classifieur utilise le principe de la cascade de haar pour reconnaître des visages.

```python
faces = faceCascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30),
)
```

Après avoir passé l'image dans un filtre gris pour n'avoir plus que des nuances allant du blanc au noir, on y applique notre classifieur avec nos paramètres.

`faces` continent alors les coordonnées des boîtes contenant les visages:

### Exemples

Visage en rotation:

![rotation visage](/tp1/image_gif_readme/1_a.png)

![rotation visage](/tp1/image_gif_readme/1_b.png)

![image genere par ia](/tp1/image_gif_readme/1_a.png)

dessin:

![ebauche](/tp1/image_gif_readme/2_a.png)

![dessin](/tp1/image_gif_readme/2_b.png)

Paréidolie:

![Paréidolie](tp1/image_gif_readme/2_c.png)

![Paréidolie 2](tp1/image_gif_readme/2_d.png)

visage avec lunette:

![lunette casquette](/tp1/image_gif_readme/3_a.png)

![lunette zoom](/tp1/image_gif_readme/3_b.png)

famille:

![famille](/tp1/image_gif_readme/family.png)

Bizarre, sur la photo de famille, il y a des boîtes en plus mais pourquoi donc ?

### Parametres

On donne 3 paramètres a notre classifieur:

- scaleFactor -> 1.1
- minNeighbors -> 5
- minSize -> (30,30)

Chaqu'un gère des choses différentes dans le traitement:

- **minSize**
Commencons par le paramètre minSize, minSize gère la taille de l'image, effectivement notre classifieur trouve des visages grâces a des rectangles d'une taille, si l'image est trop grande pour ces rectangles, le classifieur aura tendance a voir des visages la ou il n'y en pas.
Ce qui est le cas pour la photo de famille, en augmentant le paramètre, on retrouve le bon nombre de visage:

![famille](/tp1/image_gif_readme/family_min_size_300.png)

Pour la suite, on a gardé exprès le mauvais paramètre, cela nous permet de mettre plus en lumière les différents paramètres.

- **scaleFactor**

scaleFactor est le facteur de réduction de l'image à chaque itération du classifieurs, par exemple, a 1.1 l'image sera réduite de 1.1 à chaque étape. Plus il est petit, plus on est précis mais plus on est lent, et inversement.

scaleFactor = 1.01

![famille](/tp1/image_gif_readme/family_scale_1_01.png)

*45 visages 21 secondes (45 car l'image est trop grande)*

scaleFactor = 1.5

![famille](/tp1/image_gif_readme/family_scale_1_5.png)

*5 visages en 0.6 secondes*

scaleFactor = 1.99

![famille](/tp1/image_gif_readme/family_scale_1_99.png)
1 visage

- **minNeighbors**

minNeighbors est le paramètre gérant le nombre minimum de rectangles voisins requis pour qu’un objet soit retenu comme détecté. Plus il est grand plus la détection est stricte et inversement.

minNeighbors = 2

![famille](/tp1/image_gif_readme/family_min_nei_2.png)

*16 visages*

minNeighbors = 7

![famille](/tp1/image_gif_readme/family_min_nei_7.png)

*9 visages*

minNeighbors = 50

![famille](/tp1/image_gif_readme/family_min_nei_50.png)

*1 visages*

## Cascade de Haar: traitements en temps réel via OpenCV

```bash
cd face_detection
python .\face_detection_cam.py ..\xml\face.xml
```

En modifiant le code pour utilisé une webcam à la place d'une image, à l'interieur d'une boucle while, on peut appliquer en direct notre classifieur sur la capture de la webcam:

```python
logging.info("Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    logging.error("Error: Could not open webcam.")
    exit()
else:
    logging.info("Webcam opened successfully.")

frame_count = 0
while True:
    ret, frame = cap.read()
```

![face detection](/tp1/image_gif_readme/face_detection.png)

![julien doré](/tp1/image_gif_readme/face_detection_with_julien.gif)

Il est possible de faire un screen de la boîte et de l'enregistrer:

```python
# If faces are detected, save individual face screenshots
    if len(faces) > 0:
        current_time = datetime.now()
        date_string = current_time.strftime("%Y%m%d_%H%M")
        
        for idx, (x, y, w, h) in enumerate(faces, 1):
            # Draw rectangle on the main frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract face ROI (Region of Interest)
            face_roi = frame[y:y+h, x:x+w]
            
            # Generate filename with date, time and face number
            filename = f"detection_{date_string}_{idx}.jpg"
            filepath = os.path.join(output_dir, filename)
            
            # Save the face screenshot
            cv2.imwrite(filepath, face_roi)
            logging.info(f"Saved face detection: {filename}")
```

exemple:

![face detection](/tp1/face_detection\face_detections\detection_20251003_2137_1.jpg)

## Information sur Création d'un classifieur

Lors de ce tp plusieurs questions ont été posées a ChatGPT, voici [un des chat](https://chatgpt.com/share/68d1499b-0e94-8007-b6a9-03859c1eb036
), avec une dernière question sur l'utilité et comment modifier le classifieur.
