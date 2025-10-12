# Détection de Tags ArUco – Compte Rendu de TP

## Introduction

La détection de marqueurs ArUco est une technique couramment utilisée en vision par ordinateur pour identifier des repères visuels simples et robustes. Ces marqueurs, constitués de motifs carrés en noir et blanc codant un identifiant unique, peuvent être détectés rapidement dans une image ou une vidéo. Grâce à leur simplicité et leur précision, ils permettent de définir des points de référence dans l’espace et d’interagir avec l’environnement réel de manière augmentée.

L’intérêt principal des ArUco réside dans leur robustesse face aux conditions variées (changement d’éclairage, perspective, bruit visuel) et dans la facilité d’extraction de leur position et orientation 3D à partir d’une simple caméra.

## Applications

Les marqueurs ArUco sont utilisés dans de nombreux domaines, parmi lesquels :

- **Réalité augmentée** : insertion d’objets virtuels (images, modèles 3D) dans un environnement réel en utilisant les tags comme repères.  
- **Robotique** : navigation autonome et localisation des robots dans un espace balisé avec des tags.  
- **Calibration de caméras** : utilisation des marqueurs comme références pour estimer les paramètres intrinsèques et extrinsèques d’une caméra.  
- **Systèmes de suivi** : suivi du mouvement d’objets ou de personnes équipés de tags ArUco.  
- **Interaction homme-machine** : reconnaissance de gestes ou d’objets tangibles pour créer des interfaces interactives.  

Ce TP a pour objectif de mettre en pratique la détection de tags ArUco, leur identification, ainsi que leur exploitation pour réaliser des applications de vision par ordinateur et de réalité augmentée.

## Code

Le code est fortement inspiré de ce [github](https://github.com/spmallick/learnopencv/tree/master/AugmentedRealityWithArucoMarkers)

La majorité de notre code est utilisation assez classique de opencv, avec la possibilité d'utiliser:

- image:
`python .\tag_test.py --image .\tag_image\aruco1_12.png`

- video:
`python .\tag_test.py --video .\tag_image\test.gif`

- webcam:
`python .\tag_test.py`

La partie importante du code est la suivante:

```python
#Load the dictionary that was used to generate the markers.
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    
    # Initialize the detector parameters using default values
    parameters =  cv.aruco.DetectorParameters()
    
    detector = cv.aruco.ArucoDetector(dictionary, parameters)
    
    # Detect the markers in the image
    try:
        markerCorners, markerIds, rejectedCandidates = detector.detectMarkers(frame)
        cv.aruco.drawDetectedMarkers(frame, markerCorners, markerIds)
```

On initialise notre detecteur avec un dictionnaire et des paramètres.

Les paramètres sont ceux par défault.
On va charger un dictionnaire de tag aruco: `DICT_4X4_50` (dans notre cas des 4X4, ce qui est bizarre étant donné qu'il notre en 6x6, mais pas si on lui donne le dictionnaire de 6x6).

Le dictionnaire contient donc 50 tag numéroté, ce qui veut dire qu'on va pouvoir identifier les tags.
Une fois les tags reconnu on les dessinera en affichant leur id.

![tag_recognition](/tp4/tag_image/tag_recognition.gif)

En introduction, on a vu qu'une des applications de la détection de tag est la réalité augmenté. On va pouvoir inserer une image sur un flux d'une webcam.

On pourra remplacer les tags:

![tag_recognition](/tp4/tag_image/tag_realite_augmente.gif)

Ou utilisation plus géneral, en avoir 4 pour former un rectangle:

![tag_recognition](/tp4/tag_image/reality_augmented.gif)