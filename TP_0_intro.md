# G5_DEGIRONDE_ALIX

## 2. Suivi d’objets et de personnes

Un problème très récurrent de nos jours est la posture. Effectivement, nous passons de plus en plus de temps assis devant un écran, et notre dos en souffre beaucoup.
Une solution à ce problème peut être apportée via la vision d'une caméra et la détection d'une bonne ou mauvaise posture.

En utilisant le [code](https://github.com/spmallick/learnopencv/tree/master/Posture-analysis-system-using-MediaPipe-Pose) (GitHub présent dans le répertoire de learnopencv), on peut répondre à ce problème.
![body posture](/tp0/body_posture\body_posture.gif)

## 7. Reconnaissance d'activités et de gestes

La détection et la compréhension de l'humain par le robot sont des sujets très importants pour le futur.
Un futur où les robots seront amenés à interagir davantage avec le grand public, à gérer plus de choses ; comprendre l'humain devient alors essentiel.
Et l'un des aspects qui caractérise le plus les êtres vivants est les émotions. Heureusement pour les robots, les visages sont souvent très expressifs.
Grâce à la détection de visage et à un modèle entraîné sur des visages exprimant des émotions, on peut déterminer le sentiment affiché sur un visage.

C'est donc possible grâce au modèle : `emotion-ferplus-8.onnx`

![expression visage](/tp0/Facial-Emotion-Recognition/emotion_recognition.gif)

[lien github](https://github.com/spmallick/learnopencv/blob/master/Facial-Emotion-Recognition/expression_ssd_detect.py)

## 10. Détection d’anomalies et de défauts

Dans un monde où tout est de plus en plus automatisé, la détection d'anomalies devient de plus en plus importante.
Diverses solutions sont possibles, via la couleur ou des caractéristiques physiques.
Nous allons examiner une solution qui peut être utile dans notre cas.
Étudions la "edge detection" : on peut effectivement l'utiliser dans le cadre de la détection d'anomalies, mais on peut aussi la retrouver dans la navigation d'un robot, ou dans le déplacement d'un bras robotique pour aller saisir un objet.
On va voir que la détection de contours présente un autre avantage.

![edge dectection palet](/tp0/edge_detection/edge_palet.gif)

![edge dectection](/tp0/edge_detection/edge_example.gif)

Comme on peut le voir dans la vidéo, il n'existe pas une seul façon de réaliser cette détection, on a vu filtre différents et ce n'est que 3 parmis dans d'autre possibilitées.

[Edge Detection Using OpenCV](https://learnopencv.com/edge-detection-using-opencv/)
