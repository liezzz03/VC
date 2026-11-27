# Descripción

Este repositorio contiene la práctica 5 de Visión por Computador: dos prototipos que **reaccionan a la información extraída del rostro** en tiempo real con la webcam, usando los detectores y *landmarks* faciales de DeepFace. Las tareas desarrolladas incluyen:

- Detección de caras y de sus elementos faciales (ojos y nariz) con el detector **YuNet**, disponible como backend de DeepFace.
- **Prototipo 1 · Filtro de emociones con hámsters:** entrenamiento de una **CNN propia** que clasifica la emoción de la cara en 7 clases, y filtro en tiempo real que coloca sobre la cabeza un hámster distinto según la emoción (con versión "intensa" cuando la confianza es alta).
- **Prototipo 2 · Flappy de nariz:** versión del juego *Flappy Bird* en la que el pájaro está en la **nariz** del jugador y hay que esquivar las tuberías moviendo la cabeza, con un sombrero de vaquero sobre la cabeza del jugador y otro sobre el pájaro.
- Propuesta de dos escenarios de aplicación, uno por prototipo.

No se han realizado las opciones extra del enunciado (comparativa con modelos clásicos y con `DeepFace.analyze`).

Todo el flujo está en un único [cuaderno](P5_filtro_emociones.ipynb), ejecutado en local con VS Code.

# Contenido

## Entorno

El entorno se crea con Anaconda:

```bash
conda create --name VC_P5 python=3.11.5
conda activate VC_P5
pip install matplotlib mtcnn tensorflow deepface tf-keras opencv-python==4.12.0.88
pip install seaborn scikit-learn tqdm ipykernel
```

En VS Code hay que seleccionar el kernel `VC_P5` para el cuaderno. La primera vez que se ejecuta un filtro se descargan automáticamente los pesos de YuNet (`~/.deepface/weights/face_detection_yunet_2023mar.onnx`), así que hace falta conexión a internet.

## Máquina de pruebas

Todos los tiempos de este documento se midieron en la misma máquina: portátil **Acer** con Windows, Python 3.11.5, TensorFlow 2.21.0 y OpenCV 4.12.0.88. **No se usó GPU:** TensorFlow 2.11 o superior no la aprovecha en Windows nativo, así que el entrenamiento y la inferencia se hicieron en CPU.

## Archivos de la entrega

| Archivo | Descripción |
|---|---|
| `P5_filtro_emociones.ipynb` | Cuaderno completo con las salidas ejecutadas (entrenamiento, evaluación y los dos filtros) |
| `emotion_model.keras` | CNN entrenada (14,4 MB), mejor época según la validación |
| `labels.json` | Orden de las clases usado al entrenar (necesario para el filtro) |
| `datasetpreprocesado/` | Dataset de emociones, una carpeta por clase |
| `emociones/` | 10 imágenes de hámster: una por emoción y las versiones intensas `angry90`, `happy90` y `sad90` |
| `hamster-emotions.mp4` | [Vídeo](hamster-emotions.mp4) del primer filtro |
| `flappy.mp4` | [Vídeo](flappy.mp4) del segundo filtro |

# Prototipo 1: filtro de emociones con hámsters

## Dataset

Se utiliza un conjunto de imágenes de caras en **escala de grises de 48×48 píxeles** con 7 emociones, organizado en una carpeta por clase.

![Distribución de clases](resultados/distribucion_clases.png)

| Clase | Imágenes | Peso de clase |
|---|---|---|
| angry | 2174 | 1,26 |
| disgust | 624 | 4,37 |
| fear | 1587 | 1,72 |
| happy | 5200 | 0,52 |
| neutral | 6275 | 0,43 |
| sad | 1696 | 1,61 |
| surprise | 1549 | 1,76 |
| **Total** | **19105** | |

El conjunto está **desbalanceado**: `neutral` y `happy` tienen entre 3 y 10 veces más imágenes que `disgust`, `fear`, `surprise` o `sad`. Se compensa con pesos de clase (`compute_class_weight("balanced")`) en la función de pérdida.

La división es **estratificada** (conserva la proporción de cada clase) y con semilla fija (42): **70 % entrenamiento (13373), 15 % validación (2866) y 15 % test (2866)**. La validación sirve para elegir la mejor época y el test sólo se usa en la evaluación final.

## Modelo: CNN propia

Se entrena desde cero una red convolucional pequeña, **1.242.151 parámetros** (4,74 MB), pensada para funcionar en tiempo real en CPU:

```
Entrada 48×48×1 -> Rescaling(1/255)
-> Data augmentation (giro horizontal, rotación 8 %, zoom 10 %, traslación 8 %)
-> 4 bloques [Conv3×3 -> BatchNorm -> ReLU] ×2 -> MaxPool -> Dropout
       filtros 32 -> 64 -> 128 -> 256   |   dropout 0,20 -> 0,25 -> 0,30 -> 0,35
-> GlobalAveragePooling -> Dense(256, ReLU) -> Dropout(0,5) -> Dense(7, softmax)
```

Decisiones de diseño:

- **Entrada en gris y 48×48:** las expresiones se distinguen por la forma (boca, cejas), no por el color, y reduce el coste.
- **Bloques Conv-Conv-Pool con filtros crecientes:** pasan de rasgos simples (bordes) a rasgos de más alto nivel.
- **BatchNormalization, Dropout creciente y `GlobalAveragePooling`:** estabilizan el entrenamiento y reducen el sobreajuste.
- **Data augmentation dentro del modelo** (sólo activa al entrenar): hace al modelo más robusto a la pose y la posición reales de la webcam.
- **El reescalado /255 va dentro del modelo,** así el filtro en tiempo real sólo tiene que pasarle la cara en gris 48×48.

## Entrenamiento

```py
model.compile(optimizer=Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(Xtr, y_train, validation_data=(Xva, y_val), epochs=60, batch_size=64,
          class_weight=class_weight, callbacks=[EarlyStopping, ReduceLROnPlateau, ModelCheckpoint])
```

- **`EarlyStopping`** (sobre `val_accuracy`, paciencia 10, restaura los mejores pesos), **`ReduceLROnPlateau`** (factor 0,5, paciencia 4, sobre `val_loss`) y **`ModelCheckpoint`** (guarda el mejor modelo según `val_accuracy`).

![Entrenamiento](resultados/entrenamiento.png)

El entrenamiento se detuvo en la época **45** de las 60 posibles por *early stopping*, y la **mejor época fue la 35** (`val_accuracy` = 0,672). La tasa de aprendizaje bajó de 1e-3 a 5e-4 (época 7), a 2,5e-4 (época 22) y a 1,25e-4 (época 43). Tardó **3904 s (≈ 65 min) en CPU**.

Observaciones sobre las curvas:

- La precisión de validación **oscila mucho al principio** (por ejemplo, un pico de `val_loss` de ≈2,4 en la época 5) y se estabiliza al bajar la tasa de aprendizaje.
- La precisión de validación queda **por encima de la de entrenamiento** durante todo el entrenamiento (≈0,67 frente a ≈0,63 al final). Es normal con *dropout* y *data augmentation* activos sólo en entrenamiento, y es señal de que **no hay sobreajuste**. Las curvas de pérdida tampoco se separan.
- Las curvas seguían mejorando lentamente cuando se paró, así que el modelo probablemente tiene margen con más épocas o con una red mayor.

## Resultados en test

Evaluación sobre las 2866 imágenes de test, que no se usaron ni para entrenar ni para elegir la época:

| Clase | Precisión | Recall | F1 | Imágenes |
|---|---|---|---|---|
| angry | 0,47 | 0,51 | 0,49 | 326 |
| disgust | 0,82 | 0,68 | 0,74 | 94 |
| fear | 0,40 | 0,33 | 0,36 | 238 |
| happy | 0,84 | 0,79 | 0,82 | 780 |
| neutral | 0,71 | 0,69 | 0,70 | 941 |
| sad | 0,36 | 0,45 | 0,40 | 255 |
| surprise | 0,68 | 0,78 | 0,73 | 232 |
| **Global** | | | **accuracy 0,655 · macro-F1 0,606** | 2866 |

La latencia de inferencia imagen a imagen (lo que ocurre en el filtro en vivo) es de **41,0 ms por imagen** en CPU.

![Matriz de confusión](resultados/matriz_confusion.png)

### Discusión de los resultados

- **Las emociones con rasgos más marcados se reconocen mejor:** `happy` (F1 0,82), `disgust` (0,74) y `surprise` (0,73). Con 7 clases, el azar daría un 14 %, así que el modelo aprende de forma clara, pero el resultado global (0,655) es **modesto**.
- **`fear`, `sad` y `angry` son las clases débiles** (F1 entre 0,36 y 0,49). La matriz de confusión muestra que se confunden entre sí y con `neutral`: sólo un 33 % de los `fear` se clasifican bien y el resto se reparte entre `angry` (17 %), `surprise` (18 %), `sad` (16 %) y `neutral` (14 %); los `sad` se confunden con `neutral` (27 %) y `angry` (15 %). Son expresiones sutiles y parecidas entre sí a 48×48 píxeles en gris.
- **`disgust` va bien (F1 0,74) pese a tener muy pocas imágenes** (624), lo que indica que los pesos de clase cumplen su función. Aun así, el 28 % de los `disgust` se clasifican como `angry`.
- **`neutral` actúa como clase "refugio":** es la clase más numerosa y recibe una parte importante de los errores de las emociones sutiles (`sad` 27 %, `angry` 19 %, `fear` 14 %), lo que encaja con que en la práctica el modelo tienda a `neutral` cuando duda.
- **Limitaciones de la evaluación:** una sola división y una sola ejecución (sin validación cruzada ni repeticiones con otras semillas), así que diferencias de uno o dos puntos no son significativas.

## Del modelo al filtro en tiempo real

El filtro  abre la webcam y, para cada fotograma:

1. **Detección y landmarks:** `DeepFace.extract_faces` con el backend **`yunet`** devuelve la caja de la cara y la posición de los ojos. En las pruebas iniciales (con OpenCV 5.x) los backends `opencv`, `ssd`, `retinaface` y `mediapipe` no funcionaron en este entorno y sólo lo hicieron `mtcnn` y `yunet`; se eligió YuNet por ser un detector ligero y rápido, adecuado para tiempo real en CPU.
2. **Emoción:** se recorta la cara, se pasa a gris, se redimensiona a 48×48 y se clasifica con la CNN.
3. **Robustez:** se promedian las probabilidades de los **últimos 4 fotogramas** para evitar parpadeos entre emociones; si se pierde la cara, el historial se vacía para no arrastrar la emoción anterior; se ignoran caras de menos de 60 px de ancho.
4. **Corrección de sesgo:** la CNN tiende a `neutral` y `happy` con caras de webcam, así que las probabilidades suavizadas se multiplican por un peso por clase y se renormalizan antes de decidir. Los pesos se ajustaron a mano probando gestos delante de la cámara.

   | angry | disgust | fear | happy | neutral | sad | surprise |
   |---|---|---|---|---|---|---|
   | 1,6 | 1,5 | 1,8 | 0,9 | 0,5 | 1,3 | 1,2 |

5. **Reacción:** se coloca el hámster de la emoción detectada **sobre la cabeza**, apoyado en la parte superior de la caja de la cara y con un tamaño de 1,2 veces el ancho de la cara. Con una confianza del **80 % o más** se usa la versión intensa (`angry90`, `happy90`, `sad90`); para el resto de emociones no hay versión intensa y se usa la normal.
6. **Inclinación de la cabeza:** con la posición de los **dos ojos** (landmarks) se calcula el ángulo de la línea entre ellos y se rota el hámster para que siga la inclinación de la cabeza. El ángulo también se suaviza.

El filtro muestra en pantalla la emoción, las tres probabilidades más altas y los fotogramas por segundo. Se cierra con **`q`** o **ESC**.

_Limitaciones:_ el modelo sólo se entrenó con el conjunto de datos de arriba y no con caras de webcam, así que funciona peor en la práctica que en test. Con gestos poco exagerados es difícil que salgan `fear`, `sad` o `angry`; en las pruebas, `surprise` y `angry` tienden a aparecer sobre todo al abrir mucho la boca, lo que sugiere que el modelo se apoya demasiado en ese rasgo. Los pesos de corrección están ajustados a mano para una cámara y una persona, no se han validado de forma cuantitativa. Una posible diferencia de encuadre entre las caras del dataset y la caja de YuNet puede contribuir a este desajuste, pero no se ha comprobado.

https://github.com/user-attachments/assets/01814986-2ec4-4196-bfcf-525215e993b1

# Prototipo 2: Flappy de nariz

Versión del juego *Flappy Bird* controlada con la cara. El vídeo de la webcam hace de fondo, y sobre él se dibujan las tuberías, el pájaro y los sombreros. **Todos los gráficos (pájaro, tuberías y sombrero) se dibujan por código con OpenCV**, no hay imágenes externas.

## Cómo se juega

- **Pájaro = nariz:** el pájaro está exactamente en el *landmark* de la nariz (con un suavizado). Se mueve moviendo la cabeza.
- **Objetivo:** esquivar las tuberías que llegan por la derecha, pasando por el hueco. Cada tubería superada suma un punto.
- **Fin de la partida:** el pájaro choca con una tubería (`ESPACIO` reinicia, `q` o `ESC` sale). Es una partida **infinita**: la dificultad sube con la puntuación.
- **Cuenta atrás** de 3 s antes de empezar y **pausa automática** si se pierde la cara, para que no se pierda por un fallo del detector.

## Uso de detector y landmarks

| Landmark | Uso |
|---|---|
| Nariz | Posición del pájaro (x e y); su velocidad vertical inclina al pájaro y activa el aleteo |
| Ojos | Tamaño del sombrero (distancia entre ojos), posición (sobre el punto medio de los ojos, subiendo según la inclinación de la cabeza) y ángulo (la línea entre los ojos) |

Los cinco puntos que da YuNet (ojos, nariz y comisuras de la boca) se obtienen llamando directamente a `cv2.FaceDetectorYN` con los mismos pesos que DeepFace usa para su backend `yunet`, porque `DeepFace.extract_faces` sólo devuelve los ojos y no la nariz. Si esa clase no estuviera disponible, el código recurre a `DeepFace.extract_faces` y **estima la nariz** a partir de los ojos. Se puede cambiar de detector con la variable `DETECTOR` (`"yunet"`, `"mtcnn"` o cualquier backend de DeepFace), y reducir su coste con `DETECT_SCALE` y `DETECT_EVERY`.

El sombrero se coloca **a partir de los ojos y no de la caja de la cara**, porque la caja del detector es más ruidosa. Así sigue con naturalidad la inclinación de la cabeza. El sombrero del pájaro va dibujado en el propio sprite del pájaro, de modo que se mueve y gira con él. Opcionalmente se puede sustituir el sombrero dibujado por un PNG con transparencia llamado `sombrero.png`.

## Dificultad y robustez

| Parámetro | Valor |
|---|---|
| Velocidad inicial de las tuberías | 0,30 anchos de pantalla por segundo (+3 % por punto, máximo ×1,8 a partir de ≈27 puntos) |
| Hueco entre tuberías | 38 % del alto al empezar, se estrecha 0,4 puntos porcentuales por punto hasta un mínimo del 27 % (a partir de ≈28 puntos) |
| Altura del centro del hueco | Entre el 28 % y el 72 % del alto, y cambia como máximo un 22 % del alto respecto a la tubería anterior, para que siempre sea alcanzable con la cabeza |
| Colisión | Círculo de radio el 36 % del ancho del pájaro: algo menor que el dibujo, así el juego es algo permisivo |
| Suavizado de la nariz | Media móvil exponencial (`NOSE_SMOOTH = 0,45`) |

Además, el movimiento usa el tiempo real entre fotogramas (con un máximo de 0,1 s), de modo que la velocidad del juego no depende de los fotogramas por segundo del equipo.

https://github.com/user-attachments/assets/e1cb3190-2fa9-4379-9ab7-255afb7e46f1

# Ejecución

1. Crear y activar el entorno (ver arriba) y abrir el cuaderno en VS Code con el kernel `VC_P5`.
2. **Filtro de emociones:** si se quiere reentrenar, colocar el dataset en `datasetpreprocesado/` y ejecutar las celdas de entrenamiento y evaluación, que generan `emotion_model.keras` y `labels.json`. Si ya existen esos dos archivos junto al cuaderno, basta con ejecutar la celda de importaciones y la del filtro. La carpeta `emociones/` debe estar junto al cuaderno.
3. **Flappy:** ejecutar la última celda (es independiente de las demás y lleva sus propias importaciones).

Si la ventana de OpenCV se queda sin responder dentro de Jupyter, el mismo código se puede guardar como un `.py` y ejecutarse desde la terminal.

# Autoría

Este trabajo ha sido realizado por [_Paula Lijun Nuez Hernández_](https://github.com/liezzz03) del grupo 25, como parte de una práctica de visión por computador en el entorno académico.

# Bibliografía

Durante el desarrollo de la práctica se consultaron o utilizaron las siguientes fuentes:

- [DeepFace](https://github.com/serengil/deepface) (Sefik Ilkin Serengil), detección de caras y *landmarks*
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (OpenCV Zoo), detector de caras con 5 *landmarks*
- Documentación oficial de [TensorFlow / Keras](https://www.tensorflow.org/api_docs) y de [OpenCV](https://docs.opencv.org)
- [Dataset](https://github.com/Emilmrk/preprocessed-facial-emotions-224)
- [Claude](https://claude.ai) como asistente a la redacción del README y [Gemini](https://gemini.google.com/app) para el desarrollo de las tareas.
