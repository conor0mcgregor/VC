# Práctica 5 — Biometría: detección y caracterización de caras

Proyecto de la asignatura **Visión por Computador (ULPGC)** centrado en la
detección de rostros y en la extracción de información biométrica para
construir prototipos que reaccionen a la cara del usuario.

El enunciado pide **dos escenarios de aplicación**:

1. Uno que use un **modelo biométrico entrenado por el alumnado**.
2. Otro de **temática libre**.

Este repositorio resuelve ambos con dos desarrollos independientes dentro de
`devop/`:

| Parte | Prototipo | Idea |
|---|---|---|
| **Parte 1** | *Racistaneitor / Racistador definitivo* | Filtro de webcam que estima la etnia aparente y aplica efectos temáticos (sombreros, bigote, barba, fondo, audio...). Incluye el modelo propio entrenado con FairFace. |
| **Parte 2** | *Eat or Trash* | Juego mínimo de reflejos: abrir la boca o inclinar la cabeza para decidir si un objeto es comida o no. |

> La Parte 1 es un prototipo satírico de clase, no un sistema biométrico real.
> Las predicciones son una estimación estadística de la **apariencia**, no de
> la identidad de nadie.

---

## Documentación detallada

Este README es solo una visión general. Los detalles técnicos, resultados y
modo de uso están en los documentos ya existentes:

| Documento | Qué contiene |
|---|---|
| [`profe/README.md`](profe/README.md) | Enunciado de la práctica, detectores de caras, MediaPipe, análisis facial y tarea propuesta. |
| [`devop/parte1/doc/entrenamiento_clasificador_etnias.md`](devop/parte1/doc/entrenamiento_clasificador_etnias.md) | Entrenamiento del clasificador: FairFace, pipeline, arquitectura, las 3 fases, métricas, discusión y uso del modelo. |
| [`devop/parte1/extras/README.md`](devop/parte1/extras/README.md) | Comparativa de la CNN propia con HOG + SVM y con `DeepFace.analyze`: precisión, latencia, tamaño y matrices de confusión. |
| [`devop/parte2/README.md`](devop/parte2/README.md) | Instalación, controles, reglas y detalles de implementación de *Eat or Trash*. |

---

## Estructura del proyecto

```text
P5/
├── profe/                       Enunciado y material de la práctica
├── devop/
│   ├── parte1/                  Prototipo 1: filtros por etnia aparente
│   │   ├── main.py              Bucle de webcam y controles
│   │   ├── deteccion_cara.py    Detector YuNet y selección de la cara principal
│   │   ├── race_classifier.py   Carga del modelo y predicción
│   │   ├── analizador_class.py  Agregación temporal de predicciones
│   │   ├── procesador_racistadas.py  Efectos y audio por clase
│   │   ├── efectos_cara.py      Sombreros, bigote, barba y bindi
│   │   ├── cambiar_fondo_frame.py    Segmentación y cambio de fondo
│   │   ├── reproductor_audio.py      Reproducción con pygame
│   │   ├── audios/              Efectos de sonido
│   │   ├── imagenes/            Overlays y fondos
│   │   ├── models/              YuNet ONNX y race_cnn.keras
│   │   ├── doc/                 Notebook y memoria del entrenamiento
│   │   └── extras/              Comparativa con modelos clásicos y DeepFace
│   └── parte2/                  Prototipo 2: Eat or Trash
│       ├── game.py              Bucle, cámara, puntuación y estados
│       ├── gesture_detector.py  MediaPipe: boca abierta e inclinación
│       ├── renderer.py          Interfaz de espera, partida y Game Over
│       ├── resources.py         Carga de los PNG con transparencia
│       ├── comida/              Objetos comestibles
│       ├── no_comida/           Objetos no comestibles
│       └── models/              Modelo face_landmarker.task
└── readme.md
```

---

## Parte 1 — Filtro por etnia aparente

### Qué hace

El prototipo abre la webcam, detecta la cara más grande de la escena y estima
su etnia aparente entre las 7 clases de FairFace. A partir de la clase
predicha aplica un efecto temático y un audio. El jugador puede lanzar el
análisis con `Enter`, limpiar el resultado con `R` y salir con `Q`.

### Pipeline

```text
webcam
  └─ YuNet (cara más grande)
      └─ recorte de la cara → 224×224
          └─ MobileNetV2 propia (7 clases)
              └─ 20 muestras ponderadas por confianza²
                  └─ etiqueta estable
                      └─ overlay + cambio de fondo + audio
```

### Piezas principales

- **Detección**: YuNet (`face_detection_yunet_2026may.onnx`) frente a Haar;
  se queda con la cara de mayor área.
- **Clasificación**: MobileNetV2 preentrenada en ImageNet y ajustada por
  transfer learning en tres fases (cabeza, fine-tuning parcial y fine-tuning
  completo). El entrenamiento y los resultados están en la memoria enlazada.
- **Estabilización**: se acumulan 20 predicciones con confianza mínima y se
  combinan ponderándolas por `confianza²`, de modo que los frames dudosos
  pesan menos.
- **Efectos**: sombreros, bigote, barba y bindi se escalan y rotan según la
  línea de los ojos; el fondo se sustituye con la segmentación de persona de
  MediaPipe.
- **Audio**: cada clase dispara un sonido distinto mediante `pygame`.

La memoria de entrenamiento explica el dataset, el pipeline de datos, las
métricas por clase y las limitaciones del modelo. Los **extras** comparan esta
CNN con HOG + SVM y con `DeepFace.analyze`, y concluyen que la CNN propia
ofrece el mejor equilibrio entre precisión, tamaño y velocidad en CPU para
este problema.

### Cómo ejecutarlo

Desde la raíz del repositorio:

```powershell
cd P5\devop\parte1
python main.py
```

Requiere el entorno `VC_P5` con OpenCV, TensorFlow/Keras, MediaPipe y pygame.
El enunciado y las instrucciones de instalación del entorno están en
[`profe/README.md`](profe/README.md).

---

## Parte 2 — Eat or Trash

### Qué hace

Juego arcade mínimo controlado con gestos faciales. Aparece un objeto en el
centro de la pantalla y hay que decidir rápido:

- **Comida** → abrir la boca.
- **No comida** → inclinar la cabeza hacia cualquiera de los dos lados.

La puntuación se muestra durante la partida y en el Game Over. Al perder, se
reinicia con `Espacio`; `Esc` sale.

### Pipeline

```text
webcam
  └─ MediaPipe Face Landmarker (blendshapes + landmarks)
      ├─ jawOpen                     → comer
      └─ ángulo de la línea de ojos  → tirar
          └─ suavizado + confirmación + re-armado
              └─ puntuación y temporizador
```

### Piezas principales

- **MediaPipe Face Landmarker** en modo imagen, con blendshapes activados.
- **Boca**: `jawOpen` supera un umbral configurable.
- **Cabeza**: se mide el ángulo de la línea entre las comisuras externas de
  los ojos (landmarks 33 y 263). Se usa el valor absoluto, así que sirve
  inclinar hacia izquierda o derecha.
- **Estabilidad**: suavizado exponencial, tiempo de confirmación, cooldown y
  necesidad de volver a una postura neutra antes de aceptar otro gesto.
- **Recursos**: los PNG de `comida/` y `no_comida/` se cargan en memoria
  conservando el canal alfa; los originales no se modifican.

Las reglas, la instalación, los controles y los umbrales ajustables están
detallados en [`devop/parte2/README.md`](devop/parte2/README.md).

### Cómo ejecutarlo

```powershell
cd P5\devop\parte2
pip install -r requirements.txt
python game.py
```

---

## Decisiones técnicas comunes

- **OpenCV** como base de captura, dibujo y tratamiento de imágenes en ambos
  prototipos.
- **Modelos ligeros** pensados para CPU y webcam en tiempo real:
  YuNet para detección, MobileNetV2 para clasificación y MediaPipe Face
  Landmarker para gestos.
- **Estabilización temporal** en los dos desarrollos: la Parte 1 promedia
  predicciones ponderadas; la Parte 2 exige confirmación y re-armado neutral.
- **Assets locales**: modelos, imágenes y audios viven dentro de cada parte y
  las rutas se construyen desde la ubicación de cada archivo, sin rutas
  absolutas.
- **Separación de responsabilidades**: detección, clasificación, efectos,
  lógica de juego e interfaz están en módulos distintos para poder probarlos
  y ajustarlos por separado.

---

## Limitaciones y consideraciones

- La etnia estimada es **aparente** y subjetiva. El modelo devuelve una
  probabilidad, no una identidad, y puede fallar especialmente en clases con
  rasgos solapados. No debe usarse para tomar decisiones sobre personas.
- El prototipo de la Parte 1 es una **demo satírica** de asignatura. Los
  filtros y audios forman parte de la broma, no de un producto real.
- El clasificador se entrenó y validó con FairFace; el rendimiento puede
  bajar con imágenes de webcam (luz, pose, resolución). La memoria de
  entrenamiento detalla la ausencia de un test independiente y las clases
  más confundidas.
- En la Parte 2 la detección depende de que la cara esté bien iluminada y
  centrada. Los umbrales de boca e inclinación se pueden ajustar en
  `gesture_detector.py`.

---

## Resumen

El proyecto cubre el ciclo completo de un sistema de análisis facial:

1. **Detección** del rostro con YuNet y MediaPipe.
2. **Caracterización** con un modelo biométrico propio (MobileNetV2 sobre
   FairFace) y con blendshapes/landmarks.
3. **Reacción** mediante filtros, fondos, audio y un juego de gestos.

La Parte 1 demuestra el entrenamiento y la integración de un modelo propio;
la Parte 2 demuestra una aplicación interactiva en tiempo real con gestos
faciales. Para profundizar, consulta los documentos enlazados al principio.
