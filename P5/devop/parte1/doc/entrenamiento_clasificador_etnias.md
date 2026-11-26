# Clasificador de etnias con CNN (FairFace + MobileNetV2)

Documentación del entrenamiento del modelo biométrico de la Práctica 5 de Visión por Computador (ULPGC). El modelo recibe el recorte de una cara, ya detectada con YuNet, y predice una de las 7 clases de etnia del dataset FairFace.

## 1. Resumen

| Aspecto | Valor |
|---|---|
| Tarea | Clasificación de etnia aparente en 7 clases |
| Dataset | FairFace (margen 0.25), 86 744 imágenes de entrenamiento y 10 954 de validación |
| Arquitectura | MobileNetV2 preentrenada en ImageNet + cabeza de clasificación propia |
| Técnica | Transfer learning en 3 fases (cabeza, fine-tuning parcial, fine-tuning completo) |
| Entrada | Recorte de cara RGB de 224×224, valores 0-255 |
| Entorno | Google Colab con GPU, TensorFlow/Keras 2.21.0 |
| Resultado final | Accuracy 0.63 y F1 macro 0.62 en validación |
| Modelo guardado | `race_cnn.keras` (más `classes.json` con el orden de las clases) |

## 2. Datos

### 2.1 Origen

Se usa [FairFace](https://github.com/dchen236/FairFace) (Karkkainen y Joo, WACV 2021), un dataset de caras diseñado para estar equilibrado en raza, género y edad. Licencia CC BY 4.0. Se usó la versión con **padding 0.25** (caras recortadas y alineadas con `dlib.get_face_chip`, con poco margen alrededor).

Archivos utilizados, almacenados en la carpeta `p5-vc` de Google Drive:

- `fairface-img-margin025-trainval.zip`: imágenes de las carpetas `train` y `val`.
- `fairface_label_train.csv` y `fairface_label_val.csv`: etiquetas.

Cada CSV tiene las columnas `file`, `age`, `gender`, `race` y `service_test`. Para este modelo solo se usan `file` (ruta de la imagen) y `race` (etiqueta).

### 2.2 Clases y distribución

Las 7 clases, en el orden alfabético usado por el modelo (índices 0 a 6):

| Clase | Imágenes de entrenamiento |
|---|---|
| Black | 12 233 |
| East Asian | 12 287 |
| Indian | 12 319 |
| Latino_Hispanic | 13 367 |
| Middle Eastern | 9 216 |
| Southeast Asian | 10 795 |
| White | 16 527 |
| **Total** | **86 744** |

El conjunto está razonablemente equilibrado: la clase mayoritaria (White) tiene menos del doble de imágenes que la minoritaria (Middle Eastern). Por eso no se aplicaron pesos de clase ni remuestreo.

### 2.3 Particiones

- **Entrenamiento (86 744 imágenes):** única partición que se usa para ajustar los pesos.
- **Validación (10 954 imágenes):** se usa para monitorizar el entrenamiento (`EarlyStopping`, `ModelCheckpoint`) y para el informe final. Las imágenes de validación no se usan nunca para entrenar.

Hay que tener en cuenta que el modelo se selecciona con la propia partición de validación, así que las métricas finales son ligeramente optimistas. No se reservó un conjunto de test independiente.

## 3. Pipeline de datos

El pipeline se construye con `tf.data` para no cargar el dataset entero en RAM:

1. Se crea un `Dataset` con las **rutas** y las etiquetas numéricas.
2. En entrenamiento se baraja la lista de rutas completa (`shuffle(len(paths))`) **antes** de decodificar, que es barato en memoria.
3. Cada imagen se lee del disco, se decodifica (JPEG, 3 canales) y se redimensiona a 224×224.
4. Se convierte a `uint8` para ocupar cuatro veces menos memoria que `float32`.
5. Se agrupa en batches de 64 y se usa `prefetch(2)` para solapar la carga de datos con el cálculo en GPU.

> Una primera versión barajaba después del `map` con un buffer de 5000 imágenes decodificadas en `float32` (unos 3 GB) y agotó la RAM de Colab. Reordenar el pipeline y usar `uint8` lo resolvió.

Los 86 744 ejemplos de entrenamiento dan 1 356 pasos por época, y se usan todos en cada época.

## 4. Modelo

### 4.1 Arquitectura

```
Entrada (224×224×3, 0-255)
  → Aumento de datos (solo en entrenamiento)
  → preprocess_input de MobileNetV2 (escala a [-1, 1])
  → MobileNetV2 (sin la capa superior, pesos de ImageNet)
  → GlobalAveragePooling2D
  → Dropout(0.3)
  → Dense(7, softmax)
```

El preprocesado está **dentro del modelo**, así que en inferencia basta con pasar la imagen RGB redimensionada con valores 0-255.

Se eligió **MobileNetV2** por ser ligera y rápida en CPU, lo que importa para usarla en tiempo real con webcam. A cambio, tiene menos capacidad que backbones más grandes (ResNet50, EfficientNet).

### 4.2 Aumento de datos

Aplicado solo durante el entrenamiento, con capas de Keras:

- `RandomFlip('horizontal')`
- `RandomRotation(0.05)`
- `RandomZoom(0.1)`
- `RandomBrightness(0.1)`

## 5. Proceso de entrenamiento

Se entrenó en tres fases consecutivas, con la misma pérdida (entropía cruzada categórica dispersa) y el optimizador Adam. Los callbacks fueron `EarlyStopping(patience=3, restore_best_weights=True)` y `ModelCheckpoint(save_best_only=True)`, ambos vigilando `val_loss`.

### Fase 1: solo la cabeza (backbone congelado)

- Learning rate 1e-3, hasta 8 épocas.
- Solo se entrenan `GlobalAveragePooling` → `Dropout` → `Dense`.

El resultado fue pobre: la precisión de entrenamiento se estancó en torno a 0.35-0.36 y la de validación en 0.36-0.40 (máximo 0.3968 en la época 7). Las características de ImageNet, tal cual, no separan bien rasgos tan sutiles como la etnia aparente, así que **congelar el backbone no basta** para esta tarea.

### Fase 2: fine-tuning parcial

- Se descongelan las últimas 30 capas del backbone.
- Learning rate 1e-5, 10 épocas.

La mejora fue continua y sin estancarse: la validación subió de 0.4489 a 0.5655 y la pérdida de validación bajó de 1.469 a 1.141. Al terminar las 10 épocas todavía iba mejorando, lo que indicaba que el modelo estaba infraentrenado.

### Fase 3: fine-tuning completo con decaimiento coseno

- Se recarga el mejor modelo guardado y se descongela todo el backbone, **manteniendo congeladas las capas `BatchNormalization`** para dar estabilidad.
- Learning rate inicial 3e-4 con `CosineDecay` calculado para 20 épocas.
- `EarlyStopping` detuvo el entrenamiento tras 14 épocas; se restauraron los pesos de la mejor época.

Esta fase aportó la mayor parte de la mejora.

## 6. Resultados

### 6.1 Evolución de la precisión de validación

| Momento | Accuracy en validación |
|---|---|
| Fase 1 (mejor época) | 0.397 |
| Fase 2 (final, informe intermedio) | 0.566 (≈0.57) |
| Fase 3 (mejor época, 11) | 0.629 |
| Evaluación final | 0.63 |

### 6.2 Fase 3, época a época

| Época | Acc. entreno | Loss entreno | Acc. validación | Loss validación |
|---|---|---|---|---|
| 1 | 0.5129 | 1.2692 | 0.5391 | 1.1774 |
| 2 | 0.5676 | 1.1217 | 0.5745 | 1.1043 |
| 3 | 0.5940 | 1.0602 | 0.5954 | 1.0578 |
| 4 | 0.6112 | 1.0177 | 0.6008 | 1.0485 |
| 5 | 0.6242 | 0.9786 | 0.6000 | 1.0378 |
| 6 | 0.6398 | 0.9434 | 0.6094 | 1.0304 |
| 7 | 0.6528 | 0.9082 | 0.6121 | 1.0232 |
| 8 | 0.6671 | 0.8766 | 0.6148 | 1.0157 |
| 9 | 0.6770 | 0.8426 | 0.6159 | 1.0385 |
| 10 | 0.6893 | 0.8154 | 0.6202 | 1.0194 |
| **11** | 0.7024 | 0.7808 | **0.6286** | **0.9971** |
| 12 | 0.7140 | 0.7513 | 0.6218 | 1.0784 |
| 13 | 0.7275 | 0.7139 | 0.6250 | 1.0346 |
| 14 | 0.7387 | 0.6835 | 0.6194 | 1.1054 |

La mejor época según `val_loss` fue la 11. A partir de ahí la validación deja de mejorar mientras el entrenamiento sigue subiendo, y el `EarlyStopping` detiene el entrenamiento.

### 6.3 Informe de clasificación final (validación, 10 954 imágenes)

| Clase | Precisión | Recall | F1 | Soporte |
|---|---|---|---|---|
| Black | 0.85 | 0.77 | 0.81 | 1556 |
| East Asian | 0.65 | 0.75 | 0.69 | 1550 |
| Indian | 0.69 | 0.63 | 0.66 | 1516 |
| Latino_Hispanic | 0.44 | 0.54 | 0.48 | 1623 |
| Middle Eastern | 0.60 | 0.38 | 0.46 | 1209 |
| Southeast Asian | 0.60 | 0.50 | 0.55 | 1415 |
| White | 0.64 | 0.73 | 0.68 | 2085 |
| **Accuracy** | | | **0.63** | 10954 |
| Macro avg | 0.64 | 0.61 | 0.62 | 10954 |
| Weighted avg | 0.64 | 0.63 | 0.63 | 10954 |

Mejora respecto al informe intermedio (tras la fase 2): accuracy de 0.57 a 0.63 y F1 macro de 0.55 a 0.62.

## 7. Discusión

**Clases mejor y peor resueltas.** Black (F1 0.81) es la más separable. Latino_Hispanic (0.48) y Middle Eastern (0.46) son las peores. En Middle Eastern la precisión es 0.60 pero el recall solo 0.38: el modelo acierta cuando la predice, pero la infrapredice, y muchos casos reales se le escapan hacia otras clases. Es un patrón coherente con el solapamiento visual de estas categorías con White y Latino_Hispanic. La matriz de confusión normalizada, generada en el notebook, permite verificar entre qué pares de clases se concentran los errores.

**Sobreajuste moderado.** En la fase 3 la precisión de entrenamiento llega a 0.74 frente a 0.62-0.63 en validación, y la pérdida de validación deja de bajar mientras la de entrenamiento sigue cayendo. La brecha es moderada, ya que el entrenamiento se mide con aumento de datos y dropout activos. Aun así, el modelo empieza a memorizar, y `EarlyStopping` con restauración de pesos evita quedarse con la versión más sobreajustada.

**Techo del problema.** Las etiquetas de FairFace son de etnia *aparente*, asignadas por anotadores, y las categorías se solapan. Por eso el techo realista con estas etiquetas está bastante por debajo del 100 %. Como referencia, el paper original de FairFace obtiene en torno al 72 % en 7 clases con una ResNet34 completa.

**Limitaciones.**

- No hay conjunto de test independiente: la validación se usó también para seleccionar el modelo.
- Las clases con más confusión (Latino_Hispanic, Middle Eastern, Southeast Asian) tienen un rendimiento claramente inferior al de las demás, y el sistema no debería usarse para decisiones que afecten a personas.
- Clasificar etnia a partir de la cara es un problema sensible y conceptualmente ambiguo. Estas predicciones son una estimación estadística de la apariencia, no una medida de la identidad de nadie.
- El rendimiento puede bajar con imágenes reales de webcam (iluminación, pose, resolución) distintas de las de FairFace.

## 8. Mejoras posibles

- Test-time augmentation: promediar la predicción de la imagen y de su reflejo horizontal.
- Ajuste de umbrales o pesos por clase en inferencia para mejorar el recall de Middle Eastern y Southeast Asian.
- Label smoothing y mayor regularización (weight decay, más dropout) contra la sobreconfianza.
- Backbone más potente (EfficientNetV2 o ResNet50), a costa de velocidad de inferencia.
- Comparativa con un modelo clásico (HOG + SVM) y con `DeepFace.analyze`, midiendo precisión, tamaño y tiempo de inferencia.

## 9. Uso del modelo

### Archivos

- `race_cnn.keras`: modelo entrenado.
- `classes.json`: lista de clases en el orden de los índices de salida.

### Requisitos

Misma versión de TensorFlow que en Colab (2.21.0), ya comprobada en el entorno local `VC_P5`.

### Inferencia

1. Detectar la cara con YuNet y obtener su caja `(x, y, w, h)`.
2. Recortar la cara **añadiendo un margen del 25 %** alrededor de la caja, para imitar el recorte de FairFace.
3. Convertir de BGR a RGB y redimensionar a 224×224.
4. Pasar la imagen al modelo con valores 0-255 (sin normalizar, el preprocesado ya está dentro).
5. Tomar el `argmax` de la salida y mapearlo con la lista de clases.

```python
from race_classifier import predict_race

label, confidence, probs = predict_race(face_crop_bgr)
```

El módulo `race_classifier.py` (en `devop/parte1`) carga el modelo desde `models/race_cnn.keras` una sola vez y expone `predict_race()`.

## 10. Referencias

- Karkkainen, K. y Joo, J. (2021). *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation.* WACV 2021, pp. 1548-1558.
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
