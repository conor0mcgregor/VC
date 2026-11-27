# Estudio Comparativo de Modelos Biométricos (Extras P5)

Este documento recoge los **dos extras opcionales** propuestos en el enunciado de la Práctica 5 de Visión por Computador (ULPGC):
1. **Comparativa con un modelo clásico** (HOG + SVM lineal).
2. **Comparativa con `DeepFace.analyze(actions=['race'])`**.

Se evalúan los tres modelos sobre un mismo conjunto de prueba equilibrado obtenido de las particiones oficiales de **FairFace**, analizando precisión, latencia de inferencia por cara (FPS), coste de almacenamiento y matrices de confusión.

---

## 1. Modelos Comparados

| Modelo | Paradigma | Espacio de Entrada | Parámetros / Tamaño |
|---|---|---|---|
| **HOG + Linear SVM** | Visión Clásica + Clasificador Lineal | Gradientes orientados (HOG 8 orientaciones, celdas 16×16, 800 descriptores) | 1.51 MB |
| **CNN Propia (MobileNetV2)** | Deep Learning (Transfer Learning en 3 fases) | Imagen RGB 224×224 con preprocesado interno | 20.82 MB |
| **DeepFace (`analyze`)** | Deep Learning (VGG-Face / Race Model estándar) | Imagen RGB escalada internamente a 224×224 | ~537 MB |

---

## 2. Conjunto de Evaluación Común

Para una evaluación rigurosa y sin sesgo:
- Se descargó un subconjunto de validación balanceado extraído directamente de la partición oficial de **FairFace (padding 0.25)** a través de Hugging Face.
- Consta de **105 imágenes** (**15 imágenes por cada una de las 7 etnias**: *Black*, *East Asian*, *Indian*, *Latino_Hispanic*, *Middle Eastern*, *Southeast Asian* y *White*).
- Los tres modelos se evaluaron exactamente sobre las mismas imágenes y bajo las mismas condiciones de CPU local (`Intel Core / Conda VC_P5`).

---

## 3. Resultados Globales del Benchmark

| Modelo | Accuracy Global | F1-Score (Macro) | Latencia Media (CPU) | Velocidad (FPS) | Peso Modelo (Disco) |
|---|:---:|:---:|:---:|:---:|:---:|
| **HOG + Linear SVM (Clásico)** | 31.43 % | 0.31 | **3.00 ms** | **~333 FPS** | **1.51 MB** |
| **CNN Propia (MobileNetV2)** | **60.95 %** | **0.62** | 144.18 ms | ~7 FPS | 20.82 MB |
| **DeepFace (`analyze`)** | 45.71 % | 0.42 | 274.94 ms | ~3.6 FPS | 537.00 MB |

![Comparativa de Métricas](comparativa_metricas.png)

---

## 4. Análisis Detallado por Modelo

### 4.1. Modelo Clásico (HOG + SVM)
- **Rendimiento:** Obtiene un **31.43 %** de accuracy en 7 clases (por encima del azar que sería 14.28 %, pero muy limitado).
- **Ventajas:** Es extremadamente rápido (**3 ms por cara**, más de 300 FPS en CPU) y tiene un peso insignificante (1.5 MB). No requiere GPU ni librerías pesadas como TensorFlow.
- **Desventajas:** Los descriptores HOG capturan bordes y gradientes geométricos globales, pero **carecen de información cromática y de textura fina de la piel**, factores clave para diferenciar etnias con rasgos faciales similares.

### 4.2. CNN Propia (MobileNetV2 con Fine-Tuning)
- **Rendimiento:** Logra el **mejor resultado con un 60.95 % de accuracy y 0.62 de F1-Score**, prácticamente idéntico al 63 % reportado sobre las 10 954 imágenes del dataset de validación completo.
- **Ventajas:** Extrae representaciones jerárquicas profundas (color, tono, proporciones, texturas de ojos y nariz). MobileNetV2 ofrece un equilibrio ideal entre ligereza (20.8 MB) y capacidad de inferencia en tiempo real en CPU para streaming de vídeo webcam.
- **Desventajas:** La latencia ronda los 140 ms por inferencia en CPU sin GPU activa.

### 4.3. DeepFace (`analyze`)
- **Rendimiento:** Registra un **45.71 % de accuracy**.
- **Ventajas:** Muy fácil de usar como biblioteca preempaquetada en una sola línea de código Python.
- **Desventajas y Limitaciones:**
  1. **Discrepancia en las clases:** DeepFace fue entrenado con una taxonomía de solo 6 clases (`asian`, `indian`, `black`, `white`, `middle eastern`, `latino hispanic`). **No distingue la clase `Southeast Asian`**, colapsándola en `East Asian` o `Latino Hispanic`, lo que castiga fuertemente su recall y F1-score en datasets modernos como FairFace.
  2. **Sobrecarga de computación:** Emplea una arquitectura basada en VGG-Face / red pesada de más de **537 MB de pesos**, tardando el doble de tiempo (275 ms por cara) y consumiendo mucha más memoria RAM.

---

## 5. Matrices de Confusión

La siguiente imagen muestra la matriz de confusión de cada modelo sobre las 105 muestras:

![Matrices de Confusión](matrices_confusion.png)

- **HOG + SVM:** Errores muy dispersos entre todas las clases, con dificultades marcadas para separar *White*, *Southeast Asian* y *Latino_Hispanic*.
- **CNN Propia:** Diagonal fuertemente marcada. Las mayores confusiones ocurren entre *Latino_Hispanic* y *White*, y entre *Middle Eastern* y *White*, tal y como se discutió en la memoria teórica debido a la proximidad fenotípica en fotos de luz artificial.
- **DeepFace:** Asigna una gran cantidad de predicciones a *East Asian* y *White*, dejando a cero la clase *Southeast Asian* y cometiendo falsos negativos en *Indian* y *Black*.

---

## 6. Muestras Visuales Cualitativas

A continuación se muestra un mosaico con 5 caras de prueba y las predicciones obtenidas por cada uno de los 3 modelos:

![Ejemplos Cualitativos](ejemplos_cualitativos.png)

*(En verde las predicciones correctas que coinciden con la verdad terreno GT, en rojo los fallos).*

---

## 7. Conclusión de los Extras

1. **Facilidad de uso:** DeepFace es la más inmediata de llamar, pero su taxonomía fija de 6 clases y su gran peso la hacen poco adaptable e ineficiente para despliegues ligeros.
2. **Eficiencia temporal:** HOG + SVM demuestra que las técnicas clásicas siguen siendo imbatibles en tiempo de cálculo (3 ms vs 144 ms), pero su capacidad representativa es insuficiente para un problema con solapamiento visual tan sutil como las etnias.
3. **Equilibrio global:** La red convolucional **MobileNetV2 entrenada a medida en FairFace** demuestra ser la solución superior: supera en un **+15 % de exactitud a DeepFace**, utiliza un modelo **25 veces más ligero** (20 MB vs 537 MB) y clasifica correctamente las 7 clases del estándar FairFace.

---

## 8. Scripts y Archivos en esta Carpeta

- `descargar_y_entrenar_hog.py`: Descarga el subconjunto representativo de FairFace y entrena el clasificador HOG + SVM guardándolo en `hog_svm_model.joblib`.
- `comparar_modelos.py`: Ejecuta las 105 inferencias sobre los tres modelos, calcula métricas, latencias, genera las gráficas y exporta `resultados_benchmark.json`.
- `comparativa_metricas.png`: Gráficas de barras de Accuracy, Latencia y Peso.
- `matrices_confusion.png`: Matrices de confusión de los tres modelos lado a lado.
- `ejemplos_cualitativos.png`: Mosaico con predicciones visuales comparadas.
- `resultados_benchmark.json`: Reporte numérico completo con precision, recall y F1 por clase.
