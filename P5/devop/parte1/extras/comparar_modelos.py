import os
import sys

# Asegurar que Keras 3 se use directamente y no tf-keras
os.environ["TF_USE_LEGACY_KERAS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time
import json
from pathlib import Path
import numpy as np
import cv2
import joblib
from skimage.feature import hog
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import keras

EXTRAS_DIR = Path(__file__).resolve().parent
PARTE1_DIR = EXTRAS_DIR.parent
MODEL_PATH = PARTE1_DIR / "models" / "race_cnn.keras"

CLASSES = [
    "Black",
    "East Asian",
    "Indian",
    "Latino_Hispanic",
    "Middle Eastern",
    "Southeast Asian",
    "White",
]

# Mapeo de DeepFace a clases de FairFace (7 clases)
DEEPFACE_MAP = {
    "black": "Black",
    "asian": "East Asian",
    "indian": "Indian",
    "latino hispanic": "Latino_Hispanic",
    "middle eastern": "Middle Eastern",
    "white": "White",
}

_cnn_model = None

def get_cnn_model():
    global _cnn_model
    if _cnn_model is None:
        _cnn_model = keras.models.load_model(MODEL_PATH)
    return _cnn_model

def predict_cnn(face_rgb):
    face = cv2.resize(face_rgb, (224, 224))
    x = face.astype("float32")[None]
    model = get_cnn_model()
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx])

def extract_single_hog(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (96, 96))
    return hog(
        gray,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False
    )

def ejecutar_comparativa():
    print("=======================================================")
    print("  EJECUTANDO BENCHMARK: CNN vs HOG+SVM vs DEEPFACE     ")
    print("=======================================================")

    # 1. Cargar conjunto de validación
    data_file = EXTRAS_DIR / "dataset" / "fairface_subset_validation.npz"
    if not data_file.exists():
        raise FileNotFoundError(f"No se encuentra el dataset en {data_file}")

    data = np.load(data_file)
    images_rgb = data["images"]  # shape (105, 128, 128, 3), RGB uint8
    y_true = data["labels"]      # shape (105,)

    n_samples = len(images_rgb)
    print(f"Cargadas {n_samples} imágenes de validación (15 por cada una de las 7 etnias).")

    # 2. Cargar modelos
    print("Cargando modelo CNN (MobileNetV2)...")
    get_cnn_model()

    print("Cargando modelo HOG+SVM...")
    svm_path = EXTRAS_DIR / "hog_svm_model.joblib"
    svm_model = joblib.load(svm_path)

    # -------------------------------------------------------------
    # Inferencia CNN (MobileNetV2 propia)
    # -------------------------------------------------------------
    print("\n--- Evaluando CNN Propia (MobileNetV2) ---")
    preds_cnn = []
    latencias_cnn = []

    for img_rgb in images_rgb:
        t0 = time.perf_counter()
        label, conf = predict_cnn(img_rgb)
        t_inf = (time.perf_counter() - t0) * 1000.0  # ms
        preds_cnn.append(label)
        latencias_cnn.append(t_inf)

    acc_cnn = accuracy_score(y_true, preds_cnn)
    lat_cnn_mean = np.mean(latencias_cnn)
    print(f"Accuracy CNN: {acc_cnn*100:.2f}% | Latencia media: {lat_cnn_mean:.2f} ms/imagen")

    # -------------------------------------------------------------
    # Inferencia Clásica (HOG + SVM)
    # -------------------------------------------------------------
    print("\n--- Evaluando Modelo Clásico (HOG + SVM) ---")
    preds_hog = []
    latencias_hog = []

    for img_rgb in images_rgb:
        t0 = time.perf_counter()
        feat = extract_single_hog(img_rgb).reshape(1, -1)
        pred = svm_model.predict(feat)[0]
        t_inf = (time.perf_counter() - t0) * 1000.0  # ms
        preds_hog.append(pred)
        latencias_hog.append(t_inf)

    acc_hog = accuracy_score(y_true, preds_hog)
    lat_hog_mean = np.mean(latencias_hog)
    print(f"Accuracy HOG+SVM: {acc_hog*100:.2f}% | Latencia media: {lat_hog_mean:.2f} ms/imagen")

    # -------------------------------------------------------------
    # Inferencia DeepFace.analyze(race)
    # -------------------------------------------------------------
    print("\n--- Evaluando DeepFace.analyze (Race Model VGG-Face/CNN) ---")
    from deepface import DeepFace
    # Calentamiento
    DeepFace.analyze(images_rgb[0], actions=['race'], enforce_detection=False)

    preds_deepface = []
    latencias_deepface = []

    for img_rgb in images_rgb:
        t0 = time.perf_counter()
        res = DeepFace.analyze(img_rgb, actions=['race'], enforce_detection=False, silent=True)
        t_inf = (time.perf_counter() - t0) * 1000.0  # ms
        dom_race = res[0]['dominant_race'].lower()
        mapped_race = DEEPFACE_MAP.get(dom_race, "White")
        preds_deepface.append(mapped_race)
        latencias_deepface.append(t_inf)

    acc_deepface = accuracy_score(y_true, preds_deepface)
    lat_deepface_mean = np.mean(latencias_deepface)
    print(f"Accuracy DeepFace: {acc_deepface*100:.2f}% | Latencia media: {lat_deepface_mean:.2f} ms/imagen")

    # -------------------------------------------------------------
    # Guardar métricas completas en JSON
    # -------------------------------------------------------------
    resultados = {
        "n_samples": n_samples,
        "classes": CLASSES,
        "modelos": {
            "HOG_SVM": {
                "nombre": "Clásico (HOG + Linear SVM)",
                "accuracy": float(acc_hog),
                "latencia_ms": float(lat_hog_mean),
                "latencia_std": float(np.std(latencias_hog)),
                "fps": float(1000.0 / lat_hog_mean),
                "peso_mb": float((EXTRAS_DIR / "hog_svm_model.joblib").stat().st_size / (1024*1024)),
                "report": classification_report(y_true, preds_hog, labels=CLASSES, output_dict=True, zero_division=0)
            },
            "CNN_MobileNetV2": {
                "nombre": "CNN Transfer Learning (MobileNetV2)",
                "accuracy": float(acc_cnn),
                "latencia_ms": float(lat_cnn_mean),
                "latencia_std": float(np.std(latencias_cnn)),
                "fps": float(1000.0 / lat_cnn_mean),
                "peso_mb": float((PARTE1_DIR / "models" / "race_cnn.keras").stat().st_size / (1024*1024)),
                "report": classification_report(y_true, preds_cnn, labels=CLASSES, output_dict=True, zero_division=0)
            },
            "DeepFace": {
                "nombre": "DeepFace.analyze (Race Model)",
                "accuracy": float(acc_deepface),
                "latencia_ms": float(lat_deepface_mean),
                "latencia_std": float(np.std(latencias_deepface)),
                "fps": float(1000.0 / lat_deepface_mean),
                "peso_mb": 537.0,
                "report": classification_report(y_true, preds_deepface, labels=CLASSES, output_dict=True, zero_division=0)
            }
        }
    }

    with open(EXTRAS_DIR / "resultados_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=4)

    # -------------------------------------------------------------
    # Generar Gráficas y Matrices de Confusión con Matplotlib puro
    # -------------------------------------------------------------
    print("\nGenerando gráficas y figuras comparativas...")
    plt.style.use('ggplot')

    # 1. Gráfica Comparativa Accuracy, Latencia y Peso
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    names = ["HOG + SVM\n(Clásico)", "MobileNetV2\n(CNN Propia)", "DeepFace\n(Analyze)"]
    accs = [acc_hog * 100, acc_cnn * 100, acc_deepface * 100]
    lats = [lat_hog_mean, lat_cnn_mean, lat_deepface_mean]
    weights = [
        resultados["modelos"]["HOG_SVM"]["peso_mb"],
        resultados["modelos"]["CNN_MobileNetV2"]["peso_mb"],
        resultados["modelos"]["DeepFace"]["peso_mb"]
    ]

    colors = ["#2b5c8f", "#2d8a4e", "#b83b38"]

    # Barra 1: Accuracy
    bars1 = axes[0].bar(names, accs, color=colors, width=0.55)
    axes[0].set_title("Exactitud Global (Accuracy %)", fontsize=13, weight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', weight='bold')

    # Barra 2: Latencia de Inferencia
    bars2 = axes[1].bar(names, lats, color=colors, width=0.55)
    axes[1].set_title("Latencia por Inferencia (ms)", fontsize=13, weight="bold")
    axes[1].set_ylabel("Milisegundos (ms) [menor es mejor]")
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 1.0, f"{yval:.1f} ms", ha='center', va='bottom', weight='bold')

    # Barra 3: Tamaño de Modelo (Disco)
    bars3 = axes[2].bar(names, weights, color=colors, width=0.55)
    axes[2].set_title("Tamaño en Disco (MB)", fontsize=13, weight="bold")
    axes[2].set_ylabel("Megabytes (MB) [menor es mejor]")
    axes[2].set_yscale("log")
    for bar in bars3:
        yval = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2.0, yval * 1.15, f"{yval:.1f} MB", ha='center', va='bottom', weight='bold')

    plt.tight_layout()
    plt.savefig(EXTRAS_DIR / "comparativa_metricas.png", dpi=200)
    plt.close()

    # 2. Matrices de Confusión de los 3 Modelos
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    cm_hog = confusion_matrix(y_true, preds_hog, labels=CLASSES)
    cm_cnn = confusion_matrix(y_true, preds_cnn, labels=CLASSES)
    cm_df = confusion_matrix(y_true, preds_deepface, labels=CLASSES)

    cms = [(cm_hog, "HOG + SVM (Clásico)", axes[0]), 
           (cm_cnn, "MobileNetV2 (CNN Propia)", axes[1]), 
           (cm_df, "DeepFace (Analyze)", axes[2])]

    clases_cortas = [c[:4] for c in CLASSES]
    for cm, title, ax in cms:
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=12, weight="bold")
        tick_marks = np.arange(len(CLASSES))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(clases_cortas, rotation=45)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(clases_cortas)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")

        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(EXTRAS_DIR / "matrices_confusion.png", dpi=200)
    plt.close()

    # 3. Mosaico visual de predicciones de prueba
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    indices_muestra = [3, 9, 31, 66, 92]
    model_labels = ["HOG + SVM", "CNN Propia", "DeepFace"]
    all_preds = [preds_hog, preds_cnn, preds_deepface]

    for col, idx in enumerate(indices_muestra):
        for row in range(3):
            ax = axes[row, col]
            ax.imshow(images_rgb[idx])
            ax.axis("off")
            gt = y_true[idx]
            pred = all_preds[row][idx]
            is_correct = (gt == pred)
            color_text = "#1b7837" if is_correct else "#b2182b"
            ax.set_title(f"[{model_labels[row]}]\nGT: {gt}\nPred: {pred}", 
                         color=color_text, fontsize=9, weight="bold")

    plt.tight_layout()
    plt.savefig(EXTRAS_DIR / "ejemplos_cualitativos.png", dpi=200)
    plt.close()

    print("Benchmarking y generación visual completados con éxito.")

if __name__ == "__main__":
    ejecutar_comparativa()
