import os
import json
import time
import urllib.request
import io
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib

EXTRAS_DIR = Path(__file__).resolve().parent
DATA_DIR = EXTRAS_DIR / "dataset"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Clases estándar FairFace en orden del modelo CNN entrenado
CLASSES = [
    "Black",
    "East Asian",
    "Indian",
    "Latino_Hispanic",
    "Middle Eastern",
    "Southeast Asian",
    "White",
]

# Mapeo de Hugging Face a nombre estándar
HF_RACE_MAP = {
    0: "East Asian",
    1: "Indian",
    2: "Black",
    3: "White",
    4: "Middle Eastern",
    5: "Latino_Hispanic",
    6: "Southeast Asian"
}

def descargar_subset(split="train", target_per_class=30, max_offset=2000):
    subset_file = DATA_DIR / f"fairface_subset_{split}.npz"
    if subset_file.exists():
        print(f"[{split}] Cargando dataset en caché: {subset_file}")
        data = np.load(subset_file)
        return data["images"], data["labels"]

    print(f"[{split}] Descargando subset balanceado ({target_per_class} imgs/clase)...")
    images_by_class = {c: [] for c in CLASSES}
    
    offset = 0
    batch_size = 100
    while any(len(imgs) < target_per_class for imgs in images_by_class.values()) and offset < max_offset:
        url = f"https://datasets-server.huggingface.co/rows?dataset=HuggingFaceM4%2FFairFace&config=0.25&split={split}&offset={offset}&limit={batch_size}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as res:
                payload = json.loads(res.read())
                rows = payload.get("rows", [])
                if not rows:
                    break
                for row_item in rows:
                    row = row_item.get("row", {})
                    hf_race_idx = row.get("race")
                    race_name = HF_RACE_MAP.get(hf_race_idx)
                    if race_name and len(images_by_class[race_name]) < target_per_class:
                        img_data = row.get("image")
                        # Puede ser URL o binario
                        if isinstance(img_data, dict) and "src" in img_data:
                            img_url = img_data["src"]
                            img_req = urllib.request.Request(img_url, headers={"User-Agent": "Mozilla/5.0"})
                            with urllib.request.urlopen(img_req, timeout=10) as ir:
                                pil_img = Image.open(io.BytesIO(ir.read())).convert("RGB")
                        elif isinstance(img_data, dict) and "bytes" in img_data:
                            pil_img = Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")
                        else:
                            continue
                        
                        pil_img = pil_img.resize((128, 128))
                        images_by_class[race_name].append(np.array(pil_img, dtype=np.uint8))
        except Exception as e:
            print(f"Error fetching offset {offset}: {e}")
            time.sleep(1)
        
        offset += batch_size
        print(f"[{split}] Progreso: " + ", ".join(f"{c[:4]}:{len(imgs)}" for c, imgs in images_by_class.items()))

    all_images = []
    all_labels = []
    for c, imgs in images_by_class.items():
        for img in imgs:
            all_images.append(img)
            all_labels.append(c)

    all_images = np.array(all_images, dtype=np.uint8)
    all_labels = np.array(all_labels)

    np.savez_compressed(subset_file, images=all_images, labels=all_labels)
    print(f"[{split}] Guardado {len(all_images)} imágenes en {subset_file}")
    return all_images, all_labels

def extract_hog_features(images):
    print(f"Extrayendo descriptores HOG para {len(images)} imágenes...")
    from skimage.feature import hog
    features = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (96, 96))
        feat = hog(
            gray,
            orientations=8,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            visualize=False
        )
        features.append(feat)
    return np.array(features)

def train_hog_svm():
    # Descargar o cargar 30 por clase para train (210) y 15 por clase para val (105)
    train_imgs, train_labels = descargar_subset(split="train", target_per_class=35)
    val_imgs, val_labels = descargar_subset(split="validation", target_per_class=15)

    X_train = extract_hog_features(train_imgs)
    y_train = train_labels

    X_val = extract_hog_features(val_imgs)
    y_val = val_labels

    print(f"Entrenando SVM lineal (X_train shape: {X_train.shape})...")
    t0 = time.time()
    svm = SVC(kernel="linear", probability=True, C=1.0, random_state=42)
    svm.fit(X_train, y_train)
    t_train = time.time() - t0
    print(f"Entrenamiento completado en {t_train:.2f} s")

    # Evaluación
    y_pred = svm.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Accuracy en validación HOG+SVM: {acc:.4f}")
    print(classification_report(y_val, y_pred, target_names=CLASSES, zero_division=0))

    # Guardar modelo
    model_path = EXTRAS_DIR / "hog_svm_model.joblib"
    joblib.dump(svm, model_path)
    print(f"Modelo guardado en {model_path}")

if __name__ == "__main__":
    train_hog_svm()
