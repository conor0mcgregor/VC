from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "race_cnn.keras"
IMG_SIZE = 224

# Mismo orden que en el entrenamiento: sorted(train_df['race'].unique())
CLASSES = [
    "Black",
    "East Asian",
    "Indian",
    "Latino_Hispanic",
    "Middle Eastern",
    "Southeast Asian",
    "White",
]

_model = None

@dataclass
class InformeEtnia:
    etiqueta: str
    conf: float
    resto: dict
    
        

def get_model():
    """Carga el modelo una sola vez."""
    global _model
    if _model is None:
        _model = keras.models.load_model(MODEL_PATH)
    return _model


def predict_race(face_bgr, tta=False):
    """
    face_bgr: recorte de la cara como array de OpenCV (BGR, uint8).
    tta: si es True, promedia la predicción con la imagen reflejada.
    Devuelve (etiqueta, confianza, dict con la probabilidad de cada clase).
    """
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("El recorte de la cara está vacío")

    face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    x = face.astype("float32")[None]  # valores 0-255, el preprocesado va dentro del modelo

    model = get_model()
    probs = model.predict(x, verbose=0)[0]
    if tta:
        probs = (probs + model.predict(x[:, :, ::-1, :], verbose=0)[0]) / 2

    idx = int(np.argmax(probs))
    return InformeEtnia(CLASSES[idx], float(probs[idx]), dict(zip(CLASSES, probs.tolist())))


