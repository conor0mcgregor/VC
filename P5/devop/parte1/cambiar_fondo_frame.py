import os
# Silenciar warnings de C++ (TensorFlow Lite / MediaPipe / absl) ANTES de importar mediapipe
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["GLOG_minloglevel"] = "2"

import cv2
import numpy as np
import mediapipe as mp

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except ImportError:
    pass

# Inicializar el modelo UNA SOLA VEZ fuera de la función
mp_selfie = mp.solutions.selfie_segmentation
segmentador = mp_selfie.SelfieSegmentation(model_selection=1)

# Cache simple para no leer y redimensionar el fondo del disco en cada frame
_cache_fondo = {"ruta": None, "shape": None, "img": None}


def mascara_persona(frame):
    """Máscara float32 (alto, ancho, 1): 1 = persona, 0 = fondo, con bordes suaves."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mascara = segmentador.process(frame_rgb).segmentation_mask
    mascara = (mascara > 0.5).astype(np.float32)
    mascara = cv2.GaussianBlur(mascara, (7, 7), 0)
    return mascara[..., np.newaxis]


def cambiar_fondo(frame, fondo, mascara=None):
    if frame is None:
        raise ValueError("El frame recibido está vacío")

    h, w = frame.shape[:2]

    if isinstance(fondo, (str, os.PathLike)):
        ruta = str(fondo)
        if _cache_fondo["ruta"] != ruta or _cache_fondo["shape"] != (h, w):
            img = cv2.imread(ruta)
            if img is None:
                raise ValueError(f"No se pudo cargar la imagen de fondo: {ruta}")
            _cache_fondo.update({"ruta": ruta, "shape": (h, w), "img": cv2.resize(img, (w, h))})
        img_fondo = _cache_fondo["img"]
    else:
        img_fondo = fondo if fondo.shape[:2] == (h, w) else cv2.resize(fondo, (w, h))

    if mascara is None:
        mascara = mascara_persona(frame)

    return (frame * mascara + img_fondo * (1.0 - mascara)).astype(np.uint8)