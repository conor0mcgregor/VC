from pathlib import Path

import cv2


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "models" / "face_detection_yunet_2026may.onnx")

# Crear el detector UNA SOLA VEZ
detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (320, 320),
    score_threshold=0.7,
    nms_threshold=0.3,
    top_k=5000,
)

def tamano_recuadro(face):
    _, _, w, h = face[:4].astype(int)
    return w * h

def detectar_cara(frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    return faces

def cara_principal(frame):
    faces = detectar_cara(frame)
    if faces is None:
        return None
    return max(faces, key=tamano_recuadro)