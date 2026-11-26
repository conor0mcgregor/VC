import os
from pathlib import Path

from analizador_class import Analizador


# Oculta warnings de OpenCV y TensorFlow
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
from race_classifier import predict_race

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



def detectar_cara(frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    return faces


def recortar_cara(frame, face):
    x, y, w, h = face[:4].astype(int)
    h_frame, w_frame = frame.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_frame, x + w)
    y2 = min(h_frame, y + h)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


def dibujar_cara_y_etiqueta(frame, face, label, conf):
    """
    Dibuja el cuadro delimitador de la cara y la etiqueta principal con su confianza.
    """
    x, y, w, h = face[:4].astype(int)
    det_conf = float(face[14])

    # Color verde / turquesa para el cuadro
    box_color = (0, 255, 128)
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

    # Texto con la predicción principal
    texto = f"{label.replace('_', ' ')}: {conf * 100:.1f}%"
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

    # Etiqueta superior con fondo sólido oscuro para facilitar la lectura
    ty1 = max(0, y - th - 12)
    ty2 = max(th + 12, y)
    cv2.rectangle(frame, (x, ty1), (x + tw + 12, ty2), (20, 20, 20), -1)
    cv2.putText(
        frame,
        texto,
        (x + 6, ty2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 128),
        2,
        cv2.LINE_AA,
    )

    # Subtítulo con confianza de detección YuNet debajo de la cara
    sub_texto = f"YuNet: {det_conf:.2f}"
    cv2.putText(
        frame,
        sub_texto,
        (x, y + h + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

def dibujar_panel_probabilidades(frame, probs_dict, x_start=20, y_start=20):
    """
    Panel moderno y limpio con el desglose de probabilidades de etnia.
    """
    if not probs_dict:
        return

    # Ordenar de mayor a menor
    sorted_probs = sorted(probs_dict.items(), key=lambda item: item[1], reverse=True)

    # --- Configuración de estilo ---
    panel_w = 280
    padding = 16
    title_h = 32
    row_h = 28
    bar_h = 6
    radius = 8  # solo visual (OpenCV no tiene rounded rect nativo)

    panel_h = title_h + 12 + len(sorted_probs) * row_h + padding

    h_frame, w_frame = frame.shape[:2]
    x_end = min(w_frame - 12, x_start + panel_w)
    y_end = min(h_frame - 12, y_start + panel_h)

    # Fondo semitransparente oscuro
    overlay = frame.copy()
    cv2.rectangle(overlay, (x_start, y_start), (x_end, y_end), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    # Borde muy sutil
    cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), (55, 55, 65), 1)

    # Título
    cv2.putText(
        frame,
        "Probabilidades",
        (x_start + padding, y_start + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )

    # Línea separadora bajo el título
    sep_y = y_start + title_h
    cv2.line(
        frame,
        (x_start + padding, sep_y),
        (x_end - padding, sep_y),
        (50, 50, 60),
        1,
        cv2.LINE_AA,
    )

    max_bar_w = (x_end - x_start) - padding * 2 - 90  # espacio para nombre + %
    curr_y = sep_y + 18

    for idx, (etnia, prob) in enumerate(sorted_probs):
        pct = prob * 100.0
        nombre = etnia.replace("_", " ").title()

        es_ganador = idx == 0

        # Colores
        if es_ganador:
            name_color = (100, 255, 180)      # verde suave
            bar_color = (80, 220, 160)
            pct_color = (100, 255, 180)
        else:
            name_color = (190, 190, 200)
            bar_color = (90, 90, 110)
            pct_color = (160, 160, 170)

        # Nombre
        cv2.putText(
            frame,
            f"{nombre[:14]}",
            (x_start + padding, curr_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            name_color,
            1,
            cv2.LINE_AA,
        )

        # Barra de fondo
        bar_x = x_start + padding
        bar_y = curr_y + 10
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + max_bar_w, bar_y + bar_h),
            (40, 40, 48),
            -1,
        )

        # Barra de progreso
        bar_w = int(max_bar_w * prob)
        if bar_w > 0:
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + bar_h),
                bar_color,
                -1,
            )

        # Porcentaje alineado a la derecha
        pct_text = f"{pct:.1f}%"
        (tw, _), _ = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(
            frame,
            pct_text,
            (x_end - padding - tw, curr_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            pct_color,
            1,
            cv2.LINE_AA,
        )

        curr_y += row_h

def tamano_recuadro(face):
    _, _, w, h = face[:4].astype(int)
    return w * h

def cara_principal(frame):
    faces = detectar_cara(frame)
    if len(faces) <= 0:
        return None
    return max(faces, key=tamano_recuadro)




def active_filtro():
    vid = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not vid.isOpened():
        print("No se pudo abrir la webcam")
        return

    print("RACISTANEITOR ACTIVADO.")
    print("PULSE \"q\" PARA SALIR || PULSE \"ENTER\" PARA ESCANEAR")

    face_principal = None
    informacion_etnia = None

    analisis = False

    analiser = Analizador()
    while True:
        ret, frame = vid.read()
        if not ret: 
            print("error captura frame")
            return

        frame = cv2.flip(frame, 1)

        key = cv2.waitKey(1) & 0xFF

        if face_principal is not None:
            dibujar_cara_y_etiqueta(frame, face_principal, "a", 0.5)

        # Enter
        if key == 13:
            print("||||||||||||||||||||||||||||||||||||||||||||")
            analisis = True
            analiser.reset()
            informacion_etnia = None

        if analisis:
            print("---ANALIZANDO CARA----")
            face = cara_principal(frame)
            if face is None: continue

            info_etnia = predict_race(recortar_cara(frame, face))
            analiser.addMuestra(info_etnia)
            if analiser.suficientesMuestras:
                print("---COMPARANDO RESULTADOS---")
                informacion_etnia = analiser.parcer()
                analisis = False

        if key == ord("r"):
            informacion_etnia = None
        
        if informacion_etnia is not None:
            dibujar_panel_probabilidades(frame, informacion_etnia.resto)
        
        cv2.imshow("RACISTADOR DEFINITIVO", frame)
        if key == ord("q"):
            break

    vid.release()
    cv2.destroyAllWindows()





    

if __name__ == "__main__":
    active_filtro()
