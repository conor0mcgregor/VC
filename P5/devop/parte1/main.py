import os

from analizador_class import Analizador
from deteccion_cara import cara_principal
from reproductor_audio import parar_audio
from procesador_racistadas import audio_racista, parcer_racistada
# Oculta warnings de OpenCV y TensorFlow
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
from race_classifier import get_model, predict_race

import cv2
import numpy as np


def recortar_cara(frame, face, margin=0.25):
    x, y, w, h = face[:4].astype(int)

    cx, cy = x + w / 2, y + h / 2
    side = int(max(w, h) * (1 + 2 * margin))

    x1 = int(cx - side / 2)
    y1 = int(cy - side / 2)
    x2, y2 = x1 + side, y1 + side

    top    = max(0, -y1)
    left   = max(0, -x1)
    bottom = max(0, y2 - frame.shape[0])
    right  = max(0, x2 - frame.shape[1])

    if top or left or bottom or right:
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right,
                                   cv2.BORDER_REPLICATE)
        x1 += left; x2 += left
        y1 += top;  y2 += top

    crop = frame[y1:y2, x1:x2]
    return crop if crop.size else None


def dibujar_cara(frame, face):
    x, y, w, h = face[:4].astype(int)

    # Color verde / turquesa para el cuadro
    box_color = (0, 255, 128)
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)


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


def print_result(info_etnia):
    print("\n" + "=" * 40)
    print("         RESULTADO DEL ANÁLISIS")
    print("=" * 40)

    print(f"\nEtnia detectada : {info_etnia.etiqueta}")
    print(f"Confianza       : {info_etnia.conf * 100:.2f}%")

    print("\nProbabilidades:")

    sorted_probs = sorted(
        info_etnia.resto.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for etnia, prob in sorted_probs:
        porcentaje = prob * 100

        barra = "█" * int(prob * 50)

        print(f"  {etnia:<25} {barra:<100} {porcentaje:6.2f}%")

    print("=" * 40 + "\n")


def active_filtro():
    vid = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not vid.isOpened():
        print("No se pudo abrir la webcam")
        return

    get_model()

    print("RACISTANEITOR ACTIVADO.")
    print("PULSE \"q\" PARA SALIR || PULSE \"ENTER\" PARA ESCANEAR")

    informacion_etnia = None

    analizando = False

    analiser = Analizador()
    while True:
        ret, frame = vid.read()
        if not ret: 
            print("error captura frame")
            return

        frame = cv2.flip(frame, 1)

        key = cv2.waitKey(1) & 0xFF

        # Enter
        if key == 13:
            print("===================================================")
            analizando = True
            analiser.reset()
            informacion_etnia = None
            parar_audio()

        face = cara_principal(frame)

        if analizando:
            print("---ANALIZANDO CARA----")
            if face is None: continue
            dibujar_cara(frame, face)

            info_etnia = predict_race(recortar_cara(frame, face, 0))
            analiser.addMuestra(info_etnia)
            if analiser.suficientesMuestras:
                print("---COMPARANDO RESULTADOS---")
                informacion_etnia = analiser.parcer()
                analizando = False
                audio_racista(informacion_etnia.etiqueta)
                print_result(informacion_etnia)

        if key == ord("r"):
            informacion_etnia = None
            parar_audio()
        
        if informacion_etnia is not None:
            if face is not None:
                frame = parcer_racistada(frame, informacion_etnia.etiqueta)
                dibujar_panel_probabilidades(frame, informacion_etnia.resto)

        
        cv2.imshow("RACISTADOR DEFINITIVO", frame)
        if key == ord("q"):
            break

    vid.release()
    cv2.destroyAllWindows()





    

if __name__ == "__main__":
    active_filtro()
