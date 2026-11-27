from pathlib import Path

import cv2
import numpy as np
from cambiar_fondo_frame import cambiar_fondo

BASE_DIR = Path(__file__).resolve().parent


# Parámetros ajustables según tu imagen de sombrero
HAT_WIDTH_FACTOR = 3.0   # ancho del sombrero respecto al ancho de la cara
HAT_UP_FACTOR = 0.3     # cuánto sube la base del sombrero desde los ojos (x alto de cara)


def rotar_con_alfa(img, angle):
    """Rota una imagen BGRA ampliando el lienzo para no recortarla."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, M, (new_w, new_h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0, 0))


def superponer(frame, overlay, cx, cy):
    """Pega un BGRA centrado en (cx, cy), recortando si se sale del frame."""
    oh, ow = overlay.shape[:2]
    x1, y1 = int(cx - ow / 2), int(cy - oh / 2)
    x2, y2 = x1 + ow, y1 + oh

    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if fx2 <= fx1 or fy2 <= fy1:
        return frame

    ov = overlay[fy1 - y1:fy2 - y1, fx1 - x1:fx2 - x1]
    alpha = ov[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    frame[fy1:fy2, fx1:fx2] = (alpha * ov[:, :, :3] + (1 - alpha) * roi).astype(np.uint8)
    return frame


def poner_sombrero(frame, face, ruta_sombrero, escala=1.0):
    hat = cv2.imread(str(ruta_sombrero), cv2.IMREAD_UNCHANGED)
    x, y, w, h = face[:4]
    ojo_d = face[4:6]
    ojo_i = face[6:8]

    dx, dy = ojo_i - ojo_d
    dist_ojos = np.hypot(dx, dy)
    angulo = -np.degrees(np.arctan2(dy, dx))  # en OpenCV, positivo = antihorario

    # Sombrero escalado al ancho de la cara y multiplicado por la escala opcional
    nuevo_w = max(1, int(w * HAT_WIDTH_FACTOR * escala))
    nuevo_h = max(1, int(hat.shape[0] * nuevo_w / hat.shape[1]))
    hat_esc = cv2.resize(hat, (nuevo_w, nuevo_h), interpolation=cv2.INTER_AREA)
    hat_rot = rotar_con_alfa(hat_esc, angulo)

    # Dirección "arriba" de la cabeza (perpendicular a la línea de los ojos)
    arriba = np.array([dy, -dx]) / (dist_ojos + 1e-6)
    centro_ojos = (ojo_d + ojo_i) / 2
    base = centro_ojos + arriba * (HAT_UP_FACTOR * h)      # frente / base del sombrero
    centro_sombrero = base + arriba * (nuevo_h * 0.40)     # sube la mitad (aprox.) del sombrero

    return superponer(frame, hat_rot, *centro_sombrero)

# Parámetros ajustables según tus PNG
BIGOTE_WIDTH_FACTOR = 0.60   # ancho del bigote respecto al ancho de la cara
BIGOTE_GAP = 0.15             # 0 = en la nariz, 1 = en la boca
BARBA_WIDTH_FACTOR = 1.00    # ancho de la barba respecto al ancho de la cara
BARBA_DOWN_FACTOR = 0.30     # cuánto baja el centro de la barba desde la boca (x alto de cara)

def cargar_sombrero(ruta):
    hat = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)
    return hat

def _geometria_cara(face):
    """Puntos clave, eje 'arriba' de la cabeza y ángulo de inclinación."""
    ojo_d, ojo_i = face[4:6], face[6:8]
    nariz = face[8:10]
    boca = (face[10:12] + face[12:14]) / 2

    dx, dy = ojo_i - ojo_d
    dist_ojos = np.hypot(dx, dy)
    angulo = -np.degrees(np.arctan2(dy, dx))
    arriba = np.array([dy, -dx]) / (dist_ojos + 1e-6)
    return nariz, boca, arriba, angulo


def _colocar_overlay(frame, overlay, ancho, angulo, centro):
    """Escala un BGRA a un ancho dado, lo rota y lo pega centrado."""
    nuevo_w = max(1, int(ancho))
    nuevo_h = max(1, int(overlay.shape[0] * nuevo_w / overlay.shape[1]))
    esc = cv2.resize(overlay, (nuevo_w, nuevo_h), interpolation=cv2.INTER_AREA)
    rot = rotar_con_alfa(esc, angulo)
    return superponer(frame, rot, *centro)


def poner_bigote(frame, face, ruta_bigote):
    bigote = cargar_sombrero(str(ruta_bigote))
    w = face[2]
    nariz, boca, arriba, angulo = _geometria_cara(face)
    abajo = -arriba

    dist_nb = max(float(np.dot(boca - nariz, abajo)), 1.0)

    nuevo_w = max(1, int(w * BIGOTE_WIDTH_FACTOR))
    nuevo_h = max(1, int(bigote.shape[0] * nuevo_w / bigote.shape[1]))
    esc = cv2.resize(bigote, (nuevo_w, nuevo_h), interpolation=cv2.INTER_AREA)
    rot = rotar_con_alfa(esc, angulo)

    ancla = nariz + abajo * (BIGOTE_GAP * dist_nb)

    centro = ancla + abajo * (nuevo_h / 2)

    return superponer(frame, rot, *centro)


def poner_barba(frame, face, ruta_barba):
    barba = cargar_sombrero(str(ruta_barba))
    w, h = face[2], face[3]
    _, boca, arriba, angulo = _geometria_cara(face)

    # Centro por debajo de la boca, siguiendo la inclinación de la cabeza
    centro = boca - arriba * (BARBA_DOWN_FACTOR * h)
    return _colocar_overlay(frame, barba, w * BARBA_WIDTH_FACTOR, angulo, centro)


def _cargar_bgra(ruta: str):
    img = cargar_sombrero(ruta)
    if img is None:
        raise ValueError(f"No se pudo cargar la imagen: {ruta}")
    return img if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)


def poner_policia(frame, ruta_policia: str, mascara=None, escala_alto: float = 0.85, pos_x_rel: float = 0.72):
    """Coloca el PNG del policía detrás de la persona reutilizando _colocar_overlay y cambiar_fondo."""
    h, w = frame.shape[:2]
    policia = _cargar_bgra(str(ruta_policia))

    # Calculamos el ancho proporcional a la altura deseada y su centro apoyado abajo
    nuevo_h = h * escala_alto
    ancho = policia.shape[1] * (nuevo_h / policia.shape[0])
    centro = (w * pos_x_rel, h - nuevo_h / 2)

    # Creamos el fondo con el policía y dejamos que cambiar_fondo haga la mezcla
    fondo_policia = _colocar_overlay(frame.copy(), policia, ancho, 0, centro)
    return cambiar_fondo(frame, fondo_policia, mascara=mascara)

PUNTO_UP_FACTOR = 0.08     # cuánto sube desde el centro de los ojos hacia el entrecejo (x alto de cara)
PUNTO_RADIO_FACTOR = 0.045 # radio del punto proporcional al ancho de la cara


def punto_indio(frame, face):
    """Dibuja un punto rojo (bindi) en el entrecejo siguiendo la inclinación y tamaño de la cara."""
    w, h = face[2], face[3]
    ojo_d, ojo_i = face[4:6], face[6:8]
    _, _, arriba, _ = _geometria_cara(face)

    centro_ojos = (ojo_d + ojo_i) / 2
    pos = centro_ojos + arriba * (PUNTO_UP_FACTOR * h)
    centro = (int(round(pos[0])), int(round(pos[1])))

    radio = max(2, int(round(w * PUNTO_RADIO_FACTOR)))
    cv2.circle(frame, centro, radio, (0, 0, 220), -1, cv2.LINE_AA)
    return frame