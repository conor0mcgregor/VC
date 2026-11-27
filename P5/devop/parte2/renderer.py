# ============================================================
# renderer.py  -  Interfaz minima con OpenCV
#
# Pantallas: espera, partida y game over.
# Todo se dibuja sobre el frame de la camara y se escala desde
# una referencia de 1280x720.
# ============================================================

from __future__ import annotations

import textwrap

import cv2
import numpy as np

COL_DARK = (12, 11, 18)
COL_WHITE = (245, 245, 245)
COL_MUTED = (165, 170, 190)
COL_GREEN = (90, 225, 120)
COL_RED = (80, 80, 240)
COL_YELLOW = (0, 215, 255)
COL_CYAN = (235, 210, 60)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

REF_W, REF_H = 1280, 720


def _scale(frame: np.ndarray) -> float:
    return min(frame.shape[1] / REF_W, frame.shape[0] / REF_H)


def _text(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color,
    scale: float,
    thick: int = 2,
    align: str = "left",
    font: int = FONT,
) -> None:
    s = max(0.3, scale * _scale(frame))
    t = max(1, int(round(thick * _scale(frame))))

    if align != "left":
        tw, _ = cv2.getTextSize(text, font, s, t)[0]
        x -= tw // 2 if align == "center" else tw

    off = max(1, t // 2)
    cv2.putText(
        frame, text, (x + off, y + off), font, s,
        COL_DARK, t + 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, text, (x, y), font, s, color, t, cv2.LINE_AA
    )


def _dim(frame: np.ndarray, alpha: float) -> None:
    overlay = frame.copy()
    cv2.rectangle(
        overlay, (0, 0),
        (frame.shape[1], frame.shape[0]), COL_DARK, -1,
    )
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _band(frame: np.ndarray, height: int, alpha: float = 0.68) -> None:
    overlay = frame.copy()
    cv2.rectangle(
        overlay, (0, 0), (frame.shape[1], height), COL_DARK, -1
    )
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _circle(
    frame: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color,
    alpha: float,
) -> None:
    overlay = frame.copy()
    cv2.circle(overlay, center, radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def overlay_png(
    frame: np.ndarray,
    image: np.ndarray,
    cx: int,
    cy: int,
    size: int,
) -> None:
    """Dibuja un PNG BGRA centrado, respetando la transparencia."""
    if image is None or image.size == 0 or size <= 0:
        return

    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    x1, y1 = cx - new_w // 2, cy - new_h // 2
    x2, y2 = x1 + new_w, y1 + new_h

    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if fx2 <= fx1 or fy2 <= fy1:
        return

    rx1, ry1 = fx1 - x1, fy1 - y1
    rx2 = rx1 + (fx2 - fx1)
    ry2 = ry1 + (fy2 - fy1)

    alpha = (
        resized[ry1:ry2, rx1:rx2, 3:4].astype(np.float32) / 255.0
    )
    bgr = resized[ry1:ry2, rx1:rx2, :3].astype(np.float32)
    roi = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    frame[fy1:fy2, fx1:fx2] = (
        alpha * bgr + (1.0 - alpha) * roi
    ).astype(np.uint8)


def draw_waiting(frame: np.ndarray, now: float) -> None:
    _dim(frame, 0.60)
    h, w = frame.shape[:2]

    _text(
        frame, "EAT OR TRASH", w // 2, int(h * 0.28),
        COL_YELLOW, 2.4, 5, "center", FONT_BOLD,
    )
    _text(
        frame, "ABRE LA BOCA  =  COMER", w // 2, int(h * 0.47),
        COL_GREEN, 0.9, 2, "center",
    )
    _text(
        frame, "INCLINA LA CABEZA  =  TIRAR", w // 2, int(h * 0.56),
        COL_CYAN, 0.9, 2, "center",
    )

    if int(now * 2) % 2 == 0:
        _text(
            frame, "PULSA ESPACIO PARA EMPEZAR", w // 2,
            int(h * 0.73), COL_WHITE, 1.0, 2, "center", FONT_BOLD,
        )

    _text(
        frame, "ESC  SALIR", w // 2, int(h * 0.89),
        COL_MUTED, 0.6, 1, "center",
    )


def draw_playing(frame: np.ndarray, game, detection, now: float) -> None:
    h, w = frame.shape[:2]

    # Objeto central.
    if game.item is not None:
        cx, cy = w // 2, int(h * 0.56)
        size = int(min(w, h) * 0.42)
        _circle(frame, (cx, cy), int(size * 0.60), COL_DARK, 0.35)
        overlay_png(frame, game.item.image, cx, cy, size)

    # Barra superior.
    _band(frame, int(h * 0.13))
    _text(
        frame, "PUNTOS", int(w * 0.03), int(h * 0.045),
        COL_MUTED, 0.5, 1, font=FONT_BOLD,
    )
    _text(
        frame, str(game.score), int(w * 0.03), int(h * 0.115),
        COL_YELLOW, 1.4, 3, font=FONT_BOLD,
    )
    _text(
        frame, "TIEMPO", w // 2, int(h * 0.045),
        COL_MUTED, 0.5, 1, "center", FONT_BOLD,
    )

    if game.time_left > 2.0:
        time_color = COL_GREEN
    elif game.time_left > 1.0:
        time_color = COL_YELLOW
    else:
        time_color = COL_RED
    _text(
        frame, f"{game.time_left:.1f}s", w // 2, int(h * 0.115),
        time_color, 1.6, 3, "center", FONT_BOLD,
    )

    # Mensaje breve de acierto o error.
    if game.feedback and now < game.feedback_until:
        _text(
            frame, game.feedback, w // 2, int(h * 0.22),
            game.feedback_color, 1.0, 2, "center", FONT_BOLD,
        )

    # Pista inferior.
    if detection is None or not detection.face:
        hint, hint_color = "SIN CARA", COL_RED
    elif detection.active == "eat":
        hint, hint_color = "BOCA", COL_GREEN
    elif detection.active == "trash":
        hint, hint_color = "CABEZA", COL_CYAN
    else:
        hint = "ABRE LA BOCA = COMER    INCLINA LA CABEZA = TIRAR"
        hint_color = COL_MUTED

    _text(
        frame, hint, w // 2, int(h * 0.95),
        hint_color, 0.65, 1, "center",
    )


def draw_gameover(frame: np.ndarray, game) -> None:
    _dim(frame, 0.75)
    h, w = frame.shape[:2]

    _text(
        frame, "GAME OVER", w // 2, int(h * 0.30),
        COL_RED, 2.4, 5, "center", FONT_BOLD,
    )
    _text(
        frame, f"PUNTUACION: {game.score}", w // 2, int(h * 0.47),
        COL_YELLOW, 1.4, 3, "center", FONT_BOLD,
    )
    _text(
        frame, "SPACE  REINICIAR", w // 2, int(h * 0.65),
        COL_GREEN, 0.9, 2, "center", FONT_BOLD,
    )
    _text(
        frame, "ESC  SALIR", w // 2, int(h * 0.76),
        COL_MUTED, 0.7, 1, "center",
    )


def draw_error(frame: np.ndarray, title: str, lines: list[str]) -> None:
    frame[:] = (12, 12, 18)
    h, w = frame.shape[:2]

    _text(
        frame, title, w // 2, int(h * 0.18),
        COL_RED, 1.2, 3, "center", FONT_BOLD,
    )

    y = int(h * 0.30)
    for raw in lines:
        for line in textwrap.wrap(str(raw), 74) or [""]:
            _text(
                frame, line, w // 2, y,
                COL_WHITE, 0.6, 1, "center",
            )
            y += int(30 * _scale(frame))

    _text(
        frame, "Pulsa ESC para salir", w // 2, int(h * 0.92),
        COL_MUTED, 0.6, 1, "center",
    )
