# ============================================================
# game.py  -  Eat or Trash (version minima)
#
#   ESPACIO  -> empezar / reiniciar
#   ESC      -> salir
#
# Reglas:
#   - Abre la boca para comer.
#   - Inclina la cabeza a un lado para tirar.
#   - Acierto: +10 puntos y +1 s. Fallo: -1 s.
#   - Tiempo inicial 5 s, maximo 8 s. A 0 termina la partida.
# ============================================================

from __future__ import annotations

import os
import time

import cv2
import numpy as np

from gesture_detector import Detection, GestureDetector
from renderer import (
    draw_error,
    draw_gameover,
    draw_playing,
    draw_waiting,
)
from resources import (
    LABEL_FOOD,
    ResourceError,
    load_items,
    pick_item,
)

# ── Ventana y camara ────────────────────────────────────────
WINDOW_NAME = "Eat or Trash"
ERROR_WINDOW = "Eat or Trash - Error"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_DT = 0.25

# ── Reglas ──────────────────────────────────────────────────
INITIAL_TIME = 5.0
TIME_BONUS = 1.0
TIME_PENALTY = 1.0
MAX_TIME = 8.0
POINTS = 10
FEEDBACK_TIME = 0.5

COL_GREEN = (90, 225, 120)
COL_RED = (80, 80, 240)

STATE_WAIT = "wait"
STATE_PLAY = "play"
STATE_OVER = "over"


class Game:
    """Puntuacion, tiempo y objeto actual."""

    def __init__(self, items):
        self.items = items
        self.reset()

    def reset(self) -> None:
        self.score = 0
        self.time_left = INITIAL_TIME
        self.item = pick_item(self.items)
        self.over = False
        self.feedback = ""
        self.feedback_color = COL_GREEN
        self.feedback_until = 0.0

    def tick(self, dt: float) -> None:
        if self.over:
            return
        self.time_left -= dt
        if self.time_left <= 0.0:
            self.time_left = 0.0
            self.over = True

    def answer(self, gesture: str, now: float) -> None:
        if self.over:
            return

        correct = (
            (gesture == "eat" and self.item.label == LABEL_FOOD)
            or (gesture == "trash" and self.item.label != LABEL_FOOD)
        )

        if correct:
            self.score += POINTS
            self.time_left = min(MAX_TIME, self.time_left + TIME_BONUS)
            self.feedback = "BIEN  +1s"
            self.feedback_color = COL_GREEN
        else:
            self.time_left = max(0.0, self.time_left - TIME_PENALTY)
            self.feedback = "MAL  -1s"
            self.feedback_color = COL_RED

        self.feedback_until = now + FEEDBACK_TIME

        if self.time_left <= 0.0:
            self.time_left = 0.0
            self.over = True
        else:
            self.item = pick_item(self.items, avoid=self.item)


def open_camera() -> cv2.VideoCapture:
    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_ANY]
        if os.name == "nt" else [cv2.CAP_ANY]
    )
    for backend in backends:
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap
            time.sleep(0.03)
        cap.release()
    raise RuntimeError(
        "No se pudo abrir la camara.\n"
        "Cierra otros programas que la usen y revisa los permisos."
    )


def show_error(title: str, lines: list[str]) -> None:
    print(f"\n[ERROR] {title}")
    for line in lines:
        print(f"  {line}")

    try:
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
        draw_error(frame, title, lines)
        cv2.namedWindow(ERROR_WINDOW, cv2.WINDOW_NORMAL)
        cv2.imshow(ERROR_WINDOW, frame)
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (27, 13, 32):
                break
            try:
                visible = cv2.getWindowProperty(
                    ERROR_WINDOW, cv2.WND_PROP_VISIBLE
                )
                if visible < 1:
                    break
            except cv2.error:
                break
        cv2.destroyWindow(ERROR_WINDOW)
    except Exception as exc:
        print(f"[INFO] Sin ventana de error: {exc}")


def run() -> None:
    try:
        items = load_items()
    except ResourceError as exc:
        show_error("RECURSOS NO DISPONIBLES", str(exc).splitlines())
        return

    print("[INFO] Cargando MediaPipe...")
    try:
        detector = GestureDetector()
    except Exception as exc:
        show_error("NO SE PUDO INICIAR MEDIAPIPE", str(exc).splitlines())
        return
    print("[OK] MediaPipe listo.")

    print("[INFO] Abriendo camara...")
    try:
        cap = open_camera()
    except Exception as exc:
        detector.close()
        show_error("CAMARA NO DISPONIBLE", str(exc).splitlines())
        return

    game = Game(items)
    state = STATE_WAIT
    last_t = time.perf_counter()
    last_space = -1e9
    read_failures = 0
    detect_warned = False

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, FRAME_WIDTH, FRAME_HEIGHT)
    print("[INFO] SPACE empezar/reiniciar, ESC salir.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                read_failures += 1
                if read_failures > 60:
                    print("[ERROR] La camara dejo de responder.")
                    break
                time.sleep(0.01)
                continue
            read_failures = 0

            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            dt = min(max(0.0, now - last_t), MAX_DT)
            last_t = now

            key = cv2.waitKey(1) & 0xFF
            space = key == 32 and now - last_space > 0.35
            if space:
                last_space = now
            esc = key == 27

            if state == STATE_WAIT:
                draw_waiting(frame, now)
                if space:
                    game.reset()
                    detector.reset(now)
                    state = STATE_PLAY
                elif esc:
                    break

            elif state == STATE_PLAY:
                game.tick(dt)
                detection = None

                if not game.over:
                    try:
                        detection = detector.detect(frame, now)
                    except Exception as exc:
                        if not detect_warned:
                            print(f"[AVISO] Deteccion: {exc}")
                            detect_warned = True
                        detection = Detection(face=False)

                    if detection.gesture:
                        game.answer(detection.gesture, now)

                if game.over:
                    state = STATE_OVER
                    draw_gameover(frame, game)
                else:
                    draw_playing(frame, game, detection, now)

                if esc:
                    break

            elif state == STATE_OVER:
                draw_gameover(frame, game)
                if space:
                    game.reset()
                    detector.reset(now)
                    state = STATE_PLAY
                elif esc:
                    break

            cv2.imshow(WINDOW_NAME, frame)
            try:
                visible = cv2.getWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_VISIBLE
                )
                if visible < 1:
                    break
            except cv2.error:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("[INFO] Juego cerrado.")


if __name__ == "__main__":
    run()
