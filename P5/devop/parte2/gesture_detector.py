"""Deteccion de boca abierta e inclinacion de cabeza con MediaPipe."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Umbrales de activacion y liberacion (histéresis para evitar rebotes).
JAW_THRESHOLD = 0.35
JAW_RELEASE = 0.18
TILT_THRESHOLD = 15.0
TILT_RELEASE = 8.0

# Confirmacion corta: menos suavizado y menos espera hacen el gesto mas rapido.
SMOOTHING_ALPHA = 0.70
CONFIRM_TIME = 0.06
NEUTRAL_TIME = 0.10
COOLDOWN = 0.20


@dataclass
class Detection:
    face: bool
    jaw: float = 0.0
    tilt: float = 0.0
    gesture: str | None = None
    active: str | None = None


def _load_mediapipe():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        from google.protobuf import message_factory
        from google.protobuf.message_factory import MessageFactory

        # Compatibilidad con versiones recientes de protobuf.
        if not hasattr(MessageFactory, "GetPrototype"):
            MessageFactory.GetPrototype = lambda self, desc: (
                message_factory.GetMessageClass(desc)
            )
        if not hasattr(message_factory, "GetPrototype"):
            message_factory.GetPrototype = lambda desc: (
                message_factory.GetMessageClass(desc)
            )

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError(
            "Faltan dependencias. Instala las de requirements.txt."
        ) from exc
    return mp, mp_python, vision


class GestureDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Falta el modelo de MediaPipe: {MODEL_PATH}\n"
                f"Descarga: {MODEL_URL}"
            )

        self._mp, mp_python, vision = _load_mediapipe()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            # VIDEO reutiliza el seguimiento entre frames y reduce el coste.
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.jaw = None
        self.tilt = None
        self.active = None
        self._candidate = None
        self._candidate_since = 0.0
        self._last_gesture = -1e9
        self._armed = False
        self._neutral_since = None
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr, now: float) -> Detection:
        if frame_bgr is None or frame_bgr.size == 0:
            return self._no_face()

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb
        )
        timestamp_ms = max(int(now * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(image, timestamp_ms)

        if not result.face_landmarks:
            return self._no_face()

        jaw = 0.0
        if result.face_blendshapes:
            jaw = next(
                (float(shape.score) for shape in result.face_blendshapes[0]
                 if shape.category_name == "jawOpen"),
                0.0,
            )

        landmarks = result.face_landmarks[0]
        height, width = frame_bgr.shape[:2]
        dx = (landmarks[263].x - landmarks[33].x) * width
        dy = (landmarks[263].y - landmarks[33].y) * height
        tilt = abs(math.degrees(math.atan2(dy, dx)))
        return self.process(jaw, tilt, now)

    def process(self, jaw: float, tilt: float, now: float) -> Detection:
        self.jaw = self._smooth(self.jaw, jaw)
        self.tilt = self._smooth(self.tilt, abs(tilt))
        gesture = self._update(now)
        return Detection(True, self.jaw, self.tilt, gesture, self.active)

    def _update(self, now: float) -> str | None:
        jaw_active = self.jaw >= JAW_THRESHOLD
        tilt_active = self.tilt >= TILT_THRESHOLD

        if jaw_active and tilt_active:
            candidate = (
                "eat" if self.jaw / JAW_THRESHOLD >= self.tilt / TILT_THRESHOLD
                else "trash"
            )
        elif jaw_active:
            candidate = "eat"
        elif tilt_active:
            candidate = "trash"
        else:
            candidate = None
        self.active = candidate

        neutral = self.jaw < JAW_RELEASE and self.tilt < TILT_RELEASE
        if neutral:
            if self._neutral_since is None:
                self._neutral_since = now
            if now - self._neutral_since >= NEUTRAL_TIME:
                self._armed = True
        else:
            self._neutral_since = None

        if candidate is None or not self._armed:
            self._candidate = None
            return None
        if candidate != self._candidate:
            self._candidate = candidate
            self._candidate_since = now
            return None
        if (now - self._candidate_since < CONFIRM_TIME
                or now - self._last_gesture < COOLDOWN):
            return None

        self._last_gesture = now
        self._armed = False
        self._candidate = None
        self._neutral_since = None
        return candidate

    def reset(self, now: float) -> None:
        self.jaw = self.tilt = None
        self.active = self._candidate = None
        self._candidate_since = 0.0
        self._last_gesture = now
        self._armed = False
        self._neutral_since = now

    @staticmethod
    def _smooth(previous: float | None, value: float) -> float:
        if previous is None:
            return float(value)
        return SMOOTHING_ALPHA * float(value) + (1 - SMOOTHING_ALPHA) * previous

    def _no_face(self) -> Detection:
        self.jaw = self.tilt = None
        self.active = self._candidate = None
        self._candidate_since = 0.0
        self._neutral_since = None
        self._armed = False
        return Detection(face=False)

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
