# ============================================================
# resources.py  -  Carga de los PNG del juego
#
# Lee comida/ y no_comida/ conservando la transparencia.
# Las rutas se calculan desde la ubicacion de este archivo.
# Los PNG originales no se modifican.
# ============================================================

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FOOD_DIR = "comida"
TRASH_DIR = "no_comida"

LABEL_FOOD = "comida"
LABEL_TRASH = "no_comida"

ALPHA_TRIM_THRESHOLD = 8
ALPHA_TRIM_PADDING = 0.03


class ResourceError(RuntimeError):
    """Error claro cuando faltan carpetas o imagenes validas."""


@dataclass(frozen=True)
class Item:
    image: np.ndarray
    label: str
    path: Path
    name: str


def _natural_key(path: Path):
    return (0, int(path.stem)) if path.stem.isdigit() else (
        1, path.stem.lower()
    )


def _to_bgra(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    if img.shape[2] == 4:
        return img
    raise ResourceError(f"PNG con {img.shape[2]} canales no soportado")


def _trim_border(img: np.ndarray) -> np.ndarray:
    alpha = img[:, :, 3]
    ys, xs = np.where(alpha > ALPHA_TRIM_THRESHOLD)
    if xs.size == 0:
        return img

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    side = max(x2 - x1, y2 - y1)
    pad = max(2, int(round(side * ALPHA_TRIM_PADDING)))

    return img[
        max(0, y1 - pad):min(img.shape[0], y2 + pad),
        max(0, x1 - pad):min(img.shape[1], x2 + pad),
    ]


def _load_png(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ResourceError(f"No se pudo leer el PNG: {path}")

    img = _to_bgra(img)
    if int(img[:, :, 3].max()) < 10:
        raise ResourceError(f"PNG totalmente transparente: {path}")

    img = _trim_border(img)
    if img.shape[0] < 2 or img.shape[1] < 2:
        raise ResourceError(f"PNG demasiado pequeno: {path}")
    return np.ascontiguousarray(img)


def _load_folder(folder: Path, label: str) -> list[Item]:
    if not folder.is_dir():
        raise ResourceError(f"Falta la carpeta:\n  {folder}")

    pngs = sorted(
        (p for p in folder.iterdir()
         if p.is_file() and p.suffix.lower() == ".png"),
        key=_natural_key,
    )
    if not pngs:
        raise ResourceError(f"No hay archivos PNG en:\n  {folder}")

    items: list[Item] = []
    for path in pngs:
        try:
            image = _load_png(path)
        except ResourceError as exc:
            print(f"[AVISO] {exc}")
            continue
        items.append(
            Item(
                image=image,
                label=label,
                path=path,
                name=f"{folder.name}/{path.name}",
            )
        )

    if not items:
        raise ResourceError(
            f"Ningun PNG de '{folder.name}' se pudo cargar."
        )
    return items


def load_items() -> list[Item]:
    food = _load_folder(BASE_DIR / FOOD_DIR, LABEL_FOOD)
    trash = _load_folder(BASE_DIR / TRASH_DIR, LABEL_TRASH)
    items = food + trash
    print(
        f"[OK] {len(food)} comida, {len(trash)} no comida "
        f"({len(items)} objetos)."
    )
    return items


def pick_item(items: list[Item], avoid: Item | None = None) -> Item:
    """Elige un objeto al azar sin repetir el anterior si es posible."""
    pool = [item for item in items if item is not avoid] or items
    return random.choice(pool)
