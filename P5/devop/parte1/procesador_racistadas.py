
from pathlib import Path

from cambiar_fondo_frame import cambiar_fondo
from deteccion_cara import cara_principal
from reproductor_audio import reproducir_audio
from efectos_cara import poner_barba, poner_bigote, poner_policia, poner_sombrero, punto_indio

CLASSES = [
    "Black",
    "East Asian",
    "Indian",
    "Latino_Hispanic",
    "Middle Eastern",
    "Southeast Asian",
    "White",
]

BASE_DIR = Path(__file__).resolve().parent

BANDERA_USA = str(BASE_DIR / "imagenes" / "badera_USA.webp")
SOCIAL_CREDIT = str(BASE_DIR / "imagenes" / "social_credit.webp")

HAT_MEXICANO = str(BASE_DIR / "imagenes" / "sombrero_mexicano.png")
HAT_CHINO = str(BASE_DIR / "imagenes" / "sombrero_chino.png")
HAT_INDIO = str(BASE_DIR / "imagenes" / "sombrero_indio.png")

BARBA = str(BASE_DIR / "imagenes" / "barba.png")
BIGOTE = str(BASE_DIR / "imagenes" / "bigote.png")
BIGOTE_CHINO = str(BASE_DIR / "imagenes" / "bigote_chino.png")

POLICIA = str(BASE_DIR / "imagenes" / "policia.png")

AUDIO_CHINO = str(BASE_DIR / "audios" / "sonido_asiatico.mp3")
AUDIO_INDIO = str(BASE_DIR / "audios" / "sonido_india.mp3")
AUDIO_LATINO = str(BASE_DIR / "audios" / "sonido_latino.mp3")
AUDIO_NIGA = str(BASE_DIR / "audios" / "sonido_niga.mp3")
AUDIO_ARABE = str(BASE_DIR / "audios" / "sonido_oriente_medio.mp3")
AUDIO_GRINGO = str(BASE_DIR / "audios" / "sonido_white.mp3")

def audio_racista(etiqueta):
    match etiqueta:
            case "Black":
                reproducir_audio(AUDIO_NIGA)
            case "East Asian" | "Southeast Asian":
                reproducir_audio(AUDIO_CHINO)
            case "Indian":
                reproducir_audio(AUDIO_INDIO)
            case "Latino_Hispanic":
                reproducir_audio(AUDIO_LATINO)
            case "Middle Eastern":
                reproducir_audio(AUDIO_ARABE)
            case "White":
                reproducir_audio(AUDIO_GRINGO)
            case _:
                return
    

def parcer_racistada(frame, etiqueta):
    match etiqueta:
        case "Black":
            return racistada_niga(frame)
        case "East Asian" | "Southeast Asian":
            return racistada_chinos(frame)
        case "Indian":
            return racistada_indios(frame)
        case "Latino_Hispanic":
            return racistada_latinos(frame)
        case "Middle Eastern":
            return racistada_arabe(frame)
        case "White":
            return racistada_gringos(frame)
        case _:
            return

def racistada_gringos(frame):

    return cambiar_fondo(frame, BANDERA_USA)

def racistada_chinos(frame):
    face = cara_principal(frame)
    frame = cambiar_fondo(frame, SOCIAL_CREDIT)
    frame = poner_bigote(frame, face, BIGOTE_CHINO)
    return poner_sombrero(frame, face, HAT_CHINO)

def racistada_niga(frame):
    return poner_policia(frame, POLICIA)

def racistada_latinos(frame):
    face = cara_principal(frame)
    frame = poner_bigote(frame, face, BIGOTE)
    return poner_sombrero(frame, face, HAT_MEXICANO)

def racistada_arabe(frame):
    face = cara_principal(frame)
    frame = poner_barba(frame, face, BARBA)
    return frame

def racistada_indios(frame):
    face = cara_principal(frame)
    frame = poner_sombrero(frame, face, HAT_INDIO, 0.6)
    return punto_indio(frame, face)


def combinar_fondo_filtro(frame, fondo, sombreo):
    pass