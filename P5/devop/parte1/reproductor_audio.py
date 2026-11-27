import pygame

def iniciar_audio():
    if not pygame.mixer.get_init():
        pygame.mixer.init()


def reproducir_audio(ruta: str):
    try:
        iniciar_audio()
        pygame.mixer.music.load(ruta)
        pygame.mixer.music.play()
    except Exception as e:
        print(f"Error al reproducir audio: {e}")


def parar_audio():
    if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()