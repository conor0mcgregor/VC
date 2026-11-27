# Eat or Trash

Juego de webcam hecho con OpenCV y MediaPipe. Decide si el objeto que aparece
en pantalla es comida:

- Abre la boca para comer.
- Inclina la cabeza hacia cualquier lado para tirar el objeto.

## Controles y reglas

| Tecla o gesto | Accion |
|---|---|
| Espacio | Empezar o reiniciar |
| Esc | Salir |
| Boca abierta | Comer |
| Cabeza inclinada | Tirar |

La partida empieza con 5 segundos. Cada acierto suma 10 puntos y un segundo,
hasta un maximo de 8. Cada error resta un segundo. La partida termina al llegar
a cero.

## Archivos

| Archivo | Que hace |
|---|---|
| `game.py` | Abre la webcam y controla la partida |
| `gesture_detector.py` | Detecta la boca y la inclinacion de cabeza |
| `renderer.py` | Dibuja las pantallas del juego |
| `resources.py` | Carga y elige las imagenes |

El detector usa el seguimiento de video de MediaPipe para procesar frames con
menos demora. Los umbrales y tiempos de confirmacion se pueden ajustar al
principio de `gesture_detector.py`.

## Instalacion

Instala las dependencias del archivo `requirements.txt` en un entorno virtual.
El modelo de MediaPipe esta en `models/face_landmarker.task`. Las imagenes del
juego van en `comida/` y `no_comida/`.
