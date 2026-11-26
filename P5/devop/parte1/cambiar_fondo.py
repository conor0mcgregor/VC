import cv2
import mediapipe as mp
import numpy as np
import cv2
import mediapipe as mp
import numpy as np

def cambiar_fondo(frame, ruta_fondo: str):
    
    if frame is None:
        raise ValueError("El frame recibido está vacío")
    
    # Cargar imagen de fondo
    fondo = cv2.imread(ruta_fondo)
    if fondo is None:
        raise ValueError(f"No se pudo cargar la imagen de fondo: {ruta_fondo}")
    
    # Redimensionar el fondo al mismo tamaño que el frame
    h, w = frame.shape[:2]
    fondo = cv2.resize(fondo, (w, h))
    
    mp_selfie = mp.solutions.selfie_segmentation
    with mp_selfie.SelfieSegmentation(model_selection=1) as selfie:
        # Convertir a RGB (MediaPipe trabaja en RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Obtener la máscara de la persona
        resultados = selfie.process(frame_rgb)
        mascara = resultados.segmentation_mask
        
        # Crear máscara suave (persona = 1, fondo = 0)
        mascara = (mascara > 0.5).astype(np.float32)
        mascara = cv2.GaussianBlur(mascara, (7, 7), 0)
        mascara = np.stack([mascara] * 3, axis=-1)  # pasar a 3 canales
        
        # Combinar persona + nuevo fondo
        resultado = (frame * mascara + fondo * (1 - mascara)).astype(np.uint8)
    
    return resultado

# ==================== EJEMPLO DE USO ====================
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    ruta_fondo = "imagenes/social_credit.webp"

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)  # efecto espejo
        
        resultado = cambiar_fondo(frame, ruta_fondo)
        
        cv2.imshow("Fondo cambiado", resultado)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()