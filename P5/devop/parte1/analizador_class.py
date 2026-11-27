from dataclasses import dataclass

UMBRAL_MUESTRAS = 20
UMBRAL_CONFIANZA_MIN = 0.40  # Descarta frames demasiado borrosos o ambiguos

@dataclass
class InformeEtnia:
    etiqueta: str
    conf: float
    resto: dict

class Analizador:
    def __init__(self):
        self.muestras: list[InformeEtnia] = []

    def addMuestra(self, info_etnia):
        # Acepta tanto InformeEtnia como tupla (etiqueta, conf, resto) de predict_race
        if isinstance(info_etnia, tuple):
            info = InformeEtnia(info_etnia[0], info_etnia[1], info_etnia[2])
        else:
            info = info_etnia

        if info.conf >= UMBRAL_CONFIANZA_MIN:
            self.muestras.append(info)

    @property
    def suficientesMuestras(self) -> bool:
        return len(self.muestras) >= UMBRAL_MUESTRAS

    def reset(self):
        self.muestras.clear()
    
    def parcer(self) -> InformeEtnia:
        if not self.muestras:
            raise ValueError("No hay muestras para analizar")

        muestras_validas = self.muestras

        # Inicializamos acumuladores con las claves de 'resto'
        clases = muestras_validas[0].resto.keys()
        suma_ponderada = {etnia: 0.0 for etnia in clases}
        suma_pesos = 0.0

        # Acumulamos cada distribución multiplicada por su peso (confianza^2)
        for info_etnia in muestras_validas:
            peso = info_etnia.conf ** 2  # Penaliza exponencialmente las predicciones dudosas
            suma_pesos += peso
            for etnia, prob in info_etnia.resto.items():
                suma_ponderada[etnia] += prob * peso

        # Normalizamos dividiendo por la suma total de pesos
        probs_finales = {
            etnia: suma / suma_pesos
            for etnia, suma in suma_ponderada.items()
        }

        mejor_etiqueta = max(probs_finales, key=probs_finales.get)
        mejor_conf = probs_finales[mejor_etiqueta]

        return InformeEtnia(
            etiqueta=mejor_etiqueta,
            conf=mejor_conf,
            resto=probs_finales
        )
