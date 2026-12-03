"""Lectura OpenCV de los identificadores impresos en los puestos."""

import cv2
import numpy as np

from configuracion import ESTACIONES, PROYECTO
from vision import Deteccion


def forma_texto(gris):
    """Aísla las letras claras y normaliza su tamaño."""
    alto, ancho = gris.shape
    centro = gris[round(0.17 * alto):round(0.82 * alto), round(0.19 * ancho):round(0.81 * ancho)]
    if int(centro.max()) - np.median(centro) < 33:
        return None
    _, mascara = cv2.threshold(centro, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    x, y, ancho, alto = cv2.boundingRect(mascara)
    if ancho < 6 or alto < 4 or not 0.9 <= ancho / alto <= 3:
        return None
    letras = mascara[y:y + alto, x:x + ancho]
    if cv2.countNonZero(letras) > 0.85 * letras.size:
        return None
    interpolacion = cv2.INTER_AREA if ancho > 40 else cv2.INTER_LINEAR
    return cv2.resize(letras, (40, 24), interpolation=interpolacion)


class LectorLetreros:
    def __init__(self):
        """Carga las formas de E1, E2 y E3 desde las texturas del mundo."""
        self.plantillas = {}
        self.nucleo = np.ones((3, 3), np.uint8)
        for nombre in ESTACIONES:
            ruta = PROYECTO / "worlds" / "textures" / f"{nombre}.png"
            textura = cv2.imdecode(np.frombuffer(ruta.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            plantilla = forma_texto(textura) if textura is not None else None
            if plantilla is None:
                raise ValueError(f"La textura de {nombre} no contiene un letrero legible.")
            self.plantillas[nombre] = plantilla

    def leer(self, imagen):
        """Busca el letrero elevado y compara sus letras con las tres plantillas."""
        mitad_superior = imagen[:imagen.shape[0] // 2]
        hsv = cv2.cvtColor(mitad_superior, cv2.COLOR_BGR2HSV)
        gris = cv2.cvtColor(mitad_superior, cv2.COLOR_BGR2GRAY)
        mascara = cv2.inRange(hsv, (83, 35, 44), (107, 112, 142))
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, self.nucleo)
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lecturas = []
        for contorno in contornos:
            x, y, ancho, alto = cv2.boundingRect(contorno)
            if (not 21 <= ancho <= 135 or not 10 <= alto <= 70
                    or not 1.35 <= ancho / alto <= 3.45
                    or cv2.contourArea(contorno) < 0.6 * ancho * alto):
                continue
            letras = forma_texto(gris[y:y + alto, x:x + ancho])
            if letras is None:
                continue
            puntajes = sorted((
                float(cv2.matchTemplate(letras, plantilla, cv2.TM_CCOEFF_NORMED)[0, 0]), nombre
            ) for nombre, plantilla in self.plantillas.items())
            puntaje, nombre = puntajes[-1]
            if puntaje >= 0.70 and puntaje - puntajes[-2][0] >= 0.11:
                lecturas.append(Deteccion(nombre, puntaje, x, y, ancho, alto))
        return max(lecturas, key=lambda lectura: lectura.confianza, default=None)


class RegistroLetreros:
    def __init__(self, salida, evento):
        """Prepara la lectura y el registro de llegadas."""
        self.salida = salida
        self.evento = evento
        self.lector = LectorLetreros()
        self.anticipadas = set()
        self.confirmadas = []
        self.consecutivas = 0

    def observar(self, imagen, tiempo, objetivo, en_puesto):
        """Dibuja la lectura y confirma con dos cuadros en el punto de inspección."""
        lectura = self.lector.leer(imagen)
        coincide = lectura is not None and lectura.clase == objetivo
        self.consecutivas = self.consecutivas + 1 if en_puesto and coincide else 0
        if lectura is None:
            return imagen, None
        evidencia = imagen.copy()
        x, y, ancho, alto = lectura.x, lectura.y, lectura.ancho, lectura.alto
        confirmada = en_puesto and coincide and (self.consecutivas >= 2 or objetivo in self.confirmadas)
        color = (70, 255, 95) if confirmada else (0, 220, 255)
        texto = f"{lectura.clase} confirmada" if confirmada else f"{lectura.clase} detectada"
        if not coincide:
            texto = f"{lectura.clase} | se esperaba {objetivo}"
            color = (65, 85, 250)
        cv2.rectangle(evidencia, (x, y), (x + ancho - 1, y + alto - 1), color, 2)
        posicion = (max(0, min(x, imagen.shape[1] - 170)), max(12, y - 4))
        for tinta, grosor in (((15, 15, 15), 3), (color, 1)):
            cv2.putText(evidencia, texto, posicion, cv2.FONT_HERSHEY_SIMPLEX, 0.45, tinta, grosor, cv2.LINE_AA)

        if confirmada and objetivo not in self.confirmadas:
            self.guardar(evidencia, lectura, tiempo, objetivo, "llegada", "estacion_confirmada")
            self.confirmadas.append(objetivo)
            print(f"{objetivo}: llegada confirmada por cámara ({tiempo:.2f} s).", flush=True)
        elif coincide and not en_puesto and objetivo not in self.anticipadas:
            self.guardar(evidencia, lectura, tiempo, objetivo, "aproximacion", "letrero_detectado")
            self.anticipadas.add(objetivo)
        return evidencia, lectura

    def guardar(self, imagen, lectura, tiempo, objetivo, fase, tipo):
        """Guarda la captura marcada y sus coordenadas en el registro."""
        nombre = f"{objetivo}_{fase}.png"
        guardada, png = cv2.imencode(".png", imagen)
        if not guardada:
            raise OSError(f"No se pudo codificar {nombre}.")
        (self.salida / nombre).write_bytes(png.tobytes())
        self.evento(tiempo, objetivo, tipo, {
            "letrero": lectura.clase, "puntaje_visual": lectura.confianza,
            "rectangulo_px": [lectura.x, lectura.y, lectura.ancho, lectura.alto], "imagen": nombre,
        })
