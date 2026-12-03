"""Segmentación OpenCV y CNN para regiones de las estaciones."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CLASES = ("vacia", "con_caja")
TAMANO = 32


@dataclass(frozen=True)
class Deteccion:
    clase: str
    confianza: float
    x: int
    y: int
    ancho: int
    alto: int

    @property
    def centro(self):
        """Devuelve el centro del recorte en píxeles."""
        return self.x + self.ancho / 2, self.y + self.alto / 2


def segmentar(imagen):
    """Segmenta la plataforma en la mitad inferior y conserva la zona de carga."""
    # Suaviza la imagen y segmenta por color HSV.
    suave = cv2.GaussianBlur(imagen, (5, 5), 0)
    hsv = cv2.cvtColor(suave, cv2.COLOR_BGR2HSV)
    alto, ancho = imagen.shape[:2]
    corte = alto // 2
    mascara = cv2.inRange(hsv[corte:], (8, 48, 38), (38, 255, 255))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Prefiere regiones grandes y centradas.
    candidatos = []
    for contorno in contornos:
        x, y, w, h = cv2.boundingRect(contorno)
        area = cv2.contourArea(contorno)
        if area > 0.025 * ancho * alto and w > 0.26 * ancho and h > 0.10 * alto:
            centro = abs(x + w / 2 - ancho / 2) / ancho
            candidatos.append((area * (1 - centro), x, y, w, h))
    if not candidatos:
        return None
    # Recorta la carga y normaliza la entrada.
    _, x, y, w, h = max(candidatos)
    izquierda = max(0, x - round(0.14 * w))
    derecha = min(ancho, x + w + round(0.14 * w))
    abajo = min(alto, corte + y + h + round(0.08 * alto))
    arriba = max(0, abajo - round(0.95 * alto))
    region = imagen[arriba:abajo, izquierda:derecha]
    entrada = cv2.resize(region, (TAMANO, TAMANO), interpolation=cv2.INTER_AREA)
    entrada = entrada.astype(np.float32) / 255 - 0.5
    return entrada, (izquierda, arriba, derecha - izquierda, abajo - arriba)


class CNN:
    """Dos convoluciones entrenables con ReLU, seguidas por una capa densa."""

    def __init__(self, parametros):
        """Conserva los pesos y sesgos de la red."""
        self.parametros = parametros

    @classmethod
    def nueva(cls, semilla):
        """Inicializa los parámetros con una semilla fija."""
        rng = np.random.default_rng(semilla)
        formas = [(5, 5, 3, 8), (3, 3, 8, 12), (6 * 6 * 12, len(CLASES))]
        parametros = {}
        for capa, forma in enumerate(formas, 1):
            escala = np.sqrt(2 / np.prod(forma[:-1]))
            parametros[f"w{capa}"] = (rng.standard_normal(forma) * escala).astype(np.float32)
            parametros[f"b{capa}"] = np.zeros(forma[-1], np.float32)
        return cls(parametros)

    @classmethod
    def cargar(cls, archivo):
        """Recupera los pesos entrenados del archivo NPZ."""
        with np.load(archivo, allow_pickle=False) as pesos:
            return cls({nombre: pesos[nombre] for nombre in pesos.files})

    def guardar(self, archivo):
        """Guarda los parámetros de la red en un NPZ."""
        np.savez_compressed(archivo, **self.parametros)

    @staticmethod
    def convolucion(entradas, pesos, sesgo):
        """Aplica convolución con paso dos y activación ReLU."""
        alto, ancho, canales, filtros = pesos.shape
        ventanas = sliding_window_view(entradas, (alto, ancho), axis=(1, 2))[:, ::2, ::2]
        parches = ventanas.transpose(0, 1, 2, 4, 5, 3).reshape(-1, alto * ancho * canales)
        salida = (parches @ pesos.reshape(-1, filtros) + sesgo).reshape(*ventanas.shape[:3], filtros)
        return np.maximum(salida, 0), parches

    def calcular(self, entradas):
        """Ejecuta la red y devuelve probabilidades softmax."""
        p = self.parametros
        a1, parches1 = self.convolucion(entradas, p["w1"], p["b1"])
        a2, parches2 = self.convolucion(a1, p["w2"], p["b2"])
        vector = a2.reshape(len(a2), -1)
        logits = vector @ p["w3"] + p["b3"]
        exponencial = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilidad = exponencial / exponencial.sum(axis=1, keepdims=True)
        return probabilidad, (a1, a2, parches1, parches2, vector)

    def gradientes(self, entradas, objetivos):
        """Retropropaga el error para ajustar los parámetros."""
        p = self.parametros
        probabilidad, (a1, a2, parches1, parches2, vector) = self.calcular(entradas)
        # Derivada de la pérdida respecto a la salida.
        derivada = probabilidad.copy()
        derivada[np.arange(len(objetivos)), objetivos] -= 1
        derivada /= len(objetivos)
        grad = {"w3": vector.T @ derivada, "b3": derivada.sum(axis=0)}
        d2 = (derivada @ p["w3"].T).reshape(a2.shape) * (a2 > 0)
        d2_plana = d2.reshape(-1, d2.shape[-1])
        grad["w2"] = (parches2.T @ d2_plana).reshape(p["w2"].shape)
        grad["b2"] = d2_plana.sum(axis=0)
        # Acumula el gradiente de las ventanas superpuestas.
        d1 = np.zeros_like(a1)
        ventanas = (d2_plana @ p["w2"].reshape(-1, d2.shape[-1]).T).reshape(
            *d2.shape[:3], *p["w2"].shape[:3]
        )
        for fila in range(p["w2"].shape[0]):
            for col in range(p["w2"].shape[1]):
                d1[:, fila:fila + 2 * d2.shape[1]:2, col:col + 2 * d2.shape[2]:2] += ventanas[:, :, :, fila, col]
        d1_plana = (d1 * (a1 > 0)).reshape(-1, a1.shape[-1])
        grad["w1"] = (parches1.T @ d1_plana).reshape(p["w1"].shape)
        grad["b1"] = d1_plana.sum(axis=0)
        return grad

    def clasificar(self, imagen):
        """Devuelve la clase, confianza y recorte detectado."""
        segmentada = segmentar(imagen)
        if segmentada is None:
            return None
        entrada, region = segmentada
        probabilidad, _ = self.calcular(entrada[None])
        clase = int(probabilidad[0].argmax())
        return Deteccion(CLASES[clase], float(probabilidad[0, clase]), *region)
