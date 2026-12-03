"""Clasificación visual del trabajador y del carro del almacén con OpenCV."""

import cv2
import numpy as np

from vision import Deteccion

COLORES_PASILLO = {"persona": (72, 220, 75), "carro": (0, 210, 255)}


def regiones(mascara):
    """Devuelve los rectángulos y la ocupación de los contornos."""
    cerrada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(cerrada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contorno in contornos:
        x, y, ancho, alto = cv2.boundingRect(contorno)
        yield x, y, ancho, alto, cv2.contourArea(contorno) / (ancho * alto)


def ocupacion(mascara, izquierda, arriba, derecha, abajo):
    """Mide la proporción de píxeles de un color en una región."""
    region = mascara[max(0, arriba):abajo, max(0, izquierda):derecha]
    return cv2.countNonZero(region) / region.size if region.size else 0.0


def clasificar_pasillo(imagen):
    """Reconoce el uniforme del trabajador y la franja del carro."""
    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
    verde = cv2.inRange(hsv, (43, 105, 78), (82, 255, 255))
    azul = cv2.inRange(hsv, (91, 90, 46), (135, 255, 255))
    amarillo = cv2.inRange(hsv, (21, 105, 90), (43, 255, 255))
    rojo = cv2.inRange(hsv, (0, 95, 48), (20, 255, 255))
    filas, columnas = imagen.shape[:2]
    candidatos = []

    # El casco y las piernas deben quedar alineados con el chaleco.
    for x, y, ancho, alto, lleno in regiones(verde):
        if ancho < 9 or alto < 12 or not 0.25 <= ancho / alto <= 1.6 or lleno < 0.5:
            continue
        izq, der = max(0, x - ancho // 3), min(columnas, x + 4 * ancho // 3)
        arriba, abajo = max(0, y - alto), min(filas, y + 3 * alto)
        casco = ocupacion(amarillo, izq, arriba, der, y)
        piernas = ocupacion(azul, izq, y + alto, der, abajo)
        if casco >= 0.035 and piernas >= 0.09:
            puntaje = (lleno + min(1.0, casco * 5) + min(1.0, piernas * 3)) / 3
            candidatos.append(Deteccion("persona", puntaje, izq, arriba, der - izq, abajo - arriba))

    # La banda horizontal debe estar sobre una carrocería rojiza.
    bandas = cv2.morphologyEx(amarillo, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    for x, y, ancho, alto, lleno in regiones(bandas):
        altura_relativa = (y + alto / 2) / filas
        if (ancho < 16 or alto < 4 or lleno < 0.5
                or not 2.1 <= ancho / alto <= 16 or not 0.30 <= altura_relativa <= 0.78):
            continue
        cuerpo = ocupacion(rojo, x, y + alto, x + ancho, y + 3 * alto)
        if cuerpo < 0.2:
            continue
        arriba, abajo = max(0, y - alto), min(filas, y + 4 * alto)
        puntaje = (lleno + min(1.0, cuerpo * 1.5)) / 2
        candidatos.append(Deteccion("carro", puntaje, x, arriba, ancho, abajo - arriba))

    mejores = {}
    for deteccion in candidatos:
        anterior = mejores.get(deteccion.clase)
        if anterior is None or deteccion.confianza > anterior.confianza:
            mejores[deteccion.clase] = deteccion
    return mejores


def dibujar_objeto(imagen, deteccion):
    """Marca el objeto y su clase sobre el cuadro."""
    x, y, ancho, alto = deteccion.x, deteccion.y, deteccion.ancho, deteccion.alto
    clase = deteccion.clase
    color = COLORES_PASILLO[clase]
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (ancho_texto, _), _ = cv2.getTextSize(clase, fuente, 0.5, 1)
    y_etiqueta = y - 4 if y >= 18 else y + 15
    posicion = (max(0, min(x + 3, imagen.shape[1] - ancho_texto - 2)), y_etiqueta)
    cv2.rectangle(imagen, (x, y), (x + ancho - 1, y + alto - 1), color, 2)
    cv2.putText(imagen, clase, posicion, fuente, 0.5, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(imagen, clase, posicion, fuente, 0.5, color, 1, cv2.LINE_AA)


class RegistroPasillo:
    def __init__(self, salida, escritor):
        """Prepara el registro y el seguimiento entre imágenes."""
        self.salida = salida
        self.escritor = escritor
        self.consecutivas = {}
        self.registradas = set()

    def observar(self, imagen, tiempo, objetivo):
        """Devuelve los objetos confirmados y guarda la primera captura de cada clase."""
        visibles = clasificar_pasillo(imagen)
        self.consecutivas = {clase: self.consecutivas.get(clase, 0) + 1 for clase in visibles}
        confirmadas = []
        for clase, deteccion in visibles.items():
            if self.consecutivas[clase] < 2:
                continue
            confirmadas.append(deteccion)
            if clase in self.registradas:
                continue
            nombre = f"pasillo_{clase}.png"
            evidencia = imagen.copy()
            x, y, ancho, alto = deteccion.x, deteccion.y, deteccion.ancho, deteccion.alto
            dibujar_objeto(evidencia, deteccion)
            guardada, png = cv2.imencode(".png", evidencia)
            if not guardada:
                raise OSError(f"No se pudo guardar {nombre}.")
            (self.salida / nombre).write_bytes(png.tobytes())
            self.escritor.writerow([tiempo, objetivo, clase, deteccion.confianza, x, y, ancho, alto, nombre])
            self.registradas.add(clase)
            print(f"Pasillo: {clase} en la cámara ({tiempo:.2f} s).", flush=True)
        return confirmadas
