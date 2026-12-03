"""A* de ocho vecinos sobre el mapa PGM con inflación y simplificación de ruta."""

from heapq import heappop, heappush
from math import ceil, floor, hypot, sqrt

import cv2
import numpy as np

from configuracion import MARGEN, RESOLUCION

DIAGONAL = sqrt(2)
VECINOS = ((-1, 0), (1, 0), (0, -1), (0, 1),
           (-1, -1), (-1, 1), (1, -1), (1, 1))


def distancia_a_obstaculo(libre):
    """Mide en metros la distancia al obstáculo más cercano."""
    return cv2.distanceTransform(libre.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * RESOLUCION


class Cuadricula:
    def __init__(self, ruta):
        """Carga el PGM y aplica el margen del robot."""
        imagen = cv2.imdecode(np.frombuffer(ruta.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if imagen is None or imagen.shape != (160, 240):
            raise ValueError(f"El mapa debe ser un PGM de 240 por 160: {ruta}")
        self.distancia_estatica = distancia_a_obstaculo(imagen > 127)
        self.estatica = self.distancia_estatica < MARGEN
        self.bloqueada = self.estatica
        self.celdas_liberadas = False

    @staticmethod
    def celda(x, y):
        """Convierte metros a fila y columna del mapa."""
        return floor((4 - y) / RESOLUCION), floor((x + 6) / RESOLUCION)

    @staticmethod
    def punto(celda):
        """Devuelve el centro de una celda en metros."""
        fila, col = celda
        return -6 + (col + 0.5) * RESOLUCION, 4 - (fila + 0.5) * RESOLUCION

    def contiene(self, celda):
        """Comprueba si la celda está dentro del mapa."""
        return 0 <= celda[0] < self.estatica.shape[0] and 0 <= celda[1] < self.estatica.shape[1]

    def actualizar(self, obstaculos):
        """Combina los obstáculos fijos y los dinámicos con margen."""
        anterior = self.bloqueada
        if obstaculos:
            libre = np.ones_like(self.estatica)
            for celda in obstaculos:
                libre[celda] = False
            self.bloqueada = self.estatica | (distancia_a_obstaculo(libre) < MARGEN)
        else:
            self.bloqueada = self.estatica
        # Las celdas liberadas pueden abrir un atajo.
        self.celdas_liberadas = bool(np.any(anterior & ~self.bloqueada))

    def tramo_libre(self, inicio, fin):
        """Comprueba que un segmento no corte obstáculos ni esquinas."""
        muestras = max(1, ceil(hypot(fin[0] - inicio[0], fin[1] - inicio[1]) / (RESOLUCION / 3)))
        anterior = self.celda(*inicio)
        for paso in range(muestras + 1):
            t = paso / muestras
            celda = self.celda(inicio[0] + t * (fin[0] - inicio[0]), inicio[1] + t * (fin[1] - inicio[1]))
            if not self.contiene(celda) or self.bloqueada[celda]:
                return False
            if self.bloqueada[celda[0], anterior[1]] or self.bloqueada[anterior[0], celda[1]]:
                return False
            anterior = celda
        return True

    def ruta(self, inicio, destino):
        """Devuelve un tramo directo o un desvío con A*."""
        origen, meta = self.celda(*inicio), self.celda(*destino)
        if any(not self.contiene(c) or self.bloqueada[c] for c in (origen, meta)):
            return []
        if self.tramo_libre(inicio, destino):
            return [destino]
        # Expande celdas por costo más heurística octil.
        padres = {}
        costos = {origen: 0.0}
        visitados = set()
        frontera = [(0.0, origen)]
        while frontera:
            _, actual = heappop(frontera)
            if actual in visitados:
                continue
            if actual == meta:
                break
            visitados.add(actual)
            fila, col = actual
            for df, dc in VECINOS:
                vecino = fila + df, col + dc
                if not self.contiene(vecino) or self.bloqueada[vecino] or vecino in visitados:
                    continue
                diagonal = df != 0 and dc != 0
                if diagonal and (self.bloqueada[fila + df, col] or self.bloqueada[fila, col + dc]):
                    continue
                costo = costos[actual] + (DIAGONAL if diagonal else 1)
                if costo >= costos.get(vecino, float("inf")):
                    continue
                costos[vecino] = costo
                padres[vecino] = actual
                dy, dx = abs(meta[0] - vecino[0]), abs(meta[1] - vecino[1])
                heuristica = max(dx, dy) + (DIAGONAL - 1) * min(dx, dy)
                heappush(frontera, (costo + heuristica, vecino))
        if meta not in padres:
            return []
        # Reconstruye la ruta desde la meta.
        cruda = [destino]
        actual = meta
        while actual != origen:
            cruda.append(self.punto(actual))
            actual = padres[actual]
        cruda.append(self.punto(origen))
        cruda.reverse()
        # Une puntos si el tramo completo está libre.
        origen_tramo = inicio
        ruta, indice = [], 0
        while indice < len(cruda):
            ultimo = len(cruda) - 1
            while ultimo >= indice and not self.tramo_libre(origen_tramo, cruda[ultimo]):
                ultimo -= 1
            if ultimo < indice:
                return []
            origen_tramo = cruda[ultimo]
            ruta.append(origen_tramo)
            indice = ultimo + 1
        return ruta
