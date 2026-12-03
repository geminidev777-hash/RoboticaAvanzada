"""Convierte los impactos del LiDAR a coordenadas del mapa con la pose estimada."""

from math import cos, hypot, isfinite, sin


class Obstaculos:
    def __init__(self, cuadricula):
        """Inicializa el registro de impactos del LiDAR."""
        self.cuadricula = cuadricula
        self.impactos = {}

    def observar(self, puntos, pose, tiempo):
        """Proyecta los impactos recientes y actualiza el mapa."""
        x, y, rumbo = pose
        coseno, seno = cos(rumbo), sin(rumbo)
        # Descarta impactos antiguos.
        self.impactos = {celda: t for celda, t in self.impactos.items() if tiempo - t < 5.0}
        for punto in puntos:
            if not isfinite(punto.x) or not isfinite(punto.y) or not 0.18 < hypot(punto.x, punto.y) < 4.2:
                continue
            # Descarta ecos dentro de la envolvente del propio Pioneer.
            if -0.26 <= punto.x <= 0.23 and abs(punto.y) <= 0.20:
                continue
            # Transforma el punto al marco del almacén.
            celda = self.cuadricula.celda(
                x + coseno * punto.x - seno * punto.y,
                y + seno * punto.x + coseno * punto.y,
            )
            # Solo incorpora retornos lejos de obstáculos conocidos.
            if self.cuadricula.contiene(celda) and self.cuadricula.distancia_estatica[celda] > 0.18:
                self.impactos[celda] = tiempo
        self.cuadricula.actualizar(self.impactos)
