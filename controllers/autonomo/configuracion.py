"""Geometría del mundo y parámetros del Pioneer 3-DX de Webots R2025a."""

from math import pi
from pathlib import Path

# Rutas de los recursos del proyecto.
PROYECTO = Path(__file__).resolve().parents[2]
MAPA = PROYECTO / "mapas" / "ocupacion_estatica.pgm"
MODELO = Path(__file__).with_name("modelo_cnn.npz")
# Parámetros de mapa y robot en metros.
RESOLUCION = 0.05
RADIO_RUEDA = 0.0975
ANCHO_EJE = 0.330
MARGEN = 0.35
# Poses objetivo (x, y, rumbo).
BASE = (-4.60, -2.55, pi / 2)
ESTACIONES = {
    "E1": (-4.15, 0.00, pi),
    "E2": (4.15, 0.00, 0.0),
    "E3": (2.00, -2.35, -pi / 2),
}


def normalizar_orden(valores):
    """Valida las estaciones y acepta BASE al inicio y al final."""
    if not valores:
        return tuple(ESTACIONES)
    orden = tuple(valor.upper() for valor in valores)
    if orden[0] == orden[-1] == "BASE":
        orden = orden[1:-1]
    if not orden or any(nombre not in ESTACIONES for nombre in orden):
        raise ValueError("Indica E1, E2 o E3.")
    if len(set(orden)) != len(orden):
        raise ValueError("Indica cada estación una sola vez en el orden de visita.")
    return orden
