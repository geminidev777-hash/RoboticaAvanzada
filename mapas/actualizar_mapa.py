"""Exporta la planta estática del almacén como PGM. Solo usa la biblioteca estándar."""
import math
from pathlib import Path
import re

DIRECTORIO = Path(__file__).resolve().parent
MUNDO = DIRECTORIO.parent / "worlds" / "almacen_junin.wbt"
RESOLUCION = 0.05
NUMERO = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
CABECERA = re.compile(r"^(?:DEF\s+(\w+)\s+)?(\w+)\s*\{", re.MULTILINE)
# Huellas exteriores de los dos modelos propios, antes de aplicar su rotación.
HUELLAS = {"EstanteModular": (2.65, 0.94), "PuestoInspeccion": (0.84, 1.02)}


def vector(nodo, campo, n, defecto=None):
    """Extrae un vector numérico de un nodo Webots."""
    patron = rf"\b{campo}\s+(" + r"\s+".join([NUMERO] * n) + ")"
    resultado = re.search(patron, nodo)
    if resultado:
        return tuple(float(valor) for valor in resultado[1].split())
    if defecto is not None:
        return defecto
    raise ValueError(f"Falta el campo {campo} en un nodo del mapa.")


def leer_planta():
    """Lee las medidas del piso y los obstáculos fijos."""
    # Solo interesan las instancias raíz del .wbt, que Webots escribe sin sangría.
    texto = MUNDO.read_text(encoding="utf-8")
    inicios = list(CABECERA.finditer(texto))
    piso = None
    obstaculos = []
    for indice, inicio in enumerate(inicios):
        fin = inicios[indice + 1].start() if indice + 1 < len(inicios) else len(texto)
        nodo = texto[inicio.start():fin]
        etiqueta, tipo = inicio.groups()
        if etiqueta == "PISO":
            piso = vector(nodo, "size", 3)[:2]
            continue
        if tipo in HUELLAS:
            longitud, ancho = HUELLAS[tipo]
        elif tipo == "Solid" and (etiqueta or "").startswith("MURO_"):
            longitud, ancho, _ = vector(nodo, "size", 3)
        else:
            continue
        x, y, _ = vector(nodo, "translation", 3, (0, 0, 0))
        rx, ry, rz, angulo = vector(nodo, "rotation", 4, (0, 0, 1, 0))
        if abs(angulo) > 1e-8 and (abs(rx) > 1e-5 or abs(ry) > 1e-5):
            raise ValueError(f"Se requiere una rotación en el plano para {etiqueta or tipo}.")
        rumbo = angulo if rz >= 0 else -angulo
        obstaculos.append((x, y, longitud, ancho, rumbo))
    if piso is None:
        raise ValueError("Falta el nodo PISO en el mundo.")
    return piso, obstaculos


def escribir_mapa():
    """Rasteriza las huellas estáticas y exporta el PGM."""
    (largo, ancho), obstaculos = leer_planta()
    columnas, filas = round(largo / RESOLUCION), round(ancho / RESOLUCION)
    pixeles = bytearray([255]) * (columnas * filas)
    # Marca como ocupadas las celdas dentro de cada huella.
    for cx, cy, dx, dy, rumbo in obstaculos:
        coseno, seno = math.cos(rumbo), math.sin(rumbo)
        for fila in range(filas):
            y = ancho / 2 - (fila + 0.5) * RESOLUCION - cy
            for col in range(columnas):
                x = (col + 0.5) * RESOLUCION - largo / 2 - cx
                if abs(x*coseno + y*seno) <= dx/2 and abs(-x*seno + y*coseno) <= dy/2:
                    pixeles[fila*columnas + col] = 0
    salida = DIRECTORIO / "ocupacion_estatica.pgm"
    cabecera = f"P5\n{columnas} {filas}\n255\n".encode("ascii")
    salida.write_bytes(cabecera + pixeles)
    print(f"{salida.name} generado ({columnas} x {filas}, {RESOLUCION} m/celda).")


if __name__ == "__main__":
    escribir_mapa()
