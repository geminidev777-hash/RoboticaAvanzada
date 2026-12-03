"""Gestiona la salida, la flecha de misión y el cierre del ensayo."""

import json
from math import hypot
import os
from pathlib import Path
import sys

from controller import Supervisor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autonomo"))
from configuracion import BASE, ESTACIONES
from registro import limpiar_mundo_generado, reservar_salida


def dibujar_vector(campo, origen, destino):
    """Proyecta una flecha entre las poses de los dos puntos de visita."""
    x, y = origen[:2]
    u, v = destino[:2]
    largo = hypot(u - x, v - y)
    dx, dy = (u - x) / largo, (v - y) / largo
    nx, ny = -dy, dx
    punta = min(0.26, largo / 2)
    hx, hy = u - punta * dx, v - punta * dy
    semiancho = 0.022
    ancho_punta = 0.11
    z = 0.009
    vertices = (
        (x - semiancho * nx, y - semiancho * ny, z),
        (hx - semiancho * nx, hy - semiancho * ny, z),
        (hx + semiancho * nx, hy + semiancho * ny, z),
        (x + semiancho * nx, y + semiancho * ny, z),
        (hx - ancho_punta * nx, hy - ancho_punta * ny, z),
        (u, v, z),
        (hx + ancho_punta * nx, hy + ancho_punta * ny, z),
    )
    for indice, vertice in enumerate(vertices):
        campo.setMFVec3f(indice, vertice)


def main():
    """Coordina la visualización, los registros y el fin del ensayo."""
    robot = Supervisor()
    paso = int(robot.getBasicTimeStep())
    salida = reservar_salida(Path(sys.argv[1]))
    agv = robot.getFromDef("AGV")
    estado_agv = agv.getField("customData")
    estado_agv.setSFString(str(salida))
    pantalla = robot.getFromDef("VISTA_INSPECCION")
    giro_tablero = pantalla.getField("rotation") if pantalla is not None else None
    vector = robot.getFromDef("PUNTOS_VECTOR")
    campo_vector = vector.getField("point") if vector is not None else None
    poses = {"BASE": BASE, **ESTACIONES}
    tramo_anterior = ""
    print(f"Registros de esta corrida: {salida}", flush=True)
    resumen = salida / "resumen.json"
    video = "video" in sys.argv[2:]
    if robot.step(paso) == -1:
        return
    if video:
        robot.movieStartRecording(str(salida / "simulacion.mp4"), 1280, 720, 0, 85, 1, False)
    # Espera el resumen de la misión.
    while robot.step(paso) != -1:
        tramo, _, rumbo = estado_agv.getSFString().partition("\n")[2].partition("\n")
        if campo_vector is not None and tramo and tramo != tramo_anterior:
            origen, destino = tramo.split()
            dibujar_vector(campo_vector, poses[origen], poses[destino])
            tramo_anterior = tramo
        if giro_tablero is not None and rumbo:
            # Mantiene el texto orientado hacia el norte mientras gira el Pioneer.
            giro_tablero.setSFRotation([0, 0, 1, -float(rumbo)])
        if resumen.exists() or robot.getTime() > 220:
            break
    else:
        return
    if video:
        # Espera a que Webots termine de codificar.
        robot.movieStopRecording()
        while not robot.movieIsReady() and not robot.movieFailed():
            if robot.step(paso) == -1:
                return
    completado = resumen.exists() and json.loads(resumen.read_text(encoding="utf-8"))["estado"] == "completado"
    if video and robot.movieFailed():
        print("Webots no pudo completar la grabación de esta corrida.", flush=True)
        completado = False
    limpiar_mundo_generado(robot.getWorldPath(), ventana_abierta=True)
    # Cierra en lote y pausa en vista interactiva.
    if os.environ.get("JUNIN_ENSAYO_LOTE") == "1":
        robot.simulationQuit(0 if completado else 1)
    else:
        robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
    while robot.step(paso) != -1:
        pass


if __name__ == "__main__":
    main()
