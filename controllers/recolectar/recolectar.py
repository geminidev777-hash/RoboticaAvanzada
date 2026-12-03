"""Captura imágenes con poses e iluminación controladas, fuera de la misión."""

import csv
from math import cos, sin
import os
from pathlib import Path
from random import Random
import sys
from traceback import print_exc

from controller import Supervisor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autonomo"))
from configuracion import ESTACIONES, PROYECTO
from registro import limpiar_mundo_generado, reservar_salida


def recolectar(robot, paso, salida, semilla):
    """Captura las imágenes de entrenamiento y de prueba."""
    camara = robot.getDevice("camara")
    camara.enable(paso)
    cuerpo = robot.getSelf()
    traslacion = cuerpo.getField("translation")
    orientacion = cuerpo.getField("rotation")
    luz = robot.getFromDef("LUZ_PRINCIPAL").getField("intensity")
    rng = Random(semilla)
    with (salida / "imagenes.csv").open("w", encoding="utf-8", newline="") as archivo:
        datos = csv.writer(archivo)
        datos.writerow(["archivo", "particion", "estacion", "clase", "x_m", "y_m", "rumbo_rad", "luz"])
        # Genera por separado entrenamiento y prueba.
        for particion, cantidad, offset, giro_max, iluminaciones in (
            ("entrenamiento", 24, 0.16, 0.12, (0.85, 1.0, 1.14)),
            ("prueba", 12, 0.21, 0.16, (0.69, 1.24)),
        ):
            total = 2 * cantidad * len(ESTACIONES)
            print(f"Capturando {total} imágenes para {particion}.", flush=True)
            for estacion, (x, y, rumbo) in ESTACIONES.items():
                for con_caja in (False, True):
                    robot.getFromDef(estacion).getField("conCaja").setSFBool(con_caja)
                    clase = "con_caja" if con_caja else "vacia"
                    for indice in range(cantidad):
                        # Varía distancia, ángulo e iluminación.
                        frontal = rng.uniform(-offset, offset) if indice else 0.0
                        lateral = rng.uniform(-offset, offset) if indice else 0.0
                        x_actual = x + frontal * cos(rumbo) - lateral * sin(rumbo)
                        y_actual = y + frontal * sin(rumbo) + lateral * cos(rumbo)
                        direccion = rumbo + (rng.uniform(-giro_max, giro_max) if indice else 0.0)
                        intensidad = iluminaciones[indice % len(iluminaciones)]
                        luz.setSFFloat(intensidad)
                        traslacion.setSFVec3f([x_actual, y_actual, 0.0975])
                        orientacion.setSFRotation([0, 0, 1, direccion])
                        cuerpo.resetPhysics()
                        if robot.step(paso * 3) == -1:
                            return False
                        # Guarda la foto con su clase real.
                        nombre = f"{particion}_{estacion}_{clase}_{indice:03}.png"
                        if camara.saveImage(str(salida / nombre), 100) != 0:
                            raise OSError(f"No se pudo guardar {nombre}.")
                        datos.writerow([nombre, particion, estacion, clase, x_actual, y_actual, direccion, intensidad])
                        archivo.flush()
    print("Captura etiquetada terminada.", flush=True)
    return True


def main():
    """Captura fotos y ejecuta el entrenamiento si se solicitó."""
    robot = Supervisor()
    paso = int(robot.getBasicTimeStep())
    salida = reservar_salida(Path(sys.argv[1]))
    semilla = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    print(f"Imágenes de esta recolección: {salida}", flush=True)
    codigo = 0
    try:
        if not recolectar(robot, paso, salida, semilla):
            return
        if "entrenar" in sys.argv[3:]:
            sys.path.insert(0, str(PROYECTO))
            from ensayos.entrenar import entrenar_y_evaluar

            entrenar_y_evaluar(salida)
    except Exception:
        print_exc()
        codigo = 1

    limpiar_mundo_generado(robot.getWorldPath(), ventana_abierta=True)
    if os.environ.get("JUNIN_ENSAYO_LOTE") == "1":
        robot.simulationQuit(codigo)
    else:
        robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
    while robot.step(paso) != -1:
        pass


if __name__ == "__main__":
    main()
