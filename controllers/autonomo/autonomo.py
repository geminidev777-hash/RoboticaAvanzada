"""Controlador Webots para recorrer la base y las tres estaciones de inspección."""

import csv
from datetime import datetime
import json
from math import dist, isfinite, sqrt
from pathlib import Path
import sys

import cv2
import numpy as np
from controller import Robot

from configuracion import BASE, MAPA, MODELO, PROYECTO, normalizar_orden
from letreros import RegistroLetreros
from localizacion import Localizacion
from mision import Mision, ruedas
from objetos import RegistroPasillo, dibujar_objeto
from percepcion import Obstaculos
from planificacion import Cuadricula
from vision import CNN

LIMITE_SEGUNDOS = 210
ESPERA_LETRERO = 5.0


def preparar_dispositivos(robot, paso):
    """Configura motores, encoders y sensores."""
    # Control de ruedas por velocidad.
    motores = [robot.getDevice(f"{lado} wheel") for lado in ("left", "right")]
    encoders = []
    for motor in motores:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)
        encoder = motor.getPositionSensor()
        encoder.enable(paso)
        encoders.append(encoder)
    imu = robot.getDevice("imu")
    imu.enable(paso)
    lidar = robot.getDevice("lidar")
    lidar.enable(4 * paso)
    lidar.enablePointCloud()
    camara = robot.getDevice("camara")
    camara.enable(4 * paso)
    gps_referencia = robot.getDevice("gps_referencia")
    gps_referencia.enable(paso)
    return motores, encoders, imu, lidar, camara, gps_referencia


def velocidad(motores, avance, giro):
    """Aplica velocidades de rueda dentro de sus límites."""
    for motor, valor in zip(motores, ruedas(avance, giro)):
        motor.setVelocity(max(-motor.getMaxVelocity(), min(valor, motor.getMaxVelocity())))


def guardar_deteccion(salida, estacion, tiempo, candidata):
    """Guarda la foto seleccionada y prepara su fila CSV."""
    if candidata is None:
        return [tiempo, estacion, "sin_region", "", "", "", "", "", "", "", ""]
    deteccion, imagen = candidata
    nombre = f"{estacion}.png"
    guardada, png = cv2.imencode(".png", imagen)
    if not guardada:
        raise OSError(f"No se pudo codificar {nombre}.")
    (salida / nombre).write_bytes(png.tobytes())
    return [
        tiempo, estacion, deteccion.clase, deteccion.confianza,
        *deteccion.centro, deteccion.x, deteccion.y, deteccion.ancho, deteccion.alto, nombre,
    ]


def leer_imagen(camara):
    """Convierte el cuadro de Webots al formato BGR de OpenCV."""
    datos = camara.getImage()
    if not datos:
        return None
    bgra = np.frombuffer(datos, np.uint8).reshape(camara.getHeight(), camara.getWidth(), 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def mostrar_camara(pantalla, imagen):
    """Actualiza la imagen de cámara con sus detecciones."""
    alto, ancho = imagen.shape[:2]
    datos = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB).tobytes()
    cuadro = pantalla.imageNew(datos, pantalla.RGB, ancho, alto)
    pantalla.imagePaste(cuadro, 0, 0, False)
    pantalla.imageDelete(cuadro)


def mostrar_telemetria(pantalla, alto, pose, referencia, error):
    """Dibuja las lecturas del paso actual con fondo transparente."""
    if pantalla.height - alto < 60:
        return
    etiqueta_ekf = f"EKF      X {pose[0] - BASE[0]:+.2f} Y {pose[1] - BASE[1]:+.2f} m"
    etiqueta_gps = "GPS ref. esperando datos"
    etiqueta_error = "Error XY  -- cm"
    if isfinite(error):
        etiqueta_gps = f"GPS ref. X {referencia[0] - BASE[0]:+.2f} Y {referencia[1] - BASE[1]:+.2f} m"
        etiqueta_error = f"Error XY  {error * 100:.1f} cm"

    pantalla.setColor(0x10181A)
    pantalla.setAlpha(0.0)
    pantalla.fillRectangle(0, alto, pantalla.width, pantalla.height - alto)
    pantalla.setAlpha(1.0)
    textos = ((0x72F5A0, etiqueta_ekf), (0x78BAFF, etiqueta_gps), (0xFF8686, etiqueta_error))
    for fila, (color, texto) in enumerate(textos):
        y = alto + 4 + 19 * fila
        pantalla.setColor(0x10181A)
        pantalla.drawText(texto, 9, y + 1)
        pantalla.setColor(color)
        pantalla.drawText(texto, 8, y)


def ejecutar(robot, salida, poses, eventos, detecciones, objetos_visuales, orden):
    """Coordina la misión y registra las mediciones."""
    paso = int(robot.getBasicTimeStep())
    motores, encoders, imu, lidar, camara, gps = preparar_dispositivos(robot, paso)
    alto_camara = camara.getHeight()
    pantalla = robot.devices.get("vista_inspeccion")
    if pantalla is not None:
        pantalla.setFont("Lucida Console", 14, True)
    cnn = CNN.cargar(MODELO)
    estimador = Localizacion(BASE)
    mapa = Cuadricula(MAPA)
    obstaculos = Obstaculos(mapa)
    registro_pasillo = RegistroPasillo(salida, objetos_visuales)

    def evento(tiempo, objetivo, tipo, datos):
        """Añade un evento de navegación al registro."""
        eventos.write(json.dumps({"tiempo_s": tiempo, "objetivo": objetivo, "evento": tipo, **datos}) + "\n")
        eventos.flush()

    mision = Mision(mapa, evento, orden)
    tramo = f"BASE {mision.objetivo}"
    letreros = RegistroLetreros(salida, evento)
    paso_n = 0
    mejor = None
    inicio_inspeccion = None
    inicio_tramo = 0.0
    pose_anterior = BASE[:2]
    acumulada, error_cuadrado, error_maximo, muestras = 0.0, 0.0, 0.0, 0
    dist_inicio = 0.0
    tramos = []
    clases = {}
    tiempo, estado = 0.0, "interrumpido"
    while robot.step(paso) != -1:
        # Estima la pose con encoders e IMU.
        paso_n += 1
        tiempo = robot.getTime()
        yaw = imu.getRollPitchYaw()[2]
        lecturas = [encoder.getValue() for encoder in encoders]
        if not all(isfinite(dato) for dato in lecturas):
            continue
        pose = estimador.actualizar(*lecturas, yaw)
        acumulada += dist(pose[:2], pose_anterior)
        pose_anterior = pose[:2]
        robot.setCustomData(f"{salida}\n{tramo}\n{pose[2]}")
        # Compara las lecturas del mismo paso sin usar GPS para navegar.
        referencia = gps.getValues()[:2]
        error = dist(pose[:2], referencia)
        if pantalla is not None:
            mostrar_telemetria(pantalla, alto_camara, pose, referencia, error)
        actualizar_sensores = paso_n % 4 == 0
        if actualizar_sensores:
            # Actualiza la ocupación con LiDAR.
            obstaculos.observar(lidar.getPointCloud(), pose, tiempo)
            if isfinite(error):
                error_cuadrado += error**2
                error_maximo = max(error_maximo, error)
                muestras += 1
            poses.writerow([tiempo, mision.objetivo, mision.estado, *pose, yaw, *referencia, error])
        if tiempo >= LIMITE_SEGUNDOS:
            estado = "tiempo_agotado"
            break
        # Sigue la ruta y actualiza los motores.
        avance, giro = mision.actualizar(pose, tiempo, actualizar_sensores)
        velocidad(motores, avance, giro)
        if mision.estado == "fin":
            tramos.append({"destino": mision.objetivo, "tiempo_s": tiempo - inicio_tramo,
                           "distancia_m": acumulada - dist_inicio})
            estado = "completado"
            break

        estacion = mision.objetivo
        en_puesto = mision.estado == "inspeccionar"
        if en_puesto and inicio_inspeccion is None:
            inicio_inspeccion = tiempo
        imagen = leer_imagen(camara) if actualizar_sensores else None
        if imagen is not None:
            objetos = []
            if mision.cruza_pasillo and mision.estado in {"observar_pasillo", "navegar"}:
                objetos = registro_pasillo.observar(imagen, tiempo, estacion)
            # Muestra las detecciones sin alterar la imagen de la CNN.
            anotada, lectura = (imagen, None)
            if estacion != "BASE":
                anotada, lectura = letreros.observar(imagen, tiempo, estacion, en_puesto)
            if pantalla is not None:
                if objetos and anotada is imagen:
                    anotada = imagen.copy()
                for objeto in objetos:
                    dibujar_objeto(anotada, objeto)
                mostrar_camara(pantalla, anotada)
            if (en_puesto and tiempo - inicio_inspeccion >= 0.24 and estacion in letreros.confirmadas
                    and lectura is not None and lectura.clase == estacion):
                deteccion = cnn.clasificar(imagen)
                if deteccion is not None and (mejor is None or deteccion.confianza > mejor[0].confianza):
                    mejor = deteccion, imagen
        if not en_puesto:
            continue
        espera = tiempo - inicio_inspeccion
        if estacion not in letreros.confirmadas:
            if espera >= ESPERA_LETRERO:
                estado = "estacion_no_confirmada"
                evento(tiempo, estacion, estado, {"espera_s": ESPERA_LETRERO})
                print(f"{estacion}: el letrero esperado no se confirmó por cámara.", flush=True)
                break
            continue
        if espera < 1.1:
            continue
        # Registra la ocupación y continúa después de confirmar el letrero.
        fila = guardar_deteccion(salida, estacion, tiempo, mejor)
        detecciones.writerow(fila)
        clases[estacion] = fila[2]
        print(f"{estacion}: {fila[2]} ({fila[3]})", flush=True)
        tramos.append({"destino": estacion, "tiempo_s": tiempo - inicio_tramo,
                       "distancia_m": acumulada - dist_inicio})
        inicio_tramo, dist_inicio = tiempo, acumulada
        mision.siguiente()
        tramo = f"{estacion} {mision.objetivo}"
        inicio_inspeccion = mejor = None
    velocidad(motores, 0.0, 0.0)
    return {
        "estado": estado,
        "tiempo_s": tiempo,
        "distancia_ekf_m": acumulada,
        "rmse_localizacion_m": sqrt(error_cuadrado / muestras) if muestras else None,
        "error_maximo_m": error_maximo if muestras else None,
        "muestras_gps": muestras,
        "replanes": mision.replanes,
        "mejoras_ruta": mision.mejoras,
        "orden": ["BASE", *orden, "BASE"],
        "clases": clases,
        "estaciones_confirmadas": letreros.confirmadas,
        "objetos_visuales": sorted(registro_pasillo.registradas),
        "tramos": tramos,
    }


def directorio_corrida(robot, paso):
    """Obtiene una carpeta nueva para los registros."""
    if len(sys.argv) == 1:
        fecha = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return PROYECTO / "resultados" / f"autonomo_{fecha}"
    # Espera la ruta asignada por el monitor.
    while robot.step(paso) != -1:
        receptor = robot.getCustomData().partition("\n")[0]
        if receptor:
            salida = Path(receptor)
            if salida.is_dir() and not (salida / "poses.csv").exists():
                return salida
        if robot.getTime() > 1.0:
            raise RuntimeError("El monitor del ensayo no asignó una carpeta nueva para los registros.")
    return None


def main():
    """Abre los registros y ejecuta el controlador autónomo."""
    robot = Robot()
    paso = int(robot.getBasicTimeStep())
    orden = normalizar_orden(sys.argv[2:])
    salida = directorio_corrida(robot, paso)
    if salida is None:
        return
    salida.mkdir(parents=True, exist_ok=True)
    with (
        (salida / "poses.csv").open("x", encoding="utf-8", newline="", buffering=1) as poses,
        (salida / "eventos.jsonl").open("x", encoding="utf-8") as eventos,
        (salida / "detecciones.csv").open("x", encoding="utf-8", newline="", buffering=1) as detecciones,
        (salida / "objetos_pasillo.csv").open("x", encoding="utf-8", newline="", buffering=1) as objetos,
    ):
        registro, vision = csv.writer(poses), csv.writer(detecciones)
        pasillo = csv.writer(objetos)
        registro.writerow(["tiempo_s", "objetivo", "estado", "x_est_m", "y_est_m", "rumbo_est_rad",
                           "rumbo_imu_rad", "x_gps_m", "y_gps_m", "error_m"])
        vision.writerow(["tiempo_s", "estacion", "clase", "confianza", "u_px", "v_px",
                         "x_px", "y_px", "ancho_px", "alto_px", "imagen"])
        pasillo.writerow(["tiempo_s", "objetivo", "clase", "puntaje_visual",
                          "x_px", "y_px", "ancho_px", "alto_px", "imagen"])
        resumen = ejecutar(robot, salida, registro, eventos, vision, pasillo, orden)
    # Publica el resumen completo para el monitor.
    temporal = salida / "resumen.tmp"
    temporal.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    temporal.replace(salida / "resumen.json")
    print(f"Misión {resumen['estado']} en {resumen['tiempo_s']:.2f} s de simulación.", flush=True)
    while robot.step(paso) != -1:
        pass


if __name__ == "__main__":
    main()
