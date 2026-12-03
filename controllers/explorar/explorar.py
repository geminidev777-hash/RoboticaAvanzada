"""Control manual para recorrer el mundo y capturar imágenes de las estaciones."""
from datetime import datetime
from pathlib import Path

from controller import Robot


def main():
    """Conduce el Pioneer y guarda fotos con el teclado."""
    robot = Robot()
    paso = int(robot.getBasicTimeStep())
    teclado = robot.getKeyboard()
    teclado.enable(paso)
    camara = robot.getDevice("camara")
    camara.enable(paso)
    robot.getDevice("lidar").enable(paso)
    robot.getDevice("imu").enable(paso)
    izquierdo = robot.getDevice("left wheel")
    derecho = robot.getDevice("right wheel")
    for motor in (izquierdo, derecho):
        motor.setPosition(float("inf"))
        motor.setVelocity(0.0)
        encoder = motor.getPositionSensor()
        if encoder is not None:
            encoder.enable(paso)

    print("Explorar: clic en la vista 3D. W/S avanza o retrocede, A/D gira, F guarda una imagen.")
    carpeta = Path(__file__).resolve().parents[2] / "capturas"
    foto_anterior = False
    while robot.step(paso) != -1:
        # Lee las teclas activas en este paso.
        teclas = set()
        tecla = teclado.getKey()
        while tecla != -1:
            teclas.add(tecla)
            tecla = teclado.getKey()
        # Convierte WASD en movimiento de ruedas.
        avance = 3.3 * ((ord("W") in teclas) - (ord("S") in teclas))
        giro = 1.7 * ((ord("A") in teclas) - (ord("D") in teclas))
        izquierdo.setVelocity(avance - giro)
        derecho.setVelocity(avance + giro)
        foto = ord("F") in teclas
        # Toma una foto por pulsación.
        if foto and not foto_anterior:
            carpeta.mkdir(exist_ok=True)
            archivo = carpeta / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png")
            if camara.saveImage(str(archivo), 100) == 0:
                print(f"Captura guardada en {archivo}")
            else:
                print(f"No se pudo escribir {archivo}")
        foto_anterior = foto


if __name__ == "__main__":
    main()
