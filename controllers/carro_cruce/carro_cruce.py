"""Mueve el carro por su guía física. El Pioneer no recibe su posición."""
import sys

from controller import Robot


def destino(modo, segundos, recorrido):
    """Devuelve la posición del carro para cada modo."""
    if modo == "libre":
        return 0.0
    if modo == "bloqueado":
        return recorrido
    # Tiempo suficiente para que el carro llegue y permanezca en cada extremo.
    return recorrido if 10.0 <= segundos % 52.0 < 39.0 else 0.0


def main():
    """Mueve el carro sobre su guía en cada paso."""
    robot = Robot()
    paso = int(robot.getBasicTimeStep())
    motor = robot.getDevice("desplazamiento")
    motor.setVelocity(0.50)
    modo = sys.argv[1].lower() if len(sys.argv) > 1 else "ciclico"
    if modo not in {"libre", "bloqueado", "ciclico"}:
        raise ValueError("El modo del carro debe ser libre, bloqueado o ciclico.")
    recorrido = motor.getMaxPosition()
    while robot.step(paso) != -1:
        motor.setPosition(destino(modo, robot.getTime(), recorrido))


if __name__ == "__main__":
    main()
