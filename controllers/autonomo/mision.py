"""Secuencia de inspección, seguimiento de puntos y replanteo por bloqueo."""

from math import atan2, cos, dist, sin

from configuracion import BASE, ESTACIONES, ANCHO_EJE, RADIO_RUEDA, RESOLUCION
from localizacion import envolver


def limitar(valor, maximo):
    """Acota un valor entre ±máximo."""
    return max(-maximo, min(valor, maximo))


def ruedas(avance, giro):
    """Convierte avance y giro en velocidades angulares de rueda."""
    diferencia = ANCHO_EJE * giro / 2
    return (avance - diferencia) / RADIO_RUEDA, (avance + diferencia) / RADIO_RUEDA


def longitud_ruta(origen, ruta):
    """Suma las distancias de los segmentos pendientes."""
    return sum(dist(a, b) for a, b in zip([origen, *ruta], ruta))


class Mision:
    def __init__(self, mapa, evento, orden=tuple(ESTACIONES)):
        """Prepara las visitas indicadas y el retorno."""
        self.mapa = mapa
        self.evento = evento
        self.destinos = [(nombre, ESTACIONES[nombre]) for nombre in orden] + [("BASE", BASE)]
        self.indice = 0
        self.ruta = []
        self.reintentar = 0.0
        self.revisar_ruta = False
        self.estado = "navegar"
        self.replanes = 0
        self.mejoras = 0
        self.vista_desde = None

    @property
    def objetivo(self):
        """Devuelve el nombre del destino activo."""
        return self.destinos[self.indice][0]

    @property
    def cruza_pasillo(self):
        """Indica si el tramo une E1 y E2 en cualquier sentido."""
        return self.indice > 0 and {self.destinos[self.indice - 1][0], self.objetivo} == {"E1", "E2"}

    def siguiente(self):
        """Avanza al siguiente destino y limpia la ruta."""
        self.indice += 1
        self.estado = "observar_pasillo" if self.cruza_pasillo else "navegar"
        self.ruta.clear()
        self.reintentar = 0.0
        self.revisar_ruta = False
        self.vista_desde = None

    def actualizar(self, pose, tiempo, mapa_actualizado):
        """Calcula el movimiento según el estado de la misión."""
        nombre, (x, y, rumbo) = self.destinos[self.indice]
        origen = tuple(pose[:2])
        # Mira hacia el cruce antes de avanzar o tomar el desvío.
        if self.estado == "observar_pasillo":
            error = envolver(atan2(y - pose[1], x - pose[0]) - pose[2])
            if abs(error) >= 0.09:
                self.vista_desde = None
                return 0.0, limitar(3.0 * error, 2.0)
            if self.vista_desde is None:
                self.vista_desde = tiempo
            if tiempo - self.vista_desde < 0.48:
                return 0.0, 0.0
            self.estado = "navegar"
        # Alinea el robot al llegar.
        if self.estado == "navegar" and dist(origen, (x, y)) <= 0.092:
            self.estado = "alinear"
        if self.estado == "alinear":
            error = envolver(rumbo - pose[2])
            if abs(error) < 0.055:
                self.estado = "fin" if nombre == "BASE" else "inspeccionar"
                return 0.0, 0.0
            return 0.0, limitar(2.8 * error, 1.8)
        if self.estado != "navegar":
            return 0.0, 0.0
        # Invalida la ruta ante un bloqueo.
        if self.ruta and mapa_actualizado:
            tramos = zip([origen, *self.ruta], self.ruta)
            if not all(self.mapa.tramo_libre(a, b) for a, b in tramos):
                self.evento(tiempo, nombre, "ruta_bloqueada", {"desde": origen, "ruta": self.ruta})
                self.ruta = []
                self.reintentar = tiempo
                self.replanes += 1
        if mapa_actualizado and self.mapa.celdas_liberadas:
            self.revisar_ruta = True
        # Busca una ruta o compara un posible atajo.
        if (not self.ruta or self.revisar_ruta) and tiempo >= self.reintentar:
            candidata = self.mapa.ruta(origen, (x, y))
            self.reintentar = tiempo + 0.55
            self.revisar_ruta = False
            if candidata:
                largo = longitud_ruta(origen, candidata)
                actual = longitud_ruta(origen, self.ruta)
                if not self.ruta:
                    self.ruta = candidata
                    self.evento(tiempo, nombre, "ruta", {"desde": origen, "puntos": candidata, "longitud_m": largo})
                elif actual - largo >= RESOLUCION:
                    self.ruta = candidata
                    self.mejoras += 1
                    self.evento(tiempo, nombre, "ruta_mejorada", {
                        "desde": origen, "puntos": candidata, "longitud_m": largo, "longitud_anterior_m": actual,
                    })
            elif not self.ruta:
                self.evento(tiempo, nombre, "sin_ruta", {"desde": origen})
        if not self.ruta:
            return 0.0, 0.0
        # Controla el avance hacia el próximo punto.
        if (len(self.ruta) > 1 and dist(origen, self.ruta[0]) < 0.065
                and self.mapa.tramo_libre(origen, self.ruta[1])):
            self.ruta.pop(0)
        px, py = self.ruta[0]
        error = envolver(atan2(py - pose[1], px - pose[0]) - pose[2])
        giro = limitar(3.0 * error, 2.0)
        distancia = dist(origen, (px, py))
        if abs(error) >= 0.57:
            return 0.0, giro
        # Gira primero si el rumbo actual cortaría el margen.
        proyeccion = min(0.10, distancia)
        frente = (origen[0] + proyeccion * cos(pose[2]), origen[1] + proyeccion * sin(pose[2]))
        if not self.mapa.tramo_libre(origen, frente):
            return 0.0, giro
        avance = min(0.50, 2.0 * distancia) * cos(error)**2
        return avance, giro
