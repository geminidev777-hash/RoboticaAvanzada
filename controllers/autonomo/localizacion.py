"""EKF planar con encoders como entrada y rumbo de la IMU como observación."""

from math import atan2, cos, sin

import numpy as np

from configuracion import ANCHO_EJE, RADIO_RUEDA


def envolver(rumbo):
    """Normaliza el rumbo entre −π y π."""
    return atan2(sin(rumbo), cos(rumbo))


class Localizacion:
    def __init__(self, inicial):
        """Inicializa la pose y su incertidumbre."""
        self.pose = np.array(inicial, dtype=float)
        self.covarianza = np.diag([0.02**2, 0.02**2, 0.03**2])
        self.encoders = None

    def actualizar(self, izquierdo, derecho, rumbo_imu):
        """Predice con encoders y corrige con la IMU."""
        # Incrementos de rueda y movimiento diferencial.
        actual = np.array([izquierdo, derecho])
        if self.encoders is None:
            self.encoders = actual
        dl, dr = RADIO_RUEDA * (actual - self.encoders)
        self.encoders = actual
        distancia = (dl + dr) / 2
        giro = (dr - dl) / ANCHO_EJE
        medio = self.pose[2] + giro / 2
        seno, coseno = sin(medio), cos(medio)
        self.pose += [distancia * coseno, distancia * seno, giro]
        # Propaga la incertidumbre con los jacobianos.
        f = np.array([[1, 0, -distancia * seno], [0, 1, distancia * coseno], [0, 0, 1]])
        g = np.array([
            [coseno / 2 + distancia * seno / (2 * ANCHO_EJE),
             coseno / 2 - distancia * seno / (2 * ANCHO_EJE)],
            [seno / 2 - distancia * coseno / (2 * ANCHO_EJE),
             seno / 2 + distancia * coseno / (2 * ANCHO_EJE)],
            [-1 / ANCHO_EJE, 1 / ANCHO_EJE],
        ])
        ruido = np.diag(np.square(0.00015 + 0.08 * np.abs([dl, dr])))
        predicha = f @ self.covarianza @ f.T + g @ ruido @ g.T
        # Corrige el rumbo y la covarianza.
        if np.isfinite(rumbo_imu):
            varianza_imu = 0.015**2
            ganancia = predicha[:, 2] / (predicha[2, 2] + varianza_imu)
            self.pose += ganancia * envolver(rumbo_imu - self.pose[2])
            joseph = np.eye(3)
            joseph[:, 2] -= ganancia
            self.covarianza = joseph @ predicha @ joseph.T + varianza_imu * np.outer(ganancia, ganancia)
        else:
            self.covarianza = predicha
        self.pose[2] = envolver(self.pose[2])
        return self.pose.copy()
