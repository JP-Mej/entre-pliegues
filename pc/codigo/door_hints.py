"""Apertura visual de las puertas mediante bisagras y proximidad."""
from math import hypot, radians


def door_proximity(player,x,z):
    """Respuesta continua al acercarse al umbral desde el camino."""
    distance=hypot(float(player[0])-x,float(player[2])-z-1.1)
    proximity=max(0.,min(1.,(3.2-distance)/2.5)) if player[2]>z+.4 and player[1]<.7 else 0.
    return proximity*proximity*(3.-2.*proximity)


def door_open_angle(player,x,z,opening=1.):
    """Entornada en reposo; responde al acercarse por delante."""
    return radians(55.+10.*door_proximity(player,x,z))*max(0.,min(1.,opening))
