"""Luces de cada escena: sol, foco, tres puntuales y las luces de las salas del castillo.

Antes estaban repartidas dentro del dibujador; aquí quedan como datos de la escena, con los mismos valores.
"""
from dataclasses import dataclass, field
from math import cos, sin
import numpy as np
from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE
from escenario.edificios.castle_wing_layout import ROOMS as CASTLE_ROOMS
from geometria.math3d import look_at, ortho, perspective
VILLAGE_POINTS = ((-10, 3.5, 2), (3.6, 3.5, 3.5), (14.2, 3.0, -1.8))
ROOM_POINTS = ((-5.6, 4.6, 5), (5.6, 4.6, 5), (0, 5, -5))
CASTLE_POINTS = ((-3.6, 3.5, -4.1), (3.6, 3.5, -4.1), (0, 4.75, -6.4))
NO_EXTRA = (0.0, 0.0, 0.0, 0.0)

@dataclass
class SceneLights:
    direction: np.ndarray
    light_vp: np.ndarray
    spot: tuple
    spot_target: tuple
    spot_vp: np.ndarray
    points: tuple
    point_power: float
    spot_power: float
    extra: list = field(default_factory=lambda: [NO_EXTRA] * 4)
    extra_range: float = 6.0 * CASTLE_SCALE
_last = [None, None]

def scene_lights(state):
    """Luces de la escena; sólo se recalculan cuando cambian la escena, el sol, el foco o las potencias."""
    key = (getattr(state, 'scene', 'village'), state.sun_angle, state.sun_height, state.lamp_angle, state.lamp_height, state.point_power, state.lamp_power)
    if _last[0] != key:
        _last[:] = [key, _compute(state)]
    return _last[1]

def _compute(state):
    scene = getattr(state, 'scene', 'village')
    castle = scene == 'castle'
    indoors = scene not in ('village', 'castle')
    S = CASTLE_SCALE
    direction = np.array([cos(state.sun_angle) * 0.8, state.sun_height, sin(state.sun_angle) * 0.8], np.float32)
    direction /= np.linalg.norm(direction)
    center = np.array([0, 0, 0] if indoors or castle else [7, 0, 0])
    if castle or indoors:
        extent = 21 * S if castle else 13
        box = ortho(-extent, extent, -extent, extent, 1, 150 if castle else 90)
    else:
        box = ortho(-37, 37, -29, 29, 1, 125)
    light_vp = box @ look_at(direction * 55 + center, center)
    a = state.lamp_angle
    if castle:
        spot = (3 * S * cos(a), state.lamp_height, (-3.8 + 2 * sin(a)) * S)
        aim = (0, S, -3.5 * S)
    elif indoors:
        spot = (4 * cos(a), state.lamp_height, 4 * sin(a))
        aim = (0, 1, 0)
    else:
        spot = (0.0, 40.0, 0.0)
        aim = (0.0, 0.0, 0.0)
    spot_vp = perspective(82, 1, 0.4, 35 * S if castle else 35) @ look_at(spot, aim)
    if castle:
        lights = SceneLights(direction, light_vp, spot, aim, spot_vp, tuple((tuple(np.array(p) * S) for p in CASTLE_POINTS)), state.point_power * S, state.lamp_power * S)
        lights.extra = [(x * S, 3.25 * S, z * S, state.point_power * S) for _, x, z, _ in CASTLE_ROOMS]
        return lights
    return SceneLights(direction, light_vp, spot, aim, spot_vp, ROOM_POINTS if indoors else VILLAGE_POINTS, state.point_power, state.lamp_power if indoors else 0.0)
