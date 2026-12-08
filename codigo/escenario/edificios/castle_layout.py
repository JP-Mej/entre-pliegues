'Accesos, escalera y límites del castillo, compartidos con el movimiento.'
from math import ceil
from escenario.edificios.castle_wing_layout import CORRIDOR_BACK
import numpy as np
from escenario.landscape import hill_rise
from escenario.village_layout import CROSSING
VILLAGE_X = 14.0
VILLAGE_Z = -5.2
BASE = 0.94
BRIDGE_START = VILLAGE_Z + 0.15
BRIDGE_END = -2.05
BRIDGE_LOW = 0.13 + hill_rise(VILLAGE_X, BRIDGE_END)
SCALE = 2.2
VILLAGE_CASTLE_SCALE = 1.5
PLATFORM_FRONT = 0.44 * VILLAGE_CASTLE_SCALE
PLATFORM_BACK = 2.72 * VILLAGE_CASTLE_SCALE
PLATFORM_HALF = 3.3 * VILLAGE_CASTLE_SCALE
UPPER = 2.73
STAIR_BOTTOM = 4.3
STAIR_TOP = -1.45
STAIR_COUNT = 40
STAIR_LEFT = 4.95
STAIR_RIGHT = 7.05
PLAYER_RADIUS = 0.56 / SCALE
PATH = tuple(((VILLAGE_X, round(float(z), 3)) for z in np.linspace(CROSSING[1], BRIDGE_END, 5)))

def bridge_height(z):
    t = np.clip((z - BRIDGE_START) / (BRIDGE_END - BRIDGE_START), 0.0, 1.0)
    return float(BASE + (BRIDGE_LOW - BASE) * t)

def on_bridge(x, z):
    return abs(x - VILLAGE_X) < 0.87 and BRIDGE_START - 0.03 < z < BRIDGE_END + 0.03

def floor_height(x, z):
    if 4.85 < x < 7.18 and -6.4 < z <= STAIR_TOP or (-7.18 < x < 7.18 and -6.4 < z < -4.65) or (-7.18 < x < -4.85 and -6.4 < z < 1.6):
        return UPPER
    if 4.95 < x < 7.05 and STAIR_TOP < z < STAIR_BOTTOM:
        step = ceil((STAIR_BOTTOM - z) / (STAIR_BOTTOM - STAIR_TOP) * STAIR_COUNT)
        return 0.13 + (UPPER - 0.13) * min(STAIR_COUNT, max(0, step)) / STAIR_COUNT
    return 0.13

def stair_side_blocked(x, z):
    """Reserva espacio para el cuerpo junto a los laterales de la escalera."""
    if not STAIR_TOP - PLAYER_RADIUS < z < STAIR_BOTTOM + PLAYER_RADIUS:
        return False
    return (STAIR_LEFT - PLAYER_RADIUS < x < STAIR_LEFT + PLAYER_RADIUS
            or STAIR_RIGHT - PLAYER_RADIUS < x < STAIR_RIGHT + PLAYER_RADIUS)

def walkable(x, z):
    if stair_side_blocked(x, z):
        return False
    from escenario.edificios.castle_wing_layout import wing_walkable
    if wing_walkable(x, z, 0.56 / SCALE):
        return True
    if not (-6.95 < x < 6.95 and -7.05 < z < 6.85):
        return False
    for cx in (-7.05, 7.05):
        for cz in (-7.0, 7.0):
            if (x - cx) ** 2 + (z - cz) ** 2 < 1.34 ** 2:
                return False
    if (x + 2.1) ** 2 + (z - 1.6) ** 2 < 2.0 ** 2:
        return False
    if abs(x) < 1.9 and abs(z + 3.45) < 1.32:
        return False
    if __import__('escenario.edificios.paper_castle_east', fromlist=["*"]).hall_blocked(x, z):
        return False
    for cx in (-1.4, 1.4):
        if abs(x - cx) < 0.7 and abs(z + 0.55) < 0.7:
            return False
    for cx in (-3.6, 3.6):
        if abs(x - cx) < 0.61 and abs(z + 4.1) < 0.61:
            return False
    if 1.24 < abs(x) < 4.86 and abs(z + 0.55) < 0.7:
        return False
    return True

def camera_eye(eye, target):
    """Acorta la órbita si el segmento alcanza muros o el techo del salón."""
    eye = np.clip(np.asarray(eye), [-15.15, 0.5, CORRIDOR_BACK - 0.2], [15.15, 10.0, 8.2])
    target = np.asarray(target)
    direction = eye - target
    nearest = 1.0
    boxes = [((-8.0, 0.0, -8.0), (8.0, 5.5, -7.6)), ((-4.5, 5.8, -7.6), (4.5, 6.8, -0.55))]
    from escenario.edificios.castle_wing_layout import WALLS, DOOR_POSTS
    for x, z, hx, hz, h in WALLS:
        boxes.append(((x - hx, 0.0, z - hz), (x + hx, h, z + hz)))
    for x, z, hx, hz in DOOR_POSTS:
        boxes.append(((x - hx, 0.0, z - hz), (x + hx, 2.1, z + hz)))
    for side in (-1, 1):
        for a, b in ((-7.75, 3.6), (5.8, 7.75)):
            boxes.append(((side * 7.65 - 0.14, 0.0, a), (side * 7.65 + 0.14, 4.5, b)))
        boxes.append(((side * 7.65 - 0.14, 3.42, 3.6), (side * 7.65 + 0.14, 4.5, 5.8)))
        boxes.append(((side * 9.125 - 1.475, 4.48, CORRIDOR_BACK), (side * 9.125 + 1.475, 4.7, 5.8)))
    for side in (-1, 1):
        x0, x1 = sorted((side * 1.55, side * 7.5))
        boxes.append(((x0, 0.0, 7.35), (x1, 3.35, 7.75)))
        x0, x1 = sorted((side * 1.5, side * 4.35))
        boxes.append(((x0, 0.0, -0.75), (x1, 3.35, -0.35)))
        for z in (-7.0, 7.0):
            boxes.append(((side * 7.05 - 0.88, 0.1, z - 0.88), (side * 7.05 + 0.88, 6.8, z + 0.88)))
    for lo, hi in boxes:
        enter, leave = (0.0, 1.0)
        for a in range(3):
            if abs(direction[a]) < 1e-08:
                if not lo[a] <= target[a] <= hi[a]:
                    enter = 2.0
                    break
                continue
            t0 = (lo[a] - target[a]) / direction[a]
            t1 = (hi[a] - target[a]) / direction[a]
            enter = max(enter, min(t0, t1))
            leave = min(leave, max(t0, t1))
        if enter <= leave and 0.02 < enter < nearest:
            nearest = max(0.08, enter - 0.06)
    return target + direction * nearest

def area_name(position):
    x, y, z = np.asarray(position) / SCALE
    from escenario.edificios.castle_wing_layout import name_at
    wing = name_at(x, z)
    if wing:
        return wing
    if y > 2.0:
        return 'Galería superior · Vista al patio'
    if x > 4.8 and z < 4.4:
        return 'Escalera de cartón · Sube a la galería'
    if z < -0.5:
        return 'Salón de los estandartes'
    return 'Patio del dragón · Salón al fondo'
