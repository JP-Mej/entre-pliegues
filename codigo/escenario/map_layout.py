'Geometría y zonas libres compartidas por el mapa y las colisiones.'

from math import atan2, hypot
import numpy as np
from escenario.village_layout import (EXPLANADE, FLOWERS, HOUSES, MAIN_PATH, MUSEUM, PICNIC, PLAZA, PLAZA_RADII, SIDE_PATHS)
RIVER_RADIUS = 1.3
RIVER_END = 8.2
BRIDGE_HALF = 2.8
STONE_STEP = 1.1
SIDE_STEP = 0.66

def along(points, step):
    '''Puntos cada `step` a lo largo de una polilínea (empieza a medio paso): (x, z, rumbo del tramo).'''

    points = np.asarray(points, np.float64)
    result = []
    d = step / 2
    for a, b in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(b - a))
        while d <= length:
            p = a + (b - a) * d / length
            result.append((float(p[0]), float(p[1]), atan2(float(b[1] - a[1]), float(b[0] - a[0]))))
            d += step
        d -= length
    return result

def path_stones(heading=False):
    '''Losas del camino principal, de la plaza a la explanada del museo, sin las del puente del río: (x, z) o,
    con `heading`, (x, z, rumbo del tramo).'''

    stones = [s for s in along(MAIN_PATH, STONE_STEP) if abs(s[0]) >= BRIDGE_HALF + 0.1 if s[0] + 0.65 < EXPLANADE[0]]
    return stones if heading else [(x, z) for x, z, _ in stones]

def side_stones():
    '''Losas de los senderos (plaza -> puertas e inicio; cruce -> picnic y molino): (x, z, rumbo).'''

    return [stone for path in SIDE_PATHS for stone in along(path, SIDE_STEP)]

def avenue_stones():
    '''Losas de la avenida del castillo: dos hileras trabadas, del borde del camino principal a la punta del
    puente levadizo.'''

    from escenario.edificios.castle_layout import BRIDGE_END, PATH
    x = PATH[0][0]
    stones = []
    for side, shift in ((-1, 0.0), (1, 0.33)):
        for z in np.arange(PATH[0][1] - 0.85 - shift, BRIDGE_END + 0.25, -0.66):
            stones.append((x + side * 0.43, round(float(z), 3)))
    return stones

def paths():
    '''Todas las polilíneas por las que se camina: principal, senderos y avenida del castillo.'''

    from escenario.edificios.castle_layout import PATH
    return MAIN_PATH, *SIDE_PATHS, PATH

def path_distance(x, z):
    '''Distancia de (x, z) al camino más cercano (eje de la polilínea).'''

    best = float('inf')
    p = np.array([x, z], np.float64)
    for path in paths():
        points = np.asarray(path, np.float64)
        for a, b in zip(points[:-1], points[1:]):
            d = b - a
            t = float(np.clip(np.dot(p - a, d) / np.dot(d, d), 0, 1))
            best = min(best, float(np.linalg.norm(p - a - t * d)))
    return best

def in_plaza(x, z, margin=0.0):
    '''Dentro del empedrado de la plaza (elipse), agrandado en `margin`.'''

    rx, rz = PLAZA_RADII
    return ((x - PLAZA[0]) / (rx + margin)) ** 2 + ((z - PLAZA[1]) / (rz + margin)) ** 2 < 1

def in_museum_grounds(x, z, margin=0.0):
    '''Huella del museo (la construye el agente A) o su explanada, agrandadas en `margin`.'''

    half = MUSEUM['width'] / 2 + 0.4
    x0, x1, z0, z1 = EXPLANADE
    footprint = abs(x - MUSEUM['x']) < half + margin and MUSEUM['front_z'] - MUSEUM['depth'] - 0.2 - margin < z < MUSEUM['front_z'] + margin
    return footprint or x0 - margin < x < x1 + margin and z0 - margin < z < z1 + margin

def reserved_access(x, z):
    '''Zonas que deben quedar despejadas de matas, arbustos y rocas: caminos, plaza, entradas de las casas,
    castillo con su puente y el museo con su explanada.'''

    from escenario.edificios.castle_layout import (BRIDGE_END, PLATFORM_BACK, PLATFORM_HALF, VILLAGE_X, VILLAGE_Z)
    if abs(x - VILLAGE_X) < PLATFORM_HALF + 0.4:
        if VILLAGE_Z - PLATFORM_BACK - 0.3 < z < BRIDGE_END:
            return True
    if in_plaza(x, z, 0.6) or in_museum_grounds(x, z, 0.6):
        return True
    for h in HOUSES.values():
        if abs(x - h['x']) < 1.2:
            if h['z'] < z < h['z'] + 2.6:
                return True
    px, pz = PICNIC
    if abs(x - px) < 2.5 and abs(z - pz) < 1.8:
        return True
    return path_distance(x, z) < 1.15

def river_center(z):
    return 0.6 * np.sin(np.clip(z, -RIVER_END, RIVER_END) * 6 / 19)

def river_width(z):
    cap = np.maximum(np.abs(z) - RIVER_END, 0.0)
    return np.sqrt(np.maximum(RIVER_RADIUS ** 2 - cap ** 2, 0.0))

def river_banks():
    right = [(float(river_center(z)) + 1.53, float(z)) for z in np.linspace(-RIVER_END, RIVER_END, 90)]
    front = [(float(river_center(RIVER_END)) + 1.53 * np.cos(a), RIVER_END + 1.53 * np.sin(a)) for a in np.linspace(0, np.pi, 40)]
    left = [(float(river_center(z)) - 1.53, float(z)) for z in np.linspace(RIVER_END, -RIVER_END, 90)]
    back = [(float(river_center(-RIVER_END)) + 1.53 * np.cos(a), -RIVER_END + 1.53 * np.sin(a)) for a in np.linspace(np.pi, 2 * np.pi, 40)]
    loop = np.asarray(right + front + left + back)
    loop = np.vstack((loop, loop[0]))
    delta = np.diff(loop, axis=0)
    length = np.linalg.norm(delta, axis=1)
    distance = np.r_[0, np.cumsum(length)]
    poses = []
    for d in np.linspace(0, distance[-1], round(distance[-1] / 0.69), endpoint=False):
        i = min(np.searchsorted(distance, d, side='right') - 1, len(delta) - 1)
        t = (d - distance[i]) / max(length[i], 1e-10)
        p = loop[i] + delta[i] * t
        poses.append((float(p[0]), float(p[1]), float(np.arctan2(delta[i, 0], delta[i, 1]))))
    return poses

def river_blocks(x, z, radius=0.56):
    x = np.asarray(x)
    z = np.asarray(z)
    cap = np.maximum(np.abs(z) - RIVER_END, 0.0)
    water = (x - river_center(z)) ** 2 + cap ** 2 < (RIVER_RADIUS + radius) ** 2
    bridge = (np.abs(z - 2.4) < 0.72) & (np.abs(x) < 3.1)
    return water & ~bridge

def bush_spot(x, z):
    '''¿Se puede plantar un arbusto en (x, z)? Lejos del río, de las zonas despejadas y de las lomas.'''

    from escenario.landscape import on_hill
    if river_blocks(x, z, 1.0) or reserved_access(x, z) or on_hill(x, z, 0.3):
        return False
    return not any((hypot(x - fx, z - fz) < 1.6 for fx, fz, _ in FLOWERS))
