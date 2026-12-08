'Dependencias del castillo y paredes con huecos de paso reales.'
from math import hypot
ROOMS = (('armory', -12.75, 0.0, 'Armería de cartón'), ('library', -12.75, -7.0, 'Biblioteca de los pliegues'), ('origami', 12.75, 0.0, 'Galería de origami'), ('maps', 12.75, -7.0, 'Sala de mapas y maquetas'))
CORRIDOR_BACK = -13.4
CORRIDOR_FRONT = -10.0
CORRIDOR_EXTENSION = 1.6
WALLS = []
for side in (-1, 1):
    WALLS.append((side * 7.65, -8.875, 0.13, 1.125, 4.4))
    for a, b in ((CORRIDOR_BACK, -8.1), (-5.9, -1.1), (1.1, 5.8)):
        WALLS.append((side * 10.6, (a + b) / 2, 0.13, (b - a) / 2, 5.0))
    WALLS.append((side * 14.9, -3.5, 0.13, 6.4, 5.0))
    for z in (-9.9, -4.1, -2.9, 2.9):
        WALLS.append((side * 12.75, z, 2.15, 0.13, 5.0))
    WALLS.append((side * 9.125, 5.8, 1.475, 0.13, 4.4))
WALLS.extend(((0.0, CORRIDOR_BACK, 10.6, 0.13, 4.4), (0.0, CORRIDOR_FRONT, 7.65, 0.13, 4.4)))
DOOR_POSTS = []
for side in (-1, 1):
    for x, z in ((side * 7.65, 4.7), (side * 10.6, 0.0), (side * 10.6, -7.0)):
        for dz in (-1.0, 1.0):
            DOOR_POSTS.append((x, z + dz, 0.18, 0.1))
PROPS = ((-13.65, -1.65, 0.62, 0.57), (-13.65, 1.65, 0.62, 0.57), (-12.5, -2.1, 0.18, 0.07), (-12.5, 2.1, 0.18, 0.07), (-14.4, -7.0, 0.4, 2.35), (-12.65, -7.0, 0.75, 0.55), (13.7, -1.65, 0.78, 0.78), (13.7, 1.65, 0.78, 0.78), (12.8, -7.0, 1.16, 0.87))
PROPS_WEST = ((-12.4, -2.38, 0.42, 0.18), (-12.4, 2.38, 0.42, 0.18), (-14.25, -2.47, 0.42, 0.24), (-14.25, 2.47, 0.42, 0.24), (-11.36, -2.55, 0.53, 0.16), (-12.05, -1.2, 0.46, 0.54), (-11.4, 2.36, 0.52, 0.32), (-11.4, 1.7, 0.3, 0.3), (-13.85, -8.35, 0.26, 0.27), (-13.0, -9.52, 0.97, 0.2), (-11.45, -9.0, 0.32, 0.32), (-12.65, -7.85, 0.23, 0.22), (-12.65, -6.15, 0.23, 0.22), (-13.75, -4.92, 0.38, 0.38), (-12.5, -4.45, 0.57, 0.17), (-5.6, -10.38, 0.76, 0.21), (0.0, -10.38, 0.76, 0.21), (5.6, -10.38, 0.76, 0.21), (-2.8, CORRIDOR_BACK + 0.4, 0.52, 0.22), (2.8, CORRIDOR_BACK + 0.4, 0.52, 0.22), (-2.8, -10.4, 0.52, 0.22), (2.8, -10.4, 0.52, 0.22))

def wing_walkable(x, z, radius):
    if x > 10.6 and (east := __import__('escenario.edificios.paper_castle_east', fromlist=["*"])).PAPER_CASTLE_EAST:
        return east.walkable(x, z, radius)
    ax = abs(x)
    region = 7.65 < ax < 10.6 and CORRIDOR_BACK < z < 5.8 or (ax < 10.6 and CORRIDOR_BACK < z < CORRIDOR_FRONT)
    region |= 6.8 < ax < 10.0 and 4.15 < z < 5.25
    region |= 10.35 < ax < 14.9 and (-2.9 < z < 2.9 or -9.9 < z < -4.1)
    if not region:
        return False
    for cx, cz, hx, hz, *_ in (*WALLS, *PROPS, *DOOR_POSTS):
        if hypot(max(abs(x - cx) - hx, 0.0), max(abs(z - cz) - hz, 0.0)) < radius:
            return False
    if __import__('escenario.world', fromlist=["*"]).PAPER_CASTLE_WEST and any((hypot(max(abs(x - cx) - hx, 0.0), max(abs(z - cz) - hz, 0.0)) < radius for cx, cz, hx, hz in PROPS_WEST)):
        return False
    return True
PROPS_EAST = ((14.2, -1.75, 0.34, 0.34), (14.2, 0.0, 0.34, 0.34), (14.2, 1.75, 0.34, 0.34), (11.55, 2.25, 0.34, 0.34), (12.95, 2.25, 0.34, 0.34), (12.75, -2.4, 1.08, 0.29), (11.0, -2.42, 0.19, 0.19), (11.0, 2.42, 0.19, 0.19), (12.8, -7.0, 1.16, 0.87), (12.75, -9.4, 0.95, 0.3), (14.42, -7.0, 0.29, 0.87), (14.4, -4.68, 0.26, 0.26), (11.05, -9.42, 0.2, 0.2), (14.42, -9.4, 0.2, 0.2))

def name_at(x, z):
    for _, cx, cz, name in ROOMS:
        if abs(x - cx) < 2.2 and abs(z - cz) < 2.9:
            return name
    if z < -9.9:
        return 'Pasillo de las tapicerías · Conecta las dos alas'
    if x < -7.55:
        return 'Ala oeste · Armería y biblioteca'
    if x > 7.55:
        return 'Ala este · Origami y mapas'
    return None
