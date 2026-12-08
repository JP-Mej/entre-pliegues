"Fuente de la plaza y carteles guía de papel ."

from math import (atan2, cos, pi, sin)
import numpy as np
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from geometria.math3d import (rotate as R, scale as S, translate as T)
from escenario.edificios.paper_castle import _prism
from escenario.naturaleza.paper_ground import BASE_Y
from escenario.edificios.paper_house import _mesh
from escenario.village_layout import (FOUNTAIN_RADIUS, MUSEUM, PLAZA, SIGNS, house)
WATER = (0.22, 0.66, 0.76)
WATER_PROPS = dict(material=3, rough=0.23)
FALL = (0.6, 0.84, 0.89)
STONE = (0.88, 0.82, 0.7)
STONE_DARK = (0.66, 0.58, 0.47)
TRIM = (0.98, 0.94, 0.84)
KRAFT = (0.78, 0.62, 0.42)
GOLD = (1.0, 0.7, 0.22)
WOOD = (0.52, 0.35, 0.21)
INK = (0.24, 0.17, 0.13)
ICON = (0.99, 0.95, 0.85)
ARROWS = {'casas': (0.89, 0.36, 0.26), 'pueblo': (0.89, 0.36, 0.26), 'castillo': (0.27, 0.42, 0.6), 'museo': (0.93, 0.68, 0.27)}
SIDES = 16
BASIN_H = 0.42
COLUMN_H = 1.05
BOWL_R = 0.5
FINIAL_Y = 1.72

def _ring(inner, outer, sides, thickness, phase=0.0):
    '''Corona plana de cartulina (anillo poligonal) con los cantos interior y exterior a la vista.'''

    angles = [phase + k * 2 * pi / sides for k in range(sides)]
    out = [(outer * cos(a), outer * sin(a)) for a in angles]
    inn = [(inner * cos(a), inner * sin(a)) for a in angles]
    triangles = []
    for k in range(sides):
        a, b = k, (k + 1) % sides
        triangles += [(inn[a], out[a], out[b]), (inn[a], out[b], inn[b])]
    return kit.extrude(triangles, [out, inn[::-1]], thickness, ((-outer, -outer), (outer, outer)))

def _disk(radius, sides, thickness, phase=0.0):
    return kit.sheet([(radius * cos(phase + k * 2 * pi / sides), radius * sin(phase + k * 2 * pi / sides)) for k in range(sides)], thickness)

def _plume():
    '''Chorrito: silueta de agua que sube angosta y se abre en una corona de gotas (x a lo ancho, y hacia
    arriba), en dos recortes encastrados en cruz para que se lea desde cualquier lado.'''

    crown = [(-0.03, 0), (0.03, 0), (0.045, 0.2), (0.09, 0.32), (0.13, 0.37), (0.085, 0.365), (0.065, 0.41), (0.03, 0.37), (0, 0.45), (-0.03, 0.37), (-0.065, 0.41), (-0.085, 0.365), (-0.13, 0.37), (-0.09, 0.32), (-0.045, 0.2)]
    sheet = kit.silhouette(crown, 0.014)
    return pg.bake([(sheet, np.eye(4, dtype=np.float32)), (sheet, R(pi / 2, 'y'))])

def _flat():
    return R(-pi / 2, 'x')

def _face(phi):
    return R(pi / 2 - phi, 'y')

def fountain(world):
    '''Fuente de papel en el centro de la plaza (ver el docstring del módulo).'''

    world._group = 'fuente'
    cx, cz = PLAZA
    base = T(cx, BASE_Y[1], cz)
    r = FOUNTAIN_RADIUS
    phase = pi / SIDES
    apothem = r * cos(pi / SIDES)
    world.add(_mesh(world, 'fountain_core', _prism(SIDES, r - 0.04, r - 0.04, BASIN_H - 0.04, phase)), base, STONE_DARK, material=2)
    width = 2 * r * sin(pi / SIDES) * 1.03
    panel = _mesh(world, 'fountain_panel', kit.sheet([(-width / 2, 0), (width / 2, 0), (width / 2, BASIN_H), (-width / 2, BASIN_H)], 0.04))
    scallop = _mesh(world, 'fountain_scallop', kit.scalloped_strip(width, 0.05, 2, 0.045, 0.015))
    for k in range(SIDES):
        phi = 2 * pi * (k + 0.5) / SIDES + phase
        m = base @ T(apothem * cos(phi), 0, apothem * sin(phi)) @ _face(phi)
        world.add(panel, m, STONE, material=1)
        world.add(scallop, m @ T(0, BASIN_H - 0.08, 0.035), TRIM, material=1)
    world.add(_mesh(world, 'fountain_rim', _ring(r - 0.16, r + 0.06, SIDES, 0.04, phase)), base @ T(0, BASIN_H + 0.02, 0) @ _flat(), TRIM, material=1)
    world.add(_mesh(world, 'fountain_water', _disk(r - 0.13, SIDES, 0.02, phase)), base @ T(0, BASIN_H - 0.03, 0) @ _flat(), WATER, **WATER_PROPS)
    world.add(_mesh(world, 'fountain_collar', _prism(8, 0.27, 0.22, 0.12, pi / 8)), base @ T(0, BASIN_H - 0.04, 0), STONE, material=2)
    world.add(_mesh(world, 'fountain_column', _prism(8, 0.15, 0.12, COLUMN_H, pi / 8)), base @ T(0, BASIN_H - 0.04, 0), STONE, material=1)
    bowl_y = BASIN_H - 0.04 + COLUMN_H - 0.12
    world.add(_mesh(world, 'fountain_bowl', _prism(12, 0.12, BOWL_R, 0.2, pi / 12)), base @ T(0, bowl_y, 0), STONE, material=1)
    world.add(_mesh(world, 'fountain_bowl_rim', _ring(BOWL_R - 0.07, BOWL_R + 0.03, 12, 0.03, pi / 12)), base @ T(0, bowl_y + 0.215, 0) @ _flat(), TRIM, material=1)
    world.add(_mesh(world, 'fountain_bowl_water', _disk(BOWL_R - 0.06, 12, 0.02, pi / 12)), base @ T(0, bowl_y + 0.2, 0) @ _flat(), WATER, **WATER_PROPS)
    lip = BOWL_R + 0.03
    width = 2 * lip * sin(pi / 12) * 1.04
    spill = _mesh(world, 'fountain_spill', kit.scalloped_strip(width, 0.05, 2, 0.075, 0.014))
    for k in range(12):
        phi = 2 * pi * (k + 0.5) / 12 + pi / 12
        d = lip * cos(pi / 12) + 0.012
        world.add(spill, base @ T(d * cos(phi), bowl_y + 0.2 - 0.05, d * sin(phi)) @ _face(phi), FALL, cast=False, **WATER_PROPS)
    world.add(_mesh(world, 'fountain_finial', _prism(8, 0.08, 0.045, FINIAL_Y - bowl_y - 0.2, pi / 8)), base @ T(0, bowl_y + 0.2, 0), GOLD, material=4)
    world.add('sphere', base @ T(0, FINIAL_Y + 0.03, 0) @ S(0.075), GOLD, material=4)
    _mesh(world, 'fountain_plume', _plume())

def animated(world, t, opening=1.0):
    '''Chorrito del remate: late (se estira y se abre) y gira despacio. Un solo objeto por cuadro.'''

    if opening < 0.95:
        return
    world._group = 'fuente'
    cx, cz = PLAZA
    pulse = sin(t * 6.5)
    m = T(cx, BASE_Y[1] + FINIAL_Y + 0.06, cz) @ R(t * 0.4) @ S(1 + 0.07 * pulse, 1 + 0.12 * sin(t * 6.5 + 0.7), 1 + 0.07 * pulse)
    world.add('fountain_plume', m, FALL, cast=False, **WATER_PROPS)

BOARD_L, BOARD_H, BOARD_TIP, BOARD_T = 0.86, 0.26, 0.2, 0.045
BOARD_TAIL = 0.06
ARROW_LOW, ARROW_STEP = 2.62, 0.31
POST_H = ARROW_LOW + 2 * ARROW_STEP + 0.24
POST_HALF = 0.065

def _icon(kind):
    '''Piezas del icono (contorno convexo, color), en el plano de la flecha y centradas en el origen.'''

    if kind in ('casas', 'pueblo'):
        return [([(-0.075, -0.085), (0.075, -0.085), (0.075, 0.02), (0, 0.095), (-0.075, 0.02)], ICON), ([(-0.022, -0.085), (0.022, -0.085), (0.022, -0.02), (-0.022, -0.02)], INK)]
    if kind == 'castillo':
        pieces = [([(-0.055, -0.085), (0.055, -0.085), (0.055, 0.01), (-0.055, 0.01)], ICON)]
        for sx in (-1, 1):
            x0, x1 = sorted((sx * 0.055, sx * 0.1))
            pieces += [([(x0, -0.085), (x1, -0.085), (x1, 0.04), (x0, 0.04)], ICON), ([(x0 - 0.014, 0.04), (x1 + 0.014, 0.04), ((x0 + x1) / 2, 0.11)], ICON)]
        pieces += [([(x - 0.011, 0.01), (x + 0.011, 0.01), (x + 0.011, 0.034), (x - 0.011, 0.034)], ICON) for x in (-0.03, 0.0, 0.03)]
        return pieces + [([(-0.018, -0.085), (0.018, -0.085), (0.018, -0.035), (-0.018, -0.035)], INK)]
    columns = [([(x - 0.011, -0.06), (x + 0.011, -0.06), (x + 0.011, 0.025), (x - 0.011, 0.025)], ICON) for x in (-0.066, -0.022, 0.022, 0.066)]
    return [([(-0.1, -0.085), (0.1, -0.085), (0.1, -0.062), (-0.1, -0.062)], ICON), *columns, ([(-0.094, 0.027), (0.094, 0.027), (0.094, 0.046), (-0.094, 0.046)], ICON), ([(-0.104, 0.048), (0.104, 0.048), (0, 0.1)], ICON)]

def _targets():
    '''Hacia dónde apunta cada destino: la casa amarilla (al fondo de la plaza), la puerta del castillo, la del
    museo y la plaza.'''

    from escenario.edificios.castle_layout import VILLAGE_X, VILLAGE_Z
    back = house('lights')
    return {'casas': (back['x'], back['z'] + 1.1), 'castillo': (VILLAGE_X, VILLAGE_Z + 1.1), 'museo': (MUSEUM['x'], MUSEUM['front_z'] + 1.0), 'pueblo': PLAZA}

def _ground(x, z):
    from escenario.landscape import hill_rise
    from escenario.naturaleza.paper_rocks import ground_top
    return ground_top(x, z) + hill_rise(x, z)

def sign(world, x, z, destinations, name):
    '''Poste de madera con flechas de cartulina hacia `destinations` (de arriba abajo).'''

    world._group = name
    foot = T(x, _ground(x, z), z)
    world.box_matrix(foot @ T(0, 0.0175, 0), (0.38, 0.035, 0.38), KRAFT, material=2)
    tab = _mesh(world, 'sign_tab', kit.glue_tab(0.1, 0.09, 0.02))
    for k in range(4):
        world.add(tab, foot @ T(0, 0.045, 0) @ R(k * pi / 2) @ T(0, 0, -POST_HALF) @ R(-pi / 2 + 0.1, 'x'), KRAFT, material=2, cast=False)
    world.box_matrix(foot @ T(0, POST_H / 2, 0), (2 * POST_HALF, POST_H, 2 * POST_HALF), WOOD, material=6)
    world.add(_mesh(world, 'sign_cap', _prism(4, 0.1, 0.0, 0.16, pi / 4)), foot @ T(0, POST_H, 0), GOLD, material=4)
    board = _mesh(world, 'sign_board', kit.sheet([(-BOARD_L / 2, -BOARD_H / 2), (BOARD_L / 2 - BOARD_TIP, -BOARD_H / 2), (BOARD_L / 2, 0), (BOARD_L / 2 - BOARD_TIP, BOARD_H / 2), (-BOARD_L / 2, BOARD_H / 2)], BOARD_T))
    targets = _targets()
    for j, dest in enumerate(destinations):
        tx, tz = targets[dest]
        heading = atan2(-(tz - z), tx - x)
        height = ARROW_LOW + (len(destinations) - 1 - j) * ARROW_STEP
        m = foot @ T(0, height, 0) @ R(heading, 'y') @ T(BOARD_L / 2 - BOARD_TAIL, 0, 0)
        world.add(board, m, ARROWS[dest], material=1)
        for side in (1, -1):
            face = m @ T(-BOARD_TIP / 2, 0, side * (BOARD_T / 2 + 0.007)) @ R(pi if side < 0 else 0.0, 'y')
            for k, (points, color) in enumerate(_icon(dest)):
                piece = _mesh(world, f'sign_icon_{dest}_{k}', kit.sheet(points, 0.012))
                world.add(piece, face @ T(0, 0, 0.004 if color == INK else 0.0), color, material=1, cast=False)
        continue

def build(world):
    fountain(world)
    for k, ((x, z), destinations) in enumerate(SIGNS):
        sign(world, x, z, destinations, 'cartel plaza' if k == 0 else 'cartel cruce')
