"Faroles de papel y cartón armados ."

from math import (atan2, cos, hypot, pi, sin)
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import (rotate as R, scale as S, translate as T)
GLOW = (0.97, 0.66, 0.23)
GLOW_EMIT = 1.5
FRAME = (0.24, 0.16, 0.12)
POLE = (0.5, 0.34, 0.22)
KRAFT = (0.72, 0.55, 0.36)
ROOF = ((0.84, 0.29, 0.22), (0.75, 0.23, 0.18))
ROOF_DARK = (0.6, 0.18, 0.14)
RING = (0.86, 0.64, 0.28)
CORE = (0.58, 0.66, 0.43)
FRAME_T = 0.03
POLE_HALF, POLE_T = 0.065, 0.022
TRAY = (0.76, 0.045, 0.6)
EAVE, HALF_W, RISE, DEPTH = 0.4, 0.5, 0.25, 0.82
PLATE, PLATE_T = 0.36, 0.035

def _mesh(world, name, data):
    '''Registra la malla una sola vez. Se crea con `world.Mesh` (no `renderer.Mesh`) para respetar la malla de
    CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh).'''

    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def _panes(w, h, columns=2, rows=2, side=0.07, bottom=0.08, top=0.09, bar=0.05):
    '''Huecos (x0, x1, y0, y1) de una cara del marco: rejilla de ventanitas con travesaños.'''

    pw = (w - 2 * side - (columns - 1) * bar) / columns
    ph = (h - bottom - top - (rows - 1) * bar) / rows
    return [(-w / 2 + side + c * (pw + bar), -w / 2 + side + c * (pw + bar) + pw, bottom + r * (ph + bar), bottom + r * (ph + bar) + ph) for c in range(columns) for r in range(rows)]

def _bracket(w=0.2, h=0.2, tip=0.03, steps=8):
    '''Ménsula de cartón: escuadra con el lado de afuera recortado en curva cóncava (x hacia afuera, y hacia
    abajo desde 0). Se triangula en abanico desde la esquina de arriba, que ve todo el contorno.'''

    arc = [(w - (w - tip) * cos(a), -h + (h - tip) * sin(a)) for a in np.linspace(pi / 2, 0, steps)]
    return kit.star_sheet([(0, -h), (0, 0), (w, 0)] + arc[:-1] + [(tip, -h)], 0.03, center=(0.002, -0.002))

def _ring(outer=0.065, inner=0.036, steps=18, thickness=0.025):
    '''Argolla plana (corona) de cartulina, en el plano XY.'''

    angles = np.linspace(0, 2 * pi, steps, endpoint=False)
    out = [(outer * cos(a), outer * sin(a)) for a in angles]
    hole = [(inner * cos(a), inner * sin(a)) for a in angles]
    triangles = []
    for k in range(steps):
        a, b = out[k], out[(k + 1) % steps]
        c, d = hole[k], hole[(k + 1) % steps]
        triangles += [(a, b, d), (a, d, c)]
    return kit.extrude(triangles, [out, hole[::-1]], thickness)

def _flat(m):
    '''Lámina del kit (plano XY) tendida: y local -> -z, normal -> +y.'''

    return m @ R(-pi / 2, 'x')

def build(world, x, y, z, base):
    "Construye un farol con la luz en (x, y, z); base se acepta por compatibilidad."

    cx, cy, cz = CORE
    world.add('cube', T(x, y, z) @ S(cx, cy, cz), GLOW, material=3, emit=GLOW_EMIT)
    fh = cy + 0.06
    front_w, side_w = cx + 0.08, cz + 0.02
    front = _mesh(world, f'lantern_frame_{front_w:.2f}_{fh:.2f}', kit.wall(front_w, fh, _panes(front_w, fh), FRAME_T))
    side = _mesh(world, f'lantern_frame_{side_w:.2f}_{fh:.2f}', kit.wall(side_w, fh, _panes(side_w, fh, side=0.065), FRAME_T))
    bottom = y - fh / 2
    for s in (-1, 1):
        world.add(front, T(x, bottom, z + s * (cz / 2 + FRAME_T / 2 + 0.005)) @ R(0 if s > 0 else pi), FRAME)
        world.add(side, T(x + s * (cx / 2 + FRAME_T / 2 + 0.005), bottom, z) @ R(s * pi / 2), FRAME)
    tray_top = bottom
    tray = _mesh(world, 'lantern_tray', kit.sheet(_rect(TRAY[0], TRAY[2]), TRAY[1]))
    world.add(tray, _flat(T(x, tray_top - TRAY[1] / 2, z)), KRAFT, material=2)
    lid = _mesh(world, 'lantern_lid', kit.sheet(_rect(front_w + 0.06, side_w + 0.1), 0.03))
    world.add(lid, _flat(T(x, bottom + fh + 0.015, z)), FRAME)
    tray_bottom = tray_top - TRAY[1]
    for length, offset, yaw in (TRAY[0], TRAY[2] / 2, 0.0), (TRAY[2], TRAY[0] / 2, pi / 2):
        skirt = _mesh(world, f'lantern_skirt_{length:.2f}', kit.scalloped_strip(length, 0.045, 5 if length > 0.7 else 4, 0.04, 0.015))
        for s in (-1, 1):
            world.add(skirt, T(x, tray_bottom - 0.045, z) @ R(yaw + (0 if s > 0 else pi)) @ T(0, 0, offset + 0.008), ROOF[1])
    from escenario.landscape import hill_rise
    from escenario.naturaleza.paper_rocks import ground_top
    half = PLATE / 2 + 0.01
    plate_bottom = max(ground_top(x, z) - 0.003, max((0.08 + hill_rise(x + dx, z + dz) for dx in (-half, half) for dz in (-half, half))) + 0.004)
    plate_top = plate_bottom + PLATE_T
    pole_h = tray_bottom - plate_top
    face = _mesh(world, f'lantern_pole_{2 * POLE_HALF:.3f}_{pole_h:.3f}', kit.wall(2 * POLE_HALF, pole_h, [], POLE_T))
    inner = _mesh(world, f'lantern_pole_{2 * POLE_HALF - 2 * POLE_T:.3f}_{pole_h:.3f}', kit.wall(2 * (POLE_HALF - POLE_T), pole_h, [], POLE_T))
    for s in (-1, 1):
        world.add(face, T(x, plate_top, z + s * (POLE_HALF - POLE_T / 2)) @ R(0 if s > 0 else pi), POLE, material=2)
        world.add(inner, T(x + s * (POLE_HALF - POLE_T / 2), plate_top, z) @ R(s * pi / 2), POLE, material=2)
    for h in 0.32, pole_h - 0.27:
        world.box((x, plate_top + h, z), (2 * POLE_HALF + 0.025, 0.05, 2 * POLE_HALF + 0.025), KRAFT, material=2)
    bracket = _mesh(world, 'lantern_bracket', _bracket())
    for k in range(4):
        world.add(bracket, T(x, tray_bottom, z) @ R(k * pi / 2) @ T(POLE_HALF - 0.01, 0, 0), POLE, material=2)
    plate = _mesh(world, 'lantern_plate', kit.sheet(_rect(PLATE, PLATE), PLATE_T))
    world.add(plate, _flat(T(x, plate_bottom + PLATE_T / 2, z)), KRAFT, material=2)
    tab = _mesh(world, 'lantern_tab', kit.glue_tab(0.11, 0.085, 0.025))
    for k in range(4):
        world.add(tab, T(x, plate_top + 0.01, z) @ R(k * pi / 2) @ T(0, 0, -POLE_HALF) @ R(-pi / 2 + 0.1, 'x'), KRAFT, material=2, cast=False)
    _roof(world, x, y, z)

def _rect(w, d):
    return [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]

def _roof(world, x, y, z):
    '''Tejadito a dos aguas: cartón base, dos filas de tejas festoneadas por faldón, hastiales, cumbrera y argolla.'''

    eave = y + EAVE
    slope = hypot(HALF_W, RISE)
    angle = atan2(RISE, HALF_W)
    tiles = _mesh(world, 'lantern_tiles', kit.scalloped_strip(DEPTH + 0.04, 0.27, 5, 0.07, 0.02))
    for s in (-1, 1):
        world.box_matrix(T(x + s * HALF_W / 2, eave + RISE / 2, z) @ R(-s * angle, 'z'), (slope + 0.02, 0.025, DEPTH), ROOF_DARK)
        lay = np.eye(4, dtype=np.float32)
        lay[:3, 0] = 0, 0, -s
        lay[:3, 1] = -s * HALF_W / slope, RISE / slope, 0
        lay[:3, 2] = s * RISE / slope, HALF_W / slope, 0
        lay[:3, 3] = x + s * HALF_W, eave, z
        for row, (up, lift) in enumerate(((0.05, 0.032), (0.29, 0.024))):
            world.add(tiles, lay @ T(0, up, lift), ROOF[row], material=1)
        world.box_matrix(T(x, eave + RISE + 0.03, z) @ R(-s * angle, 'z') @ T(s * 0.07, 0, 0), (0.15, 0.025, DEPTH + 0.06), ROOF[1])
        continue
    gable = _mesh(world, 'lantern_gable', kit.sheet([(-HALF_W + 0.07, 0), (HALF_W - 0.07, 0), (0, RISE - 0.035)], 0.025))
    for s in (-1, 1):
        world.add(gable, T(x, eave, z + s * 0.3) @ R(0 if s > 0 else pi), ROOF_DARK)
    ring = _mesh(world, 'lantern_ring', _ring())
    world.add(ring, T(x, eave + RISE + 0.1, z), RING)
