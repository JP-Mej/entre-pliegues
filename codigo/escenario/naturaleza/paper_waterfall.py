"Las dos cascadas del río de papel : el río nace en la montaña y sale por el borde del libro."
from math import cos, pi, sin
import numpy as np
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from escenario.map_layout import RIVER_END, river_center
from geometria.math3d import rotate as R, translate as T
CLEFT = {-3: dict(main=((-1.3, 0.0), (-1.85, 3.0)), foothills=((-1.6, 0.0), (-2.0, 1.6)))}
CX = float(river_center(-RIVER_END))
FRONT_X = float(river_center(RIVER_END))
DROPS = ((-9.512, 1.86, 1.4, 0.19, -0.05), (-9.455, 1.4, 0.97, 0.29, 0.06), (-9.37, 0.97, 0.045, 0.35, -0.02))
SPLIT = (1, 0.03, 0.09)
BACKING_Z = -9.535
WALLS_X = (-0.78, 0.08)
FOOT_Y = (0.0625, 0.068)
EDGE_Z = 10.9
LINING_Y, LINING_Z = (-0.58, 11.25)
COVER_Y, COVER_Z = (-0.64, 11.55)
CURTAIN = ((10.918, 10.926, 1.3), (10.926, 10.932, 1.0), (10.932, 10.936, 0.46))
DASH_STEP = 0.06
DASH_SPEED = 0.22
DASH_RAMP = 0.12

def _mesh(world, name, data):
    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def _upright(points, z0, z1, silhouette=True):
    """Lámina de pie (contorno en el plano XY del mundo) entre z0 y z1."""
    data = kit.silhouette(points, z1 - z0) if silhouette else kit.sheet(points, z1 - z0)
    return pg.bake([(data, T(0, 0, (z0 + z1) / 2))])

def _side_wall(points_zy, x, thickness=0.03):
    """Lámina de pie en el plano ZY (contorno (z, y)) en x."""
    flip = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], np.float32)
    return pg.bake([(kit.silhouette(points_zy, thickness), T(x, 0, 0) @ flip)])

def _wavy_curtain(cx, half, top, bottom, rng, wave=0.025, steps=14):
    """Contorno de una lámina de agua que cuelga: lados apenas ondulados y el borde de abajo festoneado."""
    ys = np.linspace(top, bottom, steps)
    phase = rng.uniform(0, 2 * pi, 2)
    right = [(cx + half + wave * sin(7 * y + phase[0]), y) for y in ys]
    left = [(cx - half - wave * sin(6 * y + phase[1]), y) for y in ys[::-1]]
    scallops = []
    n = max(3, int(2 * half / 0.14))
    for k in range(1, n):
        x = cx + half - 2 * half * k / n
        scallops.append((x, bottom - (0.018 if k % 2 else 0.0)))
    return right + scallops + left

def _strip(x, top, length, width, wobble=0.0):
    """Tira vertical que se afina hacia abajo (contorno XY)."""
    ys = np.linspace(top, top - length, 8)
    right = [(x + width / 2 * (1 - 0.7 * i / 7) + wobble * sin(i), y) for i, y in enumerate(ys)]
    left = [(x - width / 2 * (1 - 0.7 * i / 7) + wobble * sin(i), y) for i, y in enumerate(ys)][::-1]
    return right + left

def _dash_columns(columns, z, top, bottom, rng):
    "Tiras cortas que bajan (en reposo)."
    pieces = []
    for x in columns:
        y = top - 0.01 - rng.uniform(0.0, DASH_STEP)
        while y - DASH_STEP > bottom + 0.005:
            middle = y - DASH_STEP / 2
            grow = min(max(min(top - middle, middle - bottom) / DASH_RAMP, 0.0), 1.0)
            grow = grow * grow * (3 - 2 * grow)
            if grow > 0.08:
                pieces.append((_upright(_strip(float(x), y, 0.045 * grow, 0.022 * (0.45 + 0.55 * grow)), z - 0.0015, z + 0.0015, False), np.eye(4)))
            y -= DASH_STEP
        continue
    return pieces

def _ragged_curtain(cx, half, top, bottom, rng, wave=0.02):
    """Lámina de agua recortada a mano: lados ondulados, labio de arriba desparejo y borde de abajo en festón de
    ondas de distinto ancho y hondura (contorno XY)."""
    ys = np.linspace(top, bottom, 12)
    ph = rng.uniform(0, 2 * pi, 4)
    right = [(cx + half + wave * sin(9 * y + ph[0]) + 0.5 * wave * sin(23 * y + ph[1]), y) for y in ys]
    left = [(cx - half - wave * sin(8 * y + ph[2]) - 0.5 * wave * sin(19 * y + ph[3]), y) for y in ys[::-1]]
    edge = []
    x = cx + half
    while x > cx - half + 0.04:
        width = min(rng.uniform(0.05, 0.11), x - (cx - half))
        depth = rng.uniform(0.012, 0.04)
        for t in np.linspace(0.25, 1, 4) * pi:
            edge.append((x - width * t / pi, bottom - depth * sin(t)))
        x -= width
    lip = [(xx, top + rng.uniform(-0.014, 0.016)) for xx in np.linspace(cx - half, cx + half, 7)[1:-1]]
    return right + edge + left + lip

def _festoon(x0, x1, base, height, rng, sign=-1):
    """Festón de espuma desparejo: borde recto en `base` y ondas de ancho y alto variados hacia `sign`
    (-1 hacia abajo, +1 hacia arriba o hacia adelante). Contorno en un plano."""
    points = [(x0, base), (x1, base)]
    x = x1
    while x > x0 + 0.02:
        width = min(rng.uniform(0.04, 0.09), x - x0)
        h = height * rng.uniform(0.55, 1.0)
        for t in np.linspace(0, 1, 5)[1:]:
            points.append((x - width * t, base + sign * (0.35 * height + h * sin(pi * t))))
        x -= width
    return points

def _flat_festoon(x0, x1, z, y0, y1, rng):
    """Festón acostado sobre una repisa: borde recto atrás (en z) y ondas hacia adelante (+z)."""
    from escenario.naturaleza.paper_water import lay
    points = _festoon(x0, x1, z, 0.035, rng, 1)
    return lay(kit.triangulate(points), [(points, False)], y0, y1)

def mountain_fall(rng):
    "Mallas por color de la cascada del fondo ({'shallow', 'mid', 'deep', 'strips', 'foam', 'rock0', 'rock1'}) y tiras que bajan."
    from escenario.naturaleza.paper_water import scallop_disc, disc_sheet, lay
    parts = {key: [] for key in ('shallow', 'mid', 'deep', 'strips', 'foam', 'rock0', 'rock1')}
    dashes = []
    for k, (z, top, bottom, half, dx) in enumerate(DROPS):
        cx = CX + dx
        pieces = [(cx - half, cx + half)]
        if k == SPLIT[0]:
            gap = cx + SPLIT[1]
            pieces = [(cx - half, gap - SPLIT[2] * 0.8), (gap + SPLIT[2] * 0.8, cx + half)]
        for a, b in pieces:
            c, h = ((a + b) / 2, (b - a) / 2)
            parts['mid'].append((_upright(_ragged_curtain(c, h, top, bottom, rng), z - 0.006, z + 0.006), np.eye(4)))
            parts['shallow'].append((_upright(_ragged_curtain(c, h + 0.045, top - 0.025, bottom + 0.01, rng, 0.025), z - 0.012, z - 0.006), np.eye(4)))
            for _ in range(max(2, int(round(h / 0.07)))):
                x = rng.uniform(a + 0.03, b - 0.03)
                start = top - rng.uniform(0.0, 0.1)
                length = (start - bottom) * rng.uniform(0.22, 0.95)
                parts['strips'].append((_upright(_strip(x, start, length, rng.uniform(0.022, 0.05), 0.004), z + 0.007, z + 0.011, False), np.eye(4)))
            dashes += _dash_columns(np.linspace(a + 0.05, b - 0.05, max(1, int(round(h / 0.1)))), z + 0.014, top, bottom, rng)
            parts['foam'].append((_upright(_festoon(a - 0.02, b + 0.02, top + 0.012, 0.045, rng), z + 0.0165, z + 0.0245), np.eye(4)))
            parts['foam'].append((_upright(_festoon(a - 0.01, b + 0.01, bottom - 0.004, 0.05, rng, 1), z + 0.017, z + 0.025), np.eye(4)))
            continue
        if k < len(DROPS) - 1:
            nz, _, _, nhalf, ndx = DROPS[k + 1]
            x0, x1 = (CX + ndx - nhalf, CX + ndx + nhalf)
            shelf = [(x0, z), (x1, z), (x1, nz), (x0, nz)]
            parts['deep'].append((lay([(shelf[0], shelf[1], shelf[2]), (shelf[0], shelf[2], shelf[3])], [(shelf, False)], bottom - 0.008, bottom + 0.002), np.eye(4)))
            parts['foam'].append((_flat_festoon(x0 - 0.01, x1 + 0.01, nz - 0.03, bottom + 0.002, bottom + 0.01, rng), np.eye(4)))
            side = x0 + 0.06 if k % 2 else x1 - 0.06
            puff = scallop_disc((side, (z + nz) / 2), 0.045, 6)
            parts['foam'].append((disc_sheet(puff, bottom + 0.002, bottom + 0.012, (side, (z + nz) / 2)), np.eye(4)))
        continue
    z_foot = DROPS[-1][0]
    arc = [p for p in scallop_disc((CX, z_foot), 0.44, 12) if p[1] >= z_foot]
    arc = [(CX + 0.44, z_foot)] + sorted(arc, key=lambda p: -p[0]) + [(CX - 0.44, z_foot)]
    parts['foam'].append((disc_sheet(arc, *FOOT_Y, (CX, z_foot + 0.05)), np.eye(4)))
    backing = [(-0.95, 0.0), (0.25, 0.0), (0.28, 0.9), (0.2, 1.6), (0.02, 2.12), (-0.18, 1.98), (CX + 0.02, 1.84), (CX - 0.12, 1.92), (-0.66, 2.2), (-0.85, 1.75), (-0.98, 0.8)]
    parts['rock0'].append((_upright(backing, BACKING_Z - 0.01, BACKING_Z + 0.01), np.eye(4)))
    z_back, z_front = (BACKING_Z + 0.01, DROPS[-1][0] + 0.07)
    wall = [(z_back, 0.0), (z_front, 0.0), (z_front, 0.45), (z_back + 0.09, 1.1), (z_back, 1.6)]
    for x in WALLS_X:
        parts['rock1'].append((_side_wall(wall, x), np.eye(4)))
    cliff = [(0.5, 0.0), (1.75, 0.0), (1.7, 0.2), (1.3, 0.8), (1.0, 1.25), (0.75, 1.7), (0.6, 1.55), (0.52, 1.15)]
    parts['rock1'].append((_upright(cliff, -9.275, -9.225), np.eye(4)))
    hill = [(0.75, 0.0), (2.3, 0.0), (2.2, 0.15), (1.8, 0.45), (1.3, 0.75), (0.95, 0.8), (0.8, 0.55)]
    parts['rock0'].append((_upright(hill, -8.925, -8.875), np.eye(4)))
    return (parts, dashes)

def edge_fall(rng):
    """Mallas por color de la cascada que cuelga del canto del libro: {'roll', 'shallow', 'mid', 'deep', 'strips',
    'foam'} y tiras que bajan."""
    from escenario.naturaleza.paper_water import scallop_disc, disc_sheet, ribbon, lay
    parts = {key: [] for key in ('roll', 'shallow', 'mid', 'deep', 'strips', 'foam')}
    zc, radius, half = (EDGE_Z - 0.025, 0.056, CURTAIN[0][2])
    arcs = np.linspace(pi / 2, 0, 5)
    for a0, a1 in zip(arcs, arcs[1:]):
        a, step = ((a0 + a1) / 2, abs(a0 - a1))
        length = 2 * radius * sin(step / 2) + 0.004
        facet = kit.sheet([(-half, -length / 2), (half, -length / 2), (half, length / 2), (-half, length / 2)], 0.012)
        m = np.eye(4, dtype=np.float32)
        m[:3, 1] = (0, cos(a), -sin(a))
        m[:3, 2] = (0, sin(a), cos(a))
        m[:3, 3] = (FRONT_X, radius * cos(step / 2) * sin(a), zc + radius * cos(step / 2) * cos(a))
        parts['roll'].append((facet, m))
        continue
    bottom = LINING_Y + 0.002
    for key, (z0, z1, half) in zip(('shallow', 'mid', 'deep'), CURTAIN):
        parts[key].append((_upright(_wavy_curtain(FRONT_X, half, 0.0, bottom + 0.02, rng, 0.03), z0, z1), np.eye(4)))
    for j in range(7):
        x = FRONT_X + (j - 3) * 0.32 + rng.uniform(-0.05, 0.05)
        length = rng.uniform(0.25, 0.52)
        parts['strips'].append((_upright(_strip(x, -0.01, length, rng.uniform(0.035, 0.05), 0.006), CURTAIN[-1][1] + 0.0005, CURTAIN[-1][1] + 0.0035, False), np.eye(4)))
    dashes = _dash_columns(FRONT_X + np.array([-0.95, -0.55, -0.2, 0.2, 0.6, 1.0]), CURTAIN[-1][1] + 0.006, -0.02, bottom, rng)

    def pool(y, z0, depth, half, bumps):
        arc = [(FRONT_X + half * cos(a), z0 + depth * sin(a)) for a in np.linspace(0, pi, 3 * bumps + 1)]
        arc = [(x, z0 + (z - z0) * (1 - 0.12 * abs(sin(3 * bumps * a / 2)))) for (x, z), a in zip(arc, np.linspace(0, pi, len(arc)))]
        return disc_sheet(arc, y, y + 0.005, (FRONT_X, z0 + depth * 0.3))
    parts['shallow'].append((pool(LINING_Y + 0.002, EDGE_Z + 0.01, LINING_Z - EDGE_Z - 0.04, 1.5, 9), np.eye(4)))
    parts['shallow'].append((pool(COVER_Y + 0.001, LINING_Z + 0.005, COVER_Z - LINING_Z - 0.08, 0.75, 6), np.eye(4)))
    spill = _wavy_curtain(FRONT_X, 0.5, LINING_Y + 0.006, COVER_Y + 0.003, rng, 0.015, 6)
    parts['mid'].append((_upright(spill, LINING_Z + 0.003, LINING_Z + 0.009), np.eye(4)))
    festoon = kit.scalloped_strip(2.5, 0.05, 16, 0.04, 0.006)
    parts['foam'].append((festoon, T(FRONT_X, LINING_Y + 0.009, CURTAIN[-1][1] + 0.05) @ R(-pi / 2, 'x')))
    rim = kit.scalloped_strip(1.0, 0.03, 7, 0.03, 0.006)
    parts['foam'].append((rim, T(FRONT_X, COVER_Y + 0.0075, LINING_Z + 0.035) @ R(-pi / 2, 'x')))
    for cx, cz, r0, hand in ((FRONT_X + 0.55, EDGE_Z + 0.17, 0.1, 1), (FRONT_X - 0.7, EDGE_Z + 0.2, 0.07, -1)):
        turns = 1.7 * pi
        a = np.linspace(0, turns, 28)
        r = r0 * (1 - 0.65 * a / turns)
        points = np.column_stack((cx + r * np.cos(a), cz + hand * r * np.sin(a)))
        tris, loops = ribbon(points, 0.028 * (1 - 0.6 * a / turns))
        parts['strips'].append((lay(tris, [(loop, False) for loop in loops], LINING_Y + 0.011, LINING_Y + 0.013), np.eye(4)))
    return (parts, dashes)

def rim_spots():
    """(x, z, tamaño, giro, tono, aplastado) de las rocas que siguen la orilla por los tramos nuevos."""
    from escenario.naturaleza.paper_water import course
    rng = np.random.default_rng(77)
    spots = []
    for side in (-1, 1):
        for z in list(np.arange(8.5, 10.5, 0.345)) + [-8.35]:
            center, half = course(z)
            size = rng.uniform(0.19, 0.29)
            yaw, squash, tone = (rng.uniform(0, 2 * pi), rng.uniform(0.6, 0.9), int(rng.integers(5)))
            jitter = rng.uniform(-0.05, 0.05)
            spots.append((center + side * (half + size * 0.35 + jitter), float(z), size, yaw, tone, squash))
    spots += [(WALLS_X[0] - 0.27, -9.27, 0.2, 0.7, 1, 0.8), (WALLS_X[1] + 0.3, -9.03, 0.17, 2.1, 3, 0.75)]
    return spots

def fall_rocks():
    """Rocas de la cascada (x, y, z, tamaño, giro, tono, aplastado): una sobre la primera repisa, que parte el
    segundo salto en dos chorros, y otra al pie, que asoma entre la espuma."""
    k, offset, size = SPLIT
    z0, z1 = (DROPS[k - 1][0], DROPS[k][0])
    return ((CX + DROPS[k][4] + offset, DROPS[k][1] - 0.015, z1 + 0.005, size, 0.6, 2, 0.9), (CX + 0.16, -0.02, DROPS[-1][0] + 0.12, 0.14, 1.9, 4, 0.8))

def _meshes(world):
    if 'waterfall_falls' in world.meshes:
        return
    back, back_dashes = mountain_fall(np.random.default_rng(98))
    rng = np.random.default_rng(97)
    rng.random(45)
    front, front_dashes = edge_fall(rng)
    for key, pieces in back.items():
        if pieces:
            _mesh(world, f'waterfall_back_{key}', pg.bake(pieces))
    for key, pieces in front.items():
        if pieces:
            _mesh(world, f'waterfall_edge_{key}', pg.bake(pieces))
    _mesh(world, 'waterfall_falls', pg.bake(back_dashes + front_dashes))

def build(world):
    """Las dos cascadas (estáticas) y las rocas de los tramos nuevos de la orilla."""
    import escenario.naturaleza.paper_water as water
    from escenario.naturaleza.paper_landscape import FOOTHILL
    _meshes(world)
    eye = np.eye(4, dtype=np.float32)
    layer = {name: (color, rough) for name, _, _, _, _, color, rough in water.LAYERS}
    world._group = 'cascada de la montaña'
    for key in ('shallow', 'mid', 'deep'):
        color, rough = layer[key]
        world.add(f'waterfall_back_{key}', eye, color, material=3, rough=rough)
    world.add('waterfall_back_strips', eye, water.CURRENT, cast=False)
    world.add('waterfall_back_foam', eye, water.FOAM, cast=False)
    world.add('waterfall_back_rock0', eye, FOOTHILL[0], inspect=True)
    world.add('waterfall_back_rock1', eye, FOOTHILL[1])
    world._group = 'cascada del borde'
    world.add('waterfall_edge_roll', eye, layer['deep'][0], material=3, rough=0.6)
    for key in ('shallow', 'mid', 'deep'):
        color, rough = layer[key]
        world.add(f'waterfall_edge_{key}', eye, color, material=3, rough=rough, book_part=True)
    world.add('waterfall_edge_strips', eye, water.CURRENT, cast=False, book_part=True)
    world.add('waterfall_edge_foam', eye, water.FOAM, cast=False, book_part=True)
    if not water.stones():
        return
    import escenario.naturaleza.paper_rocks as paper_rocks
    from escenario.naturaleza.paper_rocks import ground_top
    world._group = 'orilla del río'
    rocks = paper_rocks.variants(world)
    for k, (x, z, size, yaw, tone, squash) in enumerate(rim_spots()):
        paper_rocks.place(world, rocks, k, x, ground_top(x, z) - 0.03, z, size, yaw, paper_rocks.TONES[tone], squash)
    world._group = 'cascada de la montaña'
    for k, (x, y, z, size, yaw, tone, squash) in enumerate(fall_rocks()):
        paper_rocks.place(world, rocks, 2 + 3 * k, x, y, z, size, yaw, paper_rocks.TONES[tone], squash)

def animated(world, t):
    """La única malla animada del agua: tiras cortas que bajan por las dos cascadas (se corren un paso y vuelven)."""
    world._group = 'cascada de la montaña'
    world.add('waterfall_falls', T(0, -(t * DASH_SPEED) % DASH_STEP, 0), (1.0, 0.99, 0.95), cast=False)
