"Relleno del parque de la página derecha : objetos de papel y cartón en los huecos de pasto."
from functools import lru_cache
from math import atan2, cos, pi, sin
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, scale as S, translate as T
from escenario.objetos.paper_props import CREAM, I4, INK, KRAFT, KRAFT_DARK, RED, STICK_T, STRIPE, TEAL, WOOD, _along, _box_walls, _frame, _ground, _lay, _merge, _mesh, _rect, _stick_mesh, crumpled_ball, prism
GOLD = (1.0, 0.7, 0.22)
PINK = (0.96, 0.62, 0.7)
PURPLE = (0.56, 0.42, 0.72)
CLAY = (0.8, 0.45, 0.3)
LEAF = (0.32, 0.59, 0.35)

def _yawed(x, z, yaw, lx, lz):
    """Punto local (lx, lz) de una pieza en (x, z) girada `yaw` (R(yaw): x' = x cos + z sin, z' = -x sin + z cos)."""
    return (x + lx * cos(yaw) + lz * sin(yaw), z - lx * sin(yaw) + lz * cos(yaw))

def _box_obstacle(name, x, z, yaw, center, hx, hz):
    """Obstáculo rectangular (alineado a los ejes) que envuelve un rectángulo local girado."""
    from escenario.collisions import Obstacle
    cx, cz = _yawed(x, z, yaw, *center)
    c, s = (abs(cos(yaw)), abs(sin(yaw)))
    return Obstacle(name, cx, cz, hx * c + hz * s, hx * s + hz * c)

def _props(cast=True, inspect=False):
    """Propiedades opcionales sólo cuando cambian algo: un `cast=True` o `inspect=False` explícito separaría el
    objeto del lote de su color (PaperWorld.batch agrupa por el valor tal cual)."""
    return {**({} if cast else {'cast': False}), **({'inspect': True} if inspect else {})}

def _rod_frame(a, b):
    """Marco que lleva un cilindro unitario (prism de alto 1 sobre y) de `a` a `b`."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    d = b - a
    length = float(np.linalg.norm(d))
    y = d / length
    side = np.cross(y, (0.0, 1.0, 0.0) if abs(y[1]) < 0.9 else (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side)
    return _frame(side, y, np.cross(side, y), a) @ S(1, length, 1)

def _rod(world, a, b, radius, color, sides=6, **props):
    """Palito o hilo recto de `a` a `b` (malla unitaria compartida, escalada)."""
    name = _mesh(world, f'park_rod_{sides}', lambda: prism(sides, 1.0, 1.0, 1.0, pi / sides))
    world.add(name, _rod_frame(a, b) @ S(radius, 1, radius), color, **props)
BENCH_L, BENCH_SEAT = (1.4, 0.42)

def _bench_side():
    """Costado de cartón (perfil en z, y): pata delantera y trasera con un arco calado entre ellas, apoyo del
    asiento y poste del respaldo, algo echado hacia atrás."""
    seat = BENCH_SEAT - STICK_T
    return kit.silhouette([(-0.26, 0), (-0.15, 0), (-0.12, 0.12), (0, 0.18), (0.12, 0.12), (0.15, 0), (0.26, 0), (0.26, seat), (-0.12, seat), (-0.2, 0.9), (-0.3, 0.9), (-0.24, seat)], 0.04)

@lru_cache(maxsize=None)
def bench_meshes():
    """(costados de cartón, palitos) de la banca, de frente a +z, con el suelo en y = 0."""
    side = _bench_side()
    side_frame = _frame((0, 0, 1), (0, 1, 0), (-1, 0, 0))
    sides = _merge([(side, T(sx * (BENCH_L / 2 - 0.12), 0, 0) @ side_frame) for sx in (-1, 1)])
    sticks = []
    plank = _stick_mesh(BENCH_L, 0.13)
    for z in (0.18, 0.04, -0.1):
        sticks.append((plank, _along((1, 0, 0), (0, 1, 0), (0, BENCH_SEAT - STICK_T / 2, z))))
    seat = BENCH_SEAT - STICK_T
    front = np.array((0.0, 0.08, 0.9 - seat)) / np.linalg.norm((0.08, 0.9 - seat))
    for y in (0.62, 0.8):
        z = -0.12 - 0.08 * (y - seat) / (0.9 - seat)
        sticks.append((plank, _along((1, 0, 0), front, np.array((0.0, y, z)) + front * (STICK_T / 2 + 0.002))))
    brace = _stick_mesh(BENCH_L - 0.2, 0.07)
    sticks.append((brace, _along((1, 0, 0), (0, 0, 1), (0, 0.24, -0.21))))
    return (sides, _merge(sticks))

def bench(world, x, z, yaw):
    sides, sticks = bench_meshes()
    m = T(x, _ground(x, z, 0.7), z) @ R(yaw)
    world.add(_mesh(world, 'park_bench_sides', sides), m, KRAFT, material=2)
    world.add(_mesh(world, 'park_bench_sticks', sticks), m, WOOD, material=6)

def bench_obstacle(x, z, yaw):
    return _box_obstacle('Banca', x, z, yaw, (0.0, -0.02), BENCH_L / 2 + 0.02, 0.3)
BUSH_R, BUSH_H = (0.46, 0.6)

@lru_cache(maxsize=None)
def bush_meshes():
    """Tres capas (fondo, medio, frente) de un arbusto redondo: el armado en X con capas en V de paper_trees."""
    import escenario.naturaleza.paper_trees as paper_trees
    half = paper_trees._dome_half(BUSH_R, BUSH_H, 4, 0.14, False)
    return tuple(paper_trees._layered(half, 0.02, ((1.0, 0.0), (0.82, 0.07), (0.62, 0.14)), 0.0))

def bush(world, x, z, scale, yaw, y=None):
    import escenario.naturaleza.paper_trees as paper_trees
    m = T(x, _ground(x, z, BUSH_R * scale) - 0.004 if y is None else y, z) @ R(yaw) @ S(scale)
    for k, (data, color) in enumerate(zip(bush_meshes(), paper_trees.BUSH_COLORS)):
        world.add(_mesh(world, f'park_bush_{k}', data), m, color)
POT_H, POT_R0, POT_R1 = (0.55, 0.3, 0.4)

@lru_cache(maxsize=None)
def pot_meshes():
    """Maceta grande de cartón: (cuerpo y borde, franja clara, tierra)."""
    body = _merge([(prism(10, POT_R0, POT_R1, POT_H, 0.0, True, False), I4), (prism(10, POT_R1 + 0.03, POT_R1 + 0.03, 0.08, 0.0, True, True), T(0, POT_H - 0.05, 0))])
    r = POT_R0 + (POT_R1 - POT_R0) * 0.35
    band = prism(10, r + 0.008, r + 0.012, 0.06, 0.0, False, False)
    soil = prism(10, POT_R1 - 0.01, POT_R1 - 0.01, 0.03, 0.0, False, True)
    return (body, _merge([(band, T(0, POT_H * 0.3, 0))]), _merge([(soil, T(0, POT_H - 0.08, 0))]))

def pot(world, x, z, scale):
    g = _ground(x, z, POT_R1 * scale)
    m = T(x, g - 0.004, z) @ S(scale)
    body, band, soil = pot_meshes()
    world.add(_mesh(world, 'park_pot_body', body), m, CLAY, material=2)
    world.add(_mesh(world, 'park_pot_band', band), m, CREAM, cast=False)
    world.add(_mesh(world, 'park_pot_soil', soil), m, KRAFT_DARK, material=2, cast=False)
    bush(world, x, z, 0.82 * scale, 1.3 * x, y=g + (POT_H - 0.055) * scale)
BIN_H, BIN_R = (0.62, 0.22)

def litter_bin(world, x, z):
    """Papelera: cilindro de cartón con franja y borde, llena de bollos de papel."""
    g = _ground(x, z, BIN_R)
    m = T(x, g - 0.004, z)
    world.add(_mesh(world, 'park_bin_body', lambda: prism(12, BIN_R - 0.02, BIN_R, BIN_H, 0.0, True, False)), m, KRAFT, material=2)
    world.add(_mesh(world, 'park_bin_rim', lambda: prism(12, BIN_R + 0.02, BIN_R + 0.02, 0.06, 0.0, True, True)), m @ T(0, BIN_H - 0.05, 0), TEAL)
    world.add(_mesh(world, 'park_bin_fill', lambda: prism(12, BIN_R - 0.03, BIN_R - 0.03, 0.02, 0.0)), m @ T(0, BIN_H - 0.09, 0), KRAFT_DARK, material=2, cast=False)
    world.add(_mesh(world, 'park_bin_band', lambda: prism(12, BIN_R - 0.005, BIN_R - 0.002, 0.07, 0.0, False, False)), m @ T(0, BIN_H * 0.4, 0), TEAL, cast=False)
    for k, (bx, bz, r) in enumerate(((-0.06, 0.05, 0.1), (0.07, -0.04, 0.09), (0.0, -0.08, 0.07))):
        ball = _mesh(world, f'props_paper_ball_{k}', lambda k=k: crumpled_ball(40 + k))
        world.add(ball, m @ T(bx, BIN_H + 0.02, bz) @ R(k * 1.7) @ S(r), CREAM)

def stone(world, x, z, size, index):
    "Añade una piedra de papel plegado cuando PAPER_ROCKS está activo."
    import escenario.naturaleza.paper_rocks as paper_rocks
    import escenario.world as world_module
    if not world_module.PAPER_ROCKS:
        return
    rocks = paper_rocks.variants(world)
    tone = paper_rocks.TONES[index % len(paper_rocks.TONES)]
    paper_rocks.place(world, rocks, index + 1, x, paper_rocks.ground_top(x, z) - 0.025, z, size, 1.7 * index + x, tone, 0.75, (0.06, -0.05))

def static_tree(world, x, z, h, shape='round', palette='green'):
    """Árbol de paper_trees armado una vez (copa quieta): tronco, pestañas y copa en capas."""
    import escenario.naturaleza.paper_trees as paper_trees
    world._group = f'árbol {x},{z}'
    root = paper_trees._root(x, z, 1.0)
    for name, color in zip(paper_trees._canopy_meshes(world, shape), paper_trees.PALETTES[palette]):
        world.add(name, root @ S(h), color, inspect=True)
    paper_trees.trunks(world, 1.0, [(x, z, h)])
K_PLINTH_R, K_PLINTH_H = (1.36, 0.12)
K_DECK_R, K_DECK_H = (1.26, 0.1)
K_FLOOR = K_PLINTH_H + K_DECK_H
K_COL_RING, K_COL_R = (1.1, 0.055)
K_EAVE = 2.35
K_ROOF_R, K_ROOF_H = (1.56, 1.05)
K_RAIL_H = 0.55
K_STEP = (0.84, 0.11, 0.34)
K_RADIUS = 1.5
OCT = pi / 8

def _facing_out(angle):
    """Giro (R) que lleva +z local hacia afuera en la dirección `angle` (x = cos, z = sin)."""
    return R(pi / 2 - angle)

def _note_mesh():
    """Corchea recortada (cabeza ovalada, plica y banderín), base de la plica en el origen, en el plano XY."""
    head = [(0.1 * cos(a) * cos(0.35) - 0.072 * sin(a) * sin(0.35), 0.1 * cos(a) * sin(0.35) + 0.072 * sin(a) * cos(0.35)) for a in np.linspace(0, 2 * pi, 16, endpoint=False)]
    stem = _rect(0.03, 0.38)
    flag = [(0.0, 0.38), (0.0, 0.27), (0.07, 0.22), (0.12, 0.14), (0.115, 0.05), (0.15, 0.13), (0.13, 0.24), (0.06, 0.31)]
    return _merge([(kit.sheet(head, 0.03), I4), (kit.sheet(stem, 0.03), T(0.085, 0.19, 0)), (kit.silhouette(flag, 0.03), T(0.07, 0, 0))])

@lru_cache(maxsize=None)
def kiosk_meshes():
    """Mallas del kiosco en su marco (centro del zócalo en el suelo, entrada hacia +z), por color."""
    parts = {k: [] for k in ('dark', 'cream', 'wood', 'roof', 'valance_a', 'valance_b', 'ink', 'gold')}
    parts['dark'].append((prism(8, K_PLINTH_R, K_PLINTH_R - 0.04, K_PLINTH_H, OCT), I4))
    parts['cream'].append((prism(8, K_DECK_R, K_DECK_R, K_DECK_H, OCT), T(0, K_PLINTH_H, 0)))
    w, h, d = K_STEP
    apothem = K_DECK_R * cos(OCT)
    parts['dark'].append((kit.sheet(_rect(w, d), h), _lay(T(0, h / 2, apothem + d / 2 - 0.02))))
    col_h = K_EAVE - K_FLOOR
    column = prism(8, K_COL_R, K_COL_R * 0.85, col_h + 0.02, OCT)
    ring_apothem = K_COL_RING * cos(OCT)
    side_len = 2 * K_COL_RING * sin(OCT)
    beam = _stick_mesh(side_len + 0.1, 0.1)
    for k in range(8):
        a = OCT + k * pi / 4
        parts['wood'].append((column, T(K_COL_RING * cos(a), K_FLOOR - 0.01, K_COL_RING * sin(a))))
        c = k * pi / 4
        out = np.array((cos(c), 0.0, sin(c)))
        parts['wood'].append((beam, _along((-sin(c), 0, cos(c)), out, out * (ring_apothem + 0.07) + (0, K_EAVE - 0.1, 0))))
        continue
    panel_w = side_len - 2 * K_COL_R - 0.01
    bars, holes, gap = (5, [], 0.055)
    hole_w = (panel_w - (bars + 1) * gap) / bars
    for i in range(bars):
        x0 = -panel_w / 2 + gap + i * (hole_w + gap)
        holes.append((x0, x0 + hole_w, 0.12, K_RAIL_H - 0.1))
    panel = kit.wall(panel_w, K_RAIL_H, holes, 0.03)
    rail = _stick_mesh(side_len + 0.04, 0.09)
    for k in range(8):
        c = k * pi / 4
        if abs(c - pi / 2) < 1e-06:
            continue
        out = np.array((cos(c), 0.0, sin(c)))
        base = out * ring_apothem
        parts['cream'].append((panel, T(base[0], K_FLOOR, base[2]) @ _facing_out(c)))
        parts['wood'].append((rail, _along((-sin(c), 0, cos(c)), (0, 1, 0), base + (0, K_FLOOR + K_RAIL_H + STICK_T / 2, 0))))
        continue
    parts['roof'].append((kit.cone_shell(K_ROOF_R, K_ROOF_H, 8, 0.04, OCT), T(0, K_EAVE, 0)))
    eave_side = 2 * K_ROOF_R * sin(OCT)
    strip = kit.scalloped_strip(eave_side, 0.1, 3, 0.07, 0.02)
    eave_apothem = K_ROOF_R * cos(OCT) - 0.012
    for k in range(8):
        c = k * pi / 4
        m = T(eave_apothem * cos(c), K_EAVE - 0.1, eave_apothem * sin(c)) @ _facing_out(c)
        parts['valance_a' if k % 2 else 'valance_b'].append((strip, m))
    top = K_EAVE + K_ROOF_H
    parts['wood'].append((prism(8, 0.07, 0.02, 0.12, OCT), T(0, top - 0.05, 0)))
    parts['wood'].append((prism(6, 0.02, 0.02, 0.34, 0.0), T(0, top + 0.05, 0)))
    parts['gold'].append((_note_mesh(), T(-0.085, top + 0.36, 0)))
    stand = np.array((0.0, K_FLOOR, -0.35))
    parts['wood'].append((prism(6, 0.02, 0.02, 0.95, 0.0), T(*stand)))
    for k in range(3):
        a = pi / 2 + k * 2 * pi / 3
        foot = stand + (0.24 * cos(a), 0, 0.24 * sin(a))
        parts['wood'].append((_stick_mesh(0.34, 0.035), _along(stand + (0, 0.25, 0) - foot, (cos(a), 0.5, sin(a)), (stand + (0, 0.25, 0) + foot) / 2)))
    desk = T(*stand + (0, 0.95, 0)) @ R(-0.45, 'x')
    parts['cream'].append((kit.sheet(_rect(0.46, 0.32), 0.02), desk))
    for i in range(5):
        parts['ink'].append((kit.sheet(_rect(0.38, 0.008), 0.004), desk @ T(0, -0.08 + i * 0.035, 0.013)))
    for i, (nx, line) in enumerate(((-0.12, 1), (-0.04, 3), (0.04, 2), (0.12, 4))):
        parts['ink'].append((kit.sheet(_rect(0.03, 0.024), 0.004), desk @ T(nx, -0.08 + line * 0.035, 0.014)))
    return {k: _merge(v) for k, v in parts.items()}
KIOSK_COLORS = {'dark': (KRAFT_DARK, 2), 'cream': (CREAM, 2), 'wood': (WOOD, 6), 'roof': (RED, 1), 'valance_a': (STRIPE, 5), 'valance_b': (TEAL, 5), 'ink': (INK, 1), 'gold': (GOLD, 1)}

def kiosk(world, x, z, yaw):
    m = T(x, _ground(x, z, K_PLINTH_R) - 0.004, z) @ R(yaw)
    for key, data in kiosk_meshes().items():
        color, material = KIOSK_COLORS[key]
        world.add(_mesh(world, f'park_kiosk_{key}', data), m, color, material=material, **_props(cast=key != 'ink', inspect=key == 'roof'))
CART = (0.9, 0.42, 0.56)
CART_BOTTOM = 0.33
WHEEL_R, WHEEL_X = (0.28, 0.12)
POLE_TOP = 1.72
BALLOON_R = 0.21
BALLOONS = tuple((((0.47 * cos(a), 0.5 + 0.08 * (k % 2), 0.47 * sin(a)), c) for k, (a, c) in enumerate(zip(np.linspace(0, 2 * pi, 6, endpoint=False) + 0.3, (RED, TEAL, GOLD, PINK, PURPLE, RED))))) + (((0.02, 0.95, 0.05), TEAL),)

@lru_cache(maxsize=None)
def balloon_meshes(gores=8):
    """Globo de papel en gajos (centro en el origen, alto ~.5): (gajos de color con el nudo, gajos claros)."""
    profile = [(0.0, -0.25), (0.08, -0.22), (0.17, -0.13), (0.21, -0.01), (0.2, 0.11), (0.14, 0.21), (0.0, 0.25)]
    tris = ([], [])
    for s in range(gores):
        a0, a1 = (2 * pi * s / gores, 2 * pi * (s + 1) / gores)
        for (r0, y0), (r1, y1) in zip(profile, profile[1:]):
            p = [np.array((r * cos(a), y, r * sin(a))) for r, y, a in ((r0, y0, a0), (r0, y0, a1), (r1, y1, a1), (r1, y1, a0))]
            tris[s % 2].extend([(p[0], p[1], p[2]), (p[0], p[2], p[3])])
    from escenario.objetos.paper_props import _flat_shaded
    colored = _merge([(_flat_shaded(tris[0]), I4), (prism(6, 0.012, 0.04, 0.05, 0.0), T(0, -0.29, 0))])
    return (colored, _flat_shaded(tris[1]))

def _cart_body():
    w, h, d = CART
    parts = {'kraft': [], 'red': [], 'cream': [], 'dark': [], 'ink': [], 'wood': []}
    parts['kraft'].append((_box_walls(w, h, d), T(0, CART_BOTTOM, 0)))
    parts['kraft'].append((kit.sheet(_rect(w, d), 0.03), _lay(T(0, CART_BOTTOM - 0.015, 0))))
    parts['cream'].append((kit.sheet(_rect(w + 0.08, d + 0.08), 0.03), _lay(T(0, CART_BOTTOM + h + 0.015, 0))))
    stripe = kit.sheet(_rect(0.09, h - 0.08), 0.006)
    for sx in (-0.3, -0.1, 0.1, 0.3):
        for sz in (-1, 1):
            parts['red'].append((stripe, T(sx, CART_BOTTOM + h / 2, sz * (d / 2 + 0.004)) @ R(0 if sz > 0 else pi)))
    card = T(w / 2 + 0.004, CART_BOTTOM + h * 0.55, 0) @ R(pi / 2)
    parts['cream'].append((kit.sheet(_rect(0.34, 0.2), 0.008), card))
    for y, length in ((0.03, 0.18), (-0.03, 0.14)):
        parts['ink'].append((kit.sheet(_rect(length, 0.018), 0.004), card @ T(0.04, y, 0.006)))
    parts['red'].append((kit.sheet([(0.035 * cos(a) - 0.1, 0.04 * sin(a)) for a in np.linspace(0, 2 * pi, 10, endpoint=False)], 0.004), card @ T(0, 0, 0.006)))
    disc = kit.sheet([(WHEEL_R * cos(a), WHEEL_R * sin(a)) for a in np.linspace(0, 2 * pi, 18, endpoint=False)], 0.035)
    rim = kit.sheet([(0.2 * cos(a), 0.2 * sin(a)) for a in np.linspace(0, 2 * pi, 18, endpoint=False)], 0.01)
    hub = kit.sheet([(0.055 * cos(a), 0.055 * sin(a)) for a in np.linspace(0, 2 * pi, 10, endpoint=False)], 0.02)
    spoke = kit.sheet(_rect(0.38, 0.022), 0.004)
    for sz in (-1, 1):
        wheel = T(WHEEL_X, WHEEL_R, sz * (d / 2 + 0.06)) @ R(0 if sz > 0 else pi)
        parts['dark'].append((disc, wheel))
        parts['cream'].append((rim, wheel @ T(0, 0, 0.022)))
        for k in range(3):
            parts['ink'].append((spoke, wheel @ T(0, 0, 0.03) @ R(k * pi / 3, 'z')))
        parts['wood'].append((hub, wheel @ T(0, 0, 0.035)))
        continue
    parts['wood'].append((prism(8, 0.025, 0.025, d + 0.2, 0.0), T(WHEEL_X, WHEEL_R, -(d + 0.2) / 2) @ R(pi / 2, 'x')))
    for sz in (-1, 1):
        parts['wood'].append((prism(6, 0.03, 0.03, CART_BOTTOM + 0.02, 0.0), T(-w / 2 + 0.09, 0, sz * 0.19)))
        a, b = (np.array((-w / 2 + 0.02, CART_BOTTOM + 0.26, sz * 0.19)), np.array((-w / 2 - 0.4, CART_BOTTOM + 0.52, sz * 0.19)))
        parts['wood'].append((prism(6, 0.025, 0.025, 1.0, 0.0), _rod_frame(a, b)))
    parts['wood'].append((prism(6, 0.03, 0.03, 0.46, 0.0), T(-w / 2 - 0.4, CART_BOTTOM + 0.52, -0.23) @ R(pi / 2, 'x')))
    parts['wood'].append((prism(6, 0.028, 0.022, POLE_TOP - CART_BOTTOM - h + 0.02, 0.0), T(WHEEL_X, CART_BOTTOM + h, 0)))
    parts['wood'].append((prism(8, 0.045, 0.045, 0.05, 0.0), T(WHEEL_X, POLE_TOP - 0.02, 0)))
    return {k: _merge(v) for k, v in parts.items()}
CART_COLORS = {'kraft': (KRAFT, 2), 'red': (RED, 1), 'cream': (CREAM, 2), 'dark': (KRAFT_DARK, 2), 'ink': (INK, 1), 'wood': (WOOD, 6)}

@lru_cache(maxsize=None)
def cart_meshes():
    return _cart_body()

def balloon_cart(world, x, z, yaw):
    m = T(x, _ground(x, z, 0.6) - 0.004, z) @ R(yaw)
    for key, data in cart_meshes().items():
        color, material = CART_COLORS[key]
        world.add(_mesh(world, f'park_cart_{key}', data), m, color, material=material, **_props(cast=key != 'ink'))
    colored, light = balloon_meshes()
    top = np.array((WHEEL_X, POLE_TOP, 0.0))
    for k, (offset, color) in enumerate(BALLOONS):
        center = top + offset
        up = np.asarray(offset, np.float64) / np.linalg.norm(offset)
        side = np.cross(up, (0.0, 0.0, 1.0) if abs(up[2]) < 0.9 else (1.0, 0.0, 0.0))
        side /= np.linalg.norm(side)
        frame = _frame(side, up, np.cross(side, up), center) @ R(k * 0.9)
        world.add(_mesh(world, 'park_balloon_color', colored), m @ frame, color)
        world.add(_mesh(world, 'park_balloon_light', light), m @ frame, STRIPE)
        knot = center - up * 0.29
        _rod(world, m[:3, :3] @ top + m[:3, 3], m[:3, :3] @ knot + m[:3, 3], 0.006, INK, 4, cast=False)
        continue

def cart_obstacle(x, z, yaw):
    return _box_obstacle('Carrito de globos', x, z, yaw, (-0.22, 0.0), 0.72, 0.4)
BED_W, BED_D = (1.5, 0.8)
BED_WALL = 0.12
SOIL_TOP = 0.1
BED_COLORS = ((RED, GOLD), (PINK, PURPLE), (PURPLE, CREAM), (GOLD, RED))

def _bed_outline():
    return kit.rounded_outline([(-BED_W / 2, -BED_D / 2), (BED_W / 2, -BED_D / 2), (BED_W / 2, BED_D / 2), (-BED_W / 2, BED_D / 2)], 0.26, 5)

def _flower_head():
    pts = [((0.055 + 0.045 * abs(cos(2.5 * a)) ** 0.7) * cos(a), (0.055 + 0.045 * abs(cos(2.5 * a)) ** 0.7) * sin(a)) for a in np.linspace(0, 2 * pi, 40, endpoint=False)]
    return kit.silhouette(pts, 0.01)

def _leaf():
    return kit.sheet([(0, 0), (0.025, 0.03), (0.03, 0.07), (0.015, 0.11), (0, 0.12), (-0.015, 0.11), (-0.03, 0.07), (-0.025, 0.03)], 0.008)

@lru_cache(maxsize=None)
def bed_meshes():
    """Macizo de flores en su marco (centro en el suelo): borde, tierra, verdes, pétalos A, pétalos B y botones."""
    outline = _bed_outline()
    border = []
    for a, b in zip(outline, np.roll(outline, -1, 0)):
        length = float(np.linalg.norm(b - a))
        if length < 0.0001:
            continue
        strip = kit.scalloped_strip(length + 0.02, BED_WALL, max(1, round(length / 0.13)), 0.04, 0.025)
        d = (b - a) / length
        mid = (a + b) / 2
        frame = _frame((d[0], 0, d[1]), (0, 1, 0), (-d[1], 0, d[0]), (mid[0], BED_WALL, mid[1])) @ R(pi, 'z')
        border.append((strip, frame))
    soil = kit.star_sheet(outline * (1 - 0.05 / BED_D * 2), 0.04)
    parts = {'border': border, 'soil': [(soil, _lay(T(0, SOIL_TOP - 0.02, 0)))], 'green': [], 'a': [], 'b': [], 'gold': []}
    head, leaf = (_flower_head(), _leaf())
    button = kit.sheet([(0.025 * cos(a), 0.025 * sin(a)) for a in np.linspace(0, 2 * pi, 8, endpoint=False)], 0.016)
    rng = np.random.default_rng(91)
    k = 0
    for row, lz in enumerate((-0.18, 0.16)):
        for lx in np.linspace(-0.52, 0.52, 5) + (0.06 if row else -0.06):
            fx, fz = (lx + rng.uniform(-0.04, 0.04), lz + rng.uniform(-0.04, 0.04))
            stem_h = rng.uniform(0.2, 0.34)
            top = np.array((fx, SOIL_TOP + stem_h, fz))
            parts['green'].append((prism(4, 0.011, 0.009, stem_h + 0.02, 0.0), T(fx, SOIL_TOP - 0.02, fz)))
            turn = rng.uniform(0, 2 * pi)
            for yaw in (turn, turn + pi * 0.9):
                parts['green'].append((leaf, T(fx, SOIL_TOP + 0.01, fz) @ R(yaw) @ R(-0.9, 'x')))
            tilt = rng.uniform(0.2, 0.55)
            face = T(*top) @ R(rng.uniform(0, 2 * pi)) @ R(-pi / 2 + tilt, 'x') @ R(rng.uniform(0, pi), 'z')
            parts['a' if k % 2 == 0 else 'b'].append((head, face))
            parts['gold'].append((button, face @ T(0, 0, 0.012)))
            k += 1
            continue
        continue
    return {key: _merge(v) for key, v in parts.items()}

def flower_bed(world, x, z, yaw, index):
    m = T(x, _ground(x, z, BED_W / 2) - 0.004, z) @ R(yaw)
    a, b = BED_COLORS[index % len(BED_COLORS)]
    colors = {'border': (KRAFT, 2), 'soil': (KRAFT_DARK, 2), 'green': (LEAF, 1), 'a': (a, 1), 'b': (b, 1), 'gold': (GOLD, 1)}
    for key, data in bed_meshes().items():
        color, material = colors[key]
        world.add(_mesh(world, f'park_bed_{key}', data), m, color, material=material, **_props(cast=key in ('border', 'a', 'b')))

def bed_obstacle(x, z, yaw):
    return _box_obstacle('Macizo de flores', x, z, yaw, (0.0, 0.0), BED_W / 2 + 0.03, BED_D / 2 + 0.03)

def _data():
    from escenario.village_layout import PARK_PROPS
    return PARK_PROPS

def build(world):
    """Arma todo el relleno del parque (estático) en las posiciones de village_layout.PARK_PROPS."""
    from escenario.village_layout import PAPER_FILL_PARQUE
    if not PAPER_FILL_PARQUE:
        return
    data = _data()
    x, z, yaw = data['kiosk']
    world._group = 'parque kiosco'
    kiosk(world, x, z, yaw)
    x, z, yaw = data['balloon_cart']
    world._group = 'parque globos'
    balloon_cart(world, x, z, yaw)
    for k, (x, z, yaw) in enumerate(data['flower_beds']):
        world._group = f'parque macizo {x},{z}'
        flower_bed(world, x, z, yaw, k)
    for x, z, yaw in data['benches']:
        world._group = f'parque banca {x},{z}'
        bench(world, x, z, yaw)
    for k, (x, z, scale) in enumerate(data['bushes']):
        world._group = f'parque arbusto {x},{z}'
        bush(world, x, z, scale, 0.7 * k + x)
    for k, (x, z, size) in enumerate(data['stones']):
        world._group = f'parque piedra {x},{z}'
        stone(world, x, z, size, k)
    for x, z, scale in data['pots']:
        world._group = f'parque maceta {x},{z}'
        pot(world, x, z, scale)
    for x, z in data['bins']:
        world._group = f'parque papelera {x},{z}'
        litter_bin(world, x, z)
    static_tree(world, *data['tree'])

def obstacles():
    """Obstáculos del relleno para collisions.py (vacío con la bandera apagada)."""
    from escenario.collisions import Obstacle
    from escenario.village_layout import PAPER_FILL_PARQUE
    if not PAPER_FILL_PARQUE:
        return []
    data = _data()
    result = [Obstacle('Kiosco de música', *data['kiosk'][:2], K_RADIUS, K_RADIUS, True), cart_obstacle(*data['balloon_cart'])]
    result += [bed_obstacle(*b) for b in data['flower_beds']]
    result += [bench_obstacle(*b) for b in data['benches']]
    result += [Obstacle('Arbusto del parque', x, z, BUSH_R * s, BUSH_R * s, True) for x, z, s in data['bushes']]
    result += [Obstacle('Piedra', x, z, size, size, True) for x, z, size in data['stones']]
    result += [Obstacle('Maceta', x, z, (POT_R1 + 0.03) * s, (POT_R1 + 0.03) * s, True) for x, z, s in data['pots']]
    result += [Obstacle('Papelera', x, z, BIN_R + 0.02, BIN_R + 0.02, True) for x, z in data['bins']]
    x, z, h = data['tree'][:3]
    result.append(Obstacle('Árbol', x, z, h * 0.27, 0.44))
    return result
