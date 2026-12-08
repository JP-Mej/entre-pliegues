"Construye el museo de materiales y sus puertas de cartulina."
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin
import numpy as np
import geometria.geometry as geo
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from escenario.door_hints import door_open_angle, door_proximity
from geometria.math3d import rotate as R, scale as S, translate as T
from escenario.edificios.paper_house import _mesh
from escenario.objetos.paper_letters import letters
from salas.scene_catalog import HOUSE_BY_SCENE
from escenario.village_layout import MUSEUM
X, FRONT = (MUSEUM['x'], MUSEUM['front_z'])
HALF, DEPTH, HEIGHT = (MUSEUM['width'] / 2, MUSEUM['depth'], MUSEUM['height'])
TRIGGER = HOUSE_BY_SCENE['museum'].position
STEP_H, TREAD, SIDE = (0.2, 0.36, 0.18)
STEPS = tuple(((HALF - k * SIDE, -k * TREAD, -DEPTH + k * SIDE, (k + 1) * STEP_H) for k in range(3)))
FLOOR = STEPS[-1][3]
FOOT = 0.06
COLUMNS_X = (-2.2, -1.4, -0.6, 0.6, 1.4, 2.2)
COLUMN_Z = -1.04
PLINTH = 0.21
SHAFT = (0.155, 0.135)
SHAFT_Y = (FLOOR + 0.13, 2.58)
ARCHITRAVE, FRIEZE, CORNICE = ((2.75, 2.9), (2.9, 3.26), (3.26, 3.36))
ENT_HALF, ENT_FRONT = (2.5, -0.8)
CORNICE_HALF, CORNICE_FRONT = (2.62, -0.7)
BACK = -DEPTH + 2 * SIDE + 0.02
APEX = HEIGHT - 0.1
ROOF_T = 0.08
CELLA_HALF, CELLA_FRONT, CELLA_BACK = (2.12, -1.86, -3.4)
DOOR_W, DOOR_H = (1.0, 1.62)
PAD_Z = 0.55
IVORY = (0.95, 0.91, 0.82)
WALL = (0.93, 0.88, 0.78)
COLUMN = (0.97, 0.94, 0.87)
SEAM = (0.84, 0.79, 0.68)
KRAFT = ((0.7, 0.53, 0.34), (0.76, 0.6, 0.4))
TREAD_PAPER = (0.94, 0.89, 0.77)
FRIEZE_TEAL = (0.14, 0.34, 0.37)
GOLD = (1.0, 0.76, 0.33)
ROOF = ((0.45, 0.57, 0.6), (0.4, 0.51, 0.54))
DOOR_TEAL = (0.13, 0.31, 0.34)
DARK = (0.17, 0.11, 0.065)
GLOW = (0.96, 0.65, 0.28)
CREAM = (0.97, 0.9, 0.71)
POSTERS = (((0.86, 0.36, 0.27), (0.97, 0.9, 0.71)), ((0.16, 0.5, 0.52), (0.98, 0.8, 0.36)))
CUBE = geo.cube()
DISK = pg.ellipse()

def footprint():
    """Obstáculo del edificio para collisions.py: (nombre, x, z, medio ancho, medio fondo). Va desde la fila de
    columnas hasta el fondo de la escalinata; los peldaños delanteros y la puerta del catálogo quedan libres."""
    front = FRONT + COLUMN_Z + PLINTH
    back = FRONT - DEPTH
    return [('Museo de materiales', X, (front + back) / 2, HALF, (front - back) / 2)]

def step_ground(x, z):
    """Altura caminable (world.ground) sobre la escalinata, o None fuera de ella."""
    lx, lz = (x - X, z - FRONT)
    for half, front, back, top in reversed(STEPS):
        if abs(lx) <= half:
            if back <= lz <= front:
                return top + FOOT

def _root(opening):
    """Bisagra del libro en el borde delantero del primer peldaño, como las casas."""
    return T(X, 0.0, FRONT) @ R(-(1 - opening) * pi * 0.49, 'x')

def build(world, opening, t=0.0):
    """Museo del pueblo: se hornea una vez y se dibuja con la bisagra del libro."""
    root = _root(opening)
    world._group = 'museo exterior'
    for name, color, props in _assemble(world):
        world.add(name, root, color, **props)

def doors(world, player, opening, leaf=None):
    "Hojas de la puerta (entornadas, se abren un poco más al acercarse) y estela de entrada. Cada cuadro."
    root = _root(opening)
    world._group = 'museo exterior'
    near = door_proximity(player, *TRIGGER)
    moving = leaf is not None and leaf[0] == 'museum'
    angle = leaf[1] if moving else door_open_angle(player, *TRIGGER, opening)
    if opening > 0.998 and (not moving) and (not near):
        cache = world.__dict__.get('_museum_leaves')
        if cache is None:
            world._museum_leaves = (cache := _leaf_items(world, root, angle))
        world.items.extend(cache)
    else:
        world.items.extend(_leaf_items(world, root, angle))

def _leaf_items(world, root, angle):
    """Las dos hojas con su tirador; bisagra en el marco, se abren hacia adentro de la cella."""
    first = len(world.items)
    for side in (-1, 1):
        hinge = root @ T(side * DOOR_W / 2, FLOOR, CELLA_FRONT) @ R(-side * angle, 'y')
        leaf, knob = _leaf_meshes(world, side)
        world.add(leaf, hinge, DOOR_TEAL, material=1)
        world.add(knob, hinge, GOLD, material=4)
    items = world.items[first:]
    del world.items[first:]
    return items

class _Parts:
    """Piezas en coordenadas locales agrupadas por color y propiedades, para hornearlas en pocas mallas."""

    def __init__(self, seed=17):
        self.groups = {}
        self.rng = np.random.default_rng(seed)

    def add(self, data, m, color, **props):
        props.setdefault('material', 1)
        key = (tuple((round(float(c), 4) for c in color)), tuple(sorted(props.items())))
        self.groups.setdefault(key, []).append((data, np.asarray(m, np.float32)))

    def box(self, m, size, color, **props):
        self.add(CUBE, m @ S(*size), color, **props)

def _assemble(world):
    """Hornea el museo (una vez por mundo) en una malla por color y propiedades."""
    cache = getattr(world, '_paper_museum', None)
    if cache is None:
        p = _Parts()
        _steps(p)
        _columns(p)
        _cella(p)
        _entablature(p)
        _pediment_and_roof(p)
        cache = []
        for i, ((color, props), pieces) in enumerate(p.groups.items()):
            name = _mesh(world, f'paper_museum_{i}', pg.bake(pieces))
            cache.append((name, color, dict(props)))
        world._paper_museum = cache
    return cache

def _flat(y):
    """Lámina del kit (plano XY, normal +Z) tendida a la altura y: x -> x, y -> -z, normal -> +y."""
    return T(0, y, 0) @ R(-pi / 2, 'x')

def _rect(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

def _steps(p):
    """Escalinata de cartón en capas: cada peldaño son tres cartulinas apiladas, cortadas a mano (apenas
    desparejas), dos de cartón kraft y la de arriba de papel claro. Pestañas de pegado alrededor de la base."""
    layer = STEP_H / 3
    for k, (half, front, back, top) in enumerate(STEPS):
        for j in range(3):
            d = p.rng.uniform(-0.008, 0.008, 4)
            outline = _rect(-half + d[0], half + d[1], -front + d[2], -back + d[3])
            y = top - STEP_H + (j + 0.5) * layer
            color = TREAD_PAPER if j == 2 else KRAFT[(k + j) % 2]
            p.add(kit.sheet(outline, layer - 0.002), _flat(y), color, material=1 if j == 2 else 2)
    tab = kit.glue_tab(0.3, 0.12, 0.08)
    half, front, back, _ = STEPS[0]
    for x in np.linspace(-half + 0.4, half - 0.4, 7):
        p.add(tab, T(float(x), 0.012, back) @ R(pi, 'y') @ R(pi / 2, 'x'), KRAFT[1], cast=False)
    for side in (-1, 1):
        for z in np.linspace(back + 0.5, front - 0.6, 5):
            p.add(tab, T(side * half, 0.012, float(z)) @ R(side * pi / 2, 'y') @ R(pi / 2, 'x'), KRAFT[1], cast=False)

@lru_cache(maxsize=None)
def _prism(sides, r0, r1, h):
    """Tronco de cono de `sides` caras planas (base en y = 0, tapa en y = h), con tapas; UV propia por cara."""
    verts, idx = ([], [])
    ring = [(cos(k * 2 * pi / sides), sin(k * 2 * pi / sides)) for k in range(sides + 1)]
    for (ax, az), (bx, bz) in zip(ring, ring[1:]):
        pts = [(ax * r0, 0, az * r0), (bx * r0, 0, bz * r0), (bx * r1, h, bz * r1), (ax * r1, h, az * r1)]
        n = np.cross(np.subtract(pts[2], pts[0]), np.subtract(pts[1], pts[0]))
        mid = np.array(((ax + bx) / 2, 0, (az + bz) / 2))
        n = n / np.linalg.norm(n) * (1 if n @ mid > 0 else -1)
        s = len(verts)
        verts += [(*q, *n, *uv) for q, uv in zip(pts, ((0, 0), (1, 0), (1, 1), (0, 1)))]
        idx += [s + i for tri in kit._facing(pts, n) for i in tri]
        for y, r, normal in ((h, r1, (0, 1, 0)), (0.0, r0, (0, -1, 0))):
            cap = [(0, y, 0), (ax * r, y, az * r), (bx * r, y, bz * r)]
            s = len(verts)
            verts += [(*q, *normal, 0.5 + q[0] / r / 2, 0.5 + q[2] / r / 2) for q in cap]
            idx += [s + i for tri in kit._facing(cap, normal) for i in tri]
        continue
    return (np.array(verts, np.float32), np.array(idx, np.uint32))

@lru_cache(maxsize=None)
def _ring(major, minor):
    return geo.torus(major, minor, 24, 8)

def _columns(p):
    """Seis columnas de papel enrollado: basa (plinto y toro), fuste con la costura del papel en espiral, collarino,
    equino y ábaco de cartulina."""
    h = SHAFT_Y[1] - SHAFT_Y[0]
    shaft = _prism(16, SHAFT[0], SHAFT[1], round(h, 3))
    turns, segments = (2.75, 34)
    for x in COLUMNS_X:
        base = T(x, 0, COLUMN_Z)
        p.box(base @ T(0, FLOOR + 0.03, 0), (2 * PLINTH, 0.06, 2 * PLINTH), IVORY, material=1)
        p.add(_ring(0.172, 0.036), base @ T(0, FLOOR + 0.095, 0), COLUMN, material=1)
        p.add(shaft, base @ T(0, SHAFT_Y[0], 0), COLUMN, material=1, inspect=True)
        phase = p.rng.uniform(0, 2 * pi)
        points = []
        for k in range(segments + 1):
            u = k / segments
            a = phase + u * turns * 2 * pi
            r = SHAFT[0] + (SHAFT[1] - SHAFT[0]) * u + 0.003
            points.append(np.array((r * cos(a), SHAFT_Y[0] + 0.05 + u * (h - 0.1), r * sin(a))))
        for a, b in zip(points, points[1:]):
            mid, d = ((a + b) / 2, b - a)
            out = np.array((mid[0], 0.0, mid[2]))
            out /= np.linalg.norm(out)
            frame = np.eye(4, dtype=np.float32)
            frame[:3, 0] = d / np.linalg.norm(d)
            frame[:3, 2] = out
            frame[:3, 1] = np.cross(frame[:3, 2], frame[:3, 0])
            frame[:3, 3] = mid
            p.box(base @ frame, (float(np.linalg.norm(d)) + 0.004, 0.022, 0.008), SEAM, material=1)
            continue
        p.add(_ring(0.148, 0.026), base @ T(0, SHAFT_Y[1], 0), COLUMN, material=1)
        p.add(_prism(16, 0.15, 0.215, 0.08), base @ T(0, SHAFT_Y[1] + 0.02, 0), COLUMN, material=1)
        p.box(base @ T(0, ARCHITRAVE[0] - 0.035, 0), (0.46, 0.07, 0.46), IVORY, material=1)
        continue

def _cella(p):
    """Cella de cartulina: frente con la puerta recortada, costados y fondo; marco, dintel y montante de la
    puerta, dos carteles de exposición y la luz cálida que se ve por la puerta entornada."""
    h = ARCHITRAVE[0] - FLOOR
    opening = (-DOOR_W / 2, DOOR_W / 2, 0.0, DOOR_H)
    p.add(kit.wall(2 * CELLA_HALF, h, [opening], 0.08), T(0, FLOOR, CELLA_FRONT), WALL, inspect=True)
    depth = CELLA_FRONT - CELLA_BACK
    for side in (-1, 1):
        p.add(kit.wall(depth, h, [], 0.08), T(side * CELLA_HALF, FLOOR, (CELLA_FRONT + CELLA_BACK) / 2) @ R(side * pi / 2, 'y'), WALL)
        p.box(T(side * (CELLA_HALF - 0.02), FLOOR + h / 2, CELLA_FRONT + 0.05), (0.2, h, 0.06), IVORY)
        p.box(T(side * (CELLA_HALF + 0.05), FLOOR + h / 2, CELLA_BACK + 0.1), (0.06, h, 0.2), IVORY)
        continue
    p.add(kit.wall(2 * CELLA_HALF, h, [], 0.08), T(0, FLOOR, CELLA_BACK) @ R(pi, 'y'), WALL)
    z = CELLA_FRONT + 0.06
    for side in (-1, 1):
        p.box(T(side * (DOOR_W / 2 + 0.06), FLOOR + DOOR_H / 2, z), (0.12, DOOR_H, 0.05), IVORY)
    p.box(T(0, FLOOR + DOOR_H + 0.07, z), (DOOR_W + 0.36, 0.14, 0.07), IVORY)
    p.box(T(0, FLOOR + DOOR_H + 0.16, z + 0.02), (DOOR_W + 0.48, 0.045, 0.11), GOLD, material=7)
    fan = kit.sheet([(0.3 * cos(a), 0.3 * sin(a)) for a in np.linspace(0, pi, 13)], 0.03)
    p.add(fan, T(0, FLOOR + DOOR_H + 0.19, z - 0.01), GOLD, material=7)
    p.add(kit.sheet([(0.23 * cos(a), 0.23 * sin(a)) for a in np.linspace(0, pi, 13)], 0.03), T(0, FLOOR + DOOR_H + 0.19, z + 0.005), (0.24, 0.56, 0.63), material=3, emit=0.25, cast=False)
    p.add(kit.sheet(_rect(-0.75, 0.75, 0, DOOR_H + 0.2), 0.02), T(0, FLOOR, CELLA_FRONT - 0.9), DARK, cast=False)
    p.add(kit.sheet(_rect(-0.5, 0.5, 0.1, DOOR_H - 0.05), 0.02), T(0, FLOOR, CELLA_FRONT - 0.86), GLOW, emit=0.9, cast=False)
    for side, (card, ink) in zip((-1, 1), POSTERS):
        m = T(side * 1.0, FLOOR + 0.55, CELLA_FRONT + 0.045)
        p.add(kit.sheet(_rect(-0.27, 0.27, 0, 0.82), 0.02), m, KRAFT[0])
        p.add(kit.sheet(_rect(-0.23, 0.23, 0.04, 0.78), 0.02), m @ T(0, 0, 0.015), card)
        p.add(DISK, m @ T(0, 0.52, 0.03) @ S(0.13, 0.13, 0.4), ink)
        for k, w in enumerate((0.3, 0.22, 0.26)):
            p.box(m @ T(0, 0.24 - k * 0.065, 0.032), (w, 0.025, 0.008), ink)
        continue

def _entablature(p):
    """Arquitrabe, friso con MUSEO en letras doradas y cornisa con dentículos; rodea el edificio."""
    depth = ENT_FRONT - BACK
    p.box(T(0, sum(ARCHITRAVE) / 2, ENT_FRONT - depth / 2), (2 * ENT_HALF, ARCHITRAVE[1] - ARCHITRAVE[0], depth), IVORY, material=1)
    p.box(T(0, ARCHITRAVE[1] - 0.012, ENT_FRONT + 0.012), (2 * ENT_HALF, 0.024, 0.024), GOLD, material=7)
    p.box(T(0, sum(FRIEZE) / 2, ENT_FRONT - 0.02 - (depth - 0.04) / 2), (2 * ENT_HALF - 0.04, FRIEZE[1] - FRIEZE[0], depth - 0.04), FRIEZE_TEAL, material=1)
    letters(p.add, 'MUSEO', T(0, FRIEZE[0] + 0.045, ENT_FRONT - 0.02 + 0.016), 0.24, GOLD, material=7)
    cdepth = CORNICE_FRONT - BACK + 0.08
    p.box(T(0, sum(CORNICE) / 2, CORNICE_FRONT - cdepth / 2), (2 * CORNICE_HALF, CORNICE[1] - CORNICE[0], cdepth), IVORY, material=1)
    for x in np.arange(-ENT_HALF + 0.07, ENT_HALF - 0.05, 0.14):
        p.box(T(float(x), CORNICE[0] - 0.03, CORNICE_FRONT - 0.05), (0.06, 0.06, 0.06), IVORY, material=1)
    for side in (-1, 1):
        for z in np.arange(CORNICE_FRONT - 0.2, BACK + 0.1, -0.14):
            p.box(T(side * (ENT_HALF + 0.05), CORNICE[0] - 0.03, float(z)), (0.06, 0.06, 0.06), IVORY, material=1)

def _pediment_and_roof(p):
    """Frontón con tímpano, festón bajo los faldones y libro abierto dorado; tejado de dos aguas con juntas."""
    eave = CORNICE[1]
    rise = APEX - eave
    slope = atan2(rise, CORNICE_HALF)
    length = hypot(CORNICE_HALF, rise)
    tympanum = kit.sheet([(-(ENT_HALF - 0.04), 0), (ENT_HALF - 0.04, 0), (0, APEX - eave - 0.03)], 0.05)
    p.add(tympanum, T(0, eave, ENT_FRONT), IVORY, inspect=True)
    p.add(tympanum, T(0, eave, BACK + 0.03) @ R(pi, 'y'), IVORY)
    depth = CORNICE_FRONT + 0.04 - BACK + 0.1
    zc = CORNICE_FRONT + 0.04 - depth / 2
    seams = np.arange(CORNICE_FRONT - 0.3, BACK, -0.38)
    for side in (-1, 1):
        under = np.array((side * CORNICE_HALF / 2, eave + rise / 2))
        normal = np.array((side * sin(slope), cos(slope)))
        center = under + normal * ROOF_T / 2
        slab = T(float(center[0]), float(center[1]), zc) @ R(-side * slope, 'z')
        p.box(slab, (length + 0.02, ROOF_T, depth), ROOF[0], material=2)
        for z in seams:
            p.box(slab @ T(0, ROOF_T / 2 + 0.014, float(z) - zc), (length - 0.05, 0.028, 0.03), ROOF[1], material=2)
        p.box(slab @ T(0, 0, CORNICE_FRONT + 0.04 - zc + 0.015), (length + 0.03, ROOF_T + 0.03, 0.05), IVORY)
        strip = kit.scalloped_strip(round(length - 0.06, 3), 0.05, 15, 0.065, 0.015)
        hang = T(float(under[0]), float(under[1]), ENT_FRONT + 0.045) @ R(-side * slope, 'z') @ T(0, -0.055, 0)
        p.add(strip, hang, GOLD, material=7)
        continue
    for side in (-1, 1):
        cap = T(0, APEX + ROOF_T + 0.012, zc) @ R(-side * slope, 'z') @ T(side * 0.12, 0, 0)
        p.box(cap, (0.26, 0.03, depth + 0.06), ROOF[1], material=2)
    book = T(0, eave + 0.2, ENT_FRONT + 0.035)
    for side in (-1, 1):
        page = [(0, 0), (side * 0.36, 0.06), (side * 0.36, 0.32), (0, 0.26)]
        p.add(kit.sheet(page if side > 0 else page[::-1], 0.02), book, GOLD, material=7)
        for k in range(3):
            y = 0.11 + k * 0.055
            p.box(book @ T(side * 0.19, y + 0.02, 0.016) @ R(side * 0.17, 'z'), (0.22, 0.012, 0.006), (0.55, 0.38, 0.16))
    p.box(book @ T(0, 0.13, 0.014), (0.03, 0.27, 0.012), (0.7, 0.25, 0.2))

def _leaf_meshes(world, side):
    """Hoja de la puerta (cartulina con dos tableros en relieve) y su tirador, en el sistema de la bisagra: la hoja
    va de la bisagra hacia el centro de la puerta (-side en x)."""
    names = (f'museum_leaf_{side}', f'museum_knob_{side}')
    if names[0] not in world.meshes:
        w = DOOR_W / 2 - 0.01
        cx = -side * (w / 2 + 0.005)
        parts = [(CUBE, T(cx, DOOR_H / 2, -0.02) @ S(w, DOOR_H - 0.01, 0.035))]
        for y0, y1 in ((0.12, 0.72), (0.86, 1.5)):
            parts.append((CUBE, T(cx, (y0 + y1) / 2, 0.002) @ S(w - 0.14, y1 - y0, 0.012)))
        _mesh(world, names[0], pg.bake(parts))
        knob = [(CUBE, T(-side * (w - 0.07), 0.82, 0.02) @ S(0.05, 0.05, 0.05)), (CUBE, T(-side * (w - 0.07), 0.82, 0.002) @ S(0.03, 0.16, 0.012))]
        _mesh(world, names[1], pg.bake(knob))
    return names
