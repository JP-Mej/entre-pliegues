"Construye los interiores de las casas de espejos, sólidos y jardín con piezas de cartulina."
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin
import numpy as np
import geometria.geometry as geo
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from geometria.math3d import bezier, rotate as R, scale as S, translate as T
from salas.room_settings import CEILING_BOTTOM
IN = 7.94
FLOOR_TOP = 0.0975
FLAT = R(-pi / 2, 'x')
DOOR_HALF = 1.85
BEAM_Z = (-7.65, -3.8, 0.0, 3.8, 7.65)
ROOM_POINTS = ((-5.6, 4.6, 5), (5.6, 4.6, 5), (0, 5, -5))
CUBE = geo.cube()
INK = (0.2, 0.18, 0.17)
CREAM = (0.97, 0.92, 0.8)
GOLD = (0.85, 0.58, 0.23)
SILVER = (0.91, 0.93, 0.96)
CHALK = (0.92, 0.93, 0.87)
GLOW = (0.99, 0.91, 0.72)

@lru_cache(maxsize=None)
def _card():
    """Cartulina unitaria (x, y en [-.5, .5], grosor 1 en z) con los cantos del corte."""
    return kit.extrude(kit._rect_tris(-0.5, 0.5, -0.5, 0.5), [[(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]], 1.0)

@lru_cache(maxsize=None)
def _sil(points):
    """Silueta recortada de grosor 1 (se escala en z)."""
    return kit.silhouette(list(points), 1.0)

@lru_cache(maxsize=None)
def _circle(n=20):
    return kit.sheet([(cos(k * 2 * pi / n), sin(k * 2 * pi / n)) for k in range(n)], 1.0)

@lru_cache(maxsize=None)
def _ring(major, minor):
    return geo.torus(major, minor, 28, 6)

@lru_cache(maxsize=None)
def _ball():
    return geo.sphere(18, 12)

@lru_cache(maxsize=None)
def _frustum(sides, r0, r1, h, caps=True, phase=0.0):
    """Tronco de cono (o pirámide si r1 = 0) de `sides` caras planas, base en y = 0; tapas opcionales."""
    verts, idx = ([], [])
    ring = [(cos(phase + k * 2 * pi / sides), sin(phase + k * 2 * pi / sides)) for k in range(sides + 1)]

    def face(pts, normal, uvs):
        s = len(verts)
        verts.extend(((*q, *normal, *uv) for q, uv in zip(pts, uvs)))
        idx.extend((s + i for tri in kit._facing(pts, normal) for i in tri))
    for (ax, az), (bx, bz) in zip(ring, ring[1:]):
        if r1 > 1e-06:
            pts = [(ax * r0, 0, az * r0), (bx * r0, 0, bz * r0), (bx * r1, h, bz * r1), (ax * r1, h, az * r1)]
            uvs = ((0, 0), (1, 0), (1, 1), (0, 1))
        else:
            pts = [(ax * r0, 0, az * r0), (bx * r0, 0, bz * r0), (0, h, 0)]
            uvs = ((0, 0), (1, 0), (0.5, 1))
        n = np.cross(np.subtract(pts[2], pts[0]), np.subtract(pts[1], pts[0]))
        mid = np.array(((ax + bx) / 2, 0, (az + bz) / 2))
        n = n / np.linalg.norm(n) * (1 if n @ mid > 0 else -1)
        face(pts, n, uvs)
        if caps:
            for y, r, normal in ((h, r1, (0, 1, 0)), (0.0, r0, (0, -1, 0))):
                if r > 1e-06:
                    cap = [(0, y, 0), (ax * r, y, az * r), (bx * r, y, bz * r)]
                    face(cap, normal, [(0.5 + q[0] / r / 2, 0.5 + q[2] / r / 2) for q in cap])
        continue
    return (np.array(verts, np.float32), np.array(idx, np.uint32))

@lru_cache(maxsize=None)
def _valance(length, height, scallops, depth, pointed=False):
    return kit.scalloped_strip(length, height, scallops, depth, 1.0, pointed=pointed)

@lru_cache(maxsize=None)
def _leaf():
    return pg.leaf()

def _diamond():
    return ((0, -0.5), (0.5, 0), (0, 0.5), (-0.5, 0))

def _sparkle(k=0.28):
    pts = []
    for i in range(8):
        r = 0.5 if i % 2 == 0 else 0.5 * k
        a = pi / 2 + i * pi / 4
        pts.append((r * cos(a), r * sin(a)))
    return tuple(pts)

class _Parts:
    """Piezas de una sala agrupadas por grupo de auditoría, color y propiedades, para hornearlas en pocas mallas."""

    def __init__(self, seed=5):
        self.groups = {}
        self.group = 'recinto'
        self.rng = np.random.default_rng(seed)

    def add(self, data, m, color, **props):
        props.setdefault('material', 1)
        key = (self.group, tuple((round(float(c), 4) for c in color)), tuple(sorted(props.items())))
        self.groups.setdefault(key, []).append((data, np.asarray(m, np.float32)))

    def box(self, p, size, color, **props):
        self.add(CUBE, T(*p) @ S(*size), color, **props)

    def boxm(self, m, size, color, **props):
        self.add(CUBE, m @ S(*size), color, **props)

    def card(self, m, w, h, t, color, **props):
        self.add(_card(), m @ S(w, h, t), color, **props)

    def flat(self, x, top, z, w, d, t, color, angle=0.0, **props):
        """Lámina acostada de w (x) por d (z) con la cara de arriba en `top`."""
        self.card(T(x, top - t / 2, z) @ R(angle) @ FLAT, w, d, t, color, **props)

    def flat_mesh(self, data, x, top, z, sx, sz, t, color, angle=0.0, **props):
        self.add(data, T(x, top - t / 2, z) @ R(angle) @ FLAT @ S(sx, sz, t), color, **props)

    def stroke(self, m, a, b, width, t, color, **props):
        """Tira recta de a a b (coordenadas 2D del marco `m`), con los extremos un poco solapados."""
        a, b = (np.asarray(a, float), np.asarray(b, float))
        length = float(np.linalg.norm(b - a))
        if length < 1e-06:
            return
        mid = (a + b) / 2
        self.card(m @ T(mid[0], mid[1], 0) @ R(atan2(b[1] - a[1], b[0] - a[0]), 'z'), length + width * 0.6, width, t, color, **props)

    def polyline(self, m, points, width, t, color, closed=False, **props):
        points = list(points) + ([points[0]] if closed else [])
        for a, b in zip(points, points[1:]):
            self.stroke(m, a, b, width, t, color, **props)

def _wall(wall, s, y, d=0.0):
    """Marco sobre la cara interior de una pared: x a lo largo, y hacia arriba, z hacia dentro de la sala.
    `s` es la coordenada del mundo a lo largo de la pared (x en el fondo y el frente, z en los costados)."""
    if wall == 'back':
        return T(s, y, -IN + d)
    if wall == 'front':
        return T(s, y, IN - d) @ R(pi, 'y')
    if wall == 'left':
        return T(-IN + d, y, s) @ R(pi / 2, 'y')
    return T(IN - d, y, s) @ R(-pi / 2, 'y')

def _plate(p, wall, s, y0, y1, w, t, color, d=0.0, **props):
    """Cartulina pegada a la pared: ancho w centrado en s, de y0 a y1, cara trasera a `d` de la pared."""
    p.card(_wall(wall, s, (y0 + y1) / 2, d + t / 2), w, y1 - y0, t, color, **props)
SPANS = (('back', -IN, IN), ('left', -IN, IN), ('right', -IN, IN), ('front', -IN, -DOOR_HALF), ('front', DOOR_HALF, IN))
TOP_SPANS = (('back', -IN, IN), ('left', -IN, IN), ('right', -IN, IN), ('front', -IN, IN))

def _free(wall, s0, s1, y0, y1, holes):
    """Tramos de [s0, s1] libres de los huecos (wall, a, b, ya, yb) en la franja [y0, y1]."""
    free = [(s0, s1)]
    for w, a, b, ya, yb in holes:
        if w != wall or yb <= y0 or ya >= y1:
            continue
        free = [part for f0, f1 in free for part in ((f0, min(f1, a)), (max(f0, b), f1)) if part[1] - part[0] > 0.05]
    return free

def _inside(wall, s, y, holes, margin=0.0):
    return any((w == wall and a - margin < s < b + margin and (ya - margin < y < yb + margin) for w, a, b, ya, yb in holes))

def _shell(world, p, pal, holes=()):
    """Techo, piso de base, paredes con zócalo, moldura y festón, vigas, puerta con marco y felpudo con flechas."""
    world.box((0, CEILING_BOTTOM + 0.15, 0), (16.5, 0.3, 16.5), pal['ceiling'], material=1, ceiling=True)
    p.box((0, -0.18, 0), (16.5, 0.5, 16.5), pal['subfloor'], material=2)
    wall = pal['wall']
    for x in (-8.05, 8.05):
        p.box((x, 3.3, 0), (0.22, 6.6, 16.2), wall, material=1)
    p.box((0, 3.3, -8.05), (16.3, 6.6, 0.22), wall, material=1)
    for x in (-4.85, 4.85):
        p.box((x, 3.3, 8.05), (6.5, 6.6, 0.22), wall, material=1)
    p.box((0, 5.55, 8.05), (3.2, 2.1, 0.22), wall, material=1)
    for z in BEAM_Z:
        p.box((0, 6.4, z), (16.1, 0.24, 0.18), pal['beam'], material=6)
    for x in (-7.65, 7.65):
        p.box((x, 6.4, 0), (0.18, 0.24, 16.1), pal['beam'], material=6)
    H = pal['wainscot']
    for name, s0, s1 in SPANS:
        for a, b in _free(name, s0, s1, 0.1, H + 0.1, holes):
            c, w = ((a + b) / 2, b - a)
            _plate(p, name, c, 0.1, H, w, 0.04, pal['wainscot_color'], material=pal.get('wainscot_material', 1))
            _plate(p, name, c, 0.1, 0.26, w, 0.07, pal['baseboard'], material=6)
            _plate(p, name, c, H, H + 0.09, w, 0.08, pal['rail'], material=pal.get('rail_material', 7))
            if H > 0.8:
                n = max(1, int(round(w / 1.6)))
                step = w / n
                for k in range(n):
                    cx = a + (k + 0.5) * step
                    m = _wall(name, cx, 0, 0.05)
                    pw, y0, y1 = (step - 0.34, 0.42, H - 0.16)
                    if pw < 0.3:
                        continue
                    p.polyline(m, [(-pw / 2, y0), (pw / 2, y0), (pw / 2, y1), (-pw / 2, y1)], 0.05, 0.02, pal['molding'], closed=True)
            continue
        continue
    for name, s0, s1 in TOP_SPANS:
        for a, b in _free(name, s0, s1, 5.6, 6.5, holes):
            c, w = ((a + b) / 2, b - a)
            _plate(p, name, c, 5.62, 5.71, w, 0.06, pal['picture_rail'], material=7)
            _plate(p, name, c, 6.02, 6.55, w, 0.06, pal['cornice'], material=1)
            scallops = max(2, int(round(w / pal.get('scallop', 0.55))))
            strip = _valance(round(w, 3), 0.14, scallops, 0.11, pal.get('pointed', False))
            p.add(strip, _wall(name, c, 5.92, 0.07) @ S(1, 1, 0.02), pal['valance'], material=pal.get('valance_material', 1))
            continue
        continue
    _door(world, p, pal)
from animaciones.door_animation import ROOM_HINGE as LEAF_HINGE

def _door_leaf(world, pal):
    "la hoja de siempre (cuarterones y pomo) aparte del lote de la sala, en el sistema de su bisagra, para que gire hacia afuera de la sala al entrar y al salir (door_animation.Leaf)."
    leaf = _Parts(seed=0)
    local = np.linalg.inv(LEAF_HINGE)
    leaf.boxm(local @ T(0, 2.1, 8.13), (3.0, 4.1, 0.16), (0.43, 0.23, 0.13), material=6)
    for x in (-0.7, 0.7):
        for y0, y1 in ((0.45, 2.45), (2.75, 3.85)):
            leaf.card(local @ T(x, (y0 + y1) / 2, 8.035), 1.0, y1 - y0, 0.03, pal['door_panel'], material=6)
    leaf.add(_ball(), local @ T(1.28, 2.1, 7.97) @ S(0.075), GOLD, material=7)
    leaf.add(_circle(), local @ T(1.28, 2.1, 8.015) @ S(0.1, 0.18, 0.02), GOLD, material=7)
    parts = []
    if getattr(world, 'meshes', None) is not None:
        import animaciones.door_animation as door_animation
        import escenario.edificios.paper_house as paper_house
        for i, ((_, color, props), pieces) in enumerate(leaf.groups.items()):
            parts.append((paper_house._mesh(world, f'pi_door_leaf_{i}', pg.bake(pieces)), color, dict(props)))
        world.door_leaf = door_animation.Leaf(parts, LEAF_HINGE, -1.0, 'recinto')

def _door(world, p, pal):
    """Puerta de salida: la misma hoja, cuarterones, marco de cartón con frontón, pomo y felpudo con flechas."""
    _door_leaf(world, pal)
    for x in (-1.69, 1.69):
        p.box((x, 2.22, 7.95), (0.28, 4.44, 0.24), pal['door_frame'], material=1)
        p.box((x * 0.985, 2.22, 7.82), (0.08, 4.3, 0.04), pal['door_bead'], material=7)
    p.box((0, 4.52, 7.95), (3.66, 0.24, 0.24), pal['door_frame'], material=1)
    p.box((0, 4.36, 7.82), (3.2, 0.07, 0.04), pal['door_bead'], material=7)
    pediment = _sil(((-2.0, 0.0), (2.0, 0.0), (1.6, 0.22), (0.0, 0.78), (-1.6, 0.22)))
    p.add(pediment, T(0, 4.64, 7.86) @ R(pi, 'y') @ S(1, 1, 0.05), pal['door_frame'], material=1)
    p.add(_circle(), T(0, 5.0, 7.8) @ S(0.16, 0.16, 0.03), pal['door_bead'], material=7)
    p.flat(0, 0.108, 6.35, 1.7, 2.6, 0.012, pal['mat'], material=5)
    for x in (-0.78, 0.78):
        p.flat(x, 0.112, 6.35, 0.1, 2.6, 0.006, pal['mat_border'], material=5)
    chevron = _sil(((-0.42, 0.18), (0, -0.14), (0.42, 0.18), (0.42, 0.02), (0, -0.3), (-0.42, 0.02)))
    for z in (5.5, 6.3, 7.1):
        p.flat_mesh(chevron, 0, 0.118, z, 1, 1, 0.008, pal['chevron'], material=7)

def _floor_tiles(p, colors, size=2.0, gap=0.07, jitter=0.012, accent=None):
    """Losas de cartulina sueltas sobre el cartón (se ve la junta entre ellas)."""
    n = int(round(16 / size))
    for i in range(n):
        for j in range(n):
            x, z = (-8 + (i + 0.5) * size, -8 + (j + 0.5) * size)
            color = colors[(i + j) % len(colors)]
            ang = float(p.rng.uniform(-jitter, jitter))
            p.flat(x, FLOOR_TOP, z, size - gap, size - gap, 0.045, color, angle=ang, material=1)
    if accent:
        mesh = _sil(_diamond())
        for i in range(1, n):
            for j in range(1, n):
                p.flat_mesh(mesh, -8 + i * size, FLOOR_TOP + 0.004, -8 + j * size, 0.34, 0.34, 0.006, accent, angle=pi / 4, material=1)

def _floor_planks(p, colors, width=0.62, gap=0.035):
    """Tablas de cartulina a lo largo de z, de largos sueltos y juntas trabadas."""
    x = -8.0
    while x < 7.999999:
        w = min(width, 8.0 - x)
        z = -8.0 - float(p.rng.uniform(0, 2.2))
        while z < 8.0:
            length = float(p.rng.uniform(2.2, 4.4))
            z0, z1 = (max(z, -8.0), min(z + length, 8.0))
            if z1 - z0 > 0.2:
                color = colors[int(p.rng.integers(len(colors)))]
                p.flat(x + w / 2, FLOOR_TOP, (z0 + z1) / 2, w - gap, z1 - z0 - gap, 0.045, color, material=6)
            z += length
        x += w

def _motifs(p, holes, y0, y1, step, place, margin=0.25, spans=SPANS):
    """Papel tapiz recortado: un motivo cada `step` (filas trabadas) fuera de los huecos."""
    for name, s0, s1 in spans:
        row = 0
        y = y0
        while y <= y1:
            off = step / 2 if row % 2 else 0.0
            s = s0 + step * 0.5 + off
            while s < s1 - step * 0.3:
                if not _inside(name, s, y, holes, margin):
                    place(name, s, y, row)
                s += step
            y += step * 0.8
            row += 1

def _window(p, wall, s, y0, w, h, pal, style='curtains'):
    """Ventana con la luz de afuera: cielo y lomas de papel encendidos, marco, cruz, alféizar y cortinas."""
    m = _wall(wall, s, y0, 0.0)
    p.card(m @ T(0, h / 2, 0.01), w, h, 0.012, pal['sky'], material=0, emit=0.55)
    hills = [(-w / 2, 0), (w / 2, 0), (w / 2, h * 0.26)]
    hills += [(w / 2 - w * k / 12, h * (0.2 + 0.1 * sin(k * 0.9) + 0.05 * cos(k * 2.1))) for k in range(1, 12)]
    hills += [(-w / 2, h * 0.3)]
    p.add(_sil(tuple(((round(a, 3), round(b, 3)) for a, b in hills))), m @ T(0, 0, 0.025) @ S(1, 1, 0.01), pal['hills'], material=1, emit=0.3)
    p.add(_circle(), m @ T(-w * 0.2, h * 0.78, 0.022) @ S(w * 0.13, h * 0.05, 0.01), GLOW, material=1, emit=0.75)
    p.add(_circle(), m @ T(-w * 0.08, h * 0.81, 0.023) @ S(w * 0.09, h * 0.06, 0.01), GLOW, material=1, emit=0.75)
    fw = 0.14
    for side in (-1, 1):
        p.card(m @ T(side * (w / 2 + fw / 2), h / 2, 0.04), fw, h + 2 * fw, 0.08, pal['window_frame'], material=1)
    for y in (-fw / 2, h + fw / 2):
        p.card(m @ T(0, y, 0.04), w + 2 * fw, fw, 0.08, pal['window_frame'], material=1)
    p.card(m @ T(0, h / 2, 0.045), 0.06, h, 0.05, pal['window_frame'], material=1)
    p.card(m @ T(0, h * 0.55, 0.045), w, 0.06, 0.05, pal['window_frame'], material=1)
    p.card(m @ T(0, -fw - 0.03, 0.1), w + 0.5, 0.07, 0.2, pal['window_frame'], material=1)
    if style == 'shutters':
        for side in (-1, 1):
            sm = m @ T(side * (w / 2 + fw + w * 0.26), h / 2, 0.02)
            p.card(sm, w * 0.48, h + 0.1, 0.04, pal['shutter'], material=7)
            for k in range(-4, 5):
                p.card(sm @ T(0, k * h * 0.1, 0.025), w * 0.38, 0.035, 0.012, pal['shutter_slat'], material=7)
    else:
        curtain = _sil(((-0.3, 0.0), (0.06, 0.0), (0.0, 0.42), (0.16, 1.0), (-0.34, 1.0), (-0.22, 0.42)))
        for side in (-1, 1):
            cm = m @ T(side * (w / 2 + fw + 0.02), -0.05, 0.12) @ S(side, 1, 1)
            p.add(curtain, cm @ S(1.2, h + 0.42, 0.015), pal['curtain'], material=1)
            p.card(cm @ T(-0.1, (h + 0.42) * 0.42, 0.01), 0.3, 0.06, 0.02, pal['curtain_tie'], material=1)
        if style != 'awning':
            strip = _valance(round(w + 0.9, 3), 0.16, 7, 0.1)
            p.add(strip, m @ T(0, h + fw + 0.02, 0.16) @ S(1, 1, 0.02), pal['pelmet'], material=1)
    if style == 'flowers':
        box = m @ T(0, -fw + 0.1, 0.12)
        p.card(box, w * 0.8, 0.2, 0.14, pal['flower_box'], material=6)
        for k, fx in enumerate(np.linspace(-w * 0.34, w * 0.34, 6)):
            p.add(_circle(), box @ T(fx, 0.19 + 0.05 * (k % 2), 0.02) @ S(0.07, 0.07, 0.015), pal['flowers'][k % len(pal['flowers'])], material=1)
            p.add(_circle(), box @ T(fx + 0.06, 0.1, 0.03) @ R(0.5, 'z') @ S(0.07, 0.035, 0.015), pal['leaf'], material=1)
    elif style == 'awning':
        stripes = 8
        for k in range(stripes):
            sx = -(w + 0.5) / 2 + (k + 0.5) * (w + 0.5) / stripes
            p.card(m @ T(0, h + fw + 0.42, 0.02) @ R(2.3, 'x') @ T(sx, 0.25, 0), (w + 0.5) / stripes, 0.5, 0.02, pal['pelmet'] if k % 2 == 0 else CREAM, material=1)
        edge = _valance(round(w + 0.5, 3), 0.06, stripes, 0.07)
        p.add(edge, m @ T(0, h + fw + 0.42 - 0.333 - 0.06, 0.393) @ S(1, 1, 0.02), pal['pelmet'], material=1)

def _commit(world, prefix, p):
    """Hornea cada grupo de piezas en una malla (una vez por sala) y la agrega con su grupo de auditoría."""
    import escenario.edificios.paper_house as paper_house
    meshes = getattr(world, 'meshes', None)
    eye = np.eye(4, dtype=np.float32)
    for i, ((group, color, props), pieces) in enumerate(p.groups.items()):
        name = f'{prefix}_{i}'
        if meshes is not None:
            paper_house._mesh(world, name, pg.bake(pieces))
        world._group = group
        world.add(name, eye, color, **dict(props))
    world._group = 'recinto'
M_WALL = (0.075, 0.24, 0.27)
M_TEAL = (0.38, 0.7, 0.72)
M_WOOD = (0.55, 0.36, 0.22)
M_IVORY = (0.85, 0.79, 0.65)
M_PATTERN = (0.15, 0.38, 0.4)
M_RUG = (0.66, 0.26, 0.21)
MIRRORS_PAL = dict(ceiling=M_IVORY, subfloor=(0.36, 0.27, 0.18), wall=M_WALL, beam=M_WOOD, wainscot=0.55, wainscot_color=M_WOOD, wainscot_material=6, baseboard=(0.43, 0.23, 0.13), rail=GOLD, molding=GOLD, picture_rail=GOLD, cornice=M_IVORY, valance=SILVER, valance_material=4, scallop=0.7, door_panel=M_WOOD, door_frame=M_IVORY, door_bead=GOLD, mat=M_RUG, mat_border=CREAM, chevron=GOLD, sky=(0.72, 0.87, 0.93), hills=(0.5, 0.7, 0.45), window_frame=M_IVORY, curtain=CREAM, curtain_tie=M_TEAL, pelmet=SILVER, flower_box=M_WOOD, leaf=(0.35, 0.62, 0.32), flowers=((0.98, 0.8, 0.3), M_RUG, CREAM))

def _mirror_frame(p, mirror):
    """Marco tallado de cartón alrededor del espejo: capa de madera con borde festoneado, capa dorada, filete
    marfil, rosetas de aluminio y crestería de rayos. El plano reflectante (centro, normal, tamaño) no cambia."""
    W, H = mirror.size
    model = np.asarray(mirror.model, np.float32)
    basis = np.eye(4, dtype=np.float32)
    basis[:3, :3] = model[:3, :3] / np.linalg.norm(model[:3, :3], axis=0)
    F = T(*mirror.center) @ basis
    p.card(F @ T(0, 0, -0.07), W, H, 0.08, (0.1, 0.24, 0.27), material=2)
    for b, z0, t, color, mat in ((0.4, -0.13, 0.1, M_WOOD, 6), (0.26, -0.03, 0.1, GOLD, 7), (0.07, 0.07, 0.035, M_IVORY, 1)):
        for side in (-1, 1):
            p.card(F @ T(side * (W / 2 + b / 2), 0, z0 + t / 2), b, H + 2 * b, t, color, material=mat)
            p.card(F @ T(0, side * (H / 2 + b / 2), z0 + t / 2), W, b, t, color, material=mat)
    scallops = max(4, int(round(W / 0.45)))
    strip = _valance(round(W + 0.8, 3), 0.08, scallops, 0.1)
    p.add(strip, F @ T(0, -H / 2 - 0.4, -0.12) @ S(1, 1, 0.05), M_WOOD, material=6)
    p.add(strip, F @ T(0, H / 2 + 0.4, -0.12) @ S(1, -1, 0.05), M_WOOD, material=6)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = F @ T(sx * (W / 2 + 0.2), sy * (H / 2 + 0.2), 0.07)
            p.add(_sil(_sparkle(0.42)), c @ S(0.42, 0.42, 0.03), SILVER, material=4)
            p.add(_circle(), c @ T(0, 0, 0.02) @ S(0.08, 0.08, 0.02), GOLD, material=7)
    rays = []
    count = 13
    for k in range(count + 1):
        a = pi * k / count
        r = 0.78 if k % 2 == 0 else 0.5
        rays.append((round(r * cos(a), 4), round(r * sin(a) * 0.8, 4)))
    crest = _sil(tuple([(0.2, 0.0)] + rays[1:-1] + [(-0.2, 0.0)]))
    top = F @ T(0, H / 2 + 0.37, -0.05)
    p.add(crest, top @ S(1, 1, 0.05), GOLD, material=7)
    p.add(_circle(), top @ T(0, 0.16, 0.04) @ S(0.17, 0.17, 0.03), SILVER, material=4)
    p.add(_ring(1.0, 0.12), top @ T(0, 0.16, 0.06) @ R(pi / 2, 'x') @ S(0.18), GOLD, material=7)
    return F

def _console(p, F, W, H, kind):
    """Consola baja bajo el espejo (zona que el espejo ya bloquea), con su cartelito y un objeto de óptica."""
    top_y = -H / 2 - 0.55
    depth = 0.42
    base = F @ T(0, top_y, 0)
    plane_d = -0.14
    zc = plane_d + depth / 2
    p.card(base @ T(0, -0.04, zc), W * 0.7, 0.08, depth, GOLD, material=7)
    p.add(_valance(round(W * 0.7 - 0.1, 3), 0.1, max(4, int(W * 1.2)), 0.07), base @ T(0, -0.18, plane_d + depth - 0.02) @ S(1, 1, 0.03), M_WOOD, material=6)
    for side in (-1, 1):
        leg = _sil(((0.0, 0.0), (0.34, 0.0), (0.34, 0.08), (0.08, 0.2), (0.12, 0.9), (0.0, 0.9)))
        height = float(F[1, 3]) + top_y - 0.08 - 0.1
        p.add(leg, base @ T(side * W * 0.31, -0.08 - height, plane_d + 0.01) @ R(-pi / 2, 'y') @ S(1, height / 0.9, 0.06), M_WOOD, material=6)
    sign = base @ T(0, -0.17, plane_d + depth + 0.01)
    p.card(sign, 0.78, 0.26, 0.012, GOLD, material=7)
    p.card(sign @ T(0, 0, 0.008), 0.7, 0.2, 0.01, CREAM, material=1)
    for k, w in enumerate((0.42, 0.3)):
        p.card(sign @ T(-0.3 + w / 2, 0.04 - k * 0.08, 0.015), w, 0.025, 0.005, INK, material=1)
    p.card(sign @ T(0.25, 0, 0.015), 0.1, 0.1, 0.005, M_TEAL, material=1)
    on = base @ T(0, 0, zc)
    if kind == 'prism':
        prism = _frustum(3, 0.26, 0.26, 0.5, True, 0.0)
        p.add(prism, on @ T(-0.6, 0.13, 0) @ R(pi / 2, 'z') @ T(0, -0.25, 0), (0.74, 0.88, 0.92), material=3, rough=0.2)
        p.boxm(on @ T(0.6, 0.2, 0), (0.05, 0.4, 0.05), GOLD, material=7)
        p.add(_ring(1.0, 0.1), on @ T(0.6, 0.55, 0) @ R(pi / 2, 'x') @ S(0.17), GOLD, material=7)
        p.add(_circle(), on @ T(0.6, 0.55, 0) @ S(0.16, 0.16, 0.02), (0.74, 0.88, 0.92), material=3, rough=0.2)
    elif kind == 'camera':
        p.boxm(on @ T(0, 0.2, 0), (0.6, 0.38, 0.3), INK, material=1)
        p.add(_frustum(14, 0.12, 0.12, 0.2), on @ T(0, 0.2, 0.14) @ R(pi / 2, 'x') @ R(pi, 'z'), SILVER, material=4)
        p.add(_circle(), on @ T(0, 0.2, 0.35) @ S(0.09, 0.09, 0.01), (0.74, 0.88, 0.92), material=3, rough=0.2)
        p.boxm(on @ T(-0.18, 0.43, 0), (0.14, 0.08, 0.12), SILVER, material=4)
    else:
        for k, (h, color) in enumerate(((0.5, M_TEAL), (0.38, CREAM), (0.26, M_RUG))):
            p.card(on @ T(0, h / 2, -0.12 + k * 0.12), 0.5 - k * 0.08, h, 0.02, color, material=1)

def _pedestal(p, x, z, chip):
    """Peana de cartón: zócalo, cuerpo acanalado y cornisa dorada a la misma altura que antes (0,81)."""
    p.group = f'exposición {x:g},{z:g}'
    p.box((x, 0.17, z), (1.95, 0.12, 1.95), (0.36, 0.27, 0.18), material=2)
    p.box((x, 0.465, z), (1.55, 0.49, 1.55), (0.1, 0.24, 0.27), material=2)
    p.box((x, 0.76, z), (1.78, 0.1, 1.78), GOLD, material=7)
    p.box((x, 0.69, z), (1.64, 0.04, 1.64), M_IVORY, material=1)
    for k in range(4):
        face = T(x, 0.465, z) @ R(k * pi / 2)
        for u in np.linspace(-0.55, 0.55, 5):
            p.card(face @ T(u, 0, 0.785), 0.06, 0.4, 0.02, M_IVORY, material=1)
    stand = T(x, 0, z + 1.02)
    p.boxm(stand @ T(0, 0.34, 0), (0.05, 0.46, 0.05), GOLD, material=7)
    card = stand @ T(0, 0.58, 0.02) @ R(-0.6, 'x')
    p.card(card, 0.56, 0.36, 0.015, GOLD, material=7)
    p.card(card @ T(0, 0, 0.012), 0.5, 0.3, 0.01, CREAM, material=1)
    for k, w in enumerate((0.3, 0.22, 0.26)):
        p.card(card @ T(-0.05 - (0.3 - w) / 2, 0.08 - k * 0.07, 0.018), w, 0.022, 0.005, INK, material=1)
    p.card(card @ T(0.17, 0.03, 0.018), 0.1, 0.1, 0.005, chip, material=1)
    p.group = 'recinto'

def _floor_lamp(p, x, z, top_y):
    """Lámpara de pie: base escalonada, vara dorada y pantalla plisada de papel alrededor de la bombilla."""
    p.group = f'lámpara {x:g}'
    p.flat_mesh(_circle(), x, 0.14, z, 0.22, 0.22, 0.04, GOLD, material=7)
    p.flat_mesh(_circle(), x, 0.18, z, 0.12, 0.12, 0.04, GOLD, material=7)
    p.box((x, (0.18 + top_y - 0.28) / 2, z), (0.06, top_y - 0.28 - 0.18, 0.06), GOLD, material=7)
    p.add(_frustum(12, 0.5, 0.3, 0.65, False), T(x, top_y - 0.3, z), CREAM, material=1)
    for y, r in ((top_y - 0.3, 0.5), (top_y + 0.35, 0.3)):
        p.add(_ring(1.0, 0.04), T(x, y, z) @ S(r), GOLD, material=7)
    p.group = 'recinto'

def _pendant(p, x, y, z, color, shade=(0.6, 0.2, 0.7), group='lámpara techo', rim=GOLD):
    """Lámpara colgante: cordón hasta el techo y pantalla abierta alrededor de la bombilla."""
    p.group = group
    r0, r1, h = shade
    y0 = y - 0.15
    p.box((x, (y0 + h + CEILING_BOTTOM) / 2, z), (0.03, CEILING_BOTTOM - y0 - h, 0.03), INK)
    p.add(_frustum(14, r0, r1, h, False), T(x, y0, z), color, material=1)
    p.add(_ring(1.0, 0.035), T(x, y0, z) @ S(r0), rim, material=7)
    p.add(_circle(), T(x, y0 + h, z) @ R(-pi / 2, 'x') @ S(r1, r1, 0.02), rim, material=7)
    p.group = 'recinto'

def _plaque(p, wall, s, y0, w, h, frame_color):
    """Lámina enmarcada en la pared; devuelve el marco de dibujo (origen en el centro, z hacia la sala)."""
    m = _wall(wall, s, y0 + h / 2, 0.0)
    p.card(m @ T(0, 0, 0.03), w + 0.24, h + 0.24, 0.06, frame_color, material=7)
    p.card(m @ T(0, 0, 0.065), w, h, 0.012, CREAM, material=1)
    return m @ T(0, 0, 0.072)

def _reflection_diagram(p, m, w, h):
    """Ley de la reflexión: espejo, normal punteada, rayo incidente y reflejado con ángulos iguales."""
    base = -h * 0.28
    p.stroke(m, (-w * 0.4, base), (w * 0.4, base), 0.07, 0.01, M_WALL)
    for k in range(9):
        x = -w * 0.38 + k * w * 0.095
        p.stroke(m, (x, base - 0.02), (x - 0.1, base - 0.14), 0.02, 0.008, M_WALL)
    for k in range(6):
        y = base + 0.08 + k * h * 0.11
        p.stroke(m, (0, y), (0, y + h * 0.06), 0.025, 0.008, INK)
    hit = np.array((0.0, base))
    src, dst = (np.array((-w * 0.34, h * 0.36)), np.array((w * 0.34, h * 0.36)))
    p.stroke(m, src, hit, 0.045, 0.01, M_RUG)
    p.stroke(m, hit, dst, 0.045, 0.01, M_TEAL)
    for tip, d, color in (((src + hit) / 2, hit - src, M_RUG), (dst, dst - hit, M_TEAL)):
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        p.stroke(m, tip, tip - d * 0.18 + n * 0.1, 0.035, 0.01, color)
        p.stroke(m, tip, tip - d * 0.18 - n * 0.1, 0.035, 0.01, color)
    for sign, color in ((-1, M_RUG), (1, M_TEAL)):
        ang0 = pi / 2
        ang1 = atan2(h * 0.36 - base, sign * w * 0.34)
        arc = [(0.42 * cos(a), base + 0.42 * sin(a)) for a in np.linspace(ang0, ang1, 7)]
        p.polyline(m, arc, 0.025, 0.008, color)
    p.add(_ball(), m @ T(src[0], src[1], 0.02) @ S(0.09, 0.09, 0.02), (0.98, 0.8, 0.3), material=1)

def _camera_diagram(p, m, w, h):
    """Cámara y su volumen de visión: planos cercano y lejano (clipping) y capas de profundidad."""
    cam = (-w * 0.38, 0.0)
    p.card(m @ T(cam[0], cam[1], 0.01), 0.32, 0.24, 0.01, INK, material=1)
    p.card(m @ T(cam[0] + 0.2, cam[1], 0.01), 0.1, 0.12, 0.01, INK, material=1)
    near, far = (-w * 0.12, w * 0.4)
    top = lambda x: (x - cam[0]) * 0.42
    p.stroke(m, (cam[0] + 0.25, 0), (far, top(far)), 0.03, 0.008, INK)
    p.stroke(m, (cam[0] + 0.25, 0), (far, -top(far)), 0.03, 0.008, INK)
    for x, color in ((near, M_TEAL), (far, M_RUG)):
        p.stroke(m, (x, -top(x)), (x, top(x)), 0.05, 0.01, color)
    for k, x in enumerate(np.linspace(near + 0.25, far - 0.25, 3)):
        s = 0.14 + 0.02 * k
        p.card(m @ T(float(x), (-0.25 + 0.25 * k) * h * 0.3, 0.012), s * 2, s * 2, 0.01, (M_TEAL, GOLD, M_RUG)[k], material=1)
    outside = far + 0.25
    p.card(m @ T(min(outside, w * 0.46), h * 0.3, 0.012), 0.16, 0.16, 0.01, M_IVORY, material=1)

def mirrors(world):
    """Interior de la casa azul (escena 'mirrors')."""
    p = _Parts(seed=21)
    pal = MIRRORS_PAL
    world._group = 'recinto'
    holes = []
    for mirror in world.mirrors:
        W, H = mirror.size
        cx, cy, cz = mirror.center
        if abs(mirror.normal[2]) > 0.5:
            holes.append(('back', cx - W / 2 - 0.45, cx + W / 2 + 0.45, 0.6, 6.2))
        else:
            holes.append(('left' if cx < 0 else 'right', cz - W / 2 - 0.45, cz + W / 2 + 0.45, 0.6, 6.2))
    for side in ('left', 'right'):
        holes += [(side, 3.6, 7.2, 1.3, 4.95), (side, -7.94, -7.4, 0.0, 6.0), (side, 7.4, 7.94, 0.0, 6.0), (side, 3.0, 3.4, 0.0, 6.0)]
    holes += [('front', s0, s1, 1.55, 4.65) for s0, s1 in ((-6.3, -3.3), (3.3, 6.3))]
    _shell(world, p, pal)
    _floor_tiles(p, ((0.88, 0.85, 0.75), (0.77, 0.73, 0.63)), accent=M_TEAL)

    def place(name, s, y, row):
        if row % 2 and int(s * 1.25 + 8) % 3 == 0:
            p.add(_sil(_sparkle()), _wall(name, s, y, 0.006) @ S(0.36, 0.36, 0.012), SILVER, material=4)
            return
        p.add(_sil(_diamond()), _wall(name, s, y, 0.006) @ S(0.22, 0.3, 0.012), M_PATTERN, material=1)
    _motifs(p, holes, 1.05, 5.3, 0.78, place)
    for side in (-1, 1):
        name = 'left' if side < 0 else 'right'
        for s in (-7.67, 3.2, 7.67):
            m = _wall(name, s, 0, 0.0)
            p.card(m @ T(0, 3.05, 0.07), 0.38, 5.9, 0.14, M_IVORY, material=1)
            p.card(m @ T(0, 0.2, 0.1), 0.5, 0.2, 0.2, GOLD, material=7)
            p.card(m @ T(0, 5.92, 0.1), 0.52, 0.18, 0.2, GOLD, material=7)
            for u in (-0.1, 0.0, 0.1):
                p.card(m @ T(u, 3.05, 0.145), 0.035, 5.2, 0.012, GOLD, material=7)
    for mirror, kind in zip(world.mirrors, ('prism', 'camera', 'depth')):
        F = _mirror_frame(p, mirror)
        _console(p, F, *mirror.size, kind)
    for (x, z), chip in zip(world.display_positions, (M_TEAL, (0.98, 0.8, 0.3), M_RUG)):
        _pedestal(p, x, z, chip)
    p.flat_mesh(_circle(28), 0, 0.106, 0.5, 1.75, 1.75, 0.01, CREAM, material=5)
    p.flat_mesh(_circle(28), 0, 0.109, 0.5, 1.58, 1.58, 0.01, M_RUG, material=5)
    for x in (-3, 3):
        p.flat(x, 0.106, -3, 2.5, 2.5, 0.01, CREAM, angle=pi / 4, material=5)
        p.flat(x, 0.109, -3, 2.2, 2.2, 0.01, M_TEAL, angle=pi / 4, material=5)
    p.flat(0, 0.108, 3.65, 1.5, 2.8, 0.01, M_RUG, material=5)
    for x in (-0.69, 0.69):
        p.flat(x, 0.112, 3.65, 0.08, 2.8, 0.006, CREAM, material=5)
    for x, y, z in ROOM_POINTS[:2]:
        _floor_lamp(p, x, z, y)
    _pendant(p, 0, 5.0, -5, CREAM, shade=(0.6, 0.22, 0.62))
    for name in ('left', 'right'):
        _window(p, name, 5.4, 1.75, 2.3, 2.6, pal, 'flowers')
    m = _plaque(p, 'front', -4.8, 1.75, 2.7, 2.7, GOLD)
    _reflection_diagram(p, m, 2.7, 2.7)
    m = _plaque(p, 'front', 4.8, 1.75, 2.7, 2.7, GOLD)
    _camera_diagram(p, m, 2.7, 2.7)
    for z0, z1 in zip(BEAM_Z, BEAM_Z[1:]):
        zc, depth = ((z0 + z1) / 2, z1 - z0 - 0.18)
        for x0 in (-7.56, 0.0):
            xc, w = (x0 + 3.78, 7.4)
            m = T(xc, CEILING_BOTTOM - 0.02, zc) @ R(pi / 2, 'x')
            p.polyline(m, [(-w / 2 + 0.3, -depth / 2 + 0.3), (w / 2 - 0.3, -depth / 2 + 0.3), (w / 2 - 0.3, depth / 2 - 0.3), (-w / 2 + 0.3, depth / 2 - 0.3)], 0.1, 0.03, GOLD, closed=True, material=7)
            p.add(_sil(_sparkle(0.5)), m @ S(0.7, 0.7, 0.03), SILVER, material=4)
    _commit(world, 'pi_mirrors', p)
A_COLOR, B_COLOR = ((0.13, 0.63, 0.65), (0.95, 0.46, 0.18))
L_YELLOW = (0.96, 0.74, 0.34)
L_RED = (0.76, 0.25, 0.2)
L_SHUTTER = (0.3, 0.55, 0.52)
L_WOOD = (0.62, 0.41, 0.22)
L_DARK = (0.36, 0.24, 0.15)
L_KRAFT = (0.7, 0.55, 0.36)
L_GRID = (0.58, 0.71, 0.79)
L_MAT = (0.9, 0.87, 0.74)
SOLID_COLORS = (A_COLOR, B_COLOR, L_YELLOW, L_RED, CREAM)
SOLID_KINDS = ('cube', 'sphere', 'cylinder', 'cone', 'pyramid', 'prism', 'torus', 'octahedron', 'tetra')
LIGHTS_PAL = dict(ceiling=(0.86, 0.83, 0.71), subfloor=(0.25, 0.18, 0.12), wall=(0.93, 0.86, 0.66), beam=L_DARK, wainscot=1.1, wainscot_color=L_KRAFT, wainscot_material=2, baseboard=L_DARK, rail=L_SHUTTER, molding=L_SHUTTER, picture_rail=L_SHUTTER, cornice=CREAM, valance=L_RED, scallop=0.5, door_panel=L_WOOD, door_frame=L_SHUTTER, door_bead=L_YELLOW, mat=L_RED, mat_border=CREAM, chevron=L_YELLOW, sky=(0.72, 0.87, 0.93), hills=(0.5, 0.7, 0.45), window_frame=CREAM, shutter=L_SHUTTER, shutter_slat=L_DARK)

def _seg(a, b, radius):
    from geometria.math3d import segment
    return segment(np.asarray(a, float), np.asarray(b, float), radius)

def _free_y(wall, s, y0, y1, holes, margin=0.05):
    free = [(y0, y1)]
    for w, a, b, ya, yb in holes:
        if w != wall or not a - margin < s < b + margin:
            continue
        free = [part for f0, f1 in free for part in ((f0, min(f1, ya)), (max(f0, yb), f1)) if part[1] - part[0] > 0.05]
    return free

def _graph_paper(p, holes, y0, y1, step=0.5):
    """Papel cuadriculado: líneas finas cada `step` y más marcadas cada cuatro, fuera de los huecos."""
    for name, s0, s1 in SPANS:
        for k in range(int(np.ceil((s0 + 0.05) / step)), int(np.floor((s1 - 0.05) / step)) + 1):
            s = k * step
            width = 0.035 if k % 4 == 0 else 0.02
            for a, b in _free_y(name, s, y0, y1, holes):
                _plate(p, name, s, a, b, width, 0.006, L_GRID, d=0.002)
        for k in range(int(np.ceil(y0 / step)), int(np.floor(y1 / step)) + 1):
            y = k * step
            width = 0.035 if k % 4 == 0 else 0.02
            for a, b in _free(name, s0, s1, y - 0.01, y + 0.01, holes):
                _plate(p, name, (a + b) / 2, y - width / 2, y + width / 2, b - a, 0.006, L_GRID, d=0.002)
        continue

def _solid(p, m, kind, color, size=1.0):
    """Sólido de muestra de papel apoyado en y = 0 del marco `m`."""
    k = size
    if kind == 'cube':
        p.boxm(m @ T(0, 0.21 * k, 0), (0.42 * k, 0.42 * k, 0.42 * k), color)
    elif kind == 'sphere':
        p.add(_ball(), m @ T(0, 0.25 * k, 0) @ S(0.25 * k), color)
    elif kind == 'cylinder':
        p.add(_frustum(16, 0.21, 0.21, 0.5), m @ S(k), color)
    elif kind == 'cone':
        p.add(_frustum(16, 0.26, 0.0, 0.55), m @ S(k), color)
    elif kind == 'pyramid':
        p.add(_frustum(4, 0.3, 0.0, 0.48, True, pi / 4), m @ S(k), color)
    elif kind == 'prism':
        p.add(_frustum(6, 0.24, 0.24, 0.42), m @ S(k), color)
    elif kind == 'torus':
        p.add(_ring(1.0, 0.38), m @ T(0, 0.26 * k, 0) @ R(pi / 2, 'x') @ S(0.19 * k), color)
    elif kind == 'octahedron':
        for flip in (0.0, pi):
            p.add(_frustum(4, 0.24, 0.0, 0.26, True), m @ T(0, 0.26 * k, 0) @ R(flip, 'x') @ S(k), color)
    else:
        p.add(_frustum(3, 0.3, 0.0, 0.42, True), m @ S(k), color)

def _ruler(p, m, length, width=0.22, color=L_YELLOW):
    p.card(m @ T(0, 0, 0.01), length, width, 0.02, color, material=1)
    n = int(length / 0.1)
    for k in range(n + 1):
        x = -length / 2 + 0.05 + k * (length - 0.1) / n
        tick = 0.09 if k % 10 == 0 else 0.06 if k % 5 == 0 else 0.035
        p.card(m @ T(x, width / 2 - tick / 2, 0.022), 0.012, tick, 0.004, INK, material=1)

def _set_square(p, m, a=1.0, b=0.7, color=L_SHUTTER):
    p.polyline(m @ T(-a / 3, -b / 3, 0.008), [(0, 0), (a, 0), (0, b)], 0.13, 0.016, color, closed=True, material=7)

def _protractor(p, m, r=0.45, color=CREAM):
    arc = [(r * cos(a), r * sin(a)) for a in np.linspace(0, pi, 13)]
    p.polyline(m @ T(0, 0, 0.008), arc, 0.1, 0.016, color)
    p.stroke(m @ T(0, 0, 0.008), (-r - 0.05, 0), (r + 0.05, 0), 0.1, 0.016, color)
    for a in np.linspace(0, pi, 10):
        p.stroke(m @ T(0, 0, 0.018), (r * 0.93 * cos(a), r * 0.93 * sin(a)), (r * 1.04 * cos(a), r * 1.04 * sin(a)), 0.012, 0.004, INK)

def _scissors(p, m, size=1.0, handle=L_RED):
    blade = _sil(((0.0, -0.035), (0.62, -0.008), (0.62, 0.008), (0.0, 0.035)))
    for side in (-1, 1):
        r = m @ R(side * 0.22, 'z') @ S(size)
        p.add(blade, r @ T(0, 0, 0.012 + 0.008 * side) @ S(1, 1, 0.014), SILVER, material=4)
        p.add(_ring(1.0, 0.22), r @ T(-0.24, 0, 0.02) @ R(pi / 2, 'x') @ S(0.13, 0.13, 0.13), handle, material=7)
        p.stroke(r @ T(0, 0, 0.02), (-0.12, 0), (0, 0), 0.06, 0.02, handle, material=7)
        continue
    p.add(_circle(), m @ T(0, 0, 0.03) @ S(0.03 * size, 0.03 * size, 0.02), INK)

def _compass_flat(p, m, length=0.7):
    for side in (-1, 1):
        p.stroke(m @ T(0, 0, 0.015), (0, 0), (side * 0.2, -length), 0.045, 0.03, SILVER, material=4)
    p.add(_circle(), m @ T(0, 0, 0.03) @ S(0.07, 0.07, 0.03), INK)
    p.stroke(m @ T(0, 0, 0.03), (0, 0), (0, 0.18), 0.05, 0.03, INK, material=1)

def _pencil(p, m, length=0.9, color=L_YELLOW, eraser=B_COLOR):
    """Lápiz hexagonal acostado a lo largo de x en el marco (apoyado en z = 0)."""
    body = m @ T(-length / 2, 0, 0.05) @ R(-pi / 2, 'z')
    p.add(_frustum(6, 0.05, 0.05, length * 0.82, True), body, color, material=7)
    p.add(_frustum(6, 0.05, 0.016, length * 0.14, True), body @ T(0, length * 0.82, 0), CREAM, material=1)
    p.add(_frustum(6, 0.016, 0.0, length * 0.04, True), body @ T(0, length * 0.96, 0), INK, material=1)
    p.add(_frustum(12, 0.05, 0.05, length * 0.07, True), body @ T(0, -length * 0.07, 0), eraser, material=1)

def _open_box(p, x, z, w, d, h, contents=8, y=FLOOR_TOP, seed=0):
    """Caja de cartón abierta, con las solapas dobladas hacia afuera y piezas de colores asomando."""
    t = 0.03
    p.flat(x, y + t, z, w, d, t, L_KRAFT, material=2)
    for side in (-1, 1):
        p.box((x + side * (w / 2 - t / 2), y + h / 2, z), (t, h, d), L_KRAFT, material=2)
        p.box((x, y + h / 2, z + side * (d / 2 - t / 2)), (w - 2 * t, h, t), L_KRAFT, material=2)
        p.card(T(x + side * w / 2, y + h, z) @ R(side * pi / 2, 'y') @ R(0.6, 'x') @ T(0, 0.11, 0), d * 0.9, 0.22, 0.02, L_KRAFT, material=2)
    rng = np.random.default_rng(seed)
    for k in range(contents):
        px = x + float(rng.uniform(-w * 0.3, w * 0.3))
        pz = z + float(rng.uniform(-d * 0.28, d * 0.28))
        top = y + h * float(rng.uniform(0.5, 0.8))
        _solid(p, T(px, top, pz) @ R(float(rng.uniform(0, pi))), SOLID_KINDS[k % 4], SOLID_COLORS[k % 4], 0.4)

def _chalk_venn(p, m, cx, op):
    """Diagrama CSG en tiza: cuadrado A y círculo B solapados; el resultado de la operación, rayado."""
    a, sx, sy = (0.75, cx - 0.45, 0.0)
    r, ccx, ccy = (0.85, cx + 0.45, 0.0)
    p.polyline(m, [(sx - a, sy - a), (sx + a, sy - a), (sx + a, sy + a), (sx - a, sy + a)], 0.05, 0.006, A_COLOR, closed=True)
    p.polyline(m, [(ccx + r * cos(t), ccy + r * sin(t)) for t in np.linspace(0, 2 * pi, 41)], 0.05, 0.006, B_COLOR)
    for y in np.arange(-0.98, 0.99, 0.095):
        sq = (sx - a, sx + a) if abs(y - sy) < a else None
        ci = None
        if abs(y - ccy) < r:
            half = (r * r - (y - ccy) ** 2) ** 0.5
            ci = (ccx - half, ccx + half)
        if op == 'union':
            parts = [q for q in (sq, ci) if q]
            if len(parts) == 2 and parts[0][1] >= parts[1][0]:
                parts = [(min(parts[0][0], parts[1][0]), max(parts[0][1], parts[1][1]))]
        elif op == 'intersection':
            parts = [(max(sq[0], ci[0]), min(sq[1], ci[1]))] if sq and ci else []
        else:
            parts = [sq] if sq and (not ci) else [(sq[0], min(sq[1], ci[0]))] if sq and ci else []
        for x0, x1 in parts:
            if x1 - x0 > 0.1:
                p.stroke(m, (x0 + 0.05, y), (x1 - 0.05, y), 0.028, 0.005, L_YELLOW)
        continue
    ax, ay = (sx - a + 0.05, sy + a + 0.3)
    p.polyline(m, [(ax - 0.12, ay - 0.18), (ax, ay + 0.18), (ax + 0.12, ay - 0.18)], 0.045, 0.006, CHALK)
    p.stroke(m, (ax - 0.07, ay - 0.04), (ax + 0.07, ay - 0.04), 0.045, 0.006, CHALK)
    bx, by = (ccx + r * 0.55, ccy + r + 0.28)
    p.stroke(m, (bx, by - 0.18), (bx, by + 0.18), 0.045, 0.006, CHALK)
    for yc in (by + 0.09, by - 0.09):
        p.polyline(m, [(bx + 0.11 * sin(t), yc + 0.09 * cos(t)) for t in np.linspace(0, pi, 8)], 0.04, 0.006, CHALK)
    gx, gy = (cx, 1.1)
    if op == 'union':
        p.polyline(m, [(gx - 0.22, gy + 0.3)] + [(gx + 0.22 * cos(t), gy + 0.22 * sin(t)) for t in np.linspace(pi, 2 * pi, 9)] + [(gx + 0.22, gy + 0.3)], 0.065, 0.006, CHALK)
        return
    if op == 'intersection':
        p.polyline(m, [(gx - 0.22, gy - 0.3)] + [(gx + 0.22 * cos(t), gy + 0.22 * sin(t) - 0.08) for t in np.linspace(pi, 0, 9)] + [(gx + 0.22, gy - 0.3)], 0.065, 0.006, CHALK)
        return
    p.stroke(m, (gx - 0.25, gy), (gx + 0.25, gy), 0.075, 0.006, CHALK)

def _blackboard(p):
    """Pizarrón con marco de madera, bandeja con tizas y borrador, y los tres diagramas CSG."""
    W, y0, y1 = (12.8, 1.45, 5.35)
    m = _wall('back', 0, (y0 + y1) / 2, 0.0)
    p.card(m @ T(0, 0, 0.06), W, y1 - y0, 0.08, (0.2, 0.29, 0.27), material=1)
    for side in (-1, 1):
        p.card(m @ T(side * (W / 2 + 0.08), 0, 0.06), 0.16, y1 - y0 + 0.32, 0.12, L_WOOD, material=6)
        p.card(m @ T(0, side * ((y1 - y0) / 2 + 0.08), 0.06), W + 0.32, 0.16, 0.12, L_WOOD, material=6)
    p.box((0, y0 - 0.19, -IN + 0.12), (W + 0.2, 0.06, 0.24), L_WOOD, material=6)
    for x, color in ((-4.5, CHALK), (-4.2, L_YELLOW), (-3.9, B_COLOR), (4.6, CHALK)):
        p.box((x, y0 - 0.14, -IN + 0.14), (0.22, 0.04, 0.04), color, material=1)
    p.box((3.9, y0 - 0.11, -IN + 0.13), (0.5, 0.1, 0.16), L_RED, material=5)
    draw = m @ T(0, -0.05, 0.105)
    for cx, op in ((-4.2, 'union'), (0.0, 'intersection'), (4.2, 'difference')):
        _chalk_venn(p, draw, cx, op)
    for cx in (-2.1, 2.1):
        for k in range(11):
            p.stroke(draw, (cx, -1.75 + k * 0.32), (cx, -1.6 + k * 0.32), 0.025, 0.006, CHALK)

def _pegboard(p, s, y0, w, h):
    """Tablero perforado con las herramientas de papel colgadas."""
    m = _wall('front', s, y0 + h / 2, 0.0)
    p.card(m @ T(0, 0, 0.03), w, h, 0.04, L_KRAFT, material=2)
    for side in (-1, 1):
        p.card(m @ T(side * (w / 2 + 0.05), 0, 0.035), 0.1, h + 0.2, 0.07, L_DARK, material=6)
        p.card(m @ T(0, side * (h / 2 + 0.05), 0.035), w + 0.2, 0.1, 0.07, L_DARK, material=6)
    for i in np.arange(-w / 2 + 0.2, w / 2 - 0.1, 0.3):
        for j in np.arange(-h / 2 + 0.2, h / 2 - 0.1, 0.3):
            p.add(_circle(8), m @ T(float(i), float(j), 0.051) @ S(0.028, 0.028, 0.004), INK)
    on = m @ T(0, 0, 0.055)
    _ruler(p, on @ T(-w * 0.38, 0, 0) @ R(pi / 2, 'z'), h * 0.8)
    _set_square(p, on @ T(-w * 0.12, 0.25, 0), 0.95, 0.75)
    _scissors(p, on @ T(w * 0.1, -0.35, 0) @ R(pi / 2, 'z'), 1.2)
    _compass_flat(p, on @ T(w * 0.3, 0.55, 0), 0.8)
    _protractor(p, on @ T(w * 0.3, -0.75, 0), 0.4)
    for x, y in ((-w * 0.38, h * 0.44), (-w * 0.12, 0.75), (w * 0.1, 0.45), (w * 0.3, 0.78)):
        p.card(on @ T(x, y, 0.03), 0.05, 0.05, 0.06, INK)

def _nets_poster(p, s, y0, w, h):
    """Lámina de desarrollos: el cubo en cruz, el tetraedro y el cilindro, con sus pliegues marcados."""
    m = _plaque(p, 'front', s, y0, w, h, L_SHUTTER)
    q = 0.36
    cube = ((0, 1), (-1, 0), (0, 0), (1, 0), (0, -1), (0, -2))
    base = m @ T(-w * 0.3, 0.25, 0)
    for i, j in cube:
        p.card(base @ T(i * q, j * q, 0.005), q - 0.02, q - 0.02, 0.01, L_YELLOW, material=1)
        p.polyline(base @ T(i * q, j * q, 0.012), [(-q / 2, -q / 2), (q / 2, -q / 2), (q / 2, q / 2), (-q / 2, q / 2)], 0.015, 0.004, INK, closed=True)
    tri = m @ T(0.05, -0.1, 0)
    big = 0.95
    pts = [(-big / 2, -big * 0.43), (big / 2, -big * 0.43), (0.0, big * 0.43)]
    p.add(_sil(tuple(((round(a, 4), round(b, 4)) for a, b in pts))), tri @ T(0, 0, 0.005) @ S(1, 1, 0.01), A_COLOR)
    mids = [((pts[k][0] + pts[(k + 1) % 3][0]) / 2, (pts[k][1] + pts[(k + 1) % 3][1]) / 2) for k in range(3)]
    p.polyline(tri @ T(0, 0, 0.012), mids, 0.015, 0.004, INK, closed=True)
    p.polyline(tri @ T(0, 0, 0.012), pts, 0.015, 0.004, INK, closed=True)
    cyl = m @ T(w * 0.32, 0, 0)
    p.card(cyl @ T(0, 0, 0.005), 0.5, 0.8, 0.01, B_COLOR, material=1)
    for y in (0.6, -0.6):
        p.add(_circle(), cyl @ T(0, y, 0.005) @ S(0.2, 0.2, 0.01), B_COLOR)

def _table_tools(p, top):
    """Herramientas de papel en los bordes del tapete (lejos del sólido, que gira en el centro)."""
    _ruler(p, T(-1.5, top, 2.05) @ FLAT, 2.6, 0.24)
    _pencil(p, T(-2.75, top, 0.8) @ FLAT @ R(pi / 2, 'z'))
    _pencil(p, T(-2.45, top, 0.95) @ FLAT @ R(pi / 2 + 0.25, 'z'), 0.75, L_RED)
    net = T(-2.3, top, -0.65) @ FLAT
    q = 0.32
    for i, j in ((0, 1), (-1, 0), (0, 0), (1, 0), (0, -1), (0, -2)):
        p.card(net @ T(i * q, j * q + 0.3, 0.004), q - 0.015, q - 0.015, 0.008, CREAM, material=1)
    for y in (-q / 2, q / 2):
        p.stroke(net @ T(0, 0.3, 0.01), (-q * 1.5, y), (q * 1.5, y), 0.012, 0.003, INK)
    _set_square(p, T(2.2, top, 1.6) @ FLAT, 1.0, 0.7)
    _protractor(p, T(0.9, top, 1.95) @ FLAT @ R(pi, 'z'), 0.42)
    _scissors(p, T(1.5, top, -1.6) @ FLAT @ R(0.4, 'z'), 1.0)
    c = T(2.75, top, 0.45)
    for side in (-1, 1):
        p.add(CUBE, c @ _seg((side * 0.2, 0, 0), (0, 0.62, 0), 0.035), SILVER, material=4)
    p.add(_ball(), c @ T(0, 0.64, 0) @ S(0.05), INK)
    p.add(_frustum(10, 0.02, 0.02, 0.14), c @ T(0, 0.66, 0), INK)
    p.add(_frustum(14, 0.13, 0.13, 0.22), T(-0.9, top, -1.6), CREAM)
    p.add(_frustum(14, 0.135, 0.135, 0.05), T(-0.9, top + 0.22, -1.6), B_COLOR)
    fold = T(2.55, top, -1.25) @ R(0.5)
    e = 0.38
    p.card(fold @ T(0, 0.005, 0) @ FLAT, e, e, 0.01, L_YELLOW)
    for k, ang in enumerate((pi / 2, pi / 2, pi / 2, pi / 3)):
        side = fold @ R(k * pi / 2) @ T(0, 0, e / 2) @ R(-ang, 'x')
        p.card(side @ T(0, e / 2, 0), e, e, 0.01, L_YELLOW)

def workshop(world):
    """Interior de la casa amarilla (escena 'lights'): taller de sólidos."""
    world._group = 'recinto'
    p = _Parts(seed=33)
    pal = LIGHTS_PAL
    _shell(world, p, pal)
    _floor_planks(p, ((0.54, 0.37, 0.22), (0.66, 0.47, 0.29)))
    holes = [('back', -6.7, 6.7, 1.0, 5.6), ('front', 2.45, 6.75, 1.3, 4.05), ('front', -6.5, -2.9, 1.45, 4.3)]
    holes += [(side, 3.3, 7.5, 1.3, 4.6) for side in ('left', 'right')]
    _graph_paper(p, holes, 1.3, 5.5)
    _blackboard(p)
    p.box((0, 0.88, 0.2), (6.6, 0.24, 4.5), L_WOOD, material=6)
    top = 1.0275
    p.flat(0, top, 0.2, 6.3, 4.2, 0.025, L_MAT, material=1)
    for k, x in enumerate(np.arange(-3.0, 3.01, 0.5)):
        p.flat(float(x), top + 0.0035, 0.2, 0.03 if k % 3 == 0 else 0.018, 4.0, 0.004, L_GRID)
    for k, z in enumerate(np.arange(-1.8, 2.21, 0.5)):
        p.flat(0, top + 0.0035, float(z), 6.1, 0.03 if k % 3 == 0 else 0.018, 0.004, L_GRID)
    for x in (-2.9, 2.9):
        for z in (-1.6, 2.0):
            p.box((x, 0.43, z), (0.24, 0.86, 0.24), L_DARK, material=6)
        p.box((x, 0.17, 0.2), (0.16, 0.14, 3.9), L_DARK, material=6)
    p.box((0, 0.62, 0.2), (5.56, 0.12, 0.12), L_DARK, material=6)
    _table_tools(p, top)
    for x, color, letter in ((-4, A_COLOR, 'A'), (4, B_COLOR, 'B')):
        p.box((x, 0.75, -4.3), (2.5, 0.25, 2.5), L_WOOD, material=6)
        p.box((x, 0.91, -4.3), (2.3, 0.07, 2.3), color, material=1)
        for side in (-1, 1):
            p.box((x + side * 0.95, 0.34, -4.3), (0.16, 0.68, 1.9), L_DARK, material=6)
        p.box((x, 0.2, -4.3), (1.74, 0.05, 1.9), L_DARK, material=6)
        _open_box(p, x, -4.3, 0.9, 0.8, 0.3, 6, y=0.225, seed=3 if x < 0 else 4)
        sign = T(x, 0.66, -3.04)
        p.card(sign, 0.5, 0.34, 0.015, CREAM)
        g = sign @ T(0, 0, 0.012)
        if letter == 'A':
            p.polyline(g, [(-0.11, -0.12), (0, 0.12), (0.11, -0.12)], 0.045, 0.006, color)
            p.stroke(g, (-0.06, -0.03), (0.06, -0.03), 0.045, 0.006, color)
            continue
        p.stroke(g, (-0.07, -0.12), (-0.07, 0.12), 0.045, 0.006, color)
        for yc in (0.06, -0.06):
            p.polyline(g, [(-0.07 + 0.1 * sin(t), yc + 0.06 * cos(t)) for t in np.linspace(0, pi, 8)], 0.04, 0.006, color)
        continue
    _open_box(p, -1.4, -0.5, 0.9, 0.7, 0.42, 8, seed=1)
    _open_box(p, 1.3, 1.0, 0.8, 0.7, 0.4, 7, seed=2)
    for side in ('left', 'right'):
        for y in (2.75, 4.05):
            _plate(p, side, -2.5, y - 0.07, y, 9.4, 0.5, L_SHUTTER, material=7)
            _plate(p, side, -2.5, y - 0.07, y + 0.03, 9.4, 0.04, (0.22, 0.42, 0.4), d=0.46, material=7)
            for s in (-6.9, -4.6, -2.4, -0.2, 1.9):
                bracket = _sil(((0.0, 0.0), (0.42, 0.0), (0.0, -0.38)))
                p.add(bracket, _wall(side, s, y - 0.07, 0.0) @ R(-pi / 2, 'y') @ S(1, 1, 0.05), L_DARK, material=6)
            rng = np.random.default_rng(int(y * 10) + (0 if side == 'left' else 7))
            for k, s in enumerate(np.linspace(-6.8, 1.8, 10)):
                kind = SOLID_KINDS[(k + int(y)) % len(SOLID_KINDS)]
                color = SOLID_COLORS[int(rng.integers(len(SOLID_COLORS)))]
                _solid(p, _wall(side, float(s), y, 0.25) @ R(float(rng.uniform(-0.4, 0.4))), kind, color, float(rng.uniform(0.75, 1.0)))
            continue
        continue
    for name in ('left', 'right'):
        _window(p, name, 5.4, 1.75, 1.8, 2.5, pal, 'shutters')
    _pegboard(p, 4.6, 1.5, 4.0, 2.4)
    _nets_poster(p, -4.7, 1.65, 3.4, 2.4)
    for k, (x, y, z) in enumerate(ROOM_POINTS):
        _pendant(p, x, y, z, L_RED, shade=(0.56, 0.14, 0.5), group=f'lámpara {x:g}' if k < 2 else 'lámpara techo', rim=L_YELLOW)
    for x in np.arange(-6.3, 6.31, 1.26):
        p.box((float(x), CEILING_BOTTOM - 0.045, 0), (0.1, 0.08, 15.9), L_WOOD, material=6)
    _commit(world, 'pi_lights', p)
G_CORAL = (0.91, 0.51, 0.39)
G_TERRA = (0.8, 0.45, 0.32)
G_TEAL = (0.2, 0.45, 0.55)
G_WOOD = (0.62, 0.45, 0.26)
G_LEAF = (0.38, 0.58, 0.3)
G_LEAF2 = (0.3, 0.5, 0.27)
G_STEM = (0.3, 0.5, 0.27)
G_CREAM = CREAM
G_BLOOMS = (G_CORAL, (0.98, 0.8, 0.3), G_CREAM)
GARDEN_PAL = dict(ceiling=(0.93, 0.92, 0.84), subfloor=(0.55, 0.45, 0.32), wall=(0.7, 0.78, 0.62), beam=G_WOOD, wainscot=1.0, wainscot_color=G_CORAL, baseboard=(0.43, 0.23, 0.13), rail=G_CREAM, rail_material=1, molding=G_CREAM, picture_rail=G_WOOD, cornice=G_CREAM, valance=G_TEAL, scallop=0.45, pointed=True, door_panel=G_WOOD, door_frame=G_CREAM, door_bead=G_TEAL, mat=(0.4, 0.58, 0.32), mat_border=G_CREAM, chevron=(0.98, 0.8, 0.3), sky=(0.72, 0.87, 0.93), hills=(0.5, 0.7, 0.45), window_frame=G_CREAM, curtain=(0.97, 0.92, 0.8), curtain_tie=G_TEAL, pelmet=G_TEAL)

def _leaf_at(p, m, angle, size, color):
    """Hoja de papel (pg.leaf, base en el origen) en el plano xy del marco, girada `angle` desde +y."""
    p.add(_leaf(), m @ R(angle, 'z') @ S(size * 0.5, size * 0.5, 0.5), color)

def _vine(p, m, points, rng, leaf=0.2, width=0.045, bloom=0.25, step=0.32):
    """Enredadera: tallo que sigue una curva de Bézier cúbica (en el plano del marco) con hojas alternadas y
    algunas flores."""
    pts = [bezier(np.asarray(points, float), u) for u in np.linspace(0, 1, 28)]
    p.polyline(m, pts, width, 0.02, G_STEM)
    lengths = np.cumsum([0.0] + [float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:])])
    side = 1
    for s in np.arange(step * 0.6, lengths[-1], step):
        k = int(np.searchsorted(lengths, s)) - 1
        k = max(0, min(k, len(pts) - 2))
        d = pts[k + 1] - pts[k]
        ang = atan2(-d[0], d[1])
        side = -side
        base = m @ T(float(pts[k][0]), float(pts[k][1]), 0.012)
        _leaf_at(p, base, ang + side * 0.9, leaf * float(rng.uniform(0.75, 1.15)), G_LEAF if side > 0 else G_LEAF2)
        if rng.uniform() < bloom:
            c = G_BLOOMS[int(rng.integers(len(G_BLOOMS)))]
            p.add(_circle(10), base @ T(side * 0.1, 0.05, 0.025) @ S(0.07, 0.07, 0.015), c)
            p.add(_circle(8), base @ T(side * 0.1, 0.05, 0.035) @ S(0.025, 0.025, 0.01), (0.98, 0.8, 0.3))
        continue

def _lattice(p, m, w, h, spacing=0.72, width=0.07):
    """Celosía de listones en diagonal dentro de un rectángulo w x h (origen en el centro inferior)."""
    x0, x1, y0, y1 = (-w / 2, w / 2, 0.0, h)
    for direction in (1, -1):
        c = x0 - h
        while c < x1 + h:
            if direction > 0:
                ya, yb = (max(y0, x0 - c), min(y1, x1 - c))
            else:
                ya, yb = (max(y0, c - x1), min(y1, c - x0))
            if yb - ya > 0.05:
                p.stroke(m @ T(0, 0, 0.02 if direction > 0 else 0.045), (c + direction * ya, ya), (c + direction * yb, yb), width, 0.025, G_WOOD, material=6)
            c += spacing
    for side in (-1, 1):
        p.card(m @ T(side * (w / 2 + 0.05), h / 2, 0.04), 0.1, h + 0.1, 0.08, G_WOOD, material=6)
    for y in (0.0, h):
        p.card(m @ T(0, y, 0.04), w + 0.2, 0.1, 0.08, G_WOOD, material=6)

def _pot(p, x, y, z, r, h, color=G_TERRA, plant=True, rng=None, leaves=6, tall=1.0):
    """Maceta de barro (tronco de cono con borde) con una planta de hojas de papel."""
    p.add(_frustum(10, r * 0.78, r, h), T(x, y, z), color, material=2)
    p.add(_frustum(10, r * 1.08, r * 1.08, h * 0.2, False), T(x, y + h * 0.8, z), color, material=2)
    p.add(_circle(10), T(x, y + h * 0.9, z) @ FLAT @ S(r * 0.95, r * 0.95, 0.01), (0.25, 0.2, 0.12), material=2)
    if plant:
        rng = rng or np.random.default_rng(int(abs(x * 13 + z * 7)))
        for k in range(leaves):
            a = k * 2 * pi / leaves + float(rng.uniform(-0.3, 0.3))
            tilt = float(rng.uniform(0.25, 0.65))
            p.add(_leaf(), T(x, y + h * 0.9, z) @ R(a) @ R(-tilt, 'x') @ S(r * 0.55 * tall, r * 0.75 * tall, 0.5), G_LEAF if k % 2 else G_LEAF2)

def _planter(p, x, z):
    "Construye el macetero con la superficie de tierra a la altura 1,0975."
    p.group = f'exposición {x:g},{z:g}'
    p.add(_frustum(8, 0.8, 0.92, 0.92, True, pi / 8), T(x, 0.1, z), G_TERRA, material=2)
    p.add(_frustum(8, 0.99, 0.99, 0.09, False, pi / 8), T(x, 1.015, z), G_TERRA, material=2)
    p.add(_circle(16), T(x, 1.0875, z) @ FLAT @ S(0.9, 0.9, 0.02), (0.25, 0.2, 0.12), material=2)
    for k in range(8):
        a = pi / 8 + (k + 0.5) * pi / 4
        face = T(x, 0.55, z) @ R(pi / 2 - a) @ T(0, 0, 0.8) @ R(0.13, 'x')
        p.add(_sil(_diamond()), face @ S(0.22, 0.3, 0.02), G_CREAM)
        p.add(_sil(_diamond()), face @ T(0, 0, 0.012) @ S(0.1, 0.14, 0.02), G_TEAL)
        continue
    p.group = 'recinto'

def _lantern(p, x, y, z):
    """Farol de jardín: poste, jaula de cuatro varillas, paneles de papel encendidos y techito."""
    p.group = f'lámpara {x:g}'
    p.flat_mesh(_circle(), x, 0.15, z, 0.24, 0.24, 0.05, G_TEAL, material=7)
    p.box((x, (0.15 + y - 0.34) / 2, z), (0.08, y - 0.34 - 0.15, 0.08), G_TEAL, material=7)
    p.box((x, y - 0.32, z), (0.62, 0.05, 0.62), G_TEAL, material=7)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((x + sx * 0.29, y + 0.02, z + sz * 0.29), (0.04, 0.68, 0.04), G_TEAL, material=7)
    for k in range(4):
        p.card(T(x, y + 0.02, z) @ R(k * pi / 2) @ T(0, 0, 0.29), 0.54, 0.62, 0.01, GLOW, emit=0.75)
    p.add(_frustum(4, 0.46, 0.0, 0.3, True, pi / 4), T(x, y + 0.36, z), G_TEAL, material=7)
    p.group = 'recinto'

def _globe(p, x, y, z):
    """Farolillo de papel colgado del techo alrededor de la bombilla central."""
    p.group = 'lámpara techo'
    top = CEILING_BOTTOM - 0.05
    p.box((x, (y + 0.55 + top) / 2, z), (0.03, top - y - 0.55, 0.03), INK)
    p.add(_ball(), T(x, y, z) @ S(0.52, 0.46, 0.52), GLOW, emit=0.75)
    for h in (-0.3, -0.15, 0.0, 0.15, 0.3):
        r = 0.52 * (1 - (h / 0.46) ** 2) ** 0.5 + 0.01
        p.add(_ring(1.0, 0.025), T(x, y + h, z) @ S(r), G_TEAL, material=7)
    for yy, s in ((y + 0.44, 1), (y - 0.44, -1)):
        p.add(_frustum(12, 0.2, 0.2, 0.08), T(x, yy - (0.04 if s > 0 else 0.04), z), G_TEAL, material=7)
    p.group = 'recinto'

def _basket(p, x, z, rng):
    """Cesta colgante con plantas que caen."""
    y = 4.35
    for k in range(3):
        a = k * 2 * pi / 3
        p.add(CUBE, _seg((x + 0.3 * cos(a), y + 0.28, z + 0.3 * sin(a)), (x, CEILING_BOTTOM - 0.01, z), 0.012), G_WOOD, material=6)
    p.add(_frustum(10, 0.16, 0.36, 0.3), T(x, y, z), G_TERRA, material=2)
    p.add(_frustum(10, 0.37, 0.37, 0.05, False), T(x, y + 0.27, z), G_TERRA, material=2)
    for k in range(7):
        a = k * 2 * pi / 7
        p.add(_leaf(), T(x, y + 0.28, z) @ R(a) @ R(-0.5, 'x') @ S(0.2, 0.26, 0.5), G_LEAF if k % 2 else G_LEAF2)
    for k in range(4):
        a = k * pi / 2 + 0.4
        top = np.array((x + 0.33 * cos(a), y + 0.25, z + 0.33 * sin(a)))
        length = float(rng.uniform(0.6, 1.1))
        bottom = top + np.array((0.15 * cos(a), -length, 0.15 * sin(a)))
        p.add(CUBE, _seg(top, bottom, 0.02), G_STEM)
        for t in np.linspace(0.2, 1, 4):
            pt = top + (bottom - top) * t
            p.add(_leaf(), T(*pt) @ R(a + pi / 2 * (1 if int(t * 4) % 2 else -1)) @ R(pi * 0.8, 'x') @ S(0.12, 0.15, 0.5), G_LEAF)
        continue

def _stones(p, rng):
    """Camino de piedras de papel sobre una curva de Bézier, de la puerta al centro del jardín."""
    ctrl = np.array([[0.0, 0.0, 4.75], [2.6, 0.0, 2.6], [-2.6, 0.0, -0.4], [0.0, 0.0, -3.3]])
    samples = [bezier(ctrl, u) for u in np.linspace(0, 1, 200)]
    lengths = np.cumsum([0.0] + [float(np.linalg.norm(b - a)) for a, b in zip(samples, samples[1:])])
    for k, s in enumerate(np.linspace(0, lengths[-1], 11)):
        q = samples[int(np.searchsorted(lengths, s - 1e-06).clip(0, 199))]
        circle = [(cos(a) * 0.44, sin(a) * 0.36) for a in np.linspace(0, 2 * pi, 18, endpoint=False)]
        outline = kit.ragged_outline(circle, rng, step=0.09, torn=0.025, cut=0.05, cut_step=0.3, center=(0, 0))
        stone = kit.star_sheet(outline, 1.0, center=(0, 0))
        p.add(stone, T(float(q[0]), 0.10200000000000001, float(q[2])) @ R(float(rng.uniform(0, pi))) @ FLAT @ S(1, 1, 0.02), (G_TERRA, G_CORAL)[k % 2], material=2)
        continue

def _fringe_border(p, spans=SPANS):
    """Pasto recortado en flecos al pie de las paredes."""
    for name, s0, s1 in spans:
        w = s1 - s0
        n = max(4, int(w / 0.09))
        rng = np.random.default_rng(int(abs(s0 * 10)) + len(name))
        heights = tuple((round(float(v), 3) for v in rng.uniform(0.1, 0.24, n)))
        lean = tuple((round(float(v), 3) for v in rng.uniform(-0.03, 0.03, n)))
        mesh = _fringe(round(w, 3), 0.05, heights, lean)
        p.add(mesh, _wall(name, (s0 + s1) / 2, 0.1, 0.085) @ S(1, 1, 0.5), G_LEAF)
        continue

@lru_cache(maxsize=None)
def _fringe(width, base, heights, lean):
    return kit.fringe(width, base, heights, lean, 0.02)

def _bench(p):
    """Banco de jardinero detrás del macetero izquierdo: tablero, estante, respaldo, macetas y regadera."""
    x, z0, z1, top = (-3.0, -7.62, -7.14, 0.98)
    zc, depth = ((z0 + z1) / 2, z1 - z0)
    p.box((x, top - 0.03, zc), (2.2, 0.06, depth), G_WOOD, material=6)
    p.box((x, 0.34, zc), (2.0, 0.05, depth - 0.06), G_WOOD, material=6)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((x + sx * 1.02, (top - 0.06 + 0.1) / 2, zc + sz * (depth / 2 - 0.04)), (0.07, top - 0.16, 0.07), G_WOOD, material=6)
    p.box((x, 1.28, z0 + 0.02), (2.2, 0.6, 0.04), G_WOOD, material=6)
    p.box((x, 1.5, z0 + 0.1), (2.2, 0.04, 0.16), G_WOOD, material=6)
    rng = np.random.default_rng(12)
    _pot(p, x - 0.75, top, zc, 0.16, 0.22, rng=rng, leaves=5)
    _pot(p, x - 0.35, top, zc + 0.05, 0.12, 0.17, rng=rng, leaves=5)
    for k, px in enumerate((x - 0.8, x - 0.45, x - 0.1, x + 0.3, x + 0.7)):
        _pot(p, px, 1.52, z0 + 0.1, 0.065, 0.1, rng=rng, leaves=4, tall=0.9)
    for k, (dx, color) in enumerate(((0.05, G_CORAL), (0.22, (0.98, 0.8, 0.3)), (0.39, G_TEAL))):
        p.card(T(x + dx, top + 0.002, zc + 0.08) @ R(0.15 * k - 0.1) @ FLAT @ T(0, 0, 0.002), 0.14, 0.2, 0.004, color)
    _watering_can(p, x + 0.65, top, zc)
    _pot(p, x - 0.4, 0.365, zc, 0.14, 0.2, plant=False)
    _pot(p, x + 0.2, 0.365, zc, 0.14, 0.2, plant=False)

def _watering_can(p, x, y, z):
    """Regadera de chapa pintada con el color de los toldos de la casa."""
    p.add(_frustum(14, 0.17, 0.15, 0.34), T(x, y, z), G_TEAL, material=7)
    p.add(_frustum(14, 0.155, 0.155, 0.02), T(x, y + 0.34, z), G_CREAM, material=7)
    p.add(CUBE, _seg((x + 0.12, y + 0.08, z), (x + 0.42, y + 0.4, z), 0.035), G_TEAL, material=7)
    p.add(_frustum(10, 0.03, 0.07, 0.06), T(x + 0.43, y + 0.4, z) @ R(-pi / 4, 'z'), G_TEAL, material=7)
    p.add(_ring(1.0, 0.15), T(x - 0.02, y + 0.38, z) @ R(pi / 2, 'x') @ S(0.14, 0.14, 0.14), G_TEAL, material=7)

def _sketch_paper(p, m, w, h, kind, rng):
    """Hoja de bocetos: curva de Bézier con su polígono de control, construcción de De Casteljau o una rosa
    polar. `m` en el centro de la hoja (z hacia afuera)."""
    p.card(m @ T(0, 0, 0.003), w, h, 0.006, CREAM)
    d = m @ T(0, 0, 0.009)
    if kind == 'bezier':
        ctrl = np.array([(-w * 0.38, -h * 0.3), (-w * 0.2, h * 0.38), (w * 0.25, -h * 0.38), (w * 0.38, h * 0.25)])
        p.polyline(d, list(ctrl), 0.012, 0.003, G_TEAL)
        for q in ctrl:
            p.add(_circle(8), d @ T(q[0], q[1], 0.003) @ S(0.035, 0.035, 0.006), G_CORAL)
        p.polyline(d, [bezier(ctrl, u) for u in np.linspace(0, 1, 24)], 0.022, 0.003, INK)
    elif kind == 'casteljau':
        ctrl = np.array([(-w * 0.38, -h * 0.32), (-w * 0.12, h * 0.36), (w * 0.2, h * 0.36), (w * 0.38, -h * 0.3)])
        p.polyline(d, [bezier(ctrl, u) for u in np.linspace(0, 1, 24)], 0.02, 0.003, INK)
        level = ctrl
        for color in (G_TEAL, G_LEAF, G_CORAL):
            p.polyline(d, list(level), 0.012, 0.003, color)
            level = np.array([a + (b - a) * 0.4 for a, b in zip(level[:-1], level[1:])])
        p.add(_circle(8), d @ T(level[0][0], level[0][1], 0.003) @ S(0.04, 0.04, 0.006), (0.98, 0.8, 0.3))
    else:
        r = min(w, h) * 0.42
        p.polyline(d, [(r * cos(3 * t) * cos(t), r * cos(3 * t) * sin(t)) for t in np.linspace(0, pi, 60)], 0.018, 0.003, G_CORAL)
        p.stroke(d, (-r, 0), (r, 0), 0.006, 0.003, G_TEAL)
        p.stroke(d, (0, -r), (0, r), 0.006, 0.003, G_TEAL)
    p.add(_circle(8), m @ T(0, h / 2 - 0.05, 0.014) @ S(0.03, 0.03, 0.01), (G_CORAL, G_TEAL, (0.98, 0.8, 0.3))[int(rng.integers(3))])

def _desk(p):
    """Mesa de bocetos detrás del macetero derecho: tablero inclinado con hojas de curvas, lápiz y plantilla."""
    x, z0, z1, top = (3.0, -7.62, -7.14, 0.95)
    zc, depth = ((z0 + z1) / 2, z1 - z0)
    for sx in (-1, 1):
        p.box((x + sx * 1.0, (top + 0.1) / 2, zc), (0.08, top - 0.1, depth - 0.08), G_WOOD, material=6)
    p.box((x, 0.4, zc), (2.0, 0.05, 0.05), G_WOOD, material=6)
    board = T(x, top + 0.12, zc) @ R(-1.05, 'x')
    p.card(board, 2.2, depth + 0.16, 0.05, G_WOOD, material=6)
    on = board @ T(0, 0, 0.025)
    rng = np.random.default_rng(31)
    for dx, kind in ((-0.6, 'bezier'), (0.05, 'casteljau'), (0.68, 'rose')):
        _sketch_paper(p, on @ T(dx, 0.02, 0) @ R(float(rng.uniform(-0.06, 0.06)), 'z'), 0.58, 0.5, kind, rng)
    curve = [(-0.3, -0.06), (0.3, -0.06), (0.3, 0.02), (0.12, 0.05), (-0.05, 0.02), (-0.18, 0.09), (-0.3, 0.05)]
    p.add(_sil(tuple(curve)), on @ T(-0.6, -0.32, 0.012) @ S(1, 1, 0.01), G_TEAL)
    _pencil(p, on @ T(0.5, -0.3, 0), 0.5, G_CORAL, G_TEAL)

def _corkboard(p, wall, s, y0, w, h, rng):
    m = _wall(wall, s, y0 + h / 2, 0.0)
    p.card(m @ T(0, 0, 0.03), w, h, 0.04, GARDEN_PAL['subfloor'], material=2)
    for side in (-1, 1):
        p.card(m @ T(side * (w / 2 + 0.05), 0, 0.035), 0.1, h + 0.2, 0.07, G_WOOD, material=6)
        p.card(m @ T(0, side * (h / 2 + 0.05), 0.035), w + 0.2, 0.1, 0.07, G_WOOD, material=6)
    on = m @ T(0, 0, 0.05)
    for dx, dy, kind in ((-w * 0.27, h * 0.17, 'bezier'), (w * 0.22, h * 0.2, 'casteljau'), (-w * 0.05, -h * 0.25, 'rose')):
        _sketch_paper(p, on @ T(dx, dy, 0) @ R(float(rng.uniform(-0.08, 0.08)), 'z'), w * 0.4, h * 0.42, kind, rng)

def _surface_poster(p, wall, s, y0, w, h):
    """Lámina de una superficie paramétrica en alambre (curvas u y v)."""
    m = _plaque(p, wall, s, y0, w, h, G_TEAL)

    def f(u, v):
        x = (u - 0.5) * w * 0.62 + (v - 0.5) * w * 0.28
        y = (v - 0.5) * h * 0.38 + 0.32 * sin(2 * pi * u) * cos(pi * (v - 0.5)) - 0.05
        return (x, y)
    for k, u in enumerate(np.linspace(0, 1, 9)):
        p.polyline(m, [f(u, v) for v in np.linspace(0, 1, 14)], 0.02, 0.004, G_TEAL if k % 4 else G_CORAL)
    for k, v in enumerate(np.linspace(0, 1, 7)):
        p.polyline(m, [f(u, v) for u in np.linspace(0, 1, 20)], 0.02, 0.004, G_TEAL if k % 3 else G_CORAL)

def _tool_rack(p, s, y0, w):
    """Listón con herramientas de jardín recortadas: rastrillo, pala, horquilla y desplantador."""
    m = _wall('front', s, y0, 0.0)
    p.card(m @ T(0, 0, 0.04), w, 0.16, 0.08, G_WOOD, material=6)
    on = m @ T(0, 0, 0.09)
    for k, kind in enumerate(('rake', 'spade', 'fork', 'trowel')):
        x = -w * 0.36 + k * w * 0.24
        p.card(on @ T(x, 0.12, 0.02), 0.05, 0.1, 0.06, INK)
        handle = 1.3 if kind in ('rake', 'spade') else 0.45
        p.stroke(on, (x, 0.1), (x, 0.1 - handle), 0.07, 0.03, G_WOOD, material=6)
        tip = 0.1 - handle
        if kind == 'rake':
            p.stroke(on @ T(0, 0, 0.01), (x - 0.3, tip), (x + 0.3, tip), 0.07, 0.03, SILVER, material=4)
            for t in np.linspace(-0.27, 0.27, 7):
                p.stroke(on @ T(0, 0, 0.01), (x + t, tip), (x + t, tip - 0.15), 0.025, 0.02, SILVER, material=4)
            continue
        if kind == 'spade':
            blade = _sil(((-0.16, 0.0), (0.16, 0.0), (0.14, -0.32), (0.0, -0.42), (-0.14, -0.32)))
            p.add(blade, on @ T(x, tip + 0.02, 0.01) @ S(1, 1, 0.02), SILVER, material=4)
            continue
        if kind == 'fork':
            p.stroke(on @ T(0, 0, 0.01), (x - 0.1, tip), (x + 0.1, tip), 0.05, 0.02, SILVER, material=4)
            for t in (-0.09, -0.03, 0.03, 0.09):
                p.stroke(on @ T(0, 0, 0.01), (x + t, tip), (x + t, tip - 0.2), 0.025, 0.02, SILVER, material=4)
            continue
        blade = _sil(((-0.08, 0.0), (0.08, 0.0), (0.06, -0.18), (0.0, -0.28), (-0.06, -0.18)))
        p.add(blade, on @ T(x, tip + 0.02, 0.01) @ S(1, 1, 0.02), SILVER, material=4)
        continue

def garden(world):
    """Interior de la casa coral (escena 'garden'): jardín de curvas."""
    world._group = 'recinto'
    p = _Parts(seed=47)
    pal = GARDEN_PAL
    rng = np.random.default_rng(5)
    _shell(world, p, pal)
    _floor_tiles(p, ((0.86, 0.8, 0.64), (0.8, 0.74, 0.58)), size=1.6, gap=0.06)
    _stones(p, np.random.default_rng(9))
    _fringe_border(p)
    holes = [('back', -6.9, 6.9, 1.0, 5.6), ('front', -6.6, -2.4, 2.3, 4.3), ('front', 2.6, 6.6, 2.4, 3.6), ('front', -2.7, 2.7, 0.0, 6.0)]
    for side in ('left', 'right'):
        holes += [(side, -5.8, -2.4, 1.2, 4.75), (side, 1.8, 5.2, 1.2, 4.75), (side, -1.9, 1.1, 1.5, 4.2)]

    def place(name, s, y, row):
        sprig = _wall(name, s, y, 0.006)
        a = float(rng.uniform(-0.5, 0.5))
        _leaf_at(p, sprig @ T(0, 0, 0.003), a - 0.55, 0.2, (0.55, 0.68, 0.48))
        _leaf_at(p, sprig @ T(0, 0, 0.003), a + 0.55, 0.2, (0.55, 0.68, 0.48))
        if row % 2:
            p.add(_circle(10), sprig @ T(0, 0.05, 0.012) @ S(0.06, 0.06, 0.01), G_CORAL)
    _motifs(p, holes, 1.5, 5.2, 0.9, place)
    trellis = _wall('back', 0, 1.25, 0.0)
    _lattice(p, trellis, 13.4, 4.2)
    vines = _wall('back', 0, 0, 0.1)
    for pts in (((-4.2, 1.1), (-5.6, 3.0), (-3.0, 4.2), (-6.2, 5.3)), ((-1.8, 1.1), (-0.6, 2.6), (-2.6, 3.8), (-0.4, 5.2)), ((1.8, 1.1), (0.4, 2.8), (2.8, 3.6), (0.6, 5.3)), ((4.2, 1.1), (5.8, 2.6), (3.2, 4.4), (6.2, 5.2))):
        _vine(p, vines, pts, rng)
    _vine(p, _wall('front', 0, 0, 0.12), ((2.15, 0.3), (2.9, 7.4), (-2.9, 7.4), (-2.15, 0.3)), rng, step=0.3)
    for name in ('left', 'right'):
        for pts in (((7.6, 0.3), (7.0, 2.5), (7.8, 4.0), (6.6, 5.6)), ((-7.6, 0.3), (-7.0, 2.2), (-7.8, 4.2), (-6.8, 5.5))):
            _vine(p, _wall(name, 0, 0, 0.08), pts, rng)
    for x, z in world.display_positions:
        _planter(p, x, z)
        for sx in (-1, 1):
            _pot(p, x + sx * 0.9, FLOOR_TOP, z + 0.9, 0.19, 0.3, rng=rng, leaves=6)
    _bench(p)
    _desk(p)
    for name in ('left', 'right'):
        _window(p, name, -4.1, 1.75, 1.9, 2.5, pal, 'awning')
        _window(p, name, 3.5, 1.75, 1.9, 2.5, pal, 'awning')
    _corkboard(p, 'left', -0.4, 1.85, 2.6, 2.0, rng)
    _surface_poster(p, 'right', -0.4, 1.85, 2.6, 2.0)
    _tool_rack(p, -4.5, 3.9, 3.6)
    m = _wall('front', 4.6, 2.75, 0.0)
    p.card(m @ T(0, 0, 0.22), 3.4, 0.06, 0.44, G_WOOD, material=6)
    for side in (-1, 1):
        p.add(_sil(((0.0, 0.0), (0.4, 0.0), (0.0, -0.36))), m @ T(side * 1.3, -0.03, 0) @ R(-pi / 2, 'y') @ S(1, 1, 0.05), G_WOOD, material=6)
    for k, dx in enumerate((-1.2, -0.4, 0.4, 1.2)):
        _pot(p, 4.6 - dx, 2.78, IN - 0.22, 0.17, 0.26, color=(G_TERRA, G_CORAL, G_CREAM, G_TERRA)[k], rng=rng, leaves=6)
    for x in (-6.3, 6.3):
        for z in (-1.9, 1.9):
            _basket(p, x, z, rng)
    for x, y, z in ROOM_POINTS[:2]:
        _lantern(p, x, y, z)
    _globe(p, *ROOM_POINTS[2])
    for z0, z1 in zip(BEAM_Z, BEAM_Z[1:]):
        zc, depth = ((z0 + z1) / 2, z1 - z0 - 0.9)
        p.flat(0, CEILING_BOTTOM - 0.005, zc, 13.0, depth, 0.01, pal['sky'], material=0, emit=0.55)
        for x in np.arange(-6.5, 6.51, 1.3):
            p.flat(float(x), CEILING_BOTTOM - 0.015, zc, 0.07, depth + 0.1, 0.03, G_WOOD, material=6)
        for dz in (-depth / 2, 0.0, depth / 2):
            p.flat(0, CEILING_BOTTOM - 0.015, zc + dz, 13.07, 0.07, 0.03, G_WOOD, material=6)
    _commit(world, 'pi_garden', p)
