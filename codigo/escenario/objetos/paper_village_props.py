"Relleno del pueblo: objetos de papel y cartón para los huecos de la página izquierda y la orilla este ."
from functools import lru_cache
from math import atan2, cos, pi, sin
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, scale as S, translate as T
from escenario.objetos.paper_props import CREAM, INK, KRAFT, KRAFT_B, KRAFT_DARK, MASKING, RED, STRIPE, TEAL, WICKER, WOOD, I4, _along, _box_walls, _flat_shaded, _frame, _ground, _lay, _merge, _mesh, _rect, _sheet_grid, _stick_mesh, basket_meshes, prism
PAPER_FILL_PUEBLO = True
WOOD_DARK = (0.52, 0.35, 0.21)
PAINT = (0.15, 0.56, 0.6)
GREEN_PAINT = (0.36, 0.58, 0.4)
ORANGE = (0.96, 0.55, 0.16)
GRAPE = (0.5, 0.25, 0.52)
BANANA = (0.98, 0.82, 0.32)
LEAF = (0.36, 0.63, 0.31)
LEAF_DARK = (0.27, 0.52, 0.27)
LEAF_LIGHT = (0.62, 0.8, 0.42)
SOIL = (0.62, 0.46, 0.3)
HAY = (0.93, 0.8, 0.44)
HAY_DARK = (0.83, 0.65, 0.3)
STONE_TONES = ((0.7, 0.68, 0.62), (0.6, 0.61, 0.6), (0.76, 0.7, 0.58))
STONE_LIGHT = (0.88, 0.82, 0.7)
STONE_DARK = (0.66, 0.58, 0.47)
WATER = (0.22, 0.66, 0.76)
ROOF = (0.84, 0.29, 0.22)
ROOF_DARK = (0.6, 0.18, 0.14)
ROPE = (0.86, 0.76, 0.55)
IRON = (0.3, 0.29, 0.3)
SHIRT = (0.55, 0.72, 0.86)
DENIM = (0.27, 0.4, 0.64)
CORAL = (0.89, 0.3, 0.22)
GOLD = (1.0, 0.7, 0.22)
PINK = (0.96, 0.76, 0.76)
TERRACOTTA = (0.8, 0.42, 0.26)
PETALS = ((0.95, 0.45, 0.55), (0.98, 0.8, 0.3), (0.97, 0.95, 0.9), (0.75, 0.45, 0.85))

class _Parts:
    """Piezas de un modelo agrupadas por acabado: {(color, material, sombra): [(malla, matriz), ...]}."""

    def __init__(self):
        self.parts = {}

    def add(self, mesh, m, color, material=1, cast=True):
        self.parts.setdefault((color, material, cast), []).append((mesh, np.asarray(m, np.float32)))

    def baked(self):
        return tuple(((key, _merge(parts)) for key, parts in self.parts.items()))

def _rod(a, b, r, sides=6):
    """Palito redondo (o cuadrado con sides=4) de `a` a `b`: (malla, matriz)."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    d = b - a
    length = float(np.linalg.norm(d))
    normal = (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 * length and abs(d[2]) > 0.5 * length else (0.0, 0.0, 1.0)
    if abs(d[1]) < 0.1 * length and abs(d[0]) > 0.5 * length:
        normal = (0.0, 1.0, 0.0)
    return (prism(sides, r, r, round(length, 4), pi / sides), _along(d, normal, a))

def _stick(a, b, width, normal):
    """Palito de helado de `a` a `b` con la cara hacia `normal`: (malla, matriz)."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    return (_stick_mesh(round(float(np.linalg.norm(b - a)), 4), width), _along(b - a, normal, (a + b) / 2))

def _plate(points, thickness):
    """Lámina plana convexa con esquinas 3D (en orden, antihorario visto desde el lado de su cara): (malla,
    matriz)."""
    p = np.asarray(points, np.float64)
    origin = p.mean(0)
    x = p[1] - p[0]
    x /= np.linalg.norm(x)
    n = np.cross(p[1] - p[0], p[-1] - p[0])
    n /= np.linalg.norm(n)
    y = np.cross(n, x)
    flat = [(float((q - origin) @ x), float((q - origin) @ y)) for q in p]
    return (kit.sheet(flat, thickness), _frame(x, y, n, origin))

def _circle(r, n=20, phase=0.0):
    return [(r * cos(phase + 2 * pi * k / n), r * sin(phase + 2 * pi * k / n)) for k in range(n)]

@lru_cache(maxsize=None)
def annulus(r_in, r_out, thickness, n=24):
    """Aro plano (en XY) con el hueco recortado: rueda, brocal."""
    outer, inner = (_circle(r_out, n), _circle(r_in, n))
    triangles = []
    for k in range(n):
        o0, o1, i0, i1 = (outer[k], outer[(k + 1) % n], inner[k], inner[(k + 1) % n])
        triangles += [(o0, o1, i1), (o0, i1, i0)]
    return kit.extrude(triangles, [outer, inner[::-1]], thickness)

@lru_cache(maxsize=None)
def ball(sides, rings, rib=0.0, squash=1.0):
    """Bolita de papel plegado en gajos (radio 1, facetada): `rib` hunde un meridiano de cada dos (calabazas)."""

    def p(i, j):
        th, ph = (pi * j / rings, 2 * pi * i / sides)
        r = 1 - (rib if i % 2 else 0.0)
        return np.array((r * sin(th) * cos(ph), cos(th) * squash, r * sin(th) * sin(ph)))
    triangles = []
    for i in range(sides):
        for j in range(rings):
            a, b, c, d = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1))
            if j > 0:
                triangles.append((a, b, c))
            if j < rings - 1:
                triangles.append((a, c, d))
    return _flat_shaded(triangles)

@lru_cache(maxsize=None)
def tube(points, radii, sides=5):
    """Tubo facetado a lo largo de una polilínea (tupla de puntos 3D) con un radio por punto (0 cierra en
    punta): plátanos, tallos y soga."""
    pts = np.asarray(points, np.float64)
    rings = []
    for k, (c, r) in enumerate(zip(pts, radii)):
        t = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
        t /= np.linalg.norm(t)
        u = np.cross(t, (0.0, 0.0, 1.0) if abs(t[2]) < 0.9 else (1.0, 0.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        rings.append([c + r * (cos(2 * pi * s / sides) * u + sin(2 * pi * s / sides) * v) for s in range(sides)])
        continue
    vertices, indices = ([], [])

    def face(poly, center):
        poly = [np.asarray(q) for q in poly]
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        if np.linalg.norm(n) < 1e-12:
            n = np.cross(poly[2] - poly[0], poly[3] - poly[0]) if len(poly) > 3 else n
        size = np.linalg.norm(n)
        if size < 1e-12:
            return
        n /= size
        if n @ (np.mean(poly, 0) - center) < 0:
            n = -n
        k = len(vertices)
        vertices.extend(((*q, *n, 0.5 + 0.5 * q[0], 0.5 + 0.5 * q[1]) for q in poly))
        indices.extend((k + i for tri in kit._facing(poly, n) for i in tri))
    for k in range(len(pts) - 1):
        center = (pts[k] + pts[k + 1]) / 2
        for s in range(sides):
            quad = [rings[k][s], rings[k][(s + 1) % sides], rings[k + 1][(s + 1) % sides], rings[k + 1][s]]
            if radii[k] == 0:
                quad = [quad[0], quad[2], quad[3]]
            elif radii[k + 1] == 0:
                quad = quad[:3]
            face(quad, center)
    for k, out in ((0, pts[0] - pts[1]), (len(pts) - 1, pts[-1] - pts[-2])):
        if radii[k] > 0:
            face(rings[k], pts[k] - out)
    return (np.array(vertices, np.float32), np.array(indices, np.uint32))

def _tube_inside(sides, r, h):
    """Pared interior de un cilindro (normales hacia el eje): el hueco del pozo."""
    v, i = prism(sides, r, r, h, 0.0, False, False)
    v = v.copy()
    v[:, 3:6] *= -1
    return (v, i.reshape(-1, 3)[:, ::-1].reshape(-1).copy())

def _insert(p, sub, m):
    """Suma las piezas de otro armado (`_Parts`) movidas con la matriz `m`."""
    for (color, material, cast), items in sub.parts.items():
        for mesh, mm in items:
            p.add(mesh, m @ mm, color, material, cast)

def _fringe_tuft(width, n, height, rng, lean=0.0, thickness=0.012):
    heights = rng.uniform(0.6, 1.0, n) * height
    return kit.fringe(width, height * 0.15, heights, lean + rng.uniform(-0.015, 0.015, n), thickness)

@lru_cache(maxsize=None)
def _model(kind, variant=0):
    parts = _Parts()
    BUILDERS[kind](parts, variant)
    return parts.baked()

def _place(world, kind, m, variant=0):
    """Pone el modelo `kind` (armado una sola vez) con la matriz `m`."""
    for k, ((color, material, cast), data) in enumerate(_model(kind, variant)):
        world.add(_mesh(world, f'vprops_{kind}_{variant}_{k}', data), m, color, material=material, cast=cast)

def _fruit_ball(parts, center, r, color, sides=8, rings=5, squash=0.92, stem=False, rng=None):
    parts.add(ball(sides, rings, 0.0, squash), T(*center) @ S(r), color)
    if stem:
        tilt = rng.uniform(-0.4, 0.4) if rng is not None else 0.2
        top = np.asarray(center) + (0, r * squash * 0.92, 0)
        parts.add(*_rod(top, top + (0.012 * sin(tilt), r * 0.55, 0.012 * cos(tilt)), 0.007, 4), WOOD_DARK, material=6)

def _heap(parts, kind, w, d, y0, seed):
    """Fruta amontonada sobre un falso fondo de w x d a la altura y0 (marco local del cajón)."""
    rng = np.random.default_rng(seed)
    if kind in ('manzanas', 'naranjas'):
        r = 0.058 if kind == 'manzanas' else 0.062
        color = RED if kind == 'manzanas' else ORANGE
        step = 2 * r * 1.02
        nx, nz = (max(1, int(w / step)), max(1, int(d / step)))
        for layer in range(2):
            cx, cz = (nx - layer, nz - layer)
            for i in range(cx):
                for j in range(cz):
                    x = (i - (cx - 1) / 2) * step + rng.uniform(-0.008, 0.008)
                    z = (j - (cz - 1) / 2) * step + rng.uniform(-0.008, 0.008)
                    y = y0 + r * (0.9 + 1.45 * layer)
                    if kind == 'manzanas':
                        _fruit_ball(parts, (x, y, z), r, color, 8, 5, 0.9, stem=rng.random() < 0.6, rng=rng)
                    else:
                        _fruit_ball(parts, (x, y, z), r, color, 10, 6, 0.95)
        if kind == 'manzanas':
            leaf = kit.silhouette([(0, 0), (0.025, 0.03), (0, 0.075), (-0.025, 0.03)], 0.008)
            for k in range(2):
                parts.add(leaf, T((k - 0.5) * step, y0 + r * 2.4, 0.02) @ R(k * 2.1) @ R(-1.2, 'x'), LEAF, cast=False)
    elif kind == 'uvas':
        for k, (x, z, yaw) in enumerate(((-w / 4, -0.02, 0.3), (0.03, 0.05, -0.5), (w / 4, -0.03, 1.9))):
            root = T(x, y0 + 0.03, z) @ R(yaw) @ R(pi / 2 - 0.15, 'x')
            for i in range(5):
                n = max(1, 5 - i)
                for j in range(n):
                    a = 2 * pi * j / n + i * 0.7
                    rr = 0.028 * (n - 1) / 2.2
                    parts.add(ball(6, 4), root @ T(rr * cos(a), -i * 0.034, rr * sin(a)) @ S(0.026), GRAPE)
            parts.add(*_rod((root @ np.array((0, 0, 0, 1.0)))[:3], (root @ np.array((0, 0.05, 0, 1.0)))[:3], 0.006, 4), WOOD_DARK, material=6)
            leaf = kit.silhouette([(0, 0), (0.04, 0.02), (0.05, 0.06), (0.02, 0.055), (0, 0.085), (-0.02, 0.055), (-0.05, 0.06), (-0.04, 0.02)], 0.008)
            parts.add(leaf, root @ T(0, 0.04, -0.02) @ R(0.6, 'x') @ R(0.4, 'z'), LEAF, cast=False)
            continue
    elif kind == 'platanos':
        arc = [(0.0, 0.0, 0.0)]
        for s in np.linspace(0.1, 1, 7):
            a = s * 1.1
            arc.append((0.12 * sin(a), 0.12 * (1 - cos(a)), 0.0))
        radii = [0.012] + [0.022 * (sin(pi * s) ** 0.35 * 0.85 + 0.15) for s in np.linspace(0.1, 1, 7)]
        radii[-1] = 0.0
        banana = tube(tuple(map(tuple, arc)), tuple(radii), 5)
        for k, (x, z, yaw) in enumerate(((-w / 4, -0.06, 0.2), (w / 4, 0.06, -2.7))):
            root = T(x, y0 + 0.02, z) @ R(yaw)
            for b in range(4):
                parts.add(banana, root @ R((b - 1.5) * 0.28) @ T(0, 0.006 * (b % 2), 0) @ R(0.2, 'z'), BANANA)
            parts.add(*_rod((root @ np.array((0, 0, 0, 1.0)))[:3], (root @ np.array((-0.04, 0.02, 0, 1.0)))[:3], 0.014, 5), LEAF_DARK)
CART_L, CART_W, CART_FLOOR, CART_SIDE = (1.5, 0.86, 0.52, 0.2)
WHEEL_R = 0.36
AWNING_X, AWNING_Z, AWNING_TOP, AWNING_CROWN = (0.85, 0.58, 1.6, 0.1)
CRATE = (0.6, 0.19, 0.34)

@lru_cache(maxsize=None)
def wheel(radius, spokes=8, thickness=0.035):
    """Rueda de cartón: aro recortado, rayos de tiras y maza (en el plano XY, eje z)."""
    rim = annulus(radius * 0.8, radius, thickness, 28)
    spoke = kit.sheet(_rect(radius * 0.1, radius * 0.82), thickness * 0.8)
    parts = [(rim, I4)]
    parts += [(spoke, R(k * pi / spokes, 'z')) for k in range(spokes)]
    parts.append((prism(10, radius * 0.16, radius * 0.16, thickness * 2.4, 0.0), T(0, 0, -thickness * 1.2) @ R(pi / 2, 'x')))
    return _merge(parts)

@lru_cache(maxsize=None)
def slat_crate(w, h, d, t=0.022):
    """Cajón de listones: cuatro paredes con una ranura a lo largo (cantos del corte a la vista)."""

    def wall(length):
        return kit.wall(length, h, [(-length / 2 + 0.045, length / 2 - 0.045, h * 0.38, h * 0.58)], t)
    parts = []
    for s in (-1, 1):
        parts.append((wall(w), T(0, 0, s * (d / 2 - t / 2)) @ R(0 if s > 0 else pi)))
        parts.append((wall(d - 2 * t), T(s * (w / 2 - t / 2), 0, 0) @ R(s * pi / 2)))
    parts.append((kit.sheet(_rect(w, d), t), _lay(T(0, t / 2, 0))))
    return _merge(parts)

def _awning_meshes():
    """Toldo de la carreta: tela a rayas (abombada de adelante hacia atrás) en dos tonos."""
    stripes = ([], [])
    count = 8
    for s in range(count):
        uu, vv = np.meshgrid(np.linspace(s / count, (s + 1) / count, 3), np.linspace(0, 1, 9))
        y = AWNING_TOP + AWNING_CROWN * np.sin(np.pi * vv)
        points = np.stack(((uu - 0.5) * 2 * AWNING_X, y, (vv - 0.5) * 2 * AWNING_Z), axis=2)
        edges = ['first_row', 'last_row'] + (['first_col'] if s == 0 else []) + (['last_col'] if s == count - 1 else [])
        stripes[s % 2].append((_sheet_grid(points, np.stack((uu * 3, vv * 2), axis=2), 0.018, edges), I4))
        continue
    return (_merge(stripes[0]), _merge(stripes[1]))

def _build_cart(p, _):
    L, W, F, H = (CART_L, CART_W, CART_FLOOR, CART_SIDE)
    p.add(kit.sheet(_rect(L, W), 0.04), _lay(T(0, F - 0.02, 0)), WOOD, 6)
    for z in (-0.28, 0.28):
        p.add(*_rod((-L / 2 - 0.02, F - 0.07, z), (L / 2 + 0.02, F - 0.07, z), 0.03, 4), WOOD_DARK, 6)
    p.add(_box_walls(L, H, W, 0.03), T(0, F, 0), PAINT, 7)
    for s in (-1, 1):
        p.add(*_stick((-L / 2, F + H + 0.012, s * (W / 2 - 0.015)), (L / 2, F + H + 0.012, s * (W / 2 - 0.015)), 0.06, (0, 1, 0)), CREAM, 2)
        p.add(*_stick((s * (L / 2 - 0.015), F + H + 0.014, -W / 2), (s * (L / 2 - 0.015), F + H + 0.014, W / 2), 0.06, (0, 1, 0)), CREAM, 2)
    for k, (x, color) in enumerate(((-0.45, RED), (0.0, ORANGE), (0.45, BANANA))):
        disk = kit.sheet(_circle(0.06, 14), 0.008)
        p.add(disk, T(x, F + H * 0.52, W / 2 + 0.02), color, 1, False)
        p.add(kit.sheet([(0, 0), (0.03, 0.015), (0.045, 0.04), (0.01, 0.03)], 0.008), T(x + 0.01, F + H * 0.52 + 0.05, W / 2 + 0.025), LEAF, 1, False)
    for s in (-1, 1):
        p.add(wheel(WHEEL_R), T(-0.15, WHEEL_R, s * (W / 2 + 0.06)), KRAFT, 2)
    p.add(*_rod((-0.15, WHEEL_R, -W / 2 - 0.1), (-0.15, WHEEL_R, W / 2 + 0.1), 0.025, 8), WOOD_DARK, 6)
    for z in (-0.3, 0.3):
        p.add(*_rod((-0.62, F - 0.06, z), (-0.62, 0.0, z), 0.028, 4), WOOD_DARK, 6)
        p.add(*_rod((L / 2 - 0.1, F - 0.07, z), (L / 2 + 0.42, F - 0.03, z * 0.8), 0.026, 6), WOOD_DARK, 6)
        p.add(*_rod((L / 2 + 0.42, F - 0.03, z * 0.8), (L / 2 + 0.55, F - 0.02, z * 0.8), 0.034, 8), CREAM, 2)
        p.add(*_rod((L / 2 + 0.25, F - 0.05, z * 0.85), (L / 2 + 0.25, 0.0, z * 0.85), 0.022, 4), WOOD_DARK, 6)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = (sx * (L / 2 - 0.06), sz * (W / 2 - 0.045))
            top = AWNING_TOP + AWNING_CROWN * sin(pi * (sz * z + AWNING_Z) / (2 * AWNING_Z)) - 0.012
            p.add(*_rod((x, F, z), (x, top, z), 0.022, 6), WOOD, 6)
    stripes_a, stripes_b = _awning_meshes()
    p.add(stripes_a, I4, RED, 5)
    p.add(stripes_b, I4, STRIPE, 5)
    valance = kit.scalloped_strip(2 * AWNING_X, 0.06, 9, 0.045, 0.015)
    for s in (-1, 1):
        p.add(valance, T(0, AWNING_TOP - 0.045, s * (AWNING_Z + 0.012)) @ R(0 if s > 0 else pi), RED, 5)
    w, h, d = CRATE
    p.add(_box_walls(L - 0.1, 0.1, d + 0.02, 0.03), T(0, F, -0.2), KRAFT_B, 2)
    p.add(kit.sheet(_rect(L - 0.1, d + 0.02), 0.03), _lay(T(0, F + 0.1 + 0.015, -0.2)), KRAFT_B, 2)
    for k, (x, z, fruit) in enumerate(((-0.36, 0.2, 'manzanas'), (0.36, 0.2, 'naranjas'), (-0.36, -0.2, 'uvas'), (0.36, -0.2, 'platanos'))):
        y = F + (0.13 if z < 0 else 0.0)
        m = T(x, y, z)
        p.add(slat_crate(w, h, d), m, WOOD, 6)
        p.add(kit.sheet(_rect(w - 0.05, d - 0.05), 0.015), m @ _lay(T(0, h - 0.08, 0)), KRAFT_DARK, 2, False)
        sub = _Parts()
        _heap(sub, fruit, w - 0.07, d - 0.07, h - 0.07, 7 + k)
        _insert(p, sub, m)
    stick_base = np.array((-0.5, F + h + 0.05, 0.28))
    p.add(*_rod(stick_base, stick_base + (0, 0.2, 0), 0.006, 4), WOOD, 6)
    card = T(*stick_base + (0, 0.22, 0.008))
    p.add(kit.sheet(_rect(0.16, 0.1), 0.008), card, CREAM, 1, False)
    for y, length in ((0.018, 0.1), (-0.018, 0.07)):
        p.add(kit.sheet(_rect(length, 0.014), 0.003), card @ T(0, y, 0.006), INK, 1, False)
    body, _ = basket_meshes()
    basket = T(-L / 2 - 0.32, 0.0, 0.1) @ R(0.4)
    p.add(body, basket, WICKER, 5)
    sub = _Parts()
    _heap(sub, 'manzanas', 0.38, 0.24, 0.2, 3)
    _insert(p, sub, basket)
GARDEN = (3.0, 2.2)
FURROW_L, FURROW_W, FURROW_H = (2.45, 0.46, 0.13)
FURROWS = (-0.62, 0.0, 0.62)

def _furrow():
    """Surco de cartón: lomo con grosor y tapas recortadas en los extremos."""
    xs, zs = (np.linspace(-FURROW_L / 2, FURROW_L / 2, 9), np.linspace(-FURROW_W / 2, FURROW_W / 2, 9))
    xx, zz = np.meshgrid(xs, zs, indexing='ij')
    yy = FURROW_H * np.clip(1 - (2 * zz / FURROW_W) ** 2, 0, 1) ** 0.6
    uv = np.stack(((xx / FURROW_L + 0.5) * 3, zz / FURROW_W + 0.5), axis=2)
    shell = _sheet_grid(np.stack((xx, yy, zz), axis=2), uv, 0.02, ['first_row', 'last_row'])
    profile = [(z, FURROW_H * max(0.0, 1 - (2 * z / FURROW_W) ** 2) ** 0.6) for z in zs]
    cap = kit.silhouette([(-FURROW_W / 2, 0)] + profile[1:-1] + [(FURROW_W / 2, 0)], 0.02)
    end_a = _frame((0, 0, 1), (0, 1, 0), (-1, 0, 0), (-FURROW_L / 2, 0, 0))
    end_b = _frame((0, 0, -1), (0, 1, 0), (1, 0, 0), (FURROW_L / 2, 0, 0))
    return _merge([(shell, I4), (cap, end_a), (cap, end_b)])

def _fence(p, a, b, height=0.5, step=0.5, gap=None):
    """Tramo de cerca de `a` a `b` (x, z en el suelo): estacas cuadradas con punta y dos listones por fuera
    (hacia la izquierda de a->b). `gap` = (desde, hasta) en metros: tramo sin listones (portón aparte)."""
    a, b = (np.array((a[0], 0.0, a[1])), np.array((b[0], 0.0, b[1])))
    d = b - a
    length = float(np.linalg.norm(d))
    u = d / length
    out = np.array((u[2], 0.0, -u[0]))
    n = max(1, int(round(length / step)))
    stations = [length * k / n for k in range(n + 1)]
    if gap is not None:
        stations = [s for s in stations if not gap[0] - 0.15 < s < gap[1] + 0.15] + list(gap)
    for s in stations:
        c = a + u * s
        p.add(prism(4, 0.042, 0.042, height, pi / 4), T(*c), WOOD, 6)
        p.add(prism(4, 0.042, 0.0, 0.06, pi / 4), T(*c + (0, height, 0)), WOOD, 6)
    for y in (height * 0.32, height * 0.74):
        spans = [(0.0, length)] if gap is None else [(0.0, gap[0]), (gap[1], length)]
        for s0, s1 in spans:
            if s1 - s0 > 0.05:
                p.add(*_stick(a + u * s0 + out * 0.045 + (0, y, 0), a + u * s1 + out * 0.045 + (0, y, 0), 0.065, out), WOOD, 6)

def _cabbage(p, m):
    p.add(ball(8, 5, 0.0, 0.85), m @ T(0, 0.085, 0) @ S(0.085), LEAF_LIGHT)
    leaf = kit.silhouette([(0, 0), (0.06, 0.03), (0.075, 0.09), (0.04, 0.14), (0, 0.15), (-0.04, 0.14), (-0.075, 0.09), (-0.06, 0.03)], 0.012)
    for k in range(6):
        p.add(leaf, m @ R(k * pi / 3 + 0.2) @ T(0, 0.02, 0.045) @ R(0.95 + 0.12 * (k % 2), 'x'), LEAF)

def _carrot(p, m, rng):
    p.add(prism(6, 0.036, 0.028, 0.045), m @ T(0, -0.01, 0), ORANGE)
    for k in range(2):
        frond = _fringe_tuft(0.09, 4, 0.2, rng)
        p.add(frond, m @ T(0, 0.03, 0) @ R(k * pi / 2 + rng.uniform(-0.3, 0.3)), LEAF_DARK, 1, False)

def _lettuce(p, m):
    leaf = kit.silhouette([(0, 0)] + [(0.075 * cos(a) * (1 + 0.16 * sin(9 * a)), 0.07 + 0.075 * sin(a) * (1 + 0.16 * sin(9 * a))) for a in np.linspace(-pi / 2 + 0.5, 3 * pi / 2 - 0.5, 25)], 0.01)
    for layer, (tilt, size, color) in enumerate(((1.3, 1.1, LEAF_LIGHT), (0.85, 0.9, LEAF_LIGHT), (0.4, 0.65, LEAF_LIGHT))):
        for k in range(5):
            p.add(leaf, m @ R(k * 2 * pi / 5 + layer * 0.6) @ T(0, 0.01 + 0.015 * layer, 0.02) @ R(tilt, 'x') @ S(size), color)

def _scarecrow(p, base):
    """Espantapájaros en `base` (pie del palo): palo y travesaño, camisa remendada, pantalón, paja, cabeza de
    arpillera con cara y sombrero de paja."""
    rng = np.random.default_rng(5)
    p.add(prism(4, 0.035, 0.035, 1.5, pi / 4), base @ T(0, -0.02, 0), WOOD, 6)
    bar, m = _rod((-0.56, 1.12, -0.04), (0.56, 1.12, -0.04), 0.03, 4)
    p.add(bar, base @ m, WOOD, 6)
    front = base @ T(0, 0, 0.015)
    shirt = [(-0.17, 0.72), (0.17, 0.72), (0.17, 1.02), (0.52, 1.06), (0.54, 1.2), (0.12, 1.23), (0, 1.17), (-0.12, 1.23), (-0.54, 1.2), (-0.52, 1.06), (-0.17, 1.02)]
    p.add(kit.silhouette(shirt, 0.02), front, CORAL, 5)
    p.add(kit.sheet(_rect(0.1, 0.1), 0.006), front @ T(0.07, 0.86, 0.013) @ R(0.2, 'z'), GOLD, 5, False)
    for y in (0.82, 0.93, 1.04, 1.13):
        p.add(kit.sheet(_circle(0.013, 8), 0.006), front @ T(0, y, 0.013), CREAM, 1, False)
    pants = [(-0.17, 0.73), (-0.19, 0.36), (-0.06, 0.36), (0, 0.6), (0.06, 0.36), (0.19, 0.36), (0.17, 0.73)]
    p.add(kit.silhouette(pants, 0.02), front @ T(0, 0, -0.004), DENIM, 5)
    for s in (-1, 1):
        tuft = _fringe_tuft(0.12, 5, 0.12, rng)
        p.add(tuft, front @ T(s * 0.55, 1.13, 0) @ R(-s * pi / 2, 'z'), HAY, 1)
        p.add(_fringe_tuft(0.1, 4, 0.1, rng), front @ T(s * 0.125, 0.37, 0.005) @ R(pi, 'z'), HAY, 1)
    p.add(_fringe_tuft(0.14, 6, 0.07, rng), front @ T(0, 1.18, 0.012), HAY_DARK, 1)
    head = base @ T(0, 1.37, 0)
    p.add(ball(8, 6, 0.0, 1.0), head @ S(0.15), KRAFT, 2)
    for x in (-0.05, 0.05):
        for a in (0.8, -0.8):
            p.add(kit.sheet(_rect(0.045, 0.012), 0.004), head @ T(x, 0.03, 0.146) @ R(a, 'z'), INK, 1, False)
    for k in range(5):
        p.add(kit.sheet(_rect(0.02, 0.008), 0.004), head @ T(-0.05 + 0.025 * k, -0.055 - 0.008 * (k % 2), 0.14) @ R(0.3 * (1 - 2 * (k % 2)), 'z'), INK, 1, False)
    hat = head @ T(0, 0.1, 0) @ R(0.12, 'z')
    p.add(kit.sheet(_circle(0.27, 18), 0.02), _lay(hat), HAY, 1)
    p.add(prism(12, 0.13, 0.1, 0.13, 0.0, False, True), hat, HAY, 1)
    p.add(prism(12, 0.134, 0.128, 0.03, 0.0, False, False), hat @ T(0, 0.012, 0), RED, 1)

def _build_garden(p, _):
    gx, gz = GARDEN
    rng = np.random.default_rng(31)
    soil = kit.ragged_outline(np.array(_rect(gx - 0.14, gz - 0.14)), rng, step=0.12, torn=0.04, cut=0.04)
    p.add(kit.star_sheet(soil, 0.022), _lay(T(0, 0.011, 0)), SOIL, 2)
    furrow = _furrow()
    for z in FURROWS:
        p.add(furrow, T(0, 0.02, z), KRAFT_DARK, 2)
    top = 0.02 + FURROW_H - 0.012
    for k, x in enumerate((-0.95, -0.4, 0.15)):
        _cabbage(p, T(x, top, FURROWS[0]) @ R(k * 1.3))
    for k, x in enumerate(np.linspace(-1.0, 1.0, 8)):
        _carrot(p, T(x + rng.uniform(-0.04, 0.04), top, FURROWS[1] + rng.uniform(-0.04, 0.04)), rng)
    for k, x in enumerate(np.linspace(-0.92, 0.92, 5)):
        _lettuce(p, T(x, top - 0.005, FURROWS[2]) @ R(k * 0.9))
    carrot = tube(((0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.11, 0.0, 0.0), (0.16, 0.0, 0.0)), (0.032, 0.028, 0.018, 0.0), 6)
    lying = T(1.12, 0.05, 0.3) @ R(0.5)
    p.add(carrot, lying, ORANGE)
    p.add(_fringe_tuft(0.08, 4, 0.14, rng), lying @ R(pi / 2, 'z'), LEAF_DARK, 1, False)
    hx, hz = (gx / 2, gz / 2)
    corners = [(-hx, hz), (hx, hz), (hx, -hz), (-hx, -hz)]
    for k in range(4):
        a, b = (corners[k], corners[(k + 1) % 4])
        _fence(p, b, a, gap=(gx / 2 - 0.4, gx / 2 + 0.4) if k == 0 else None, step=0.5)
    gate = _Parts()
    for x in (0.06, 0.74):
        gate.add(*_stick((x, 0.06, 0.03), (x, 0.46, 0.03), 0.06, (0, 0, 1)), WOOD, 6)
    for y in (0.14, 0.38):
        gate.add(*_stick((0.0, y, 0.055), (0.8, y, 0.055), 0.065, (0, 0, 1)), WOOD, 6)
    gate.add(*_stick((0.08, 0.14, 0.075), (0.72, 0.38, 0.075), 0.05, (0, 0, 1)), WOOD, 6)
    _insert(p, gate, T(-0.4, 0, hz) @ R(-0.35))
    _scarecrow(p, T(0.85, top, FURROWS[0]))
WELL_R, WELL_H = (0.47, 0.58)
WELL_RIDGE, WELL_EAVE, WELL_ROOF_X, WELL_ROOF_Z = (1.8, 1.5, 0.68, 0.56)

@lru_cache(maxsize=None)
def bucket():
    """Balde pintado: cuerpo abierto, agua adentro y asa de alambre (base en y = 0); el asa llega a y = .27."""
    outer = [(0.11 * cos(a), 0.16 + 0.11 * sin(a)) for a in np.linspace(0, pi, 13)]
    inner = [(0.097 * cos(a), 0.16 + 0.097 * sin(a)) for a in np.linspace(pi, 0, 13)]
    return (prism(12, 0.085, 0.11, 0.16, 0.0, True, False), _merge([(kit.sheet(_circle(0.1, 12), 0.01), _lay(T(0, 0.13, 0)))]), kit.silhouette(outer + inner, 0.012))

def _bucket(p, m):
    body, water, handle = bucket()
    p.add(body, m, PAINT, 7)
    p.add(water, m, WATER, 3, False)
    p.add(handle, m, IRON, 2)

def _stone(rng):
    w, h, c = (rng.uniform(0.17, 0.21), rng.uniform(0.095, 0.115), 0.03)
    pts = [(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c), (w / 2, h / 2 - c), (w / 2 - c, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)]
    return kit.sheet([(x + rng.uniform(-0.006, 0.006), y + rng.uniform(-0.006, 0.006)) for x, y in pts], 0.03)

def _build_well(p, _):
    rng = np.random.default_rng(17)
    p.add(prism(16, WELL_R, WELL_R, WELL_H, 0.0, False, False), I4, STONE_DARK, 2)
    cols = 11
    for row in range(4):
        for col in range(cols):
            a = 2 * pi * (col + 0.5 * (row % 2)) / cols + rng.uniform(-0.05, 0.05)
            y = 0.085 + row * 0.13 + rng.uniform(-0.01, 0.01)
            radial = np.array((cos(a), 0.0, sin(a)))
            frame = _frame((sin(a), 0.0, -cos(a)), (0.0, 1.0, 0.0), radial, radial * (WELL_R + 0.012) + (0, y, 0))
            p.add(_stone(rng), frame, STONE_TONES[int(rng.integers(len(STONE_TONES)))], 2)
            continue
        continue
    p.add(annulus(0.35, 0.56, 0.05, 24), _lay(T(0, WELL_H + 0.025, 0)), STONE_LIGHT, 2)
    p.add(_tube_inside(16, 0.36, 0.3), T(0, 0.3, 0), STONE_DARK, 2)
    p.add(kit.sheet(_circle(0.365, 16), 0.01), _lay(T(0, 0.33, 0)), WATER, 3, False)
    for x in (-0.455, 0.455):
        p.add(prism(4, 0.045, 0.045, WELL_RIDGE - WELL_H - 0.1, pi / 4), T(x, WELL_H + 0.05, 0), WOOD, 6)
    p.add(*_rod((-0.56, 1.2, 0), (0.64, 1.2, 0), 0.02, 8), WOOD_DARK, 6)
    p.add(prism(10, 0.07, 0.07, 0.6), T(-0.3, 1.2, 0) @ R(-pi / 2, 'z'), WOOD, 6)
    p.add(prism(10, 0.079, 0.079, 0.26, 0.0, False, False), T(-0.2, 1.2, 0) @ R(-pi / 2, 'z'), ROPE, 5)
    p.add(*_rod((0.62, 1.2, 0), (0.62, 1.03, 0.1), 0.018, 4), WOOD_DARK, 6)
    p.add(*_rod((0.62, 1.03, 0.1), (0.77, 1.03, 0.1), 0.024, 8), WOOD, 6)
    p.add(*_rod((-0.1, 1.2, 0.076), (-0.1, 0.98, 0.076), 0.01, 5), ROPE, 5)
    _bucket(p, T(-0.1, 0.71, 0.076) @ R(0.3))
    _bucket(p, T(0.48, 0.0, 0.5) @ R(-0.6))
    shingle = kit.scalloped_strip(2 * WELL_ROOF_X + 0.04, 0.16, 8, 0.05, 0.02)
    slope_len = float(np.hypot(WELL_RIDGE - WELL_EAVE, WELL_ROOF_Z))
    for s in (-1, 1):
        corners = [(-WELL_ROOF_X, WELL_EAVE, s * WELL_ROOF_Z), (WELL_ROOF_X, WELL_EAVE, s * WELL_ROOF_Z), (WELL_ROOF_X, WELL_RIDGE, 0.0), (-WELL_ROOF_X, WELL_RIDGE, 0.0)]
        p.add(*_plate(corners, 0.03), KRAFT, 2)
        up = np.array((0.0, WELL_RIDGE - WELL_EAVE, -s * WELL_ROOF_Z)) / slope_len
        out = np.cross((1.0, 0.0, 0.0), up)
        if out[1] < 0:
            out = -out
        right = np.cross(up, out)
        for i in range(3):
            v = 0.05 + i * 0.19
            origin = np.array((0.0, WELL_EAVE, s * WELL_ROOF_Z)) + up * v + out * (0.03 + 0.011 * (2 - i))
            p.add(shingle, _frame(right, up, out, origin), ROOF if i % 2 == 0 else ROOF_DARK, 1)
        continue
    p.add(*_rod((-WELL_ROOF_X - 0.03, WELL_RIDGE + 0.02, 0), (WELL_ROOF_X + 0.03, WELL_RIDGE + 0.02, 0), 0.045, 4), ROOF_DARK, 1)
LINE_HALF, LINE_TOP, LINE_SAG = (1.25, 1.45, 0.12)

def line_y(x):
    return LINE_TOP - LINE_SAG * (1 - (x / LINE_HALF) ** 2)

def _hang(x):
    """Marco de una prenda colgada en x: arriba en la cuerda, inclinada como la cuerda."""
    return T(x, line_y(x) - 0.004, 0) @ R(atan2(2 * LINE_SAG * x / LINE_HALF ** 2, 1), 'z')

def _pins(p, frame, xs):
    pin = kit.sheet(_rect(0.024, 0.08), 0.014)
    for x in xs:
        for z in (-0.016, 0.016):
            p.add(pin, frame @ T(x, -0.012, z), WOOD, 6)

def _post_base(p, x, z=0.0, yaw=0.0):
    p.add(kit.sheet(_rect(0.2, 0.2), 0.03), _lay(T(x, 0.017, z) @ R(yaw)), KRAFT, 2)
    tab = kit.glue_tab(0.07, 0.06, 0.016)
    for k in range(4):
        p.add(tab, T(x, 0.036, z) @ R(yaw + k * pi / 2) @ T(0, 0, -0.04) @ R(-pi / 2 + 0.12, 'x'), KRAFT, 2, False)

def _rippled_sheet(width, height, amp, wave):
    """Sábana colgada con ondas verticales (más hondas abajo): (malla, onda(x, y) -> (z, pendiente))."""
    xs, ys = (np.linspace(-width / 2, width / 2, 17), np.linspace(0, -height, 6))
    xx, yy = np.meshgrid(xs, ys, indexing='ij')
    zz = amp * np.sin(2 * pi * xx / wave) * (0.3 + 0.7 * -yy / height)
    uv = np.stack((xx / width + 0.5, yy / height + 1), axis=2)
    mesh = _sheet_grid(np.stack((xx, yy, zz), axis=2), uv, 0.012, ['first_row', 'last_row', 'first_col', 'last_col'])
    return (mesh, lambda x, y: (amp * sin(2 * pi * x / wave) * (0.3 + 0.7 * -y / height), amp * 2 * pi / wave * cos(2 * pi * x / wave) * (0.3 + 0.7 * -y / height)))

def _build_line(p, _):
    rng = np.random.default_rng(9)
    for s in (-1, 1):
        x = s * (LINE_HALF + 0.04)
        p.add(prism(4, 0.05, 0.05, 1.55, pi / 4), T(x, 0.02, 0), WOOD, 6)
        p.add(*_stick((x, 1.5, -0.2), (x, 1.5, 0.2), 0.07, (s, 0, 0)), WOOD, 6)
        _post_base(p, x)
    xs = np.linspace(-LINE_HALF, LINE_HALF, 17)
    p.add(tube(tuple(((float(x), line_y(x), 0.0) for x in xs)), (0.009,) * len(xs), 4), I4, ROPE, 5)
    shirt = [(-0.18, -0.45), (0.18, -0.45), (0.18, -0.17), (0.3, -0.22), (0.34, -0.12), (0.2, 0), (0.07, 0), (0, -0.06), (-0.07, 0), (-0.2, 0), (-0.34, -0.12), (-0.3, -0.22), (-0.18, -0.17)]
    frame = _hang(-0.7)
    p.add(kit.silhouette(shirt, 0.014), frame, SHIRT, 5)
    for y in (-0.12, -0.22, -0.32):
        for z in (-0.01, 0.01):
            p.add(kit.sheet(_circle(0.013, 8), 0.004), frame @ T(0, y, z), CREAM, 1, False)
    p.add(kit.sheet(_rect(0.08, 0.07), 0.004), frame @ T(-0.09, -0.15, 0.009), CREAM, 1, False)
    _pins(p, frame, (-0.13, 0.13))
    sock = kit.silhouette([(-0.045, 0), (-0.045, -0.2), (-0.025, -0.235), (0.09, -0.235), (0.11, -0.2), (0.095, -0.17), (0.045, -0.15), (0.045, 0)], 0.014)
    for x in (-0.25, -0.08):
        frame = _hang(x)
        p.add(sock, frame, RED, 5)
        for y in (-0.035, -0.075):
            for z in (-0.009, 0.009):
                p.add(kit.sheet(_rect(0.092, 0.016), 0.004), frame @ T(0, y, z), CREAM, 1, False)
        _pins(p, frame, (0.0,))
    frame = _hang(0.22)
    p.add(kit.sheet([(-0.15, -0.42), (0.15, -0.42), (0.15, 0), (-0.15, 0)], 0.014), frame, GOLD, 5)
    for y in (-0.31, -0.35):
        for z in (-0.009, 0.009):
            p.add(kit.sheet(_rect(0.3, 0.02), 0.004), frame @ T(0, y, z), TEAL, 5, False)
    _pins(p, frame, (-0.1, 0.1))
    frame = _hang(0.8)
    sheet, wave = _rippled_sheet(0.78, 0.8, 0.03, 0.26)
    p.add(sheet, frame, PINK, 5)
    dot = kit.sheet(_circle(0.022, 10), 0.004)
    for k in range(14):
        x, y = (rng.uniform(-0.34, 0.34), rng.uniform(-0.74, -0.08))
        z, slope = wave(x, y)
        tilt = atan2(-slope, 1)
        for side in (-1, 1):
            n = np.array((sin(tilt), 0.0, cos(tilt))) * side
            p.add(dot, frame @ T(x + n[0] * 0.009, y, z + n[2] * 0.009) @ R(tilt, 'y'), CREAM, 1, False)
    _pins(p, frame, (-0.3, 0.0, 0.3))
    body, _ = basket_meshes()
    basket = T(0.95, 0.0, 0.55) @ R(0.3)
    p.add(body, basket, WICKER, 5)
    for k, color in enumerate((SHIRT, CREAM, CORAL)):
        p.add(kit.sheet(_rect(0.32, 0.2), 0.03), basket @ _lay(T(0.01 * k, 0.2 + 0.033 * k, -0.01 * k) @ R(0.08 * k)), color, 5)

def _build_pot(p, variant):
    """Maceta de barro con tierra y planta: variantes 0-3 con flores (color de PETALS), 4 con hojas."""
    rng = np.random.default_rng(50 + variant)
    p.add(prism(10, 0.07, 0.1, 0.17, 0.0, True, False), I4, TERRACOTTA, 2)
    p.add(prism(10, 0.108, 0.108, 0.045, 0.0, False, False), T(0, 0.15, 0), TERRACOTTA, 2)
    p.add(kit.sheet(_circle(0.096, 10), 0.012), _lay(T(0, 0.16, 0)), KRAFT_DARK, 2, False)
    leaf = kit.silhouette([(0, 0), (0.03, 0.04), (0.035, 0.1), (0, 0.15), (-0.035, 0.1), (-0.03, 0.04)], 0.01)
    if variant >= 4:
        for k in range(7):
            p.add(leaf, T(0, 0.16, 0) @ R(k * 2 * pi / 7) @ R(0.5 + 0.25 * (k % 2), 'x') @ S(1.3 - 0.1 * (k % 3)), LEAF)
        return
    petals = [(0.0, 0.0)]
    for a in np.linspace(0, 2 * pi, 41)[:-1]:
        r = 0.05 * (0.45 + 0.55 * abs(cos(2.5 * a)))
        petals.append((r * cos(a), r * sin(a)))
    flower = kit.silhouette(petals[1:], 0.008)
    for k in range(3):
        a = k * 2 * pi / 3 + rng.uniform(-0.3, 0.3)
        top = np.array((0.045 * cos(a), 0.3 + 0.05 * k, 0.045 * sin(a)))
        p.add(*_rod((0, 0.15, 0), top, 0.007, 4), LEAF_DARK)
        head = T(*top) @ R(a) @ R(-0.5, 'x')
        p.add(flower, head, PETALS[variant], 1)
        p.add(kit.sheet(_circle(0.016, 8), 0.012), head @ T(0, 0, 0.008), GOLD if variant != 1 else ORANGE, 1, False)
        continue
    for k in range(4):
        p.add(leaf, T(0, 0.16, 0) @ R(k * pi / 2 + 0.4) @ R(0.7, 'x'), LEAF)

def _build_barrow(p, _):
    """Carretilla pintada: batea de cartón, rueda adelante (+x), varas, patas y tres macetas adentro."""
    bottom = [(-0.25, 0.3, -0.18), (0.25, 0.3, -0.18), (0.25, 0.3, 0.18), (-0.25, 0.3, 0.18)]
    top = [(-0.42, 0.56, -0.3), (0.45, 0.56, -0.3), (0.45, 0.56, 0.3), (-0.42, 0.56, 0.3)]
    p.add(*_plate(bottom, 0.03), GREEN_PAINT, 7)
    for k in range(4):
        quad = [bottom[k], bottom[(k + 1) % 4], top[(k + 1) % 4], top[k]]
        p.add(*_plate(quad, 0.03), GREEN_PAINT, 7)
        p.add(*_rod(top[k], top[(k + 1) % 4], 0.018, 6), CREAM, 2)
    p.add(wheel(0.17, 6), T(0.58, 0.17, 0), KRAFT, 2)
    for z in (-0.06, 0.06):
        p.add(*_rod((0.58, 0.17, z), (0.18, 0.3, z * 2.2), 0.016, 4), WOOD_DARK, 6)
    for z in (-1, 1):
        p.add(*_rod((0.3, 0.27, z * 0.13), (-0.68, 0.5, z * 0.27), 0.022, 6), WOOD, 6)
        p.add(*_rod((-0.68, 0.5, z * 0.27), (-0.84, 0.53, z * 0.29), 0.03, 8), CREAM, 2)
        p.add(*_rod((-0.2, 0.29, z * 0.15), (-0.24, 0.0, z * 0.19), 0.02, 4), WOOD_DARK, 6)
    for x, z, variant, tilt in ((-0.12, -0.08, 0, 0.12), (0.13, 0.07, 3, -0.1), (-0.14, 0.13, 4, 0.05)):
        sub = _Parts()
        _build_pot(sub, variant)
        _insert(p, sub, T(x, 0.315, z) @ R(tilt, 'z') @ S(0.85))

def _build_bench(p, _):
    """Banca: dos laterales de cartón recortados (pata, asiento y respaldo) y tablillas de palitos de helado."""
    side = kit.silhouette([(0.17, 0), (0.23, 0), (0.23, 0.43), (-0.17, 0.43), (-0.21, 0.86), (-0.27, 0.86), (-0.24, 0), (-0.18, 0), (-0.18, 0.37), (0.17, 0.37)], 0.04)
    for x in (-0.55, 0.55):
        p.add(side, _frame((0, 0, 1), (0, 1, 0), (-1, 0, 0), (x, 0, 0)), IRON, 2)
    for z in (0.13, 0.0, -0.13):
        p.add(*_stick((-0.66, 0.45, z), (0.66, 0.45, z), 0.11, (0, 1, 0)), WOOD, 6)
    for y in (0.6, 0.76):
        u = -0.17 - 0.04 * (y - 0.43) / 0.43 + 0.022
        p.add(*_stick((-0.66, y, u), (0.66, y, u), 0.1, (0, 0.1, 1)), WOOD, 6)
MAIL_W, MAIL_SIDE, MAIL_L, MAIL_Y = (0.2, 0.12, 0.44, 0.95)

def _mail_profile(scale=1.0):
    w, h = (MAIL_W / 2 * scale, MAIL_SIDE)
    return [(w, 0.0)] + [(w * cos(a), h + w * sin(a)) for a in np.linspace(0, pi, 11)] + [(-w, 0.0)]

def _build_mailbox(p, _):
    box = T(0, MAIL_Y, 0)
    outline = _mail_profile()
    shell = np.array([[(x, y, z) for x, y in outline] for z in (-MAIL_L / 2, MAIL_L / 2)])
    uu, vv = np.meshgrid(np.linspace(0, 1, len(outline)), (0.0, 1.0))
    p.add(_sheet_grid(shell, np.stack((uu, vv), axis=2), 0.018, ['first_row', 'last_row', 'first_col', 'last_col']), box, PAINT, 7)
    p.add(kit.sheet(_rect(MAIL_W, MAIL_L), 0.018), box @ _lay(T(0, 0.009, 0)), PAINT, 7)
    p.add(kit.silhouette(outline, 0.02), box @ T(0, 0, -MAIL_L / 2 + 0.01), PAINT, 7)
    p.add(kit.silhouette(_mail_profile(1.08), 0.022), box @ T(0, -0.004, MAIL_L / 2 + 0.012), PAINT, 7)
    p.add(prism(8, 0.016, 0.016, 0.03), box @ T(0, 0.16, MAIL_L / 2 + 0.022) @ R(pi / 2, 'x'), GOLD, 1)
    rod, m = _rod((MAIL_W / 2 + 0.014, 0.06, -0.12), (MAIL_W / 2 + 0.014, 0.32, -0.12), 0.009, 4)
    p.add(rod, box @ m, RED, 1)
    p.add(kit.sheet([(0, 0), (0.12, 0), (0.12, 0.065), (0, 0.065)], 0.012), box @ _frame((0, 0, -1), (0, 1, 0), (1, 0, 0), (MAIL_W / 2 + 0.014, 0.255, -0.12)), RED, 1)
    for y, z, w, h in ((0.1, 0.05, 0.06, 0.012), (0.07, 0.07, 0.012, 0.06)):
        p.add(kit.sheet(_rect(w, h), 0.004), box @ _frame((0, 0, 1), (0, 1, 0), (-1, 0, 0), (-MAIL_W / 2 - 0.01, y, z)), CREAM, 1, False)
    p.add(prism(4, 0.05, 0.05, MAIL_Y - 0.03, pi / 4), T(0, 0.01, 0), WOOD, 6)
    p.add(kit.sheet(_rect(0.16, 0.3), 0.03), _lay(T(0, MAIL_Y - 0.015, 0)), WOOD, 6)
    _post_base(p, 0.0)
BARREL_H, BARREL_END, BARREL_MID = (0.6, 0.21, 0.26)
WOOD_BARREL = (0.66, 0.45, 0.27)

def _barrel_r(y):
    return BARREL_END + (BARREL_MID - BARREL_END) * sin(pi * y / BARREL_H)

def _build_barrel(p, variant):
    """Barril de duelas (caras planas), aros de hierro y tapa de tablas; la variante 1 lleva manzanas arriba."""
    ys = np.linspace(0, BARREL_H, 7)
    for k, (y0, y1) in enumerate(zip(ys, ys[1:])):
        p.add(prism(14, _barrel_r(y0), _barrel_r(y1), y1 - y0, 0.0, k == 0, False), T(0, y0, 0), WOOD_BARREL, 6)
    for y in (0.06, 0.2, BARREL_H - 0.235, BARREL_H - 0.095):
        r = _barrel_r(y + 0.0175) + 0.007
        p.add(prism(14, r, r, 0.035, 0.0, False, False), T(0, y, 0), IRON, 2)
    lid_y = BARREL_H - 0.03
    p.add(_tube_inside(14, BARREL_END - 0.004, 0.03), T(0, lid_y, 0), WOOD_DARK, 6)
    p.add(kit.sheet(_circle(BARREL_END - 0.006, 14), 0.014), _lay(T(0, lid_y, 0)), WOOD, 6)
    for x in (-0.07, 0.0, 0.07):
        p.add(kit.sheet(_rect(0.004, 0.36 if x == 0 else 0.32), 0.002), _lay(T(x, lid_y + 0.008, 0)), WOOD_DARK, 1, False)
    if variant == 1:
        for k, (x, z) in enumerate(((-0.06, -0.04), (0.07, -0.02), (0.0, 0.08))):
            _fruit_ball(p, (x, lid_y + 0.008 + 0.0522, z), 0.058, RED, 8, 5, 0.9, stem=True, rng=np.random.default_rng(k))
BALE = (0.7, 0.36, 0.42)

def _bale(p, m, rng):
    w, h, d = BALE
    p.add(_box_walls(w, h, d, 0.03), m, HAY, 1)
    p.add(kit.sheet(_rect(w, d), 0.03), m @ _lay(T(0, h + 0.015, 0)), HAY, 1)
    for x in (-w / 4, w / 4):
        p.add(kit.sheet(_rect(0.025, d + 0.012), 0.006), m @ _lay(T(x, h + 0.033, 0)), KRAFT_DARK, 2, False)
        for s in (-1, 1):
            p.add(kit.sheet(_rect(0.025, h), 0.006), m @ T(x, h / 2, s * (d / 2 + 0.004)), KRAFT_DARK, 2, False)
    for s in (-1, 1):
        p.add(_fringe_tuft(w - 0.04, 9, 0.06, rng), m @ T(0, h + 0.02, s * (d / 2 - 0.01)) @ R(0 if s > 0 else pi) @ R(0.7, 'x'), HAY_DARK, 1, False)
        p.add(_fringe_tuft(d - 0.04, 6, 0.05, rng), m @ T(s * (w / 2 - 0.01), h + 0.02, 0) @ R(s * pi / 2) @ R(0.7, 'x'), HAY_DARK, 1, False)
        for k in range(4):
            y = rng.uniform(0.06, h - 0.06)
            p.add(kit.sheet(_rect(rng.uniform(0.12, 0.3), 0.008), 0.003), m @ T(rng.uniform(-w / 3, w / 3), y, s * (d / 2 + 0.004)) @ R(rng.uniform(-0.1, 0.1), 'z'), HAY_DARK, 1, False)
        continue

def _build_hay(p, _):
    rng = np.random.default_rng(12)
    w, h, d = BALE
    _bale(p, T(-0.37, 0, 0) @ R(0.04), rng)
    _bale(p, T(0.37, 0, 0.03) @ R(-0.05), rng)
    _bale(p, T(0, h + 0.04, -0.02) @ R(pi / 2 + 0.08), rng)

def _build_pumpkin(p, _):
    """Calabaza de radio 1 (se escala al ponerla): gajos con surcos, tallo curvo y una hoja en el suelo."""
    p.add(ball(16, 8, 0.12, 0.7), T(0, 0.68, 0), ORANGE, 1)
    p.add(tube(((0.0, 1.3, 0.0), (0.02, 1.5, 0.0), (0.1, 1.62, 0.0), (0.2, 1.64, 0.0)), (0.12, 0.1, 0.08, 0.06), 5), I4, LEAF_DARK)
    lobes = []
    for a in np.linspace(-pi / 2 + 0.35, 3 * pi / 2 - 0.35, 22):
        r = 0.55 * (0.75 + 0.25 * abs(cos(2.5 * (a - pi / 2))))
        lobes.append((r * cos(a), 0.5 + r * sin(a)))
    p.add(kit.silhouette([(0.0, 0.0)] + lobes, 0.03), _lay(T(0.75, 0.025, 0.55) @ R(-0.9)), LEAF, 1, False)

def _build_fence(p, length):
    _fence(p, (-length / 2, 0.0), (length / 2, 0.0), step=0.5)
BUILDERS = {'carreta': _build_cart, 'huerto': _build_garden, 'pozo': _build_well, 'tendedero': _build_line, 'carretilla': _build_barrow, 'maceta': _build_pot, 'banca': _build_bench, 'buzon': _build_mailbox, 'barril': _build_barrel, 'pacas': _build_hay, 'calabaza': _build_pumpkin, 'cerca': _build_fence}
SCALED = {'calabaza', 'maceta'}
FOOTPRINTS = {'carreta': (('Carreta de frutas', -0.01, 0.0, 1.33, 0.6, False),), 'huerto': (('Huerto', 0.0, 0.0, 1.56, 1.16, False), ('Portón del huerto', 0.0, 1.27, 0.45, 0.16, False)), 'pozo': (('Pozo', 0.0, 0.0, 0.79, 0.63, False),), 'tendedero': (('Tendedero', 0.0, 0.0, 1.36, 0.22, False), ('Canasta de ropa', 0.95, 0.55, 0.27, 0.25, False)), 'carretilla': (('Carretilla', -0.07, 0.0, 0.8, 0.33, False),), 'maceta': (('Maceta', 0.0, 0.0, 0.11, 0.11, True),), 'banca': (('Banca', 0.0, -0.02, 0.68, 0.3, False),), 'buzon': (('Buzón', 0.01, 0.0, 0.14, 0.25, False),), 'barril': (('Barril', 0.0, 0.0, 0.27, 0.27, True),), 'pacas': (('Pacas de heno', 0.0, -0.02, 0.76, 0.37, False),), 'calabaza': (('Calabaza', 0.0, 0.0, 1.0, 1.0, True),), 'cerca': (('Cerca', 0.0, -0.03, 0.06, 0.08, False),), 'arbusto': (('Arbusto', 0.0, 0.0, 0.16, 0.06, False),)}

def entries():
    """VILLAGE_PROPS con los valores por omisión: (pieza, x, z, giro, tamaño, variante)."""
    from escenario.village_layout import VILLAGE_PROPS
    for entry in VILLAGE_PROPS:
        kind, x, z, yaw, *rest = entry
        size = rest[0] if rest else 1.0
        variant = rest[1] if len(rest) > 1 else 0
        yield (kind, float(x), float(z), float(yaw), float(size), int(variant))

def obstacles():
    """Huellas (nombre, x, z, medio ancho, medio fondo, redonda) de todas las piezas, en el mundo. Las giradas
    toman la caja que envuelve su rectángulo girado."""
    if not PAPER_FILL_PUEBLO:
        return []
    result = []
    for kind, x, z, yaw, size, variant in entries():
        if kind == 'arbol':
            result.append(('Árbol', x, z, size * 0.27, 0.44, False))
            continue
        c, s = (cos(yaw), sin(yaw))
        k = size if kind in SCALED else 1.0
        for name, lx, lz, hx, hz, round_ in FOOTPRINTS[kind]:
            if kind == 'cerca':
                hx += size / 2
            lx, lz, hx, hz = (lx * k, lz * k, hx * k, hz * k)
            wx, wz = (x + lx * c + lz * s, z - lx * s + lz * c)
            if round_:
                result.append((name, wx, wz, hx, hz, True))
            else:
                result.append((name, wx, wz, abs(c) * hx + abs(s) * hz, abs(s) * hx + abs(c) * hz, False))
        continue
    return result

def build(world):
    """Arma todas las piezas de VILLAGE_PROPS (estáticas)."""
    if not PAPER_FILL_PUEBLO:
        return
    import escenario.naturaleza.paper_trees as paper_trees
    from escenario.landscape import paper_base
    for kind, x, z, yaw, size, variant in entries():
        group = f'relleno {kind} {x:g},{z:g}'
        world._group = group
        if kind == 'arbol':
            paper_trees.trunks(world, 1.0, [(x, z, size)])
            paper_trees.canopy(world, x, z, size, 0.0, 1.0)
            continue
        if kind == 'arbusto':
            paper_trees.bush(world, T(x, paper_base(x, z, 0.3, 0.18), z) @ R(yaw), variant)
            continue
        k = size if kind in SCALED else 1.0
        reach = max((max(abs(lx) + hx, abs(lz) + hz) for _, lx, lz, hx, hz, _ in FOOTPRINTS[kind])) * k
        m = T(x, _ground(x, z, reach), z) @ R(yaw)
        if kind in SCALED:
            m = m @ S(size)
        _place(world, kind, m, round(size, 3) if kind == 'cerca' else variant)
        continue
