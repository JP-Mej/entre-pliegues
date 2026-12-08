"Decorados del pueblo armados con papel y cartón ."
from functools import lru_cache
from math import atan2, cos, pi, sin
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, scale as S, translate as T
FOIL = (0.94, 0.95, 0.98)
WOOD = (0.84, 0.66, 0.44)
KRAFT = (0.76, 0.58, 0.38)
KRAFT_B = (0.7, 0.52, 0.33)
KRAFT_DARK = (0.56, 0.41, 0.27)
CREAM = (0.97, 0.92, 0.79)
MASKING = (0.93, 0.84, 0.62)
TAPE = (0.84, 0.68, 0.45)
INK = (0.17, 0.15, 0.14)
RED = (0.83, 0.22, 0.19)
TEAL = (0.15, 0.56, 0.6)
STRIPE = (0.97, 0.93, 0.82)
GINGHAM = ((0.99, 0.97, 0.92), (0.96, 0.68, 0.62), (0.83, 0.22, 0.19))
WICKER = (0.8, 0.6, 0.34)
T_BOARD = 0.035

def _mesh(world, name, data):
    """Registra la malla una sola vez (`data` puede ser una función que la arma). Se crea con `world.Mesh` (no
    `renderer.Mesh`) para respetar la malla de CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh)."""
    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data() if callable(data) else data)
    return name

def _frame(x_axis, y_axis, z_axis, origin=(0, 0, 0)):
    """Matriz con los ejes locales dados (columnas) y el origen."""
    m = np.eye(4, dtype=np.float32)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (x_axis, y_axis, z_axis, origin)
    return m

def _lay(m):
    """Lámina del kit (plano XY) tendida: y local -> -z, normal -> +y."""
    return m @ R(-pi / 2, 'x')

def _rect(w, h):
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]

def _ground(x, z, reach=0.0):
    """Altura del suelo donde se apoya una pieza: el pasto de papel, la hoja o, en una loma, su capa más alta."""
    from escenario.landscape import hill_rise
    from escenario.naturaleza.paper_rocks import ground_top
    hill = max((hill_rise(x + dx, z + dz) for dx in (-reach, 0, reach) for dz in (-reach, 0, reach)))
    base = ground_top(x, z)
    return max(base, 0.08 + hill + 0.002) if hill > 0.0001 else base

def _merge(parts):
    """Une mallas: lista de ((vértices, índices), matriz)."""
    from geometria.paper_geometry import bake
    return bake([(mesh, np.asarray(m, np.float32)) for mesh, m in parts])
I4 = np.eye(4, dtype=np.float32)

@lru_cache(maxsize=None)
def prism(sides, r0, r1, h, phase=0.0, bottom=True, top=True):
    """Cilindro o tronco de cono facetado (`sides` caras), base en y = 0 y boca en y = h, con o sin tapas."""
    vertices, indices = ([], [])
    ring = [(cos(phase + 2 * pi * s / sides), sin(phase + 2 * pi * s / sides)) for s in range(sides)]
    for s in range(sides):
        (ax, az), (bx, bz) = (ring[s], ring[(s + 1) % sides])
        pts = [np.array(p) for p in ((ax * r0, 0, az * r0), (bx * r0, 0, bz * r0), (bx * r1, h, bz * r1), (ax * r1, h, az * r1))]
        n = np.cross(pts[2] - pts[0], pts[1] - pts[0])
        n = n / np.linalg.norm(n) * (1 if n @ np.array([ax + bx, 0, az + bz]) > 0 else -1)
        k = len(vertices)
        uvs = ((s / sides, 0), ((s + 1) / sides, 0), ((s + 1) / sides, 1), (s / sides, 1))
        vertices += [(*p, *n, *uv) for p, uv in zip(pts, uvs)]
        indices += [k + i for tri in kit._facing(pts, n) for i in tri]
        continue
    for y, r, sign, wanted in ((0.0, r0, -1, bottom), (h, r1, 1, top)):
        if r <= 0 or not wanted:
            continue
        cap = [np.array((r * cx, y, r * cz)) for cx, cz in ring]
        k = len(vertices)
        vertices += [(*p, 0, sign, 0, 0.5 + p[0] / r / 2, 0.5 + p[2] / r / 2) for p in cap]
        indices += [k + i for tri in kit._facing(cap, (0, sign, 0)) for i in tri]
    return (np.array(vertices, np.float32), np.array(indices, np.uint32))

def _flat_shaded(triangles, uv=lambda p: (p[0] * 0.5 + 0.5, p[1] * 0.5 + 0.5)):
    """Malla facetada: cada triángulo con su propia normal (hacia afuera del origen) y la UV que da `uv`."""
    vertices = []
    for a, b, c in triangles:
        a, b, c = (np.asarray(p, np.float64) for p in (a, b, c))
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n)
        if size < 1e-12:
            continue
        n /= size
        if n @ (a + b + c) < 0:
            b, c, n = (c, b, -n)
        vertices += [(*p, *n, *uv(p)) for p in (a, b, c)]
    vertices = np.array(vertices, np.float32)
    return (vertices, np.arange(len(vertices), dtype=np.uint32))

def _crumple(triangles, rng, amount, levels=2, planar=0.3):
    "Subdivide cada triángulo en cuatro y corre al azar los puntos medios (compartidos entre caras vecinas, así la superficie no se abre): papel arrugado."
    for _ in range(levels):
        cache = {}

        def mid(p, q):
            key = tuple(sorted((tuple(np.round(p, 6)), tuple(np.round(q, 6)))))
            if key not in cache:
                jitter = rng.normal(0, 1, 3) * (planar, planar, 1.0)
                cache[key] = (p + q) / 2 + jitter * amount * np.linalg.norm(q - p)
            return cache[key]
        result = []
        for a, b, c in triangles:
            ab, bc, ca = (mid(a, b), mid(b, c), mid(c, a))
            result += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        triangles = result
    return triangles

def _box_walls(w, h, d, t=T_BOARD):
    """Cuatro paredes de cartón con grosor (frente y fondo enteros, laterales entre ellos): se ven los cantos del
    corte en las esquinas y arriba. Origen en el centro de la base."""
    front = kit.wall(w, h, [], t)
    side = kit.wall(d - 2 * t, h, [], t)
    parts = []
    for s in (-1, 1):
        parts.append((front, T(0, 0, s * (d / 2 - t / 2)) @ R(0 if s > 0 else pi)))
        parts.append((side, T(s * (w / 2 - t / 2), 0, 0) @ R(s * pi / 2)))
    return _merge(parts)

def _frame_sheet(w, h, t, bar):
    """Marco rectangular (contorno impreso de una tarjeta o un sello) centrado: lámina con el hueco recortado."""
    vertices, indices = kit.wall(w, h, [(-w / 2 + bar, w / 2 - bar, bar, h - bar)], t)
    vertices = vertices.copy()
    vertices[:, 1] -= h / 2
    return (vertices, indices)

def _ink_line(world):
    """Renglón de tinta (cuadrado unitario que se estira con S)."""
    return _mesh(world, 'props_ink_line', lambda: kit.sheet(_rect(1, 1), 0.004))

@lru_cache(maxsize=None)
def foil_star(seed, inner=0.45, depth=0.3, crumple=0.1):
    "Estrella de papel aluminio (radio 1, en el plano XY, punta hacia +y): plegada con una cresta por punta y arrugada."
    rng = np.random.default_rng(seed)
    rim, tips = ([], [])
    for i in range(10):
        a = pi / 2 + i * pi / 5 + rng.uniform(-0.035, 0.035)
        r = (1.0 if i % 2 == 0 else inner) * rng.uniform(0.95, 1.04)
        rim.append(np.array((r * cos(a), r * sin(a), rng.uniform(-0.02, 0.02))))
        if i % 2 == 0:
            tips.append(tuple(rim[-1]))
    triangles = []
    for sign in (1, -1):
        apex = np.array((rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), sign * depth * rng.uniform(0.9, 1.1)))
        for i in range(10):
            triangles.append((apex, rim[i], rim[(i + 1) % 10]))
    return (_flat_shaded(_crumple(triangles, rng, crumple)), tuple(tips))

def _star_name(world, seed):
    return _mesh(world, f'props_foil_star_{seed}', lambda: foil_star(seed)[0])
PEDESTAL = (1.0, 0.6, 0.9)
SCULPTURE_STAR = 0.74

def sculpture(world, x, z):
    """La estrella de aluminio sobre su peana de cartón (cabe en el obstáculo 'Escultura de la plaza')."""
    w, h, d = PEDESTAL
    root = T(x, _ground(x, z, 0.55), z)
    plinth_t, lid_t = (0.05, 0.045)
    world.add(_mesh(world, 'props_plinth', lambda: kit.sheet(_rect(w + 0.14, d + 0.14), plinth_t)), _lay(root @ T(0, plinth_t / 2 - 0.004, 0)), KRAFT_DARK, material=2)
    base = plinth_t - 0.004
    world.add(_mesh(world, 'props_pedestal', lambda: _box_walls(w, h, d)), root @ T(0, base, 0), KRAFT, material=2)
    top = base + h
    world.add(_mesh(world, 'props_pedestal_lid', lambda: kit.sheet(_rect(w + 0.09, d + 0.09), lid_t)), _lay(root @ T(0, top + lid_t / 2, 0)), CREAM, material=2)
    strip = _mesh(world, 'props_masking_strip', lambda: kit.sheet(_rect(0.075, h - 0.1), 0.006))
    y = base + h / 2
    for sx in (-1, 1):
        for sz in (-1, 1):
            world.add(strip, root @ T(sx * (w / 2 - 0.036), y, sz * (d / 2 + 0.004)), MASKING, cast=False)
            world.add(strip, root @ T(sx * (w / 2 + 0.004), y, sz * (d / 2 - 0.036)) @ R(pi / 2), MASKING, cast=False)
    card = root @ T(0, base + h * 0.52, d / 2 + 0.008)
    world.add(_mesh(world, 'props_label_card', lambda: kit.sheet(_rect(0.56, 0.26), 0.012)), card, CREAM, cast=False)
    world.add(_mesh(world, 'props_label_frame', lambda: _frame_sheet(0.5, 0.2, 0.004, 0.012)), card @ T(0, 0, 0.008), INK, cast=False)
    for line_y, length, thick in ((0.045, 0.3, 0.03), (-0.02, 0.36, 0.012), (-0.055, 0.26, 0.012)):
        world.add(_ink_line(world), card @ T(0, line_y, 0.009) @ S(length, thick, 1), INK, cast=False)
    _standing_star(world, root, top + lid_t, seed=11, radius=SCULPTURE_STAR, yaw=0.22)

def _standing_star(world, root, floor_y, seed, radius, yaw):
    """Estrella apoyada en sus dos puntas de abajo, niveladas sobre `floor_y` (marco local `root`)."""
    _, tips = foil_star(seed)
    left, right = (np.array(tips[2]), np.array(tips[3]))
    roll = -atan2(right[1] - left[1], right[0] - left[0])
    low = (R(roll, 'z')[:3, :3] @ left)[1]
    m = root @ T(0, floor_y - low * radius - 0.006, 0) @ R(yaw) @ R(roll, 'z') @ S(radius)
    world.add(_star_name(world, seed), m, FOIL, material=4, inspect=True)
MARKER_STAR = 0.5
MARKER_HEIGHT = 1.3
DOWEL_R = 0.045

def marker(world, x, z):
    """Estrella de aluminio arrugada en un palito de madera, clavado en una base de cartón con pestañas (cabe en
    el obstáculo 'Estrella de aluminio')."""
    from escenario.village_layout import MARKERS
    index = next((i for i, p in enumerate(MARKERS) if abs(p[0] - x) + abs(p[1] - z) < 1e-06), 0)
    g = _ground(x, z, 0.12)
    seed, yaw = (21 + index, (-0.35, 0.3, -0.15)[index % 3])
    center = g + MARKER_HEIGHT
    world.add(_star_name(world, seed), T(x, center, z) @ R(yaw) @ S(MARKER_STAR), FOIL, material=4)
    height = round(center - 0.45 * MARKER_STAR + 0.13 - g + 0.02, 3)
    world.add(_mesh(world, f'props_dowel_{height:.3f}', lambda: prism(8, DOWEL_R, DOWEL_R, height, pi / 8)), T(x, g - 0.02, z), WOOD, material=6)
    plate_t = 0.03
    world.add(_mesh(world, 'props_marker_plate', lambda: kit.sheet(_rect(0.22, 0.22), plate_t)), _lay(T(x, g + plate_t / 2 + 0.002, z) @ R(yaw)), KRAFT, material=2)
    tab = _mesh(world, 'props_marker_tab', lambda: kit.glue_tab(0.075, 0.07, 0.018))
    for k in range(4):
        world.add(tab, T(x, g + plate_t + 0.006, z) @ R(yaw + k * pi / 2) @ T(0, 0, -DOWEL_R) @ R(-pi / 2 + 0.12, 'x'), KRAFT, material=2, cast=False)
CRATE_KINDS = (dict(size=(0.8, 0.78, 0.8), yaw=0.03, color=KRAFT, style='label'), dict(size=(0.72, 0.6, 0.66), yaw=-0.12, color=KRAFT_B, style='open'), dict(size=(0.58, 0.5, 0.56), yaw=0.22, color=KRAFT, style='fragile'))

def _aabb(c, pad=0.0):
    """Caja envolvente (x0, x1, y0, y1, z0, z1) de una caja girada."""
    cs, sn = (abs(cos(c['yaw'])), abs(sin(c['yaw'])))
    hx = c['w'] / 2 * cs + c['d'] / 2 * sn + pad
    hz = c['w'] / 2 * sn + c['d'] / 2 * cs + pad
    return (c['x'] - hx, c['x'] + hx, c['base'], c['top'] + pad, c['z'] - hz, c['z'] + hz)

def crate_layout(positions):
    """Dónde va cada caja: en el suelo o, si pisa una anterior, apilada sobre la más alta de las que pisa (las
    cajas no se atraviesan). Una caja con otra encima queda cerrada."""
    placed = []
    for i, (x, z) in enumerate(positions):
        kind = CRATE_KINDS[i % len(CRATE_KINDS)]
        w, h, d = kind['size']
        base, under = (_ground(x, z, max(w, d) / 2), None)
        for j, other in enumerate(placed):
            if abs(x - other['x']) < (w + other['w']) / 2 + 0.02 and abs(z - other['z']) < (d + other['d']) / 2 + 0.02:
                if under is None or other['top'] > placed[under]['top']:
                    under = j
        if under is not None:
            base = placed[under]['top'] + 0.008
            placed[under]['loaded'] = True
        placed.append(dict(x=x, z=z, w=w, h=h, d=d, yaw=kind['yaw'], color=kind['color'], style=kind['style'], base=base, top=base + h + T_BOARD, loaded=False, index=i))
        continue
    for c in placed:
        if c['loaded'] and c['style'] == 'open':
            c['style'] = 'label'
    return placed

def crates(world, positions):
    """Cajas de cartón en las posiciones de village_layout.CRATES (obstáculo 'Cajas' de siempre)."""
    world._group = 'cajas'
    placed = crate_layout(positions)
    for c in placed:
        _crate(world, c, placed)

def _crate(world, c, placed):
    w, h, d = (c['w'], c['h'], c['d'])
    frame = T(c['x'], c['base'], c['z']) @ R(c['yaw'])
    world.add(_mesh(world, f'props_crate_{w:.2f}_{h:.2f}_{d:.2f}', lambda: _box_walls(w, h, d)), frame, c['color'], material=2)
    if c['style'] == 'open':
        _open_flaps(world, c, frame, placed)
        return
    flap_l = d / 2
    flap = _mesh(world, f'props_flap_{w:.2f}_{flap_l:.2f}', lambda: kit.sheet(_rect(w - 0.004, flap_l - 0.006), T_BOARD))
    for s in (-1, 1):
        world.add(flap, _lay(frame @ T(0, h + T_BOARD / 2, s * (flap_l / 2 + 0.003))), c['color'], material=2)
    tape_w = 0.11
    top_tape = _mesh(world, f'props_tape_top_{w:.2f}', lambda: kit.sheet(_rect(w + 0.012, tape_w), 0.005))
    world.add(top_tape, _lay(frame @ T(0, h + T_BOARD + 0.003, 0)), TAPE, material=3, rough=0.32, cast=False)
    side_tape = _mesh(world, 'props_tape_side', lambda: kit.sheet(_rect(tape_w, 0.2), 0.005))
    for s in (-1, 1):
        world.add(side_tape, frame @ T(s * (w / 2 + 0.003), h + T_BOARD - 0.1, 0) @ R(s * pi / 2), TAPE, material=3, rough=0.32, cast=False)
    if c['style'] == 'label':
        _shipping_label(world, frame @ T(w * 0.18, h * 0.6, d / 2 + 0.004))
        _arrows(world, frame @ T(w / 2 + 0.004, h * 0.58, 0) @ R(pi / 2))
        return
    _fragile(world, frame @ T(-w * 0.05, h * 0.5, d / 2 + 0.004) @ R(-0.12, 'z'))

def _open_flaps(world, c, frame, placed):
    """Caja abierta: las solapas largas se abren hacia afuera y las cortas cuelgan por fuera de los costados (si
    una solapa abierta chocara con otra caja, también cuelga). Adentro, papel arrugado."""
    w, h, d = (c['w'], c['h'], c['d'])
    flap_l = d / 2
    others = [_aabb(o, 0.02) for o in placed if o is not c]
    long_flap = _mesh(world, f'props_flap_{w:.2f}_{flap_l:.2f}_open', lambda: kit.sheet([(-w / 2 + 0.002, 0), (w / 2 - 0.002, 0), (w / 2 - 0.02, flap_l), (-w / 2 + 0.02, flap_l)], T_BOARD))
    short_flap = _mesh(world, f'props_flap_{d:.2f}_{flap_l:.2f}_side', lambda: kit.sheet([(-d / 2 + T_BOARD, 0), (d / 2 - T_BOARD, 0), (d / 2 - T_BOARD - 0.02, flap_l), (-d / 2 + T_BOARD + 0.02, flap_l)], T_BOARD))

    def hits(m, length, width):
        corners = [m @ np.array((sx * width / 2, length * sy, 0, 1)) for sx in (-1, 1) for sy in (0, 1)]
        lo, hi = (np.min(corners, 0), np.max(corners, 0))
        return any((lo[0] < b[1] and (hi[0] > b[0] and (lo[1] < b[3] and (hi[1] > b[2] and (lo[2] < b[5] and hi[2] > b[4])))) for b in others))

    def hanging(hinge):
        return hinge @ R(pi - 0.05, 'x') @ T(0, 0, -T_BOARD)
    for s, tilt in ((1, 0.42), (-1, 0.22)):
        hinge = frame @ T(0, h, s * (d / 2 - T_BOARD / 2)) @ R(0 if s > 0 else pi)
        m = hinge @ R(tilt, 'x')
        world.add(long_flap, hanging(hinge) if hits(m, flap_l, w) else m, c['color'], material=2)
    for s in (-1, 1):
        hinge = frame @ T(s * (w / 2 - T_BOARD / 2), h, 0) @ R(s * pi / 2)
        world.add(short_flap, hanging(hinge), c['color'], material=2)
    world.add(_mesh(world, f'props_crate_fill_{w:.2f}_{d:.2f}', lambda: kit.sheet(_rect(w - 2 * T_BOARD - 0.004, d - 2 * T_BOARD - 0.004), 0.02)), _lay(frame @ T(0, h - 0.17, 0)), KRAFT_DARK, material=2, cast=False)
    for k, (bx, bz, r) in enumerate(((-0.14, -0.08, 0.16), (0.13, 0.1, 0.15), (0.07, -0.14, 0.12), (-0.12, 0.16, 0.11))):
        ball = _mesh(world, f'props_paper_ball_{k}', lambda k=k: crumpled_ball(40 + k))
        world.add(ball, frame @ T(bx * w / 0.72, h - 0.17 + r * 0.85, bz * d / 0.66) @ R(k * 1.3) @ S(r), CREAM)

@lru_cache(maxsize=None)
def crumpled_ball(seed):
    """Bollo de papel arrugado: un icosaedro subdividido con los puntos corridos al azar, facetado (radio ~1)."""
    rng = np.random.default_rng(seed)
    g = 1.618033988749895
    v = [np.array(p, np.float64) for p in ((-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1))]
    v = [p / np.linalg.norm(p) * rng.uniform(0.85, 1.1) for p in v]
    faces = ((0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1))
    triangles = _crumple([(v[a], v[b], v[c]) for a, b, c in faces], rng, 0.2, levels=1, planar=1.0)
    return _flat_shaded(triangles, uv=lambda p: (atan2(p[2], p[0]) / (2 * pi) + 0.5, p[1] * 0.5 + 0.5))

def _shipping_label(world, m):
    """Etiqueta de envío: papel claro con renglones y código de barras."""
    world.add(_mesh(world, 'props_ship_label', lambda: kit.sheet(_rect(0.27, 0.19), 0.006)), m, CREAM, cast=False)
    line = _ink_line(world)
    for y, length in ((0.06, 0.19), (0.03, 0.15), (0.0, 0.17)):
        world.add(line, m @ T(-0.02, y, 0.005) @ S(length, 0.014, 1), INK, cast=False)
    rng = np.random.default_rng(3)
    x = -0.11
    while x < 0.1:
        width = float(rng.choice((0.005, 0.008, 0.012)))
        world.add(line, m @ T(x + width / 2, -0.055, 0.005) @ S(width, 0.055, 1), INK, cast=False)
        x += width + float(rng.choice((0.005, 0.008)))

def _arrows(world, m):
    """Dos flechas de "este lado arriba" impresas en un costado, con su raya debajo."""
    arrow = _mesh(world, 'props_arrow', lambda: kit.silhouette([(-0.018, -0.06), (0.018, -0.06), (0.018, 0.01), (0.045, 0.01), (0, 0.065), (-0.045, 0.01), (-0.018, 0.01)], 0.004))
    for x in (-0.06, 0.06):
        world.add(arrow, m @ T(x, 0, 0), INK, cast=False)
    world.add(_ink_line(world), m @ T(0, -0.085, 0) @ S(0.2, 0.012, 1), INK, cast=False)

def _fragile(world, m):
    """Sello de FRÁGIL: marco rojo, una copa y dos renglones, estampado algo torcido."""
    world.add(_mesh(world, 'props_stamp_frame', lambda: _frame_sheet(0.3, 0.15, 0.004, 0.014)), m, RED, cast=False)
    line = _ink_line(world)
    world.add(line, m @ T(0.035, 0.022, 0) @ S(0.15, 0.03, 1), RED, cast=False)
    world.add(line, m @ T(0.035, -0.03, 0) @ S(0.15, 0.014, 1), RED, cast=False)
    glass = _mesh(world, 'props_glass', lambda: kit.silhouette([(-0.006, -0.05), (0.006, -0.05), (0.006, -0.012), (0.03, 0.005), (0.034, 0.05), (-0.034, 0.05), (-0.03, 0.005), (-0.006, -0.012)], 0.004))
    world.add(glass, m @ T(-0.1, 0, 0), RED, cast=False)
    world.add(line, m @ T(-0.1, -0.05, 0) @ S(0.05, 0.008, 1), RED, cast=False)
POST_X, POST_Z = (2.1, 1.4)
POST_R = 0.07
CANOPY_TOP = 2.95
CANOPY_X, CANOPY_Z = (2.22, 1.5)
SAG_X, SAG_Z, SAG_C = (0.2, 0.12, 0.55)
STRIPES = 10
VALANCE_H, VALANCE_D = (0.12, 0.11)
CLOTH_T = 0.018
TABLE_TOP = 0.62
TABLE_L, PLANKS, PLANK_W, PLANK_GAP = (2.3, 4, 0.2, 0.012)
BENCH_Z, BENCH_W, BENCH_Y = (0.6, 0.22, 0.36)
STICK_T = 0.035

def canopy_height(u, v):
    """Altura de la tela del toldo en (u, v) de 0 a 1: las esquinas en lo alto de los postes, los bordes caen un
    poco entre poste y poste y el centro cae más."""
    su, sv = (np.sin(np.pi * np.asarray(u)), np.sin(np.pi * np.asarray(v)))
    return CANOPY_TOP - SAG_X * su - SAG_Z * sv - (SAG_C - SAG_X - SAG_Z) * su * sv

def _sheet_grid(points, uv, thickness, edges):
    """Lámina con grosor a partir de una superficie media en grilla (filas x columnas x 3): cara de arriba, cara de
    abajo y los cantos de los bordes pedidos ('first_row', 'last_row', 'first_col', 'last_col')."""
    rows, cols = points.shape[:2]
    normals = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
    if normals[rows // 2, cols // 2, 1] < 0:
        normals = -normals
    half = thickness / 2
    vertices, indices = ([], [])
    for sign in (1, -1):
        base = len(vertices)
        offset = (points + sign * half * normals).reshape(-1, 3)
        face_n = (sign * normals).reshape(-1, 3)
        vertices += [(*p, *n, *q) for p, n, q in zip(offset, face_n, uv.reshape(-1, 2))]
        for i in range(rows - 1):
            for j in range(cols - 1):
                a, b, c, d = (i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j)
                for tri in ((a, b, c), (a, c, d)):
                    facing = np.cross(offset[tri[1]] - offset[tri[0]], offset[tri[2]] - offset[tri[0]]) @ face_n[tri[0]]
                    indices.extend((base + k for k in (tri if facing >= 0 else tri[::-1])))
        continue
    lines = {'first_row': (points[0], normals[0], uv[0], points[1]), 'last_row': (points[-1], normals[-1], uv[-1], points[-2]), 'first_col': (points[:, 0], normals[:, 0], uv[:, 0], points[:, 1]), 'last_col': (points[:, -1], normals[:, -1], uv[:, -1], points[:, -2])}
    for key in edges:
        line, n, line_uv, inner = lines[key]
        for s in range(len(line) - 1):
            a, b = (line[s], line[s + 1])
            out = np.cross(b - a, n[s] + n[s + 1])
            if out @ ((inner[s] + inner[s + 1]) / 2 - (a + b) / 2) > 0:
                out = -out
            out /= max(np.linalg.norm(out), 1e-12)
            quad = (a + n[s] * half, b + n[s + 1] * half, b - n[s + 1] * half, a - n[s] * half)
            k = len(vertices)
            vertices += [(*p, *out, *q) for p, q in zip(quad, (line_uv[s], line_uv[s + 1], line_uv[s + 1], line_uv[s]))]
            order = (0, 1, 2, 0, 2, 3) if np.cross(quad[1] - quad[0], quad[2] - quad[0]) @ out > 0 else (0, 2, 1, 0, 3, 2)
            indices.extend((k + o for o in order))
            continue
        continue
    return (np.array(vertices, np.float32), np.array(indices, np.uint32))

def _valance_piece(s0, s1, length, side):
    """Una onda del festón en su plano (x a lo largo del borde, y hacia arriba), entre s0 y s1: cuelga del borde
    de la tela siguiendo su caída y termina abajo en media onda."""

    def edge_y(s):
        t = (s + length) / (2 * length)
        return float(canopy_height(t, 0.0) if side == 0 else canopy_height(0.0, t))
    top = [(s, edge_y(s) + 0.03) for s in np.linspace(s1, s0, 4)]
    mid = (s0 + s1) / 2
    bottom = edge_y(mid) - VALANCE_H
    arc = [(mid + (s1 - s0) / 2 * cos(a), bottom + VALANCE_D * sin(a)) for a in np.linspace(pi, 2 * pi, 9)]
    return kit.silhouette(arc + top, 0.016)

@lru_cache(maxsize=None)
def canopy_meshes():
    """Tela del toldo en rayas y su festón, en el marco del picnic (centro, en el suelo): ((rayas A, rayas B),
    (festón A, festón B)). Las ondas del festón de los bordes largos siguen el color de la raya de arriba."""
    stripes = ([], [])
    for s in range(STRIPES):
        uu, vv = np.meshgrid(np.linspace(s / STRIPES, (s + 1) / STRIPES, 4), np.linspace(0, 1, 17))
        points = np.stack(((uu - 0.5) * 2 * CANOPY_X, canopy_height(uu, vv), (vv - 0.5) * 2 * CANOPY_Z), axis=2)
        edges = ['first_row', 'last_row'] + (['first_col'] if s == 0 else []) + (['last_col'] if s == STRIPES - 1 else [])
        stripes[s % 2].append((_sheet_grid(points, np.stack((uu * 4, vv * 3), axis=2), CLOTH_T, edges), I4))
        continue
    valance = ([], [])
    for side, (length, count) in enumerate(((CANOPY_X, STRIPES), (CANOPY_Z, 7))):
        for sign in (-1, 1):
            for k in range(count):
                s0, s1 = (-length + 2 * length * k / count, -length + 2 * length * (k + 1) / count)
                if side == 0:
                    m = T(0, 0, sign * (CANOPY_Z + 0.012)) @ R(0 if sign > 0 else pi)
                else:
                    m = T(sign * (CANOPY_X + 0.012), 0, 0) @ R(sign * pi / 2)
                color = (count - 1 - k if sign < 0 else k) % 2
                valance[color].append((_valance_piece(s0, s1, length, side), m))
    return (tuple((_merge(p) for p in stripes)), tuple((_merge(p) for p in valance)))

@lru_cache(maxsize=None)
def _stick_mesh(length, width, thickness=STICK_T):
    """Palito de helado: tira con las puntas redondas (largo en y: la veta de la madera sigue el largo)."""
    r = width / 2
    top = [(r * cos(a), length / 2 - r + r * sin(a)) for a in np.linspace(0, pi, 8)]
    bottom = [(r * cos(a), -length / 2 + r + r * sin(a)) for a in np.linspace(pi, 2 * pi, 8)]
    return kit.sheet(top + bottom, thickness)

def _along(axis, normal, center):
    """Marco para un palito: su largo (y local) sobre `axis` y su cara (z local) hacia `normal`."""
    y = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    z = np.asarray(normal, np.float64)
    z = z - z @ y * y
    z /= np.linalg.norm(z)
    return _frame(np.cross(y, z), y, z, center)

def _table_depth():
    return PLANKS * PLANK_W + (PLANKS - 1) * PLANK_GAP

@lru_cache(maxsize=None)
def table_mesh():
    """Mesa de picnic de palitos de helado con sus dos bancas, en el marco del picnic (suelo en y = 0)."""
    t, depth = (STICK_T, _table_depth())
    parts = []
    plank = _stick_mesh(TABLE_L, PLANK_W)
    for k in range(PLANKS):
        z = -depth / 2 + PLANK_W / 2 + k * (PLANK_W + PLANK_GAP)
        parts.append((plank, _along((1, 0, 0), (0, 1, 0), (0, TABLE_TOP - t / 2, z))))
    cleat = _stick_mesh(depth + 0.02, 0.1)
    brace = _stick_mesh(2 * BENCH_Z + BENCH_W, 0.1)
    for x in (-0.78, 0.78):
        side = np.sign(x)
        parts.append((cleat, _along((0, 0, 1), (1, 0, 0), (x, TABLE_TOP - t - 0.05, 0))))
        parts.append((brace, _along((0, 0, 1), (1, 0, 0), (x + 0.04 * side, BENCH_Y - t - 0.05, 0))))
        for s in (-1, 1):
            a = np.array((x - 0.04 * side, TABLE_TOP - t - 0.02, s * 0.12))
            b = np.array((x - 0.04 * side, 0.0, s * 0.5))
            leg = _stick_mesh(round(float(np.linalg.norm(b - a)) + 0.04, 3), 0.1)
            parts.append((leg, _along(a - b, (1, 0, 0), (a + b) / 2)))
        continue
    seat = _stick_mesh(TABLE_L - 0.2, BENCH_W)
    for s in (-1, 1):
        parts.append((seat, _along((1, 0, 0), (0, 1, 0), (0, BENCH_Y - t / 2, s * BENCH_Z))))
    return _merge(parts)
CLOTH_W = 1.3

@lru_cache(maxsize=None)
def cloth_meshes(cell=0.125, hang=0.13, fold=0.03):
    """Mantel a cuadros vichy (blanco, rosa y rojo) sobre la mesa, que dobla por el canto y cae por los bordes
    largos. Una malla por tono, en el marco del picnic."""
    half = _table_depth() / 2 + 0.004
    nx = int(round(CLOTH_W / cell))
    extent = half + pi / 2 * fold + hang
    nz = int(np.ceil(extent * 2 / cell))
    ss = np.linspace(-CLOTH_W / 2, CLOTH_W / 2, nx + 1)
    ts = np.linspace(-nz * cell / 2, nz * cell / 2, nz + 1)
    y0 = TABLE_TOP + 0.007

    def place(s, t):
        a, sign = (abs(t), 1 if t >= 0 else -1)
        if a <= half:
            return np.array((s, y0, t))
        e = a - half
        if e <= pi / 2 * fold:
            phi = e / fold
            return np.array((s, y0 - fold * (1 - cos(phi)), sign * (half + fold * sin(phi))))
        e -= pi / 2 * fold
        return np.array((s, y0 - fold - e, sign * (half + fold + 0.12 * e)))
    tones = ([], [], [])
    for i in range(nx):
        for j in range(nz):
            tone = 2 if i % 2 and j % 2 else 1 if (i + j) % 2 else 0
            sub = np.linspace(ts[j], ts[j + 1], 4)
            for t0, t1 in zip(sub, sub[1:]):
                quad = [place(ss[i], t0), place(ss[i + 1], t0), place(ss[i + 1], t1), place(ss[i], t1)]
                n = np.cross(quad[1] - quad[0], quad[3] - quad[0])
                if np.linalg.norm(n) < 1e-12:
                    continue
                n /= np.linalg.norm(n)
                if n[1] < -1e-06 or (abs(n[1]) <= 1e-06 and n[2] * quad[0][2] < 0):
                    quad, n = (quad[::-1], -n)
                tones[tone].append((quad, n))
        continue
    result = []
    for quads in tones:
        vertices, indices = ([], [])
        for quad, n in quads:
            k = len(vertices)
            vertices += [(*p, *n, p[0] / CLOTH_W + 0.5, p[2] / extent * 0.5 + 0.5) for p in quad]
            indices += [k, k + 1, k + 2, k, k + 2, k + 3]
        result.append((np.array(vertices, np.float32), np.array(indices, np.uint32)))
    return tuple(result)
BASKET = (0.44, 0.24, 0.3)

@lru_cache(maxsize=None)
def basket_meshes():
    """Canasta de mimbre (cuerpo, y tapas con el asa), base en y = 0. Las dos tapas se abren desde el medio, bajo
    el asa; la de adelante queda entreabierta."""
    w, h, d = BASKET
    body = _merge([(_box_walls(w, h, d, 0.03), I4), (kit.sheet(_rect(w, d), 0.03), _lay(T(0, 0.015, 0)))])
    lid = kit.sheet(_rect(w + 0.02, d / 2 + 0.01), 0.025)
    back = _lay(T(0, h + 0.0125, -d / 4 - 0.005))
    front = T(0, h + 0.0125, 0) @ R(-0.45, 'x') @ _lay(T(0, 0, d / 4 + 0.005))
    ro, ri = (w / 2 - 0.04, w / 2 - 0.07)
    outer = [(ro * cos(a), 0.2 * sin(a)) for a in np.linspace(0, pi, 13)]
    inner = [(ri * cos(a), 0.17 * sin(a)) for a in np.linspace(pi, 0, 13)]
    handle = kit.silhouette(outer + inner, 0.022)
    return (body, _merge([(lid, back), (lid, front), (handle, T(0, h + 0.02, 0))]))

@lru_cache(maxsize=None)
def plate_mesh(radius=0.14):
    """Plato de papel: un disco con el borde levantado en tronco de cono, hueco por arriba."""
    base = kit.sheet([(radius * 0.72 * cos(a), radius * 0.72 * sin(a)) for a in np.linspace(0, 2 * pi, 20, endpoint=False)], 0.008)
    rim = prism(20, radius * 0.72, radius, 0.022, 0.0, False, False)
    return _merge([(base, _lay(T(0, 0.004, 0))), (rim, I4)])

def picnic(world, px, pz):
    """Toldo, postes, mesa de palitos, mantel, canasta, platos y vasos (mismas huellas que antes: 'Poste del
    toldo' y 'Mesa del toldo')."""
    g = _ground(px, pz)
    root = T(px, g, pz)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = (px + sx * POST_X, pz + sz * POST_Z)
            gp = _ground(x, z)
            height = round(g + CANOPY_TOP + 0.03 - gp, 3)
            world.add(_mesh(world, f'props_post_{height:.3f}', lambda: prism(8, POST_R, POST_R * 0.9, height, pi / 8)), T(x, gp - 0.01, z), WOOD, material=6)
            world.add('sphere', T(x, g + CANOPY_TOP + 0.08, z) @ S(0.1, 0.085, 0.1), WOOD, material=6)
    (stripes_a, stripes_b), (valance_a, valance_b) = canopy_meshes()
    for name, data, color in (('props_canopy_a', stripes_a, TEAL), ('props_canopy_b', stripes_b, STRIPE), ('props_valance_a', valance_a, TEAL), ('props_valance_b', valance_b, STRIPE)):
        world.add(_mesh(world, name, data), root, color, material=5, inspect=True)
    world.add(_mesh(world, 'props_picnic_table', table_mesh), root, WOOD, material=6)
    for k, (data, color) in enumerate(zip(cloth_meshes(), GINGHAM)):
        world.add(_mesh(world, f'props_cloth_{k}', data), root, color, material=5)
    body, lid = basket_meshes()
    basket = root @ T(0.88, TABLE_TOP, -0.04) @ R(0.15)
    world.add(_mesh(world, 'props_basket_body', body), basket, WICKER, material=5)
    world.add(_mesh(world, 'props_basket_lid', lid), basket, WICKER, material=5)
    top = TABLE_TOP + 0.012
    for x, z in ((-0.42, 0.2), (0.12, -0.22), (-0.08, 0.24)):
        world.add(_mesh(world, 'props_plate', plate_mesh), root @ T(x, top, z), CREAM)
    cup = _mesh(world, 'props_cup', lambda: prism(10, 0.042, 0.056, 0.13, 0.0, True, False))
    for (x, z), color in zip(((-0.52, -0.2), (0.36, 0.18), (-0.24, -0.22)), (RED, TEAL, RED)):
        world.add(cup, root @ T(x, top, z), color)
