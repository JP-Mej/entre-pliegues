"Construye flores de papel con pétalos curvos, hojas plegadas y animación."

from math import (cos, pi, sin)
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, translate as T
from geometria.paper_geometry import bake
from escenario.edificios.paper_house import _mesh
FOLD = 1.3
FOLD_POSES = 12
STEM = (0.3, 0.56, 0.3)
TAPE = (0.21, 0.44, 0.24)
LEAF = ((0.36, 0.63, 0.31), (0.27, 0.54, 0.29))
VEIN = (0.2, 0.42, 0.22)
CALYX = (0.29, 0.53, 0.27)
KRAFT = (0.76, 0.6, 0.4)
STEM_RADIUS = 0.052
BASE_RADIUS = 0.3

def section_grid(ts, lower, upper, rows, swap=False, skip=()):
    "Grilla de una lámina monótona: para cada t de `ts` la sección va de lower(t) a upper(t), en `rows` tramos."

    ts = np.asarray(ts, np.float64)
    lo = np.array([lower(t) for t in ts], np.float64)
    hi = np.array([upper(t) for t in ts], np.float64)
    k = rows + 1
    s = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, k)[None, :]
    points = np.stack([np.repeat(ts[:, None], k, 1), s], -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(len(ts) - 1), np.arange(rows), indexing='ij')
    a = (i * k + j).ravel()
    tris = np.concatenate([np.stack([a, a + k, a + k + 1], 1), np.stack([a, a + k + 1, a + 1], 1)])
    p = points[tris]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    tris = tris[area > 1e-12]
    n = len(ts)
    rim = []
    if 'lower' not in skip:
        rim += [(q * k, (q + 1) * k) for q in range(n - 1)]
    if 'end' not in skip:
        rim += [((n - 1) * k + r, (n - 1) * k + r + 1) for r in range(rows)]
    if 'upper' not in skip:
        rim += [((q + 1) * k + rows, q * k + rows) for q in range(n - 2, -1, -1)]
    if 'start' not in skip:
        rim += [(r + 1, r) for r in range(rows - 1, -1, -1)]
    rim = [(u, v) for u, v in rim if np.hypot(*(points[u] - points[v])) > 1e-9]
    if swap:
        points = points[:, ::-1].copy()
        tris = tris[:, ::-1]
        rim = [(v, u) for u, v in rim]
    return points, tris, np.array(rim, np.int64).reshape(-1, 2)

def curved_sheet(points, triangles, rim, warp, thickness, uv_box=None, h=0.0001):
    "Lámina de papel con grosor sobre una superficie curva."

    xy = np.asarray(points, np.float64)
    x, y = xy[:, 0], xy[:, 1]
    p = warp(x, y)
    n = np.cross(warp(x + h, y) - warp(x - h, y), warp(x, y + h) - warp(x, y - h))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    lo = xy.min(0) if uv_box is None else np.asarray(uv_box[0], np.float64)
    hi = xy.max(0) if uv_box is None else np.asarray(uv_box[1], np.float64)
    uv = (xy - lo) / np.maximum(hi - lo, 1e-6)
    half = thickness / 2
    m = len(xy)
    tris = np.asarray(triangles, np.int64).reshape(-1, 3)
    parts = [np.hstack([p + n * half, n, uv]), np.hstack([p - n * half, -n, uv])]
    index = [tris.ravel(), (tris[:, ::-1] + m).ravel()]
    e = np.asarray(rim, np.int64).reshape(-1, 2)
    if len(e):
        a, b = e[:, 0], e[:, 1]
        out = np.cross(p[b] - p[a], n[a] + n[b])
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        corners = np.stack([p[a] - n[a] * half, p[b] - n[b] * half, p[b] + n[b] * half, p[a] + n[a] * half], 1)
        uvs = np.stack([uv[a], uv[b], uv[b], uv[a]], 1)
        parts.append(np.concatenate([corners, np.repeat(out[:, None], 4, 1), uvs], 2).reshape(-1, 8))
        q = 2 * m + 4 * np.arange(len(e))[:, None]
        index.append(np.concatenate([q + (0, 1, 2), q + (0, 2, 3)], 1).ravel())
    return np.concatenate(parts).astype(np.float32), np.concatenate(index).astype(np.uint32)

def mirrored(mesh, axis):
    '''Copia espejada de una malla (eje 0, 1 o 2), con las normales y el sentido de giro corregidos.'''

    v, i = mesh
    v = v.copy()
    v[:, axis] *= -1
    v[:, 3 + axis] *= -1
    return v, i.reshape(-1, 3)[:, ::-1].ravel().copy()

def join(*meshes):
    return bake([(m, np.eye(4, dtype=np.float32)) for m in meshes])

def tube(path, radius, sides=8, closed=False):
    "Tubo de papel enrollado a lo largo de `path` (n, 3); `radius` es un número o uno por punto."

    path = np.asarray(path, np.float64)
    n = len(path)
    radius = np.broadcast_to(np.asarray(radius, np.float64), (n,))
    tangent = np.roll(path, -1, 0) - np.roll(path, 1, 0) if closed else np.gradient(path, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    ref = np.array([0.0, 1.0, 0.0]) if abs(tangent[(0, 1)]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(tangent[0], ref)
    normal /= np.linalg.norm(normal)
    frames = []
    for k in range(n):
        normal = normal - tangent[k] * (normal @ tangent[k])
        normal /= max(np.linalg.norm(normal), 1e-12)
        frames.append((normal, np.cross(tangent[k], normal)))
    angles = np.linspace(0, 2 * pi, sides + 1)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    verts = []
    for k in range(n):
        nx, bx = frames[k]
        for j, a in enumerate(angles):
            d = cos(a) * nx + sin(a) * bx
            verts.append((*(path[k] + radius[k] * d), *d, j / sides, length[k] * 2.0))
    rings = n if closed else n - 1
    idx = []
    for k in range(rings):
        k1 = (k + 1) % n
        for j in range(sides):
            a, b = k * (sides + 1) + j, k1 * (sides + 1) + j
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return np.array(verts, np.float32), np.array(idx, np.uint32)

def polar_sheet(outer, warp, sections, rows, thickness, inner=0.004):
    '''Lámina redonda (disco, estrella de sépalos, botón): de radio `inner` a outer(ángulo), sobre la superficie
    `warp(ángulo, radio)`. El agujero del centro deja pasar el tallo.'''

    points, tris, rim = section_grid(np.linspace(0, 2 * pi, sections + 1), (lambda a: inner), outer, rows, skip=('start', 'end'))
    return curved_sheet(points, tris, rim, warp, thickness)

def flat_polar(height=0.0, droop=0.0, radius=1.0):
    '''Superficie de una lámina redonda: plana a la altura `height`, cayendo `droop` hacia el borde (radio `radius`).'''

    def warp(a, r):
        return np.column_stack((r * np.cos(a), height - droop * (r / radius) ** 2, r * np.sin(a)))

    return warp

def ring_strip(radius, sections, top, rows=2, splay=0.0, thickness=0.012):
    '''Tira de papel parada en círculo (flecos, coronas): la altura del borde de arriba es top(ángulo) y se abre
    hacia afuera `splay` x altura². Los extremos de la tira quedan como un corte.'''

    def warp(a, s):
        rho = radius + splay * s * s
        return np.column_stack((rho * np.cos(a), s, rho * np.sin(a)))

    points, tris, rim = section_grid(sections, (lambda a: 0.0), top, rows)
    return curved_sheet(points, tris, rim, warp, thickness)

def fringe_ring(radius, teeth, base, height, splay, thickness=0.012):
    '''Flecos: tira recortada en dientes finos, enrollada en círculo y con las puntas abiertas hacia afuera.'''

    step = 2 * pi / teeth
    marks = [step * (k + f) for k in range(teeth) for f in (0.0, 0.14, 0.5, 0.86)] + [2 * pi]
    def top(a):
        f = a / step % 1.0 if a < 2 * pi - 1e-9 else 0.0
        if f < 0.14 or f > 0.86:
            return base
        return base + height * (1 - abs(f - 0.5) / 0.36)

    return ring_strip(radius, marks, top, 3, splay, thickness)

def coil(r0, r1, gap, height, thickness=0.01, step=0.3, dome=0.0):
    '''Espiral de papel enrollado (quilling): tira parada en espiral de Arquímedes de r0 a r1, con `gap` entre
    vueltas. `dome` baja el borde de arriba hacia afuera (centro abombado).'''

    turns = (r1 - r0) / gap
    angles = np.arange(0, 2 * pi * turns, step)
    angles = np.r_[angles, 2 * pi * turns]
    def rho(a):
        return r0 + gap * a / (2 * pi)

    def warp(a, s):
        r = rho(a)
        return np.column_stack((r * np.cos(a), s, r * np.sin(a)))

    points, tris, rim = section_grid(angles, (lambda a: 0.0), (lambda a: height - dome * ((rho(a) - r0) / (r1 - r0)) ** 2), 1)
    return curved_sheet(points, tris, rim, warp, thickness)

def _bend_table(length, angles, r0, extra=1.3, samples=300):
    '''Recorrido del eje de un pétalo curvado: radio, altura y ángulo para s = y / length (0 base, 1 punta).'''

    s = np.linspace(0.0, extra, samples)
    th = angles(s)
    ds = length * (s[1] - s[0])
    r = r0 + np.r_[0.0, np.cumsum((np.cos(th[1:]) + np.cos(th[:-1])) / 2) * ds]
    h = np.r_[0.0, np.cumsum((np.sin(th[1:]) + np.sin(th[:-1])) / 2) * ds]
    return s, r, h, th

def petal_warp(length, angles, r0=0.0, cup=0.0, crease=0.0):
    "Curvatura de la mitad derecha de un pétalo (x >= 0 es el ancho, y el largo desde la bisagra)."

    s_tab, r_tab, h_tab, th_tab = _bend_table(length, angles, r0)
    def warp(x, y):
        s = y / length
        r, hgt, th = np.interp(s, s_tab, r_tab), np.interp(s, s_tab, h_tab), np.interp(s, s_tab, th_tab)
        c = cup * x * x - crease * x
        return np.column_stack((r - c * np.sin(th), hgt + c * np.cos(th), x))

    return warp

def _cosine_steps(a, b, n):
    return a + (b - a) * (1 - np.cos(np.linspace(0, pi, n))) / 2

def petal_shape(kind, length, width):
    "Mitad derecha de la silueta de un pétalo: (secciones, inferior, superior, swap, bordes sin canto)."

    w = width / 2
    if kind == 'pointed':
        def half_width(y):
            return w * sin(pi * (0.097 + 0.903 * min(max(y / length, 0.0), 1.0) ** 0.88))

        return np.linspace(0, length, 11), (lambda y: 0.0), half_width, True, ('lower',)
    if kind == 'scalloped':
        base = 0.2 * w
        cusp = w / 3, w
        def bottom(x):
            if x <= base:
                return 0.0
            return length * 0.5 * ((x - base) / (w - base)) ** 1.5

        def top(x):
            q = (x + w / 3) / (2 * w / 3)
            f = q % 1.0 if abs(q - round(q)) > 1e-9 else 0.0
            shoulder = length * (1 - 0.2 * (x / w) ** 2)
            return shoulder - 0.09 * length * (1 - sin(pi * f) ** 0.5)

        xs = np.unique(np.r_[np.linspace(0, w, 6), [c - 0.0001 for c in cusp], cusp, _cosine_steps(w / 3, w, 6)])
        return xs[xs <= w], bottom, top, False, ('start',)
    if kind == 'notched':
        lobe = w / 2
        def bottom(x):
            return 0.45 * w * (1 - (1 - (x / w) ** 2) ** 0.5)

        def top(x):
            return length - lobe + max(lobe * lobe - (x - lobe) ** 2, 0.0) ** 0.5

        return _cosine_steps(0, w, 5), bottom, top, False, ('start',)
    raise ValueError(kind)

def petal_mesh(kind, length, width, angles, r0=0.0, cup=0.0, crease=0.0, rows=6, thickness=0.014):
    '''Pétalo entero (dos mitades unidas en la vena central) en el marco del pétalo (ver petal_warp).'''

    ts, lower, upper, swap, skip = petal_shape(kind, length, width)
    points, tris, rim = section_grid(ts, lower, upper, rows, swap, skip)
    box = (-width / 2, 0.0), (width / 2, length)
    right = curved_sheet(points, tris, rim, petal_warp(length, angles, r0, cup, crease), thickness, box)
    return join(right, mirrored(right, 2))

def _hinge(r0, fold):
    '''Giro de un pétalo sobre su bisagra (radio r0) hacia arriba: con el libro cerrado la flor se cierra.'''

    return T(r0, 0, 0) @ R(fold, 'z') @ T(-r0, 0, 0)

def layer_mesh(layer, fold=0.0):
    '''Todos los pétalos de una capa horneados en una malla, en la pose de cierre `fold`.'''

    petal = petal_mesh(layer['kind'], layer['length'], layer['width'], layer['angles'], layer['r0'], layer.get('cup', 0.0), layer.get('crease', 0.0), layer.get('rows', 6))
    count, turn, lift = layer['count'], layer.get('turn', 0.0), layer.get('lift', 0.0)
    hinge = _hinge(layer['r0'], fold)
    return bake([(petal, T(0, lift, 0) @ R(turn + k * 2 * pi / count) @ hinge) for k in range(count)])

def _poly(*c):
    return lambda s: sum((k * s ** i for i, k in enumerate(c)))

SPECIES = {'girasol': dict(layers=(dict(kind='pointed', count=13, length=0.86, width=0.27, r0=0.27, angles=_poly(0.17, 0.12, -0.34), crease=0.42, rows=3, color=(0.94, 0.53, 0.15)), dict(kind='pointed', count=13, length=0.72, width=0.25, r0=0.25, angles=_poly(0.32, -0.04, -0.3), crease=0.42, rows=3, turn=pi / 13, lift=0.035, color=(1.0, 0.75, 0.24))), center=(('coil', (0.3, 0.19, 0.11)), ('fringe', (0.6, 0.37, 0.16))), center_lift=0.07, coil=(0.035, 0.29, 0.022, 0.075, 0.03), fringe=(0.31, 30, 0.03, 0.085, 2.2), calyx=(7, 0.42, 0.15)), 'peonia': dict(layers=(dict(kind='scalloped', count=8, length=0.74, width=0.62, r0=0.12, angles=_poly(0.1, 1.3, -1.25), cup=1.1, rows=4, color=(0.85, 0.34, 0.46)), dict(kind='scalloped', count=7, length=0.56, width=0.5, r0=0.09, angles=_poly(0.42, 1.0, -0.85), cup=1.5, rows=4, turn=pi / 7, lift=0.03, color=(0.93, 0.49, 0.59)), dict(kind='scalloped', count=6, length=0.4, width=0.38, r0=0.06, angles=_poly(0.88, 0.55, -0.4), cup=2.2, rows=4, turn=pi / 12, lift=0.06, color=(0.98, 0.69, 0.75))), center=(('spiral', (0.99, 0.8, 0.33)),), center_lift=0.07, spiral=(0.03, 0.16, 0.05, 0.15, 0.09), calyx=(6, 0.32, 0.12)), 'margarita': dict(layers=(dict(kind='notched', count=16, length=0.8, width=0.15, r0=0.2, angles=_poly(0.05, 0.0, -0.3), crease=0.25, rows=6, color=(0.95, 0.92, 0.82)), dict(kind='notched', count=16, length=0.67, width=0.14, r0=0.19, angles=_poly(0.17, 0.0, -0.3), crease=0.25, rows=6, turn=pi / 16, lift=0.03, color=(1.0, 0.99, 0.95))), center=(('button', (0.94, 0.56, 0.17)), ('fringe', (0.99, 0.79, 0.29))), center_lift=0.055, button=(0.2, 0.075), fringe=(0.22, 34, 0.02, 0.07, 2.6), calyx=(8, 0.32, 0.1))}
ORDER = ('girasol', 'peonia', 'margarita')

def _center_mesh(species, part):
    spec = SPECIES[species]
    lift = spec['center_lift']
    if part == 'coil':
        r0, r1, gap, height, dome = spec['coil']
        disk = polar_sheet((lambda a: r1 + 0.012), flat_polar(0.012), 36, 2, 0.02)
        return bake([(join(coil(r0, r1, gap, height, dome=dome), disk), T(0, lift - 0.01, 0))])
    if part == 'spiral':
        r0, r1, gap, height, dome = spec['spiral']
        disk = polar_sheet((lambda a: 0.07), flat_polar(0.01), 24, 1, 0.02)
        return bake([(join(coil(r0, r1, gap, height, 0.012, 0.18, dome), disk), T(0, lift - 0.02, 0))])
    if part == 'button':
        radius, height = spec['button']
        def dome(a, r):
            return np.column_stack((r * np.cos(a), height * np.maximum(1 - (r / radius) ** 2, 0.0) ** 0.6, r * np.sin(a)))

        return bake([(polar_sheet((lambda a: radius), dome, 40, 5, 0.02), T(0, lift, 0))])
    if part == 'fringe':
        radius, teeth, base, height, splay = spec['fringe']
        return bake([(fringe_ring(radius, teeth, base, height, splay), T(0, lift - 0.02, 0))])
    raise ValueError(part)

def calyx_mesh(sepals, radius, droop):
    '''Cáliz: estrella verde de sépalos en punta, algo caída hacia el borde, bajo la corola.'''

    def outer(a):
        f = a * sepals / (2 * pi) % 1.0
        return radius * (0.42 + 0.58 * (1 - abs(2 * f - 1)) ** 1.6)

    return bake([(polar_sheet(outer, flat_polar(0.0, droop, radius), sepals * 8, 3, 0.018, STEM_RADIUS * 0.7), T(0, -0.035, 0))])

def _head_meshes(world, species, fold_pose=0):
    '''Nombres de las mallas de la corola (capas, centro y cáliz). `fold_pose` > 0: capas en una pose de cierre.'''

    spec = SPECIES[species]
    layers = []
    for k, layer in enumerate(spec['layers']):
        name = f'flower_{species}_layer{k}' + (f'_fold{fold_pose}' if fold_pose else '')
        if name not in world.meshes:
            _mesh(world, name, layer_mesh(layer, FOLD * (fold_pose / FOLD_POSES) ** 2))
        layers.append((name, layer['color']))
    center = []
    for part, color in spec['center']:
        name = f'flower_{species}_{part}'
        if name not in world.meshes:
            _mesh(world, name, _center_mesh(species, part))
        center.append((name, color))
    calyx = f'flower_{species}_calyx'
    if calyx not in world.meshes:
        _mesh(world, calyx, calyx_mesh(*spec['calyx']))
    return layers, center, calyx

def fold_pose(opening):
    '''Pose horneada más cercana al cierre de los pétalos (0 = abiertos). Las poses van más juntas cerca de
    abiertos, donde el movimiento del libro es más lento.'''

    fold = min(max((1 - float(opening)) * FOLD, 0.0), FOLD)
    return int(round(FOLD_POSES * (fold / FOLD) ** 0.5))

def heads(world, t, opening, flowers):
    "Anima el balanceo de las corolas y su cierre con el libro."

    pose = fold_pose(opening)
    for index, (x, z, height) in enumerate(flowers):
        world._group = f'flor {x},{z}'
        species = ORDER[index % len(ORDER)]
        layers, center, calyx = _head_meshes(world, species, pose)
        phase = 2.1 * index
        root = T(x, height, z) @ R(0.08 * sin(t * 0.7 + phase), 'z') @ R(0.04 * sin(t * 0.53 + phase), 'x')
        for k, (name, color) in enumerate(layers):
            world.add(name, root, color, inspect=k == 0)
        for name, color in center:
            world.add(name, root, color)
        world.add(calyx, root, CALYX)
        continue

def leaf_mesh(length=0.62, width=0.32, fold=0.5, pleat=0.28, thickness=0.014):
    "Hoja de papel plegada en acordeón a lo largo de sus nervios: valle en la vena central y, a cada lado, un pliegue en monte y otro en valle (las aletas vecinas comparten la arista exacta del pliegue), con una tira más oscura sobre la vena central."

    w = width / 2
    edge = [(w * sin(pi * u) ** 0.75 * (1 - 0.2 * u), length * u) for u in np.linspace(0, 1, 16)]
    half = [(0.0, 0.0)] + edge[1:-1] + [(0.0, length)]
    d = w * 0.36
    creases = [((c, -1.0), (c, length + 1.0)) for c in (0.0, d, 2 * d)]
    frames = kit.fold_frames(creases, [-fold / 2, pleat, -pleat])
    right = kit.folded(half, creases, frames, thickness, ((-w, 0.0), (w, length)))
    vein = kit.sheet([(-0.01, 0.02), (0.01, 0.02), (0.006, length * 0.9), (-0.006, length * 0.9)], 0.012)
    return join(right, mirrored(right, 0)), bake([(vein, T(0, 0, 0.02))])

def ground_height(x, z, radius):
    '''Altura donde apoya la base de la flor: el pasto o la hoja del libro, o la loma (sin enterrarse).'''

    from escenario.landscape import hill_rise
    from escenario.naturaleza.paper_rocks import ground_top
    rise = max((hill_rise(x + dx, z + dz) for dx in (-radius, 0.0, radius) for dz in (-radius, 0.0, radius)))
    if rise > 0.0:
        return 0.08 + rise + 0.004
    return ground_top(x, z) + 0.002

def _stem_meshes(world):
    names = dict(tube='flower_stem', tape='flower_stem_tape', leaf='flower_leaf', vein='flower_leaf_vein', base='flower_base', tab='flower_base_tab')
    if names['tube'] not in world.meshes:
        _mesh(world, names['tube'], tube([(0.0, y, 0.0) for y in np.linspace(0, 1, 6)], STEM_RADIUS, 10))
        leaf, vein = leaf_mesh()
        _mesh(world, names['leaf'], leaf)
        _mesh(world, names['vein'], vein)
        scallops = 14
        outline = [((BASE_RADIUS - 0.025 * (1 - abs(sin(scallops * a / 2)))) * cos(a), (BASE_RADIUS - 0.025 * (1 - abs(sin(scallops * a / 2)))) * sin(a)) for a in np.linspace(0, 2 * pi, scallops * 6, endpoint=False)]
        _mesh(world, names['base'], kit.star_sheet(outline, 0.028, center=(0.0, 0.0)))
        _mesh(world, names['tab'], kit.glue_tab(0.075, 0.15, 0.022))
    return names

def _tape_mesh(world, length):
    '''Cinta verde enrollada en espiral alrededor del tallo (alto `length`).'''

    name = f'flower_stem_tape_{length:.3f}'
    if name not in world.meshes:
        pitch, width = 0.3, 0.05
        turns = (length - 0.1) / pitch
        r = STEM_RADIUS + 0.004
        def warp(s, a):
            return np.column_stack((r * np.cos(a), 0.05 + a * pitch / (2 * pi) + s, r * np.sin(a)))

        points, tris, rim = section_grid(np.linspace(0, 2 * pi * turns, int(turns * 18) + 2), (lambda a: -width / 2), (lambda a: width / 2), 1, swap=True)
        _mesh(world, name, curved_sheet(points, tris, rim, warp, 0.008))
    return name

def stems(world, flowers):
    '''Tallos, hojas y bases de las flores (estáticos: el lote estático los agrupa).'''

    names = _stem_meshes(world)
    for index, (x, z, height) in enumerate(flowers):
        world._group = f'flor {x},{z}'
        y0 = ground_height(x, z, BASE_RADIUS)
        spin = 1.3 + 2.4 * index
        world.add(names['base'], T(x, y0 + 0.014, z) @ R(spin) @ R(-pi / 2, 'x'), KRAFT, material=2)
        top = y0 + 0.028
        for k in range(6):
            world.add(names['tab'], T(x, top + 0.011, z) @ R(spin + k * pi / 3) @ T(0, 0, -STEM_RADIUS + 0.006) @ R(-pi / 2, 'x'), STEM, cast=False)
        stem_top = height - 0.03
        world.add(names['tube'], T(x, top, z) @ np.diag([1.0, stem_top - top, 1.0, 1.0]).astype(np.float32), STEM)
        world.add(_tape_mesh(world, stem_top - top), T(x, top, z) @ R(spin), TAPE)
        for k, (u, side) in enumerate(((0.33, 0.0), (0.58, pi))):
            size = (0.9 + 0.25 * u) * min(1.0, 0.55 + 0.35 * height)
            leaf = T(x, top + (stem_top - top) * u, z) @ R(spin + side) @ T(STEM_RADIUS * 0.6, 0, 0) @ R(-pi / 2, 'y') @ R(-0.95 + 0.2 * k, 'x') @ np.diag([size, size, 1.0, 1.0]).astype(np.float32)
            world.add(names['leaf'], leaf, LEAF[k % 2])
            world.add(names['vein'], leaf, VEIN, cast=False)
            continue
        continue
