"Árboles y arbustos de papel armados con el kit ."

from functools import lru_cache
from math import (atan2, cos, pi, sin, sqrt)
import numpy as np
import geometria.paper_kit as kit
from escenario.landscape import paper_base
from geometria.math3d import (rotate as R, scale as S, translate as T)
from geometria.paper_geometry import bake
from escenario.edificios.paper_house import _mesh
KRAFT_TRUNK = (0.58, 0.4, 0.24)
KRAFT_TAB = (0.78, 0.62, 0.42)
PALETTES = {'green': ((0.22, 0.52, 0.37), (0.4, 0.65, 0.35), (0.62, 0.75, 0.36)), 'pine': ((0.13, 0.42, 0.36), (0.24, 0.55, 0.4), (0.45, 0.68, 0.38)), 'autumn': ((0.72, 0.28, 0.21), (0.88, 0.46, 0.23), (0.96, 0.68, 0.3)), 'gold': ((0.85, 0.4, 0.15), (0.95, 0.58, 0.19), (0.99, 0.78, 0.32))}
from escenario.village_layout import TREE_STYLES as STYLES
BUSH_COLORS = ((0.32, 0.59, 0.35), (0.4, 0.63, 0.36), (0.47, 0.67, 0.37))
LAYERS = ((1.0, 0.0), (0.8, 0.085), (0.6, 0.17))
SHEET = 0.012
BOARD = 0.016
FLARE = 0.062
TAB_DEPTH = 0.13

def _crown_half(cy, a, b, bumps, depth, pointed, egg=0.0, steps=7):
    "Mitad derecha de una copa elíptica de centro (0, cy) y semiejes a, b, con el borde festoneado (pointed=False) o dentado (True)."

    points = []
    n = bumps * steps
    for k in range(n + 1):
        th = -pi / 2 + pi * k / n
        s = (0.5 + bumps * k / n) % 1.0
        bump = 1 - abs(2 * s - 1) if pointed else sqrt(max(sin(pi * s), 0.0))
        r = a * b / sqrt((b * cos(th)) ** 2 + (a * sin(th)) ** 2) * (1 + egg * sin(th))
        r *= 1 - depth + depth * bump
        x = 0.0 if k in (0, n) else r * cos(th)
        points.append((x, cy + r * sin(th)))
        continue
    return points

def _pine_half(base, top, width, tiers=4):
    '''Mitad derecha de un pino de pisos: cada piso termina en una punta caída y se mete bajo el siguiente.'''

    step = (top - base) * 0.2
    widths = [width * (1 - 0.21 * i) for i in range(tiers)]
    points = [(0.0, base)]
    for i, w in enumerate(widths):
        y = base + i * step
        tip = w, y - 0.035
        points.append(tip)
        if i + 1 < tiers:
            notch = widths[i + 1] * 0.5, y + step + 0.02
        else:
            notch = 0.0, top
        mid = (tip[0] + notch[0]) / 2 - 0.02, (tip[1] + notch[1]) / 2 + 0.015
        points += [mid, notch]
    return points

def _dome_half(a, b, bumps, depth, pointed, steps=6):
    '''Mitad derecha de un mechón de arbusto: media elipse con base plana y borde festoneado o en flecos.'''

    points = [(0.0, 0.0)]
    n = bumps * steps
    for k in range(n + 1):
        th = pi / 2 * k / n
        s = (bumps * k / n + 0.5) % 1.0 if pointed else bumps * k / n % 1.0
        bump = 1 - abs(2 * s - 1) if pointed else sqrt(max(sin(pi * s), 0.0))
        f = 1 - depth + depth * bump
        x = 0.0 if k == n else a * cos(th) * f
        points.append((x, max(b * sin(th) * f, 0.0)))
    return points

SHAPES = {'round': (lambda: _crown_half(0.86, 0.46, 0.53, 5, 0.13, False)), 'oak': (lambda: _crown_half(0.85, 0.44, 0.52, 7, 0.12, True, egg=0.1)), 'pine': (lambda: _pine_half(0.23, 1.46, 0.42))}

def _fin(angle, origin=(0.0, 0.0)):
    '''Lleva una media silueta (plano z = 0, x >= 0) a una aleta vertical que sale de `origin` (x, z) en la
    dirección `angle` vista desde arriba (0 = +x, pi/2 = +z).'''

    return T(origin[0], 0, origin[1]) @ R(atan2(-sin(angle), cos(angle)), 'y')

def _layered(half, thickness, layers, pivot_y, bisectors=(0.0, pi / 2, pi, 3 * pi / 2), spread=pi / 4):
    "Mallas de una copa en capas: una por capa (tono)."

    sheet = kit.silhouette(half, thickness)
    meshes = []
    for scale, offset in layers:
        size = T(0, pivot_y, 0) @ S(scale, scale, 1) @ T(0, -pivot_y, 0)
        fins = {}
        for bisector in bisectors:
            apex = offset * cos(bisector), offset * sin(bisector)
            for side in (-1, 1):
                angle = (bisector + side * spread) % (2 * pi)
                fins[round(angle, 4), apex] = _fin(angle, apex) @ size
        meshes.append(bake([(sheet, m) for m in fins.values()]))
    return meshes

@lru_cache(maxsize=None)
def _half(shape):
    return tuple(SHAPES[shape]())

def _canopy_meshes(world, shape):
    '''Nombres de las tres mallas (fondo, medio, frente) de la copa `shape`, creadas una sola vez.'''

    names = [f'paper_tree_{shape}_{i}' for i in range(len(LAYERS))]
    if names[0] not in world.meshes:
        half = _half(shape)
        pivot = 0.86 if shape != 'pine' else 0.8
        for name, data in zip(names, _layered(half, SHEET, LAYERS, pivot)):
            _mesh(world, name, data)
    return names

def _canopy_base(shape):
    return min((y for _, y in _half(shape)))

def _trunk_mesh(world):
    '''Tronco: cruz de cartón con base ensanchada (alto 1; se escala a la base de cada copa).'''

    name = 'paper_tree_trunk'
    if name not in world.meshes:
        half = [(0.0, 0.0), (FLARE, 0.0), (0.048, 0.05), (0.04, 0.14), (0.036, 0.4), (0.032, 1.0), (0.0, 1.0)]
        sheet = kit.silhouette(half, BOARD)
        _mesh(world, name, bake([(sheet, _fin(k * pi / 2)) for k in range(4)]))
    return name

def _style(x, z):
    return STYLES.get((x, z), ('round', 'autumn' if x > 0 else 'green'))

def _root(x, z, opening):
    '''Base del árbol: pliegue con el libro (igual que antes) y un giro fijo propio de cada árbol, para que
    las cruces de las copas no queden todas alineadas.'''

    return T(x, paper_base(x, z, 0.16, 0.05), z) @ R((1 - opening) * 1.4, 'x') @ R(0.4 * sin(2.3 * x + 1.7 * z), 'y')

def canopy(world, x, z, h, t, opening):
    '''Copa animada de un árbol (reemplaza a las tres hojas planas de PaperWorld.tree).'''

    world._group = f'árbol {x},{z}'
    shape, palette = _style(x, z)
    root = _root(x, z, opening)
    hinge = h * 0.32
    sway = root @ T(0, hinge, 0) @ R(0.025 * sin(0.8 * t + x), 'z') @ R(0.06 * sin(t + x), 'y') @ T(0, -hinge, 0) @ S(h)
    for name, color in zip(_canopy_meshes(world, shape), PALETTES[palette]):
        world.add(name, sway, color, inspect=True)

def _rest(x, z):
    '''Altura donde una pieza de papel apoya sin hundirse en el suelo ni en la loma.'''

    return paper_base(x, z, 0.0, 0.0)

def trunks(world, opening, trees):
    "Troncos de cartón y pestañas de pegado (estáticos cuando el libro está abierto)."

    trunk = _trunk_mesh(world)
    tab = _mesh(world, 'paper_tree_tab', kit.glue_tab(1.0, TAB_DEPTH, 0.25))
    for x, z, h in trees:
        world._group = f'árbol {x},{z}'
        shape, _ = _style(x, z)
        root = _root(x, z, opening)
        flat = _root(x, z, 1.0)
        base = float(flat[(1, 3)])
        reach = FLARE * h
        def ground(lx, lz):
            p = flat @ np.array([lx, 0.0, lz, 1.0])
            return _rest(float(p[0]), float(p[2]))

        feet = [(cos(k * pi / 2) * r, sin(k * pi / 2) * r) for k in range(4) for r in np.linspace(0, reach, 5)]
        lift = max(0.0, max((ground(lx, lz) for lx, lz in feet)) - base)
        top = _canopy_base(shape) * h + 0.05 * h - lift
        world.add(trunk, root @ T(0, lift, 0) @ S(h, top, h), KRAFT_TRUNK, material=2)
        for k in range(4):
            a = k * pi / 2
            d = np.array([cos(a), 0.0, sin(a)])
            side = np.array([sin(a), 0.0, -cos(a)])
            outer = [d * u + side * TAB_DEPTH for u in (0.0, reach)]
            drop = base + lift + 0.006 - max((ground(p[0], p[2]) for p in outer))
            tilt = atan2(max(drop, 0.0), TAB_DEPTH)
            m = np.eye(4, dtype=np.float32)
            m[:3, 0] = d * reach
            m[:3, 1] = side * cos(tilt) - np.array([0.0, sin(tilt), 0.0])
            m[:3, 2] = np.cross(d, m[:3, 1])
            m[:3, 3] = d * reach / 2 + (0.0, lift + 0.006, 0.0)
            world.add(tab, root @ m, KRAFT_TAB, cast=False)
            continue
        continue

def _bush_meshes(world, kind):
    names = [f'paper_bush_{kind}_{i}' for i in range(3)]
    if names[0] not in world.meshes:
        if kind == 'round':
            half = _dome_half(0.26, 0.56, 3, 0.16, False)
        else:
            half = _dome_half(0.24, 0.62, 5, 0.32, True)
        layers = ((1.0, 0.0), (0.8, 0.05), (0.6, 0.1))
        for name, data in zip(names, _layered(half, 0.02, layers, 0.0, (pi / 2, 3 * pi / 2), pi / 2 - 0.3)):
            _mesh(world, name, data)
    return names

def bush(world, root, index):
    "Construye un arbusto estático de papel en tres capas sobre root."

    kind = 'round' if index % 2 == 0 else 'tuft'
    for name, color in zip(_bush_meshes(world, kind), BUSH_COLORS):
        world.add(name, root, color)
