"Construye y anima el puente, los barcos y los peces del río."

from math import (atan, atan2, cos, floor, pi, sin)
import numpy as np
import geometria.geometry as geo
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from escenario.map_layout import river_center
from geometria.math3d import (rotate as R, scale as S, translate as T)
CREAM = (0.97, 0.9, 0.71)
WATER_Y = 0.067
BRIDGE_Z = 2.4
HALF_SPAN = 2.8
RISE = 0.51
GROUND = 0.13
FOOT = 0.06
PLANKS = 16
PLANK_T = 0.05
PLANK_HALF = 1.05
SIDE_Z, SIDE_T = 0.88, 0.06
RAIL_Z = 0.98
RAIL_X = 2.72
POSTS = 8
ARCH_X = float(river_center(BRIDGE_Z))
ARCH_HALF, ARCH_RISE = 1.62, 0.36
BOTTOM = -0.02
PLANK_TONES = ((0.82, 0.62, 0.4), (0.75, 0.54, 0.33))
SIDE_COLOR = (0.74, 0.34, 0.24)
VOUSSOIR_TONES = CREAM, (0.94, 0.78, 0.52)
SOFFIT_COLOR = (0.64, 0.47, 0.31)
ABUTMENT_COLOR = (0.68, 0.52, 0.35)
POST_COLOR = (0.58, 0.4, 0.25)
KRAFT = (0.78, 0.62, 0.42)

def walk_height(x):
    '''Altura caminable sobre el puente (world.ground) para |x| < HALF_SPAN: un arco de coseno que en las puntas
    llega a la altura del suelo, así el personaje sube y baja sin escalón.'''

    return GROUND + RISE * cos(x / HALF_SPAN * pi / 2)

def flat_walk_height(x):
    "Calcula la altura caminable del puente de tableros."

    return 0.2 + 0.44 * cos(x / HALF_SPAN * pi / 2)

def deck_top(x):
    '''Cara de arriba de los tablones: donde apoya los pies el personaje.'''

    return walk_height(min(abs(x), HALF_SPAN)) - FOOT

def arch(x):
    '''Borde del arco recortado en los paneles laterales (0 fuera del arco).'''

    u = (x - ARCH_X) / ARCH_HALF
    return ARCH_RISE * cos(u * pi / 2) if abs(u) < 1 else 0.0

def _mesh(world, name, data):
    '''Registra la malla una sola vez. Se crea con `world.Mesh` (no `renderer.Mesh`) para respetar la malla de
    CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh).'''

    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def _band(xs, bottom, top, thickness):
    '''Tira de cartulina en el plano XY entre dos curvas (bottom < top) muestreadas en las mismas xs.'''

    lower = [(float(x), float(y)) for x, y in zip(xs, bottom)]
    upper = [(float(x), float(y)) for x, y in zip(xs, top)]
    triangles = []
    for k in range(len(xs) - 1):
        triangles += [(lower[k], lower[k + 1], upper[k + 1]), (lower[k], upper[k + 1], upper[k])]
    loop = lower + upper[::-1]
    return kit.extrude(triangles, [loop], thickness)

def _ring(inner, outer=1.0, n=40, thickness=0.006):
    '''Anillo recortado en el plano XY.'''

    angles = np.linspace(0, 2 * pi, n, endpoint=False)
    out = [(outer * cos(a), outer * sin(a)) for a in angles]
    inn = [(inner * cos(a), inner * sin(a)) for a in angles]
    triangles = []
    for k in range(n):
        j = (k + 1) % n
        triangles += [(inn[k], out[k], out[j]), (inn[k], out[j], inn[j])]
    return kit.extrude(triangles, [out, inn[::-1]], thickness)

def ripple_mesh():
    '''Onda en el agua: dos anillos de papel recortado, concéntricos, tendidos en el plano XZ.'''

    flat = R(-pi / 2, 'x')
    return pg.bake([(_ring(0.9), flat), (_ring(0.52, 0.6, 32), flat)])

def _flat(points, thickness):
    '''Lámina del kit acostada (normal +y), con x -> x y la y del contorno -> -z.'''

    return kit.sheet(points, thickness), R(-pi / 2, 'x')

def _chords(curve, xs):
    '''Cuerdas de una curva y = curve(x): centro, ángulo y largo de cada tramo entre estaciones.'''

    out = []
    for a, b in zip(xs, xs[1:]):
        ya, yb = curve(a), curve(b)
        out.append(((a + b) / 2, (ya + yb) / 2, atan2(yb - ya, b - a), float(np.hypot(b - a, yb - ya))))
    return out

def _bridge_meshes(world):
    '''Mallas del puente (se arman una vez): un lote por color, todo en coordenadas del mundo.'''

    if 'river_bridge_side' in world.meshes:
        return
    bake = pg.bake
    xs = np.linspace(-HALF_SPAN, HALF_SPAN, PLANKS + 1)
    rng = np.random.default_rng(23)
    planks = [], []
    for k, (cx, cy, angle, length) in enumerate(_chords(deck_top, xs)):
        wobble = float(rng.uniform(-0.035, 0.035))
        sheet = kit.sheet([(-length / 2 - 0.003, -PLANK_HALF), (length / 2 + 0.003, -PLANK_HALF), (length / 2 + 0.003, PLANK_HALF), (-length / 2 - 0.003, PLANK_HALF)], PLANK_T)
        down = PLANK_T / 2
        m = T(cx + down * sin(angle), cy - down * cos(angle), BRIDGE_Z + wobble) @ R(angle, 'z') @ R(-pi / 2, 'x')
        planks[k % 2].append((sheet, m))
        continue
    for k in (0, 1):
        _mesh(world, f'river_bridge_planks_{k}', bake(planks[k]))
    xs = np.linspace(-HALF_SPAN, HALF_SPAN, 113)
    top = [deck_top(x) - PLANK_T for x in xs]
    bottom = [max(arch(x), BOTTOM) for x in xs]
    side = _band(xs, bottom, top, SIDE_T)
    _mesh(world, 'river_bridge_side', bake([(side, T(0, 0, BRIDGE_Z + s * SIDE_Z)) for s in (-1, 1)]))
    edges = np.linspace(ARCH_X - ARCH_HALF + 0.08, ARCH_X + ARCH_HALF - 0.08, 10)
    stones = [], []
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        a, b = a + 0.012, b - 0.012
        quad = []
        for x in a, b:
            slope = (arch(x + 0.001) - arch(x - 0.001)) / 0.002
            n = np.array([-slope, 1.0]) / np.hypot(slope, 1.0)
            quad.append((np.array([x, arch(x)]), n))
        (pa, na), (pb, nb) = quad
        depth = 0.12 + 0.02 * (k % 2)
        outline = [tuple(pa), tuple(pb), tuple(pb + nb * depth), tuple(pa + na * depth)]
        if (pb - pa)[0] < 0:
            outline = outline[::-1]
        for s in (-1, 1):
            stones[k % 2].append((kit.sheet(outline, 0.014), T(0, 0, BRIDGE_Z + s * (SIDE_Z + SIDE_T / 2 + 0.008))))
        continue
    for k in (0, 1):
        _mesh(world, f'river_bridge_voussoirs_{k}', bake(stones[k]))
    xs = np.linspace(ARCH_X - ARCH_HALF, ARCH_X + ARCH_HALF, 15)
    inner = 2 * SIDE_Z - SIDE_T - 0.01
    strips = []
    for cx, cy, angle, length in _chords(arch, xs):
        sheet = kit.sheet([(-length / 2 - 0.004, -inner / 2), (length / 2 + 0.004, -inner / 2), (length / 2 + 0.004, inner / 2), (-length / 2 - 0.004, inner / 2)], 0.03)
        m = T(cx - 0.015 * sin(angle), cy + 0.015 * cos(angle), BRIDGE_Z) @ R(angle, 'z') @ R(-pi / 2, 'x')
        strips.append((sheet, m))
    _mesh(world, 'river_bridge_soffit', bake(strips))
    blocks = []
    for x0, x1 in (-HALF_SPAN, ARCH_X - ARCH_HALF), (ARCH_X + ARCH_HALF, HALF_SPAN):
        xs = np.linspace(x1, x0, 12)
        outline = [(x0, BOTTOM), (x1, BOTTOM)] + [(float(x), deck_top(x) - PLANK_T - 0.004) for x in xs]
        blocks.append((kit.sheet(outline, inner - 0.01), T(0, 0, BRIDGE_Z)))
    _mesh(world, 'river_bridge_abutments', bake(blocks))
    xs = np.linspace(-RAIL_X, RAIL_X, 81)
    rails = []
    for low, high, thick in ((0.76, 0.84, 0.06), (0.4, 0.45, 0.04)):
        band = _band(xs, [deck_top(x) + low for x in xs], [deck_top(x) + high for x in xs], thick)
        rails += [(band, T(0, 0, BRIDGE_Z + s * RAIL_Z)) for s in (-1, 1)]
    _mesh(world, 'river_bridge_rails', bake(rails))
    cube = geo.cube()
    posts, caps, tabs = [], [], []
    for x in np.linspace(-RAIL_X + 0.38, RAIL_X - 0.38, POSTS - 2):
        y = deck_top(x) - 0.02
        for s in (-1, 1):
            posts.append((cube, T(x, y + 0.4, BRIDGE_Z + s * RAIL_Z) @ S(0.065, 0.8, 0.065)))
    for side in (-1, 1):
        x = side * (RAIL_X + 0.03)
        for s in (-1, 1):
            z = BRIDGE_Z + s * RAIL_Z
            posts.append((cube, T(x, 0.5, z) @ S(0.13, 1.04, 0.13)))
            caps.append((cube, T(x, 1.04, z) @ S(0.19, 0.05, 0.19)))
            caps.append((cube, T(x, 1.09, z) @ R(pi / 4) @ S(0.09, 0.05, 0.09)))
            for dx, dz in (side, 0), (0, s):
                tab = kit.glue_tab(0.12, 0.06, 0.03)
                yaw = atan2(dx, dz)
                tabs.append((tab, T(x + dx * 0.065, 0.075, z + dz * 0.065) @ R(yaw) @ R(pi / 2, 'x')))
            continue
        continue
    _mesh(world, 'river_bridge_posts', bake(posts))
    _mesh(world, 'river_bridge_caps', bake(caps))
    _mesh(world, 'river_bridge_tabs', bake(tabs))

def bridge(world, opening, paper=True):
    if not paper:
        return flat_bridge(world, opening)
    _bridge_meshes(world)
    world._group = 'puente'
    fold = S(1, max(float(opening), 0.02), 1)
    parts = [('river_bridge_planks_0', PLANK_TONES[0], dict(material=2, inspect=True)), ('river_bridge_planks_1', PLANK_TONES[1], dict(material=2)), ('river_bridge_side', SIDE_COLOR, {}), ('river_bridge_voussoirs_0', VOUSSOIR_TONES[0], {}), ('river_bridge_voussoirs_1', VOUSSOIR_TONES[1], {}), ('river_bridge_soffit', SOFFIT_COLOR, dict(material=2)), ('river_bridge_abutments', ABUTMENT_COLOR, dict(material=2)), ('river_bridge_rails', CREAM, {}), ('river_bridge_posts', POST_COLOR, {}), ('river_bridge_caps', CREAM, {}), ('river_bridge_tabs', KRAFT, dict(cast=False))]
    for name, color, props in parts:
        world.add(name, fold, color, **props)

def flat_bridge(world, opening):
    "Construye el puente con tableros que giran alrededor de su arista."

    world._group = 'puente'
    for i in range(7):
        x = -2.4 + i * 0.8
        y = 0.18 + 0.45 * sin(pi * i / 6)
        world.add('cube', T(x, y, 2.4) @ R((1 - opening) * (-1 if i % 2 else 1) * 1.2, 'z') @ S(0.84, 0.12, 2.0), (0.8, 0.49, 0.27), material=6)
        for side in (-1, 1):
            world.box((x, y + 0.4, 2.4 + side), (0.055, 0.8, 0.055), CREAM)
            world.box((x, y + 0.8, 2.4 + side), (0.85, 0.05, 0.055), CREAM)

BOATS = ((-4, 0.65, (0.97, 0.4, 0.28)), (6.5, 0.46, (1.0, 0.84, 0.32)))
BOAT_INSIDE = (0.98, 0.96, 0.9)
HULL_L, KEEL, HULL_H, BEAM = 1.0, 0.42, 0.4, 0.36
SAIL_HALF, SAIL_Y0, SAIL_TOP = 0.52, 0.16, 1.02

def _shell(facets, thickness):
    '''Lámina doblada en 3D. facets: (puntos, afuera) con polígonos planos convexos y un vector hacia la cara
    exterior. Devuelve (exterior, interior), cada una (vertices, indices), separadas por el grosor del papel.'''

    faces = ([], []), ([], [])
    for points, outward in facets:
        p = np.asarray(points, np.float32)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n)
        if np.dot(n, outward) < 0:
            n = -n
        for (vertices, indices), sign in zip(faces, (1, -1)):
            k = len(vertices)
            for q in p:
                vertices.append((*(q + sign * n * thickness / 2), *(sign * n), q[0] * 0.5 + 0.5, q[1] + 0.35 * q[2]))
            for i in range(1, len(p) - 1):
                indices.extend((k, k + i, k + i + 1))
        continue
    return tuple(((np.array(v, np.float32), np.array(i, np.uint32)) for v, i in faces))

def boat_meshes():
    '''Barco de papel clásico (largo en x, de -1 a 1; quilla en y = 0): (exterior, interior).'''

    k1, k2 = (-KEEL, 0, 0), (KEEL, 0, 0)
    stern, bow = (-HULL_L, HULL_H, 0), (HULL_L, HULL_H, 0)
    hull = []
    for s in (-1, 1):
        mid = 0, HULL_H, s * BEAM
        out = 0, -0.25, s
        hull += [((k1, k2, mid), out), ((k2, bow, mid), (0.4, -0.2, s)), ((stern, k1, mid), (-0.4, -0.2, s))]
    outside, inside = _shell(hull, 0.014)
    sail = []
    for s in (-1, 1):
        sail.append((((-SAIL_HALF, SAIL_Y0, s * 0.05), (SAIL_HALF, SAIL_Y0, s * 0.05), (0, SAIL_TOP, 0)), (0, 0, s)))
    sail_out, sail_in = _shell(sail, 0.012)
    outside = pg.bake([(outside, np.eye(4)), (sail_out, np.eye(4)), (sail_in, np.eye(4))])
    return outside, inside

def flat_boats(world):
    "Construye barcos planos de aluminio con mástil y vela."

    for z, size in ((-4, 0.65), (6.5, 0.46)):
        world._group = f'barco {z}'
        x = 0.6 * sin(z * 0.31)
        root = T(x, 0.22, z) @ R(0.28)
        for side in (-1, 1):
            world.add('triangle', root @ R(side * 0.7, 'x') @ R(-pi / 2, 'z') @ S(0.45 * size, 1.6 * size, 1), (0.87, 0.92, 0.97), material=4, inspect=True)
        world.box_matrix(root @ T(0, 0.48 * size, 0), (0.045, 1.2 * size, 0.045), (0.4, 0.26, 0.18), material=6)
        world.add('triangle', root @ T(0.27 * size, 0.4 * size, 0.03) @ S(0.3 * size, 0.62 * size, 1), CREAM, material=5)
        continue

def boats(world, t):
    if 'river_boat_outside' not in world.meshes:
        for name, data in zip(('outside', 'inside'), boat_meshes()):
            _mesh(world, f'river_boat_{name}', data)
    for i, (z, size, color) in enumerate(BOATS):
        world._group = f'barco {z}'
        phase = 1.7 * i + z
        x = 0.6 * sin(z * 0.31)
        root = T(x, WATER_Y - 0.09 * size + 0.012 * sin(1.6 * t + phase), z) @ R(-pi / 2 + 0.25 + 0.05 * sin(0.27 * t + phase)) @ R(0.075 * sin(1.25 * t + phase), 'x') @ R(0.035 * sin(0.9 * t + 2 * phase), 'z') @ S(size)
        world.add('river_boat_outside', root, color, inspect=True)
        world.add('river_boat_inside', root, BOAT_INSIDE, cast=False)
        continue

APPROACH, JUMP, GLIDE, JUMP_HEIGHT = 0.8, 0.9, 0.6, 0.62
SPOTS = (0.0, -2.2, 0.5), (0.1, 0.3, pi - 0.4), (-0.1, 4.4, 0.5), (-0.1, -6.7, 0.25)
FISH = dict(body=(0.99, 0.5, 0.12), fins=(0.99, 0.97, 0.92), size=0.42, period=7.0, offset=0.45, spots=(0, 2, 3, 1)), dict(body=(0.18, 0.52, 0.86), fins=(0.99, 0.82, 0.25), size=0.38, period=9.5, offset=4.2, spots=(3, 1, 2, 0)), dict(body=(0.93, 0.36, 0.52), fins=(0.99, 0.74, 0.3), size=0.36, period=11.5, offset=7.7, spots=(1, 3, 0, 2))
INK = (0.1, 0.09, 0.08)
SHADOW = (0.1, 0.4, 0.47)
RIPPLE = (0.74, 0.91, 0.93)
RIPPLE_TIME = 1.0
APPROACH_TIME, JUMP_TIME, GLIDE_TIME = 1.2, 0.9, 0.8
SINK = 0.03
BODY_T = 0.03
FISH_BODY = [(0.47 * cos(a), 0.21 * sin(a) * (0.8 + 0.2 * cos(a))) for a in np.linspace(0, 2 * pi, 30, endpoint=False)]
FISH_TAIL = [(-0.36, 0.05), (-0.74, 0.27), (-0.62, 0.0), (-0.74, -0.27), (-0.36, -0.05)]
FISH_DORSAL = [(0.16, 0.15), (-0.02, 0.33), (-0.17, 0.31), (-0.27, 0.12)]
FISH_BELLY = [(0.02, -0.14), (-0.1, -0.26), (-0.21, -0.24), (-0.24, -0.1)]
FISH_PECTORAL = [(0.17, -0.03), (0.03, -0.12), (-0.03, -0.07), (0.05, -0.005)]
FISH_STRIPES = [(0.2, 0.165), (0.26, 0.155), (0.26, -0.155), (0.2, -0.165)], [(-0.16, 0.144), (-0.09, 0.155), (-0.09, -0.155), (-0.16, -0.144)]
FISH_EYE = (0.32, 0.05, 0.036)

def fish_meshes():
    '''Pez recortado (de perfil en el plano XY, la cabeza hacia +x): cuerpo, aletas y rayas, ojos y silueta.'''

    body = kit.star_sheet(FISH_BODY, BODY_T)
    flat = [(kit.star_sheet(FISH_TAIL, 0.018, (-0.5, 0)), np.eye(4)), (kit.star_sheet(FISH_DORSAL, 0.018), np.eye(4)), (kit.star_sheet(FISH_BELLY, 0.018), np.eye(4))]
    for s in (-1, 1):
        lift = T(0, 0, s * (BODY_T / 2 + 0.004))
        flat.append((kit.star_sheet(FISH_PECTORAL, 0.006), lift @ T(0, 0, s * 0.003)))
        flat += [(kit.star_sheet(stripe, 0.006), lift) for stripe in FISH_STRIPES]
    fins = pg.bake(flat)
    x, y, r = FISH_EYE
    circle = [(r * cos(a), r * sin(a)) for a in np.linspace(0, 2 * pi, 14, endpoint=False)]
    eyes = pg.bake([(kit.sheet(circle, 0.006), T(x, y, s * (BODY_T / 2 + 0.006))) for s in (-1, 1)])
    shadow = pg.bake([(kit.star_sheet(FISH_BODY, 0.004), np.eye(4)), (kit.star_sheet(FISH_TAIL, 0.004, (-0.5, 0)), np.eye(4))])
    return body, fins, eyes, shadow

def _fish_names(world):
    if 'river_fish_body' not in world.meshes:
        for name, data in zip(('body', 'fins', 'eyes', 'shadow'), fish_meshes()):
            _mesh(world, f'river_fish_{name}', data)
        _mesh(world, 'river_ripple', ripple_mesh())

def fish_event(fish, t):
    "Dónde está un pez en el instante t."

    clock = t + fish['offset']
    cycle = floor(clock / fish['period'])
    u = clock - cycle * fish['period']
    sx, sz, heading = SPOTS[fish['spots'][cycle % len(fish['spots'])]]
    sx += float(river_center(sz))
    d = np.array([sin(heading), cos(heading)])
    yaw = atan2(-d[1], d[0])
    takeoff = APPROACH_TIME
    landing = takeoff + JUMP_TIME
    gone = landing + GLIDE_TIME
    def at(distance):
        p = np.array([sx, sz]) + d * distance
        return float(p[0]), float(p[1])

    ripples = []
    for moment, distance in (takeoff, 0.0), (landing, JUMP):
        age = (u - moment) / RIPPLE_TIME
        if 0 <= age < 1:
            x, z = at(distance)
            ripples.append((x, WATER_Y, z, age))
    if u < takeoff:
        s = u / takeoff
        x, z = at(-APPROACH * (1 - s))
        return ('shadow', (x, WATER_Y - SINK * max(0.0, 1 - s / 0.3), z, yaw)), ripples
    if u < landing:
        s = (u - takeoff) / JUMP_TIME
        x, z = at(JUMP * s)
        h = JUMP_HEIGHT * sin(pi * s) - 0.09
        pitch = atan(JUMP_HEIGHT * pi * cos(pi * s) / JUMP)
        return ('jump', (x, WATER_Y + h, z, yaw, pitch)), ripples
    if u < gone:
        s = (u - landing) / GLIDE_TIME
        x, z = at(JUMP + GLIDE * s)
        return ('shadow', (x, WATER_Y - SINK * max(0.0, (s - 0.6) / 0.4), z, yaw)), ripples
    return None, ripples

def fishes(world, t):
    _fish_names(world)
    world._group = 'peces del río'
    for index, fish in enumerate(FISH):
        state, ripples = fish_event(fish, t)
        size = fish['size']
        for x, y, z, age in ripples:
            sink = SINK * max(0.0, (age - 0.7) / 0.3)
            radius = size * (0.45 + 1.5 * age)
            world.add('river_ripple', T(x, y + 0.004 - sink, z) @ S(radius, 1, radius), RIPPLE, cast=False)
        if state is None:
            continue
        kind, data = state
        wiggle = sin(t * 11 + index)
        if kind == 'jump':
            x, y, z, yaw, pitch = data
            root = T(x, y, z) @ R(yaw) @ R(pitch, 'z') @ R(0.12 * wiggle) @ S(size)
            world.add('river_fish_body', root, fish['body'], inspect=True)
            world.add('river_fish_fins', root, fish['fins'])
            world.add('river_fish_eyes', root, INK, cast=False)
            continue
        x, y, z, yaw = data
        root = T(x, y + 0.003, z) @ R(yaw) @ R(0.2 * wiggle) @ R(-pi / 2, 'x') @ S(size)
        world.add('river_fish_shadow', root, SHADOW, cast=False, material=3)
        continue

def animated(world, t):
    '''Lo que se mueve en el río en cada cuadro: barquitos y peces.'''

    boats(world, t)
    fishes(world, t)
