"Protagonista original: recortes de cartulina, anverso/reverso y articulación."
from math import sin, cos, pi, atan2, exp
import numpy as np
from geometria.paper_geometry import cutout
from geometria.math3d import translate as T, rotate as R, scale as S
PAPER_CHARACTER_V2 = True
PAPER = (0.98, 0.93, 0.79)
INK = (0.13, 0.16, 0.18)
SKIN = (0.96, 0.73, 0.47)
COAT = (0.08, 0.44, 0.46)
BACK = (0.08, 0.36, 0.38)
SCARF = (0.86, 0.24, 0.18)

def ellipse(rx, ry, n=40):
    return [(rx * cos(i * 2 * pi / n), ry * sin(i * 2 * pi / n)) for i in range(n)]

def meshes():
    result = _meshes_v1()
    if PAPER_CHARACTER_V2:
        result.update(_meshes_v2())
    return result

def _meshes_v1():
    contours = {'coat': [(-0.31, 0), (0.31, 0), (0.26, 0.58), (0.14, 0.68), (-0.14, 0.68), (-0.26, 0.58)], 'head': ellipse(0.4, 0.39), 'hat': [(-0.34, 0), (0.34, 0), (0.3, 0.53), (0.24, 0.57), (-0.24, 0.57), (-0.3, 0.53)], 'brim': ellipse(0.54, 0.085), 'arm': [(-0.075, 0), (0.075, 0), (0.1, -0.3), (0.065, -0.34), (-0.065, -0.34), (-0.1, -0.3)], 'leg': [(-0.075, 0), (0.075, 0), (0.085, -0.3), (-0.085, -0.3)], 'shoe': ellipse(0.205, 0.11), 'hand': ellipse(0.105, 0.14)}
    result = {}
    for name, contour in contours.items():
        vertices, indices = cutout(contour, 0.038)
        result['char_' + name] = (vertices, indices)
        for side, label in ((1, 'front'), (-1, 'back')):
            faces = indices.reshape(-1, 3)
            keep = np.all(vertices[faces, 5] * side > 0.9, axis=1)
            data = vertices.copy()
            data[:, :2] *= 0.92
            data[:, 2] += side * 0.002
            result['char_' + name + '_' + label] = (data, faces[keep].ravel())
    return result

def advance(state, dt, velocity, position, eye, distance):
    v = np.asarray(velocity, float).copy()
    v[1] = 0
    speed = float(np.linalg.norm(v))
    to_eye = np.asarray(eye, float) - position
    to_eye[1] = 0
    to_eye /= max(np.linalg.norm(to_eye), 1e-09)
    front = getattr(state, 'character_front', True)
    side = getattr(state, 'character_side', 1)
    flip = max(0.0, getattr(state, 'character_flip', 0.0) - dt)
    lean = 0.0
    if speed > 0.15:
        depth = float(v @ to_eye)
        if abs(depth) > 0.4 * speed:
            front = depth > 0
        horizontal = float(v @ np.array([to_eye[2], 0, -to_eye[0]]))
        lean = horizontal / speed
        if abs(horizontal) > 0.45 * speed:
            target = 1 if horizontal > 0 else -1
            if target != side:
                flip = 0.24
                side = target
    target = 0.0 if front else pi
    turn = getattr(state, 'character_turn', 0.0)
    delta = (target - turn + pi) % (2 * pi) - pi
    state.character_turn = turn + delta * (1 - exp(-18 * dt))
    state.character_front = front
    state.character_side = side
    state.character_flip = flip
    state.character_phase = float(distance) * 2 * pi / 1.35
    goal = 0.55 * side + 0.45 * lean
    previous = getattr(state, 'character_lean', 0.55 * side)
    state.character_lean = previous + (goal - previous) * (1 - exp(-7 * dt))

def draw(world, p, eye, walk, t, state=None):
    (_draw_v2 if PAPER_CHARACTER_V2 else _draw_v1)(world, p, eye, walk, t, state)

def _draw_v1(world, p, eye, walk, t, state=None):
    phase = getattr(state, 'character_phase', t * 12)
    turn = getattr(state, 'character_turn', 0.0)
    flip = getattr(state, 'character_flip', 0.0)
    if flip:
        turn += 0.49 * pi * sin(pi * (1 - flip / 0.24))
    yaw = atan2(eye[0] - p[0], eye[2] - p[2]) + turn
    root = T(*p) @ R(yaw) @ T(0, -0.06 + 0.025 * abs(sin(phase)) * walk, 0) @ R(0.035 * sin(phase) * walk, 'z')

    def part(name, model, front, back=None):
        world.add('char_' + name, model, PAPER, material=1)
        world.add('char_' + name + '_front', model, front, material=1)
        world.add('char_' + name + '_back', model, back if back is not None else front, material=1)

    def mark(model, size, color):
        world.box_matrix(model, size, color, material=1)
    for side in (-1, 1):
        leg = root @ T(side * 0.16, 0.5, 0) @ R(side * 0.32 * sin(phase) * walk, 'z')
        part('leg', leg, (0.62, 0.43, 0.25))
        part('shoe', leg @ T(side * 0.025, -0.38, 0.015), INK, (0.19, 0.19, 0.17))
        arm = root @ T(side * 0.29, 1.04, -0.015) @ R(-side * 0.23 * sin(phase) * walk, 'z')
        part('arm', arm, COAT, BACK)
        part('hand', arm @ T(side * 0.025, -0.37, 0), PAPER)
    part('coat', root @ T(0, 0.42, 0.018), COAT, BACK)
    part('head', root @ T(0, 1.47, 0.015), SKIN, (0.3, 0.2, 0.14))
    for side in (-1, 1):
        world.disk(root @ T(side * 0.13, 1.49, 0.044), 0.027, 0.046, INK, material=1)
        world.disk(root @ T(side * 0.245, 1.38, 0.043), 0.052, 0.024, (0.91, 0.48, 0.34), material=1)
        world.disk(root @ T(side * 0.335, 1.42, -0.045), 0.04, 0.065, SKIN, material=1)
    for x in (-0.17, 0, 0.17):
        mark(root @ T(x, 1.51, -0.014) @ R(-0.17, 'z'), (0.015, 0.25, 0.008), (0.43, 0.29, 0.19))
    mark(root @ T(0, 1.33, 0.045), (0.13, 0.015, 0.008), INK)
    world.add('triangle', root @ T(0.025, 1.41, 0.045) @ R(-pi / 2, 'z') @ S(0.025, 0.035, 0.15), (0.8, 0.44, 0.24), material=1)
    mark(root @ T(0, 0.72, -0.008), (0.014, 0.38, 0.012), (0.37, 0.62, 0.57))
    for side in (-1, 1):
        mark(root @ T(side * 0.15, 0.56, -0.01) @ R(-side * 0.18, 'z'), (0.012, 0.14, 0.012), (0.3, 0.53, 0.47))
    for y in (0.67, 0.84):
        world.disk(root @ T(0, y, 0.047), 0.025, 0.025, (0.95, 0.73, 0.29), material=1)
    mark(root @ T(0, 1.105, 0), (0.59, 0.13, 0.095), SCARF)
    world.add('triangle', root @ T(-0.26, 1.09, 0.055) @ R(-1.9 - 0.08 * sin(phase) * walk, 'z') @ S(0.1, 0.23, 0.8), SCARF, material=1)
    world.disk(root @ T(0.17, 1.07, -0.062), 0.085, 0.065, (0.72, 0.18, 0.15), material=1)
    mark(root @ T(0.2, 0.96, -0.067) @ R(-0.22, 'z'), (0.09, 0.2, 0.018), SCARF)
    hat = root @ T(0, 1.79, 0.02) @ R(-0.025 * sin(phase) * walk, 'z')
    part('hat', hat, INK, (0.16, 0.18, 0.19))
    part('brim', hat @ T(0, 0.01, 0.012), INK)
    mark(hat @ T(0, 0.105, 0), (0.62, 0.11, 0.09), SCARF)
    mark(hat @ T(-0.22, 0.36, 0.045) @ R(0.07, 'z'), (0.027, 0.21, 0.008), (0.36, 0.39, 0.38))
    mark(hat @ T(0.22, 0.36, -0.045) @ R(-0.07, 'z'), (0.018, 0.2, 0.008), (0.29, 0.32, 0.31))
CORE = (0.95, 0.88, 0.72)
DARK = (0.05, 0.31, 0.33)
GOLD = (0.95, 0.73, 0.29)
HAIR = (0.3, 0.2, 0.14)
CHEEK = (0.91, 0.48, 0.34)
WHITE = (0.99, 0.98, 0.94)
SHEEN = (0.36, 0.39, 0.38)
TROUSER = (0.62, 0.43, 0.25)
BOOT = (0.17, 0.14, 0.13)
SOLE = (0.93, 0.85, 0.68)
HIP, SHOULDER, NECK, HEAD, HAT = ((0.15, 0.5), (0.3, 1.03), (-0.14, 1.06), 1.47, 1.79)
ARM_Z = 0.17
PARTS = {'body': (('coat', COAT), ('back', BACK), ('core', CORE), ('dark', DARK), ('gold', GOLD), ('scarf', SCARF)), 'head': (('skin', SKIN), ('core', CORE), ('hair', HAIR), ('ink', INK), ('white', WHITE), ('cheek', CHEEK)), 'hat': (('ink', INK), ('core', CORE), ('scarf', SCARF), ('gold', GOLD), ('sheen', SHEEN)), 'tail': (('scarf', SCARF), ('core', CORE)), 'arm': (('coat', COAT), ('dark', DARK), ('paper', PAPER), ('gold', GOLD)), 'leg': (('trouser', TROUSER), ('boot', BOOT), ('sole', SOLE))}

def _ring(cx, cy, rx, ry, n=28, a0=0.0, a1=2 * pi, closed=True):
    count = n if closed else n + 1
    return [(cx + rx * cos(a0 + (a1 - a0) * k / n), cy + ry * sin(a0 + (a1 - a0) * k / n)) for k in range(count)]

def _rect(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

def _arc_band(cx, cy, r, a0, a1, width, n=10):
    """Trazo curvo (ceja, sonrisa): banda entre dos arcos concéntricos."""
    outer = _ring(cx, cy, r + width / 2, r + width / 2, n, a0, a1, False)
    inner = _ring(cx, cy, r - width / 2, r - width / 2, n, a0, a1, False)
    return outer + inner[::-1]

def _flip(points):
    return [(-x, y) for x, y in points]

def _scallops(x0, x1, y, count, depth, steps=6):
    """Borde festoneado de x0 a x1 a la altura y, con las ondas hacia abajo."""
    width = (x1 - x0) / count
    points = []
    for k in range(count):
        cx = x0 + (k + 0.5) * width
        arc = [(cx - width / 2 * cos(a), y - depth * sin(a)) for a in np.linspace(0, pi, steps)]
        points += arc if not points else arc[1:]
    return points

def _meshes_v2():
    import geometria.paper_kit as kit
    from geometria.paper_geometry import bake

    def piece(points, z, thick, m=None):
        return (kit.silhouette(points, thick), T(0, 0, z) @ (np.eye(4, dtype=np.float32) if m is None else m))

    def wrap(x, y0, y1, depth, thick):
        """Tira lateral que dobla de la cara a la espalda (bufanda, cinta del sombrero)."""
        return (kit.silhouette(_rect(-depth, depth, y0, y1), thick), T(x, 0, 0) @ R(pi / 2))
    pieces = {}

    def put(part, color, *items):
        pieces.setdefault((part, color), []).extend(items)
    coat = [(-0.31, 0.42), (0.31, 0.42), (0.285, 0.7), (0.262, 0.97), (0.225, 1.05), (0.14, 1.1), (-0.14, 1.1), (-0.225, 1.05), (-0.262, 0.97), (-0.285, 0.7)]
    put('body', 'coat', piece(coat, 0.038, 0.036))
    put('body', 'back', piece(coat, -0.038, 0.036))
    lining = _scallops(-0.295, 0.295, 0.445, 7, 0.075) + [(0.25, 0.97), (0.13, 1.08), (-0.13, 1.08), (-0.25, 0.97)]
    put('body', 'core', piece(lining, 0.0, 0.04))
    put('body', 'core', piece([(-0.085, 1.09), (0, 0.8), (0.085, 1.09)], 0.0625, 0.011))
    lapel = [(0.005, 0.79), (0.15, 0.94), (0.122, 0.972), (0.172, 1.03), (0.1, 1.1), (0.058, 1.1)]
    flap = [(-0.075, 0.03), (0.075, 0.03), (0.075, -0.005), (0, -0.035), (-0.075, -0.005)]
    for s in (-1, 1):
        put('body', 'dark', piece(lapel if s > 0 else _flip(lapel), 0.065, 0.016))
        put('body', 'dark', piece([(x + s * 0.17, y + 0.6) for x, y in flap], 0.065, 0.016))
        put('body', 'dark', piece(_rect(-0.006, 0.006, 0.0, 0.15), -0.065, 0.016, T(s * 0.15, 0.5, 0) @ R(s * 0.18, 'z')))
    put('body', 'dark', piece(_rect(-0.2, -0.1, 0.853, 0.877), 0.065, 0.016))
    hem = kit.scalloped_strip(0.635, 0.06, 6, 0.045, 0.016)
    put('body', 'dark', (hem, T(0, 0.45, 0.065)), (hem, T(0, 0.45, -0.065)))
    put('body', 'dark', piece(_rect(-0.18, 0.18, 0.77, 0.83), -0.065, 0.016), piece(_rect(-0.009, 0.009, 0.45, 0.7), -0.065, 0.016))
    put('body', 'scarf', piece([(-0.19, 0.872), (-0.12, 0.872), (-0.168, 0.925)], 0.062, 0.01))
    for y in (0.71, 0.58):
        put('body', 'gold', piece(_ring(0, y, 0.034, 0.034, 18), 0.071, 0.03), piece(_ring(0, y, 0.022, 0.022, 14), 0.09, 0.008))
    for s in (-1, 1):
        put('body', 'gold', piece(_ring(s * 0.14, 0.8, 0.03, 0.03, 16), -0.085, 0.025), piece(_ring(s * 0.14, 0.8, 0.019, 0.019, 12), -0.1, 0.006))
    xs = np.linspace(-0.28, 0.28, 9)
    band = [(x, 1.17 - 0.02 * (1 - (x / 0.28) ** 2)) for x in xs[::-1]] + [(x, 1.05 - 0.02 * (1 - (x / 0.28) ** 2)) for x in xs]
    put('body', 'scarf', piece(band, 0.095, 0.034), piece(band, -0.095, 0.034), wrap(-0.272, 1.05, 1.17, 0.112, 0.03), wrap(0.272, 1.05, 1.17, 0.112, 0.03))
    put('body', 'scarf', piece(_ring(NECK[0], NECK[1], 0.078, 0.066, 20), 0.1275, 0.035))
    put('head', 'skin', piece(ellipse(0.4, 0.39), 0.037, 0.034), piece(ellipse(0.4, 0.39), -0.037, 0.034))
    put('head', 'core', piece(ellipse(0.375, 0.365), 0.0, 0.04))
    hair = _ring(0, 0, 0.39, 0.38, 22, -0.33, pi + 0.33, False) + _scallops(-0.37, 0.37, -0.125, 5, 0.07)[1:-1]
    put('head', 'hair', piece(hair, -0.066, 0.022))
    for s in (-1, 1):
        put('head', 'ink', piece(_ring(s * 0.13, 0.02, 0.03, 0.048, 20), 0.06, 0.01))
        put('head', 'ink', piece(_arc_band(s * 0.13, 0.05, 0.075, pi / 2 - 0.55 + s * 0.08, pi / 2 + 0.55 + s * 0.08, 0.014), 0.06, 0.01))
        put('head', 'white', piece(_ring(s * 0.13 - 0.01, 0.042, 0.012, 0.014, 12), 0.0675, 0.005), piece(_ring(s * 0.13 + 0.009, 0.0, 0.006, 0.006, 10), 0.0675, 0.005))
        put('head', 'cheek', piece(_ring(s * 0.245, -0.085, 0.058, 0.032, 22), 0.06, 0.008))
    put('head', 'ink', piece(_arc_band(0, -0.055, 0.08, 1.5 * pi - 0.55, 1.5 * pi + 0.55, 0.016), 0.06, 0.01))
    put('head', 'cheek', piece([(-0.01, -0.03), (-0.01, -0.088), (0.052, -0.06)], 0.06, 0.008))
    crown = [(-0.33, 0), (0.33, 0), (0.295, 0.3), (0.305, 0.52), (0.25, 0.57), (-0.25, 0.57), (-0.305, 0.52), (-0.295, 0.3)]
    put('hat', 'ink', piece(crown, 0.07, 0.03), piece(crown, -0.07, 0.03))
    put('hat', 'core', piece([(-0.31, 0.01), (0.31, 0.01), (0.278, 0.3), (0.285, 0.5), (0.235, 0.55), (-0.235, 0.55), (-0.285, 0.5), (-0.278, 0.3)], 0.0, 0.11))
    brim = _ring(0, 0.01, 0.54, 0.085, 40)
    put('hat', 'ink', piece(brim, 0.107, 0.02), piece(brim, -0.107, 0.02))
    put('hat', 'ink', (kit.silhouette(ellipse(0.52, 0.1), 0.02), T(0, 0.01, 0) @ R(-pi / 2, 'x')))
    put('hat', 'scarf', piece(_rect(-0.327, 0.327, 0.07, 0.19), 0.091, 0.01), piece(_rect(-0.327, 0.327, 0.07, 0.19), -0.091, 0.01), wrap(-0.322, 0.07, 0.19, 0.096, 0.012), wrap(0.322, 0.07, 0.19, 0.096, 0.012))
    for x0, x1, y0, y1 in ((0.13, 0.22, 0.095, 0.11), (0.13, 0.22, 0.17, 0.185), (0.13, 0.145, 0.095, 0.185), (0.205, 0.22, 0.095, 0.185), (0.17, 0.18, 0.11, 0.17)):
        put('hat', 'gold', piece(_rect(x0, x1, y0, y1), 0.108, 0.012))
    t = np.linspace(0, 1, 13)
    spine = np.array([(1 - u) ** 2 * np.array([0.175, 0.1]) + 2 * (1 - u) * u * np.array([0.29, 0.28]) + u * u * np.array([0.4, 0.52]) for u in t])
    tangent = np.gradient(spine, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    width = 0.05 * np.sin(pi * np.clip(t, 0.04, 0.96)) ** 0.6
    notch = np.where(np.isin(np.arange(13), (5, 8)), 0.45, 1.0)
    left = spine + normal * (width * notch)[:, None]
    right = spine - normal * (width * notch[::-1])[:, None]
    put('hat', 'core', piece([tuple(p) for p in right] + [tuple(p) for p in left[::-1]], 0.099, 0.006))
    put('hat', 'ink', piece([tuple(p + n * 0.005) for p, n in zip(spine[2:], normal[2:])] + [tuple(p - n * 0.005) for p, n in zip(spine[2:][::-1], normal[2:][::-1])], 0.1035, 0.003))
    put('hat', 'sheen', piece(_rect(-0.014, 0.014, 0, 0.26), 0.0875, 0.005, T(-0.22, 0.23, 0) @ R(0.07, 'z')), piece(_rect(-0.01, 0.01, 0, 0.25), -0.0875, 0.005, T(0.22, 0.23, 0) @ R(-0.07, 'z')))
    for k, (length, z) in enumerate(((0.34, 0.136), (0.26, 0.119))):
        w0, w1 = (0.045, 0.055)
        outline = [(-w0, 0), (w0, 0), (w1, -length)]
        for j in range(4):
            xa = w1 - 2 * w1 * j / 4
            xb = w1 - 2 * w1 * (j + 1) / 4
            outline += [((xa + xb) / 2, -length - 0.035), (xb, -length)]
        put(f'tail{k}', 'scarf', piece(outline, z, 0.012))
        for y in (length - 0.1, length - 0.065):
            put(f'tail{k}', 'core', piece(_rect(-0.056, 0.056, -y - 0.007, -y + 0.007), z + 0.008, 0.004))
    for s in (-1, 1):
        sleeve = _ring(0, 0, 0.075, 0.055, 10, 0, pi, False) + [(-0.09, -0.27), (0.09, -0.27)]
        put(f'arm{s}', 'coat', piece(sleeve, 0.0, 0.04))
        put(f'arm{s}', 'dark', piece(kit.rounded_outline(_rect(-0.102, 0.102, -0.305, -0.245), 0.018, 4), 0.0, 0.056))
        center = np.array((0.0, -0.378))
        angles = np.linspace(0, 2 * pi, 40, endpoint=False)
        thumb = pi / 2 + s * 1.05
        radius = 1 / np.sqrt((np.cos(angles) / 0.072) ** 2 + (np.sin(angles) / 0.088) ** 2)
        gap = (angles - thumb + pi) % (2 * pi) - pi
        radius += 0.045 * np.exp(-(gap / 0.28) ** 2) - 0.012 * np.exp(-((gap - s * 0.42) / 0.12) ** 2)
        mitten = [tuple(center + r * np.array((cos(a), sin(a)))) for a, r in zip(angles, radius)]
        put(f'arm{s}', 'paper', (kit.star_sheet(mitten, 0.034, center=center), np.eye(4, dtype=np.float32)))
        for z in (0.026, -0.026):
            put(f'arm{s}', 'gold', piece(_ring(0, 0, 0.024, 0.024, 14), z, 0.012), piece(_ring(0, 0, 0.012, 0.012, 10), z * 1.27, 0.004))
        continue
    for s in (-1, 1):
        f = (lambda pts: pts) if s > 0 else _flip
        put(f'leg{s}', 'trouser', piece([(-0.075, 0), (0.075, 0), (0.08, -0.3), (-0.08, -0.3)], 0.0, 0.03))
        boot = kit.rounded_outline([(-0.078, -0.21), (0.078, -0.21), (0.088, -0.32), (0.17, -0.338), (0.235, -0.37), (0.262, -0.41), (0.25, -0.44), (-0.1, -0.44), (-0.112, -0.39), (-0.092, -0.32)], 0.035, 4)
        put(f'leg{s}', 'boot', piece(f([tuple(p) for p in boot]), 0.0, 0.046))
        put(f'leg{s}', 'sole', piece(f([tuple(p) for p in kit.rounded_outline(_rect(-0.125, 0.27, -0.49, -0.435), 0.024, 4)]), 0.0, 0.062))
        for y in (-0.245, -0.28, -0.315):
            put(f'leg{s}', 'sole', piece(f(_rect(-0.045, 0.045, y - 0.0065, y + 0.0065)), 0.0265, 0.007))
        continue
    return {f'char2_{part}_{color}': bake(items) for (part, color), items in pieces.items()}

def _part(world, part, model, kind=None):
    for color_name, color in PARTS[kind or part]:
        name = f'char2_{part}_{color_name}'
        if name in world.meshes:
            world.add(name, model, color, material=1)

def _draw_v2(world, p, eye, walk, t, state=None):
    phase = getattr(state, 'character_phase', t * 12)
    turn = getattr(state, 'character_turn', 0.0)
    flip = getattr(state, 'character_flip', 0.0)
    if flip:
        turn += 0.49 * pi * sin(pi * (1 - flip / 0.24))
    lean = 0.34 * getattr(state, 'character_lean', 0.0)
    yaw = atan2(eye[0] - p[0], eye[2] - p[2]) + turn + lean * cos(turn)
    face = 1.0 if cos(turn) >= 0 else -1.0
    breath = sin(t * 2.4) * (1 - walk)
    step = sin(phase)
    bob = 0.032 * abs(step) * walk
    root = T(*p) @ R(yaw) @ T(0, -0.06 + bob, 0) @ R(-0.045 * step * walk, 'z')
    body = root @ T(0, 0.42, 0) @ S(1, 1 + 0.012 * breath, 1) @ T(0, -0.42, 0)
    _part(world, 'body', body)
    for s in (-1, 1):
        lift = max(0.0, -s * step) * walk
        leg = root @ T(s * HIP[0], HIP[1] + 0.05 * lift, 0) @ R(s * (0.16 * lift - 0.03 * walk), 'z')
        _part(world, f'leg{s}', leg, 'leg')
        forward = s * step * walk
        swing = -0.18 * sin(phase - 0.5) * walk + s * (0.13 + 0.015 * breath)
        pitch = -face * float(np.clip(0.26 * forward, -0.1, 0.26))
        arm = root @ T(s * SHOULDER[0], SHOULDER[1] + 0.006 * breath, face * ARM_Z) @ R(swing, 'z') @ R(pitch, 'x')
        _part(world, f'arm{s}', arm, 'arm')
        continue
    head = root @ T(0, HEAD + 0.01 * breath + 0.012 * sin(2 * phase - 1.0) * walk, 0) @ R(0.03 * sin(phase - 0.6) * walk + 0.012 * sin(t * 0.9) * (1 - walk), 'z')
    _part(world, 'head', head)
    hat = head @ T(0, HAT - HEAD + 0.012 * max(0.0, sin(2 * phase - 1.6)) * walk, 0) @ R(-0.035 * sin(phase - 1.1) * walk, 'z')
    _part(world, 'hat', hat)
    for k, (base, amount, delay) in enumerate(((0.1, 0.16, 1.2), (-0.3, 0.2, 1.6))):
        angle = base + amount * sin(phase - delay) * walk + 0.04 * sin(t * 1.7 + k) * (1 - walk)
        _part(world, f'tail{k}', body @ T(NECK[0], NECK[1], 0) @ R(angle, 'z'), 'tail')
