"Construye y anima las alas articuladas de las mariposas de papel."

from math import (atan2, cos, pi, sin)
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import translate as T
from escenario.naturaleza.paper_flowers import (join, mirrored, tube)
from geometria.paper_geometry import bake
from escenario.edificios.paper_house import _mesh
COUNT = 3
SPEED, SPACING = 0.045, 0.33
FLAP_MID, FLAP_AMP, FLAP_RATE = 0.74, 0.55, 6.0
THETA0 = 0.35
WING_COLORS = ((1.0, 0.7, 0.22), (0.89, 0.3, 0.22), (0.12, 0.58, 0.57))
PATTERN_COLORS = ((0.29, 0.16, 0.08), (0.33, 0.1, 0.17), (0.06, 0.21, 0.3))
DOTS = (0.98, 0.95, 0.86)
BODY = (0.21, 0.15, 0.11)
WING_T, PATTERN_T, DOT_T = 0.012, 0.006, 0.005

def path(i):
    '''Puntos de control de la curva de vuelo de la mariposa i (los mismos de antes).'''

    h = 4.6 + i * 1.05
    return (6.2, h, 1.5), (8.0, h, -0.5), (15.0, h, 6.0), (6.2, h, 1.5)

def _cubic(points, u):
    '''Punto y tangente de la Bézier cúbica (igual que math3d.bezier, sin crear arreglos).'''

    (ax, ay, az), (bx, by, bz), (cx, cy, cz), (dx, dy, dz) = points
    w = 1 - u
    k0, k1, k2, k3 = w * w * w, 3 * w * w * u, 3 * w * u * u, u * u * u
    point = k0 * ax + k1 * bx + k2 * cx + k3 * dx, k0 * ay + k1 * by + k2 * cy + k3 * dy, k0 * az + k1 * bz + k2 * cz + k3 * dz
    j0, j1, j2 = 3 * w * w, 6 * w * u, 3 * u * u
    tangent = j0 * (bx - ax) + j1 * (cx - bx) + j2 * (dx - cx), j0 * (bz - az) + j1 * (cz - bz) + j2 * (dz - cz)
    return point, tangent

def flight(i, t):
    '''Posición, rumbo (giro en y), alabeo y ángulo de las alas de la mariposa i en el tiempo t.'''

    u = (t * SPEED + i * SPACING) % 1
    points = path(i)
    position, (tx, tz) = _cubic(points, u)
    yaw = atan2(tx, tz)
    (_, (ax, az)), (_, (bx, bz)) = _cubic(points, (u - 0.01) % 1), _cubic(points, (u + 0.01) % 1)
    turn = (atan2(bx, bz) - atan2(ax, az) + pi) % (2 * pi) - pi
    bank = max(-0.35, min(0.35, -0.6 * turn / 0.02 * SPEED))
    flap = FLAP_MID + FLAP_AMP * sin(t * FLAP_RATE + i)
    return position, yaw, bank, flap

def frame(position, yaw, bank, pitch):
    """T(posición) @ R(yaw, 'y') @ R(bank, 'z') @ R(pitch, 'x') en una sola matriz."""

    cy, sy, cb, sb, cp, sp = cos(yaw), sin(yaw), cos(bank), sin(bank), cos(pitch), sin(pitch)
    right = cy * cb, sb, -sy * cb
    up = -cy * sb * cp + sy * sp, cb * cp, sy * sb * cp + cy * sp
    forward = cy * sb * sp + sy * cp, -cb * sp, -sy * sb * sp + cy * cp
    x, y, z = position
    return np.array([[right[0], up[0], forward[0], x], [right[1], up[1], forward[1], y], [right[2], up[2], forward[2], z], [0.0, 0.0, 0.0, 1.0]], np.float32)

def flap_scale(theta):
    '''Escala diagonal que abre o cierra el pliegue: alas de la pose THETA0 a la pose theta.'''

    return cos(theta) / cos(THETA0), sin(theta) / sin(THETA0)

def _smooth(points, steps=5):
    '''Contorno cerrado suavizado (Catmull-Rom) a partir de puntos de control.'''

    p = np.asarray(points, np.float64)
    out = []
    for k in range(len(p)):
        p0, p1, p2, p3 = p[k - 1], p[k], p[(k + 1) % len(p)], p[(k + 2) % len(p)]
        for s in np.linspace(0, 1, steps, endpoint=False):
            out.append(0.5 * (2 * p1 + (p2 - p0) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s + (3 * p1 - p0 - 3 * p2 + p3) * s ** 3))
    return np.array(out)

WING = ((0.17, 0.0), (0.25, 0.24), (0.34, 0.5), (0.41, 0.73), (0.37, 0.87), (0.24, 0.88), (0.1, 0.8), (0.01, 0.66), (-0.04, 0.53), (-0.15, 0.59), (-0.31, 0.57), (-0.43, 0.45), (-0.48, 0.3), (-0.43, 0.14), (-0.31, 0.04), (-0.2, 0.0), (0.0, -0.005))
BORDER = (3, 12)

def wing_outline():
    outline = _smooth(WING)
    outline[:, 1] = np.maximum(outline[:, 1], 0.0)
    return kit.ccw(outline)

def _band(outline, start, end, width):
    '''Borde oscuro: franja entre el contorno y una línea interior festoneada, del punto start al end.'''

    pts = np.asarray(outline, np.float64)
    seg = pts[start:end + 1]
    tangent = np.gradient(seg, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    inward = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    s = np.linspace(0, 1, len(seg))
    depth = width * np.sin(pi * s) ** 0.35 * (1 + 0.3 * np.cos(2 * pi * 7 * s))
    inner = seg + inward * depth[:, None]
    return np.vstack((seg, inner[::-1]))

def _disk(cx, cy, r, n=14):
    return [(cx + r * cos(a), cy + r * sin(a)) for a in np.linspace(0, 2 * pi, n, endpoint=False)]

def _both_sides(pieces, base, thickness):
    '''Piezas planas pegadas a ambas caras del ala, apenas separadas de su superficie.'''

    lift = WING_T / 2 + thickness / 2 + base
    return bake([(m, T(0, 0, side * lift)) for m in pieces for side in (1, -1)])

def _wing_frame():
    '''Ala derecha en la pose de referencia: x de la hoja -> adelante (+z), y -> afuera y arriba a THETA0.'''

    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = (0.0, 0.0, 1.0)
    m[:3, 1] = cos(THETA0), sin(THETA0), 0.0
    m[:3, 2] = -sin(THETA0), cos(THETA0), 0.0
    return m

def _pair(mesh):
    right = bake([(mesh, _wing_frame())])
    return join(right, mirrored(right, 0))

def wing_meshes():
    '''Mallas (alas, dibujo oscuro, lunares claros) de las dos alas en la pose de referencia.'''

    outline = np.asarray(wing_outline(), np.float64)
    wings = kit.silhouette(outline, WING_T)
    marks = [int(np.argmin(np.linalg.norm(outline - WING[k], axis=1))) for k in BORDER]
    start, end = min(marks), max(marks)
    band = kit.silhouette(_band(outline, start, end, 0.1), PATTERN_T)
    pattern = [band]
    for (x0, y0), (x1, y1) in (((0.08, 0.06), (0.27, 0.66)), ((-0.02, 0.06), (0.05, 0.6)), ((-0.12, 0.05), (-0.3, 0.45))):
        d = np.array([x1 - x0, y1 - y0])
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        pattern.append(kit.sheet([tuple(np.array((x0, y0)) - n * 0.012), tuple(np.array((x0, y0)) + n * 0.012), tuple(np.array((x1, y1)) + n * 0.005), tuple(np.array((x1, y1)) - n * 0.005)], PATTERN_T))
        continue
    pattern.append(kit.sheet(_disk(0.2, 0.52, 0.065), PATTERN_T))
    pattern.append(kit.sheet(_disk(-0.3, 0.36, 0.075), PATTERN_T))
    inner = _band(outline, start, end, 0.1)
    edge, back = inner[:end - start + 1], inner[end - start + 1:][::-1]
    dots = [kit.sheet(_disk(-0.3, 0.36, 0.032, 10), DOT_T)]
    for s in np.linspace(0.1, 0.9, 8):
        k = int(round(s * (len(edge) - 1)))
        cx, cy = (edge[k] + back[k]) / 2
        dots.append(kit.sheet(_disk(cx, cy, 0.022, 8), DOT_T))
    return _pair(wings), _pair(_both_sides(pattern, 0.0005, PATTERN_T)), _pair(_both_sides(dots, PATTERN_T + 0.001, DOT_T))

def body_mesh():
    '''Cuerpo de papel enrollado (abdomen anillado, tórax y cabeza) con dos antenas de punta enroscada.'''

    z = np.linspace(-0.44, 0.2, 40)
    radius = np.interp(z, (-0.44, -0.32, -0.08, -0.02, 0.1, 0.125, 0.15, 0.2), (0.012, 0.03, 0.042, 0.052, 0.05, 0.03, 0.04, 0.012))
    rings = np.where(z < -0.05, 1 - 0.14 * np.abs(np.sin((z + 0.44) * pi / 0.065)), 1.0)
    body = tube(np.column_stack((np.zeros_like(z), np.full_like(z, 0.05), z)), radius * rings, 10)
    parts = [body]
    for side in (-1, 1):
        u = np.linspace(0, 1, 16)[:, None]
        a, b, c = np.array((side * 0.02, 0.08, 0.17)), np.array((side * 0.05, 0.2, 0.27)), np.array((side * 0.13, 0.27, 0.4))
        stalk = (1 - u) ** 2 * a + 2 * (1 - u) * u * b + u * u * c
        curl = [c + np.array((side * 0.028 * (1 - cos(w)), 0.028 * sin(w) * 0.9, 0.028 * sin(w))) for w in np.linspace(0, 1.7 * pi, 12)[1:]]
        parts.append(tube(np.vstack((stalk, curl)), 0.007, 5))
        continue
    return join(*parts)

def meshes(world):
    names = dict(wings='butterfly_wings', pattern='butterfly_pattern', dots='butterfly_dots', body='butterfly_body')
    if names['wings'] not in world.meshes:
        for key, data in zip(('wings', 'pattern', 'dots'), wing_meshes()):
            _mesh(world, names[key], data)
        _mesh(world, names['body'], body_mesh())
    return names

def build(world, t):
    '''Mariposas animadas (reemplaza a las de PaperWorld.objects).'''

    names = meshes(world)
    for i in range(COUNT):
        world._group = f'mariposa {i}'
        position, yaw, bank, flap = flight(i, t)
        body = frame(position, yaw, bank, 0.1 * sin(t * FLAP_RATE + i + 0.6))
        wings = body.copy()
        sx, sy = flap_scale(flap)
        wings[:3, 0] *= sx
        wings[:3, 1] *= sy
        world.add(names['wings'], wings, WING_COLORS[i])
        world.add(names['pattern'], wings, PATTERN_COLORS[i])
        world.add(names['dots'], wings, DOTS, cast=False)
        world.add(names['body'], body, BODY)
        continue
