"Rehilete de papel : el molino del pueblo es ahora un molinete de juguete gigante."
from functools import lru_cache
from math import cos, pi, sin
import numpy as np
import escenario.objetos.windmill as windmill
from geometria.math3d import rotate as R, scale as S, translate as T
RADIUS = 1.3
CUT = 0.34
CURL = 0.26
STACK = 0.026
PAPER_T = 0.022
SPEED = 0.9
STICK_R = 0.065
STICK_TOP = 0.24
GAP = 0.13
BEAD_R = 0.075
PIN_R = 0.016
HEAD_R = 0.085
FOOT_DEPTH = 2.5
PAPERS = (((0.91, 0.33, 0.26), (1.0, 0.77, 0.31)), ((0.13, 0.58, 0.6), (0.98, 0.93, 0.8)))
WOOD = (0.84, 0.66, 0.44)
PIN = (0.8, 0.82, 0.86)
HEAD = (0.93, 0.24, 0.2)
NW, NT = (18, 12)

def paper_z():
    """z del plano del papel (su centro): delante del palito, separado por la cuenta."""
    return windmill.POST_Z + STICK_R + GAP + PAPER_T / 2

def foot_y():
    "Sitúa el pie del palito 2,5 unidades bajo el eje del rotor."
    return windmill.ROTOR_Y - FOOT_DEPTH

def head_z():
    """Centro de la cabeza del alfiler, sobre las cuatro esquinas apiladas (z del mundo)."""
    return paper_z() + CURL + 3 * STACK + PAPER_T / 2 + HEAD_R * 0.8

def _arc(a, b, length, bow, ts):
    """Puntos (len(ts) x 3) de un arco de circunferencia de `a` a `b` de largo `length`, abombado hacia el lado de
    `bow`, en las fracciones `ts` de su largo. Si el largo no supera la cuerda, es la recta a-b."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    ts = np.asarray(ts, np.float64)
    chord = b - a
    c = float(np.linalg.norm(chord))
    if c < 1e-09 or length <= c * 1.00001:
        return a + ts[:, None] * chord
    e = chord / c
    n = np.asarray(bow, np.float64) - np.asarray(bow, np.float64) @ e * e
    n /= np.linalg.norm(n)
    ratio = c / length
    lo, hi = (1e-06, 2 * pi - 1e-06)
    for _ in range(60):
        mid = (lo + hi) / 2
        if sin(mid / 2) / (mid / 2) > ratio:
            lo = mid
        else:
            hi = mid
    phi = (lo + hi) / 2
    r = length / phi
    center = (a + b) / 2 - n * r * cos(phi / 2)
    angles = phi / 2 - phi * ts
    return center + r * (np.cos(angles)[:, None] * n - np.sin(angles)[:, None] * e)

def blade_surface(k):
    "Superficie media del aspa k en el marco del rotor (centro del papel en el origen, frente hacia +z)."
    angle = pi / 4 + k * pi / 2
    d_f = np.array([cos(angle), sin(angle), 0.0])
    d_k = np.array([cos(angle + pi / 2), sin(angle + pi / 2), 0.0])
    f, corner = (RADIUS * d_f, RADIUS * d_k)
    tip = np.array([0.0, 0.0, CURL + k * STACK])
    ws = np.concatenate((np.linspace(0, CUT, 4), np.linspace(CUT, 1, NW - 2)[1:]))
    ts = np.linspace(0, 1, NT + 1)
    edge_ts = (ws[ws > CUT] - CUT) / (1 - CUT)
    curled = _arc(CUT * corner, tip, (1 - CUT) * RADIUS, d_k * 0.8 + np.array([0, 0, 0.6]), edge_ts)
    points = np.zeros((len(ws), len(ts), 3))
    flat = np.zeros((len(ws), len(ts), 2))
    m = 0
    for i, w in enumerate(ws):
        edge = w * corner
        if w > CUT:
            target = curled[m]
            m += 1
        else:
            target = edge
        length = float(np.linalg.norm(edge - f))
        chord = target - f
        side = d_k - d_k @ chord / (chord @ chord) * chord
        points[i] = _arc(f, target, length, side / np.linalg.norm(side) + np.array([0, 0, 0.6]), ts)
        flat[i] = (f + ts[:, None] * (edge - f))[:, :2]
    return (points, flat)

def _normals(points):
    """Normales de la superficie media (hacia el frente del papel, +z en la parte plana)."""
    dw = np.gradient(points, axis=0)
    dt = np.gradient(points, axis=1)
    n = np.cross(dt, dw)
    size = np.linalg.norm(n, axis=2, keepdims=True)
    n[:, 0] = n[:, 1]
    size[:, 0] = size[:, 1]
    n = n / np.maximum(size, 1e-12)
    if n[0, len(n[0]) // 2, 2] < 0:
        n = -n
    return n

def _uv(flat):
    return flat / (2 * RADIUS) + 0.5

def blade_mesh(k):
    """(frente, revés) del aspa k: cada uno (vértices, índices). El frente lleva también los cantos."""
    points, flat = blade_surface(k)
    normals = _normals(points)
    uv = _uv(flat)
    rows, cols = points.shape[:2]
    half = PAPER_T / 2

    def face(sign):
        offset = points + sign * half * normals
        vertices = np.concatenate((offset.reshape(-1, 3), (sign * normals).reshape(-1, 3), uv.reshape(-1, 2)), 1)
        tris = []
        for i in range(rows - 1):
            for j in range(cols - 1):
                a, b, c, d = (i * cols + j, (i + 1) * cols + j, (i + 1) * cols + j + 1, i * cols + j + 1)
                if j > 0:
                    tris.append((a, b, c))
                tris.append((a, c, d))
        tris = np.array(tris, np.uint32)
        p = offset.reshape(-1, 3)
        geometric = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
        facing = np.einsum('ij,ij->i', geometric, (sign * normals).reshape(-1, 3)[tris[:, 0]])
        if np.sum(facing) < 0:
            tris = tris[:, ::-1]
        return (vertices.astype(np.float32), tris.ravel())
    front, back = (face(1), face(-1))
    edges_v, edges_i = ([], [])
    boundaries = ((points[0], normals[0], uv[0], points[1]), (points[-1], normals[-1], uv[-1], points[-2]), (points[:, -1], normals[:, -1], uv[:, -1], points[:, -2]))
    for line, n, line_uv, inner in boundaries:
        for s in range(len(line) - 1):
            a, b = (line[s], line[s + 1])
            if np.linalg.norm(b - a) < 1e-07:
                continue
            out = np.cross(b - a, n[s] + n[s + 1])
            if out @ ((inner[s] + inner[s + 1]) / 2 - (a + b) / 2) > 0:
                out = -out
            out /= max(np.linalg.norm(out), 1e-12)
            quad = (a + n[s] * half, b + n[s + 1] * half, b - n[s + 1] * half, a - n[s] * half)
            quad_uv = (line_uv[s], line_uv[s + 1], line_uv[s + 1], line_uv[s])
            base = len(edges_v)
            edges_v.extend(((*p, *out, *q) for p, q in zip(quad, quad_uv)))
            geometric = np.cross(quad[1] - quad[0], quad[2] - quad[0])
            order = (0, 1, 2, 0, 2, 3) if geometric @ out > 0 else (0, 2, 1, 0, 3, 2)
            edges_i.extend((base + o for o in order))
    fv, fi = front
    ev = np.array(edges_v, np.float32)
    front = (np.concatenate((fv, ev)), np.concatenate((fi, np.array(edges_i, np.uint32) + len(fv))))
    return (front, back)

def _merge(parts):
    vertices, indices, offset = ([], [], 0)
    for v, i in parts:
        vertices.append(v)
        indices.append(np.asarray(i, np.uint32) + offset)
        offset += len(v)
    return (np.concatenate(vertices).astype(np.float32), np.concatenate(indices).astype(np.uint32))

def _prism(sides, radius, z0, z1, phase=pi / 8):
    """Cilindro facetado (prisma de `sides` caras) a lo largo de z, de z0 a z1, con sus tapas."""
    vertices, indices = ([], [])
    ring = [(radius * cos(phase + 2 * pi * s / sides), radius * sin(phase + 2 * pi * s / sides)) for s in range(sides)]
    for s in range(sides):
        (ax, ay), (bx, by) = (ring[s], ring[(s + 1) % sides])
        n = np.array([(ax + bx) / 2, (ay + by) / 2, 0.0])
        n /= np.linalg.norm(n)
        k = len(vertices)
        u0, u1 = (s / sides, (s + 1) / sides)
        vertices += [(ax, ay, z0, *n, u0, 0), (bx, by, z0, *n, u1, 0), (bx, by, z1, *n, u1, 1), (ax, ay, z1, *n, u0, 1)]
        indices += [k, k + 1, k + 2, k, k + 2, k + 3]
    for z, sign in ((z0, -1), (z1, 1)):
        k = len(vertices)
        vertices.append((0, 0, z, 0, 0, sign, 0.5, 0.5))
        vertices += [(x, y, z, 0, 0, sign, 0.5 + x / radius / 2, 0.5 + y / radius / 2) for x, y in ring]
        for s in range(sides):
            a, b = (k + 1 + s, k + 1 + (s + 1) % sides)
            indices += [k, a, b] if sign > 0 else [k, b, a]
    return (np.array(vertices, np.float32), np.array(indices, np.uint32))

def _bead(radius, rows=5, sides=10):
    """Cuenta de madera facetada (esfera baja, aplastada a lo largo de z), centrada en el origen."""
    vertices, indices = ([], [])
    for r in range(rows):
        for s in range(sides):
            corners = []
            for dr, ds in ((0, 0), (1, 0), (1, 1), (0, 1)):
                lat = -pi / 2 + pi * (r + dr) / rows
                lon = 2 * pi * (s + ds) / sides
                corners.append(np.array([radius * cos(lat) * cos(lon), radius * cos(lat) * sin(lon), radius * 0.8 * sin(lat)]))
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            if np.linalg.norm(normal) < 1e-12:
                normal = np.cross(corners[2] - corners[0], corners[3] - corners[0])
            normal /= np.linalg.norm(normal)
            if normal @ sum(corners) < 0:
                normal = -normal
            k = len(vertices)
            vertices += [(*p, *normal, (s + ds) / sides, (r + dr) / rows) for p, (dr, ds) in zip(corners, ((0, 0), (1, 0), (1, 1), (0, 1)))]
            p = corners
            order = [0, 1, 2, 0, 2, 3] if np.cross(p[1] - p[0], p[2] - p[0]) @ normal >= 0 else [0, 2, 1, 0, 3, 2]
            indices += [k + o for o in order]
            continue
        continue
    return (np.array(vertices, np.float32), np.array(indices, np.uint32))

def _stand():
    """Palito (vertical, del pie hasta un poco por encima del eje) y la cuenta delante, en un solo trozo de
    madera. Origen en el pie del palito; la cuenta queda sobre el eje del rotor, entre el palito y el papel."""
    height = windmill.ROTOR_Y - foot_y() + STICK_TOP
    stick = _prism(8, STICK_R, 0.0, height)
    upright = np.eye(4, dtype=np.float32)
    upright[:3, :3] = ((1, 0, 0), (0, 0, 1), (0, -1, 0))
    bead = _bead(BEAD_R)
    at = T(0, windmill.ROTOR_Y - foot_y(), STICK_R + GAP / 2)
    from geometria.paper_geometry import bake
    return bake([(stick, upright), (bead, at)])

def _pin():
    """Vástago del alfiler: del centro del palito a la cabeza, a lo largo de z (origen en el eje del palito)."""
    return _prism(6, PIN_R, 0.0, head_z() - windmill.POST_Z)

@lru_cache(maxsize=None)
def meshes():
    """Mallas del rehilete {nombre: (vértices, índices)} (las crea una sola vez)."""
    result = {'pinwheel_stand': _stand(), 'pinwheel_pin': _pin()}
    for pair in (0, 1):
        fronts, backs = zip(*(blade_mesh(k) for k in (pair, pair + 2)))
        result[f'pinwheel_front_{pair}'] = _merge(fronts)
        result[f'pinwheel_back_{pair}'] = _merge(backs)
    return result

def register(world):
    """Registra las mallas en el mundo una sola vez. Se crean con `world.Mesh` (no `renderer.Mesh`) para respetar
    la malla de CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh)."""
    if 'pinwheel_stand' in world.meshes:
        return
    import escenario.world as world_module
    for name, data in meshes().items():
        world.meshes[name] = world_module.Mesh(data)

def rotor_model(time):
    "Calcula la posición y el giro del rotor alrededor de su eje."
    return T(windmill.X, windmill.ROTOR_Y, paper_z()) @ R(time * SPEED, 'z')

def parts(time):
    """Piezas a dibujar en cada cuadro, con la misma forma que `windmill.parts`: (malla, modelo, color, props)."""
    x = windmill.X
    yield ('pinwheel_stand', T(x, foot_y(), windmill.POST_Z), WOOD, dict(material=6))
    yield ('pinwheel_pin', T(x, windmill.ROTOR_Y, windmill.POST_Z), PIN, dict(material=4))
    yield ('sphere', T(x, windmill.ROTOR_Y, head_z()) @ S(HEAD_R, HEAD_R, HEAD_R * 0.8), HEAD, dict(material=3, rough=0.3))
    rotor = rotor_model(time)
    for pair, (front, back) in enumerate(PAPERS):
        yield (f'pinwheel_front_{pair}', rotor, front, dict(material=1, inspect=True))
        yield (f'pinwheel_back_{pair}', rotor, back, dict(material=1))
