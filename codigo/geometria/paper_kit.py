"Kit de papel: piezas de cartulina con grosor para construir modelos con aspecto de maqueta."
from math import cos, pi, sin
import numpy as np
THICKNESS = 0.06

def extrude(triangles, loops, thickness=THICKNESS, uv_box=None):
    "Malla de lámina a partir de triángulos 2D (caras) y contornos (cantos)."
    tris = np.asarray(triangles, np.float32).reshape(-1, 3, 2)
    points = tris.reshape(-1, 2)
    lo = np.asarray(uv_box[0] if uv_box else points.min(0), np.float32)
    span = np.maximum(np.asarray(uv_box[1] if uv_box else points.max(0), np.float32) - lo, 0.001)
    half = thickness / 2
    vertices, indices = ([], [])

    def vertex(p, z, normal):
        p = np.asarray(p, np.float32)
        u, v = (p - lo) / span
        return (p[0], p[1], z, *normal, u, v)
    for sign in (1, -1):
        for a, b, c in tris:
            k = len(vertices)
            order = (a, b, c) if sign == 1 else (a, c, b)
            vertices.extend((vertex(p, sign * half, (0, 0, sign)) for p in order))
            indices.extend((k, k + 1, k + 2))
    for loop in loops:
        loop = np.asarray(loop, np.float32)
        for a, b in zip(loop, np.roll(loop, -1, axis=0)):
            d = b - a
            n = np.array([d[1], -d[0], 0.0], np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-08)
            k = len(vertices)
            vertices.extend([vertex(a, -half, n), vertex(b, -half, n), vertex(b, half, n), vertex(a, half, n)])
            indices.extend((k, k + 1, k + 2, k, k + 2, k + 3))
        continue
    return (np.array(vertices, np.float32), np.array(indices, np.uint32))

def _rect_tris(x0, x1, y0, y1):
    return [((x0, y0), (x1, y0), (x1, y1)), ((x0, y0), (x1, y1), (x0, y1))]

def wall(w, h, openings, thickness=THICKNESS):
    "Pared de w x h (x en [-w/2, w/2], y en [0, h]) con huecos rectangulares (x0, x1, y0, y1)."
    xs = sorted({-w / 2, w / 2, *(v for o in openings for v in o[:2])})
    triangles = []
    for x0, x1 in zip(xs, xs[1:]):
        mid = (x0 + x1) / 2
        blocked = sorted(((o[2], o[3]) for o in openings if o[0] < mid < o[1]))
        y = 0.0
        for y0, y1 in blocked + [(h, h)]:
            if y0 > y + 1e-06:
                triangles += _rect_tris(x0, x1, y, y0)
            y = max(y, y1)
    loops = [[(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)]]
    loops += [[(x0, y0), (x0, y1), (x1, y1), (x1, y0)] for x0, x1, y0, y1 in openings]
    return extrude(triangles, loops, thickness, ((-w / 2, 0), (w / 2, h)))

def scalloped_strip(length, height, scallops, depth, thickness=0.025, steps=7, pointed=False):
    """Tira de length x height (x centrada, y en [0, height]) con `scallops` ondas bajo y=0 de profundidad depth.
    pointed=True: dientes en punta en lugar de ondas redondas (otro corte de teja)."""
    x0, x1 = (-length / 2, length / 2)
    triangles = _rect_tris(x0, x1, 0, height)
    width = length / scallops
    bottom = []
    for k in range(scallops):
        cx = x0 + (k + 0.5) * width
        if pointed:
            arc = [(cx - width / 2, 0.0), (cx, -depth), (cx + width / 2, 0.0)]
        else:
            arc = [(cx + width / 2 * cos(a), depth * sin(a)) for a in np.linspace(pi, 2 * pi, steps)]
        for a, b in zip(arc, arc[1:]):
            triangles.append(((cx, 0), a, b))
        bottom += arc if not bottom else arc[1:]
    loop = [(x0, height)] + bottom + [(x1, height)]
    return extrude(triangles, [loop], thickness, ((x0, -depth), (x1, height)))

def sheet(points, thickness=0.03):
    """Lámina convexa (contorno antihorario), triangulada en abanico."""
    points = [tuple(p) for p in points]
    triangles = [(points[0], a, b) for a, b in zip(points[1:], points[2:])]
    return extrude(triangles, [points], thickness)

def glue_tab(width=0.34, depth=0.13, taper=0.09):
    """Pestaña de pegado: trapecio que sale de la base de una pared (y = 0 es el pliegue)."""
    return sheet([(-width / 2, 0), (width / 2, 0), (width / 2 - taper, depth), (-width / 2 + taper, depth)], 0.02)

def star_sheet(points, thickness=0.03, center=None, uv_box=None):
    "Lámina de contorno estrellado respecto de `center` (por defecto el centroide de los puntos)."
    pts = np.asarray(points, np.float64)
    area = float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    if area < 0:
        pts = pts[::-1]
    c = pts.mean(0) if center is None else np.asarray(center, np.float64)
    loop = [tuple(p) for p in pts]
    triangles = [(tuple(c), a, b) for a, b in zip(loop, loop[1:] + loop[:1])]
    return extrude(triangles, [loop], thickness, uv_box)

def rounded_outline(points, radius, steps=6):
    """Contorno cerrado con las esquinas redondeadas (curva cuadrática de radio aproximado `radius`)."""
    pts = np.asarray(points, np.float64)
    out = []
    for prev, corner, nxt in zip(np.roll(pts, 1, 0), pts, np.roll(pts, -1, 0)):
        a = corner + (prev - corner) * min(0.3333333333333333, radius / max(np.linalg.norm(prev - corner), 1e-09))
        b = corner + (nxt - corner) * min(0.3333333333333333, radius / max(np.linalg.norm(nxt - corner), 1e-09))
        for t in np.linspace(0, 1, steps):
            out.append((1 - t) ** 2 * a + 2 * (1 - t) * t * corner + t * t * b)
    return np.array(out)

def resample_outline(points, step):
    """Puntos cada `step` a lo largo de un contorno cerrado (conserva los vértices originales)."""
    pts = np.asarray(points, np.float64)
    out = []
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.extend((a + (b - a) * t for t in np.arange(n) / n))
    return np.array(out)

def ragged_outline(points, rng, step=0.12, torn=0.05, cut=0.0, cut_step=0.8, offset=0.0, center=None):
    "Borde irregular de papel a partir de un contorno: `cut` desplaza tramos rectos de tijera (cada `cut_step`), `torn` añade el diente fino y desparejo del papel rasgado y `offset` agranda (o achica) la silueta."
    pts = resample_outline(points, step)
    c = pts.mean(0) if center is None else np.asarray(center, np.float64)
    radial = pts - c
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-09)
    n = len(pts)
    shift = np.full(n, float(offset))
    if cut:
        knots = max(3, int(n * step / cut_step))
        values = rng.uniform(-cut, cut, knots)
        s = np.arange(n) * knots / n
        k = s.astype(int)
        shift += values[k % knots] + (values[(k + 1) % knots] - values[k % knots]) * (s - k)
    if torn:
        noise = rng.uniform(-torn, torn, n)
        shift += 0.5 * noise + 0.25 * (np.roll(noise, 1) + np.roll(noise, -1))
    return pts + radial * shift[:, None]

def clip_outline(points, direction, limit):
    """Parte un contorno con la recta dot(p, direction) = limit. Devuelve (lo que queda del lado <= limit,
    lo que queda del lado >= limit); sirve para recortar una esquina y doblarla."""
    pts = np.asarray(points, np.float64)
    d = np.asarray(direction, np.float64)
    keep, cut = ([], [])
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        da, db = (a @ d - limit, b @ d - limit)
        (keep if da <= 0 else cut).append(a)
        if da * db < 0:
            p = a + (b - a) * (da / (da - db))
            keep.append(p)
            cut.append(p)
    return (np.array(keep), np.array(cut))

def fringe(width, base, heights, lean=None, thickness=0.012):
    """Tira de papel recortada en flecos (hierba): franja inferior de alto `base` y un diente por cada valor
    de `heights`, con la punta corrida `lean` (dientes de sierra si todas se inclinan igual). x centrada."""
    heights = np.asarray(heights, np.float64)
    n = len(heights)
    lean = np.zeros(n) if lean is None else np.asarray(lean, np.float64)
    xs = np.linspace(-width / 2, width / 2, n + 1)
    valleys = [(x, base) for x in xs]
    tips = [((xs[i] + xs[i + 1]) / 2 + lean[i], base + heights[i]) for i in range(n)]
    triangles = _rect_tris(-width / 2, width / 2, 0, base)
    triangles += [(valleys[i], valleys[i + 1], tips[i]) for i in range(n)]
    loop = [(-width / 2, 0), (width / 2, 0)]
    for i in range(n, 0, -1):
        loop += [valleys[i], tips[i - 1]]
    loop.append(valleys[0])
    return extrude(triangles, [loop], thickness, ((-width / 2, 0), (width / 2, base + heights.max())))

def _signed_area(points):
    p = np.asarray(points, np.float64)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

def ccw(points):
    """Contorno sin puntos repetidos y en sentido antihorario (lo que esperan `extrude` y `triangulate`)."""
    clean = []
    for p in points:
        p = (float(p[0]), float(p[1]))
        if not clean or abs(p[0] - clean[-1][0]) + abs(p[1] - clean[-1][1]) > 1e-06:
            clean.append(p)
    if len(clean) > 1 and abs(clean[0][0] - clean[-1][0]) + abs(clean[0][1] - clean[-1][1]) <= 1e-06:
        clean.pop()
    return clean if _signed_area(clean) >= 0 else clean[::-1]

def triangulate(points):
    "Triangulación por orejas de un polígono simple (cóncavo o convexo); triángulos en sentido antihorario."
    pts = ccw(points)
    idx = list(range(len(pts)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-12 and cross(b, c, p) >= -1e-12 and (cross(c, a, p) >= -1e-12)
    while len(idx) > 3:
        n = len(idx)
        for k in range(n):
            ia, ib, ic = (idx[k - 1], idx[k], idx[(k + 1) % n])
            a, b, c = (pts[ia], pts[ib], pts[ic])
            if cross(a, b, c) <= 1e-12:
                continue
            if any((inside(pts[j], a, b, c) for j in idx if j not in (ia, ib, ic) if pts[j] not in (a, b, c))):
                continue
            tris.append((a, b, c))
            idx.pop(k)
            break
        else:
            k = min(range(n), key=lambda k: abs(cross(pts[idx[k - 1]], pts[idx[k]], pts[idx[(k + 1) % n]])))
            idx.pop(k)
    a, b, c = (pts[j] for j in idx)
    if cross(a, b, c) > 1e-12:
        tris.append((a, b, c))
    return tris

def silhouette(points, thickness=0.03, uv_box=None):
    """Lámina de contorno cualquiera (cóncavo), como una silueta recortada con tijera."""
    points = ccw(points)
    return extrude(triangulate(points), [points], thickness, uv_box)

def torn_edge(a, b, rng, step=0.09, rough=0.035, sway=0.0):
    "Puntos intermedios de un borde rasgado de a a b (sin incluir a ni b), desplazados a la izquierda de a->b."
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    d = b - a
    length = float(np.linalg.norm(d))
    count = max(int(length / step), 2)
    normal = np.array([-d[1], d[0]]) / max(length, 1e-09)
    phase = rng.uniform(0, 2 * pi)
    points = []
    for k in range(1, count):
        t = k / count
        wave = sway * sin(pi * t) * (0.55 + 0.45 * sin(5 * pi * t + phase))
        jitter = rng.uniform(-rough, rough) * (1.7 if k % 3 == 0 else 1.0) * min(1.0, 5 * min(t, 1 - t))
        points.append(tuple(a + d * t + normal * (wave + jitter)))
    return points

def clip_halfplane(points, a, b, keep_left=True):
    """Parte del polígono a un lado de la recta a->b (Sutherland-Hodgman). keep_left: lado izquierdo de a->b."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    d = b - a

    def side(p):
        s = d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])
        return s if keep_left else -s
    out = []
    pts = [np.asarray(p, np.float64) for p in points]
    for p, q in zip(pts, pts[1:] + pts[:1]):
        sp, sq = (side(p), side(q))
        if sp >= 0:
            out.append(tuple(p))
        if (sp >= 0) != (sq >= 0):
            out.append(tuple(p + (q - p) * (sp / (sp - sq))))
    return out

def _axis_rotation(a, b, angle):
    """Giro de `angle` alrededor de la recta a->b del plano z = 0 (matriz 4x4, regla de la mano derecha)."""
    a = np.array([a[0], a[1], 0.0])
    u = np.array([b[0], b[1], 0.0]) - a
    u /= np.linalg.norm(u)
    c, s = (cos(angle), sin(angle))
    k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    rot = np.eye(3) * c + s * k + (1 - c) * np.outer(u, u)
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = a - rot @ a
    return m

def fold_frames(creases, angles, start=0.0):
    "Marco 4x4 de cada cara de una lámina plegada (len(creases) + 1 caras)."
    frames = [_axis_rotation(*creases[0], start) if creases else np.eye(4)]
    for (a, b), angle in zip(creases, angles):
        frames.append(frames[-1] @ _axis_rotation(a, b, angle))
    return frames

def folded(points, creases, frames, thickness=0.03, uv_box=None, lift=0.0):
    "Lámina cóncava plegada: cada cara entre dos pliegues se recorta, se extruye y se coloca con su marco."
    from geometria.paper_geometry import bake
    points = ccw(points)
    box = uv_box or (np.min(points, 0), np.max(points, 0))
    lifted = np.eye(4, dtype=np.float32)
    lifted[2, 3] = lift
    parts = []
    for k, frame in enumerate(frames):
        face = points
        if k > 0:
            face = clip_halfplane(face, *creases[k - 1], keep_left=False)
        if k < len(creases) and len(face) >= 3:
            face = clip_halfplane(face, *creases[k], keep_left=True)
        if len(face) < 3 or abs(_signed_area(face)) < 1e-05:
            continue
        face = ccw(face)
        parts.append((extrude(triangulate(face), [face], thickness, box), np.asarray(frame, np.float32) @ lifted))
    return bake(parts)

def battlement(length, height, merlons, notch, thickness=0.08):
    """Parapeto almenado: tira de length x height (x centrada, y en [0, height]) con `merlons` merlones y las
    troneras recortadas de `notch` de alto entre ellos (hay merlón en ambos extremos)."""
    gap = 0.75
    mw = length / (merlons + (merlons - 1) * gap)
    x0, x1 = (-length / 2, length / 2)
    outline = [(x0, 0.0), (x1, 0.0)]
    for k in range(merlons - 1, -1, -1):
        a = x0 + k * mw * (1 + gap)
        outline += [(a + mw, height), (a, height)]
        if k:
            outline += [(a, height - notch), (a - mw * gap, height - notch)]
    return silhouette(outline, thickness)

def arch_outline(half_width, spring, steps=12):
    """Vano de medio punto: jambas de alto `spring` y arco de radio `half_width`, de la jamba izquierda a la
    derecha pasando por la clave."""
    arc = [(half_width * cos(a), spring + half_width * sin(a)) for a in np.linspace(pi, 0, steps + 1)]
    return [(-half_width, 0.0)] + arc + [(half_width, 0.0)]

def arch_wall(width, height, half_width, spring, thickness=0.06, steps=12):
    """Muro de width x height (x centrada, y en [0, height]) con un portal de medio punto recortado abajo al
    centro; los cantos del corte siguen la curva del arco."""
    outline = [(-width / 2, 0.0)] + arch_outline(half_width, spring, steps)
    outline += [(width / 2, 0.0), (width / 2, height), (-width / 2, height)]
    return silhouette(outline, thickness)

def lancet(width, height, thickness=0.03, steps=5):
    """Ventana ojival (arco apuntado equilátero) de width x height, base en y = 0, x centrada."""
    r = width
    spring = height - r * sin(pi / 3)
    right = [(-width / 2 + r * cos(a), spring + r * sin(a)) for a in np.linspace(0, pi / 3, steps)]
    left = [(width / 2 - r * cos(a), spring + r * sin(a)) for a in np.linspace(pi / 3, 0, steps)][1:]
    return sheet([(-width / 2, 0.0), (width / 2, 0.0)] + right + left, thickness)

def _facing(points, normal):
    """Índices 0..n-1 de un polígono plano convexo ordenados para que su cara mire hacia `normal`."""
    p = np.asarray(points, np.float64)
    order = list(range(len(p)))
    if np.cross(p[1] - p[0], p[2] - p[0]) @ np.asarray(normal) < 0:
        order.reverse()
    return [(order[0], order[k], order[k + 1]) for k in range(1, len(order) - 1)]

def cone_shell(radius, height, sides, thickness=0.03, phase=0.0):
    "Cono de papel plegado en `sides` caras planas (base en y = 0, punta en y = height), con el canto de la cartulina a la vista en el alero y una tapa por debajo."
    verts, idx = ([], [])

    def face(points, normal, uvs):
        s = len(verts)
        verts.extend(((*p, *normal, *uv) for p, uv in zip(points, uvs)))
        idx.extend((s + i for tri in _facing(points, normal) for i in tri))
    ring = [np.array((radius * cos(phase + k * 2 * pi / sides), 0.0, radius * sin(phase + k * 2 * pi / sides))) for k in range(sides + 1)]
    apex = np.array((0.0, height, 0.0))
    down = np.array((0.0, -thickness, 0.0))
    for a, b in zip(ring, ring[1:]):
        n = np.cross(apex - a, b - a)
        n = n / np.linalg.norm(n) * (1 if n @ (a + b) > 0 else -1)
        face([a, b, apex], n, [(0, 0), (1, 0), (0.5, 1)])
        rim = (a + b) / np.linalg.norm(a + b)
        face([a, b, b + down, a + down], rim, [(0, 0), (1, 0), (1, 0), (0, 0)])
        face([down, a + down, b + down], (0.0, -1.0, 0.0), [(0.5, 0.5), (0.5 + a[0] / radius / 2, 0.5 + a[2] / radius / 2), (0.5 + b[0] / radius / 2, 0.5 + b[2] / radius / 2)])
        continue
    return (np.array(verts, np.float32), np.array(idx, np.uint32))
