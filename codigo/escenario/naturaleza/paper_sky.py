"Cielo de papel del pueblo : sol, luna, estrellas y nubes de cartulina que flotan en el aire."
from functools import lru_cache
from math import atan2, cos, pi, sin, sqrt
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, scale as S, translate as T
HINGE = (8.0, 0.0, -11.6)
ORBIT_X, ORBIT_RX = (6.0, 15.0)
ORBIT_Y0, ORBIT_Y1 = (5.2, 12.6)
ORBIT_Z = -19.0
SUN_SCALE, MOON_SCALE = (1.05, 1.3)
FLOAT_HEIGHT = 0.3
SWITCH_SINK = 2.5
SUN_COLORS = dict(back=(0.97, 0.52, 0.16), front=(1.0, 0.74, 0.22), disk=(1.0, 0.84, 0.33), core=(1.0, 0.95, 0.66))
MOON_COLORS = dict(back=(0.78, 0.82, 0.93), front=(0.99, 0.95, 0.78))
CLOUD_FRONT, CLOUD_BACK = ((0.99, 0.98, 0.95), (0.86, 0.9, 0.95))
STAR_COLOR = (1.0, 0.83, 0.36)
CLOUDS = ((0, -12.5, 9.2, -14.6, 1.0, 2.8, 96.0, 0.0), (1, -2.0, 8.6, -18.0, 1.25, 3.6, 128.0, 0.33), (2, 10.5, 12.9, -15.6, 0.85, 2.4, 84.0, 0.64), (0, 26.0, 12.2, -16.4, 1.1, 2.2, 112.0, 0.21), (1, 31.5, 8.6, -14.6, 0.9, 2.6, 90.0, 0.83), (2, -21.5, 5.4, -14.2, 0.9, 1.5, 76.0, 0.52))
CLOUD_DEPTH = 0.8
STAR_SIZE = 1.6
STARS = ((-15.0, 13.2, -15.5, 0.9, 0.2), (-8.5, 15.4, -18.0, 1.1, -0.3), (-3.0, 11.4, -14.8, 0.75, 0.5), (4.5, 15.8, -17.2, 1.0, 0.1), (12.5, 13.8, -14.6, 0.8, -0.4), (21.0, 15.6, -18.4, 1.15, 0.3), (27.0, 12.2, -15.0, 0.85, -0.1), (33.0, 14.6, -16.6, 0.95, 0.45))

def _section_sheet(ts, lower, upper, thickness, swap=False):
    "Lámina monótona: para cada t de `ts` la sección va de lower(t) a upper(t) (x = t, o y = t si swap)."
    lo = [lower(t) for t in ts]
    hi = [upper(t) for t in ts]
    point = (lambda t, v: (v, t)) if swap else lambda t, v: (t, v)
    triangles = []
    for i in range(len(ts) - 1):
        a, b = (point(ts[i], lo[i]), point(ts[i + 1], lo[i + 1]))
        c, d = (point(ts[i + 1], hi[i + 1]), point(ts[i], hi[i]))
        if hi[i + 1] - lo[i + 1] > 1e-06:
            triangles.append((a, b, c))
        if hi[i] - lo[i] > 1e-06:
            triangles.append((a, c, d))
    loop = [point(t, v) for t, v in zip(ts, lo)] + [point(t, v) for t, v in zip(ts[::-1], hi[::-1])]
    clean = []
    for p in loop:
        if not clean or np.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-06:
            clean.append(p)
    if np.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) < 1e-06:
        clean.pop()
    if swap:
        triangles = [(a, c, b) for a, b, c in triangles]
        clean = clean[::-1]
    return kit.extrude(triangles, [clean], thickness)

def _ends_dense(a, b, n):
    """n valores de a a b, más juntos en los extremos (puntas redondas de la silueta)."""
    return [a + (b - a) * (1 - cos(pi * k / (n - 1))) / 2 for k in range(n)]

def cloud(bumps, bottom, thickness=0.1, n=110):
    """Nube de papel: unión de círculos (cx, cy, r) recortada abajo por una recta y = bottom."""
    x0 = min((cx - r for cx, cy, r in bumps))
    x1 = max((cx + r for cx, cy, r in bumps))

    def arcs(x):
        return [(cy, sqrt(max(r * r - (x - cx) ** 2, 0.0))) for cx, cy, r in bumps if abs(x - cx) <= r]

    def upper(x):
        return max((cy + h for cy, h in arcs(x)), default=bottom)

    def lower(x):
        return min(max(bottom, min((cy - h for cy, h in arcs(x)), default=bottom)), upper(x))
    xs = [x for x in np.linspace(x0, x1, 400) if upper(x) > bottom + 0.0001]
    return _section_sheet(_ends_dense(xs[0], xs[-1], n), lower, upper, thickness)

def rays(count, outer, inner, thickness=0.05, phase=0.0):
    """Corona de rayos en punta (estrella de `count` puntas)."""
    points = []
    for k in range(2 * count):
        a = phase + pi / 2 + k * pi / count
        r = outer if k % 2 == 0 else inner
        points.append((r * cos(a), r * sin(a)))
    return kit.star_sheet(points, thickness, center=(0.0, 0.0))

def scalloped_disk(radius, scallops, depth, thickness=0.05, steps=6):
    """Disco con el borde festoneado (ondas de profundidad `depth`)."""
    points = [((radius - depth * (1 - abs(sin(scallops * a / 2)))) * cos(a), (radius - depth * (1 - abs(sin(scallops * a / 2)))) * sin(a)) for a in np.linspace(0, 2 * pi, scallops * steps, endpoint=False)]
    return kit.star_sheet(points, thickness, center=(0.0, 0.0))

def crescent(radius, cut_radius, cut_dx, cut_dy, thickness=0.05, n=90):
    """Cuarto de luna: disco de `radius` menos el disco (cut_dx, cut_dy, cut_radius); cuernos a la derecha."""

    def left(y):
        return -sqrt(max(radius * radius - y * y, 0.0))

    def right(y):
        edge = sqrt(max(radius * radius - y * y, 0.0))
        if abs(y - cut_dy) < cut_radius:
            edge = min(edge, cut_dx - sqrt(cut_radius ** 2 - (y - cut_dy) ** 2))
        return max(edge, left(y))
    return _section_sheet(_ends_dense(-radius, radius, n), left, right, thickness, swap=True)

@lru_cache(maxsize=1)
def star_field():
    """Todas las estrellas en una sola malla (se mueven juntas: bajan al anochecer y flotan)."""
    stars = []
    for x, y, z, s, turn in STARS:
        s *= STAR_SIZE
        v, i = kit.star_sheet([((0.5 if k % 2 == 0 else 0.21) * s * cos(pi / 2 + turn + k * pi / 5), (0.5 if k % 2 == 0 else 0.21) * s * sin(pi / 2 + turn + k * pi / 5)) for k in range(10)], 0.04, center=(0.0, 0.0))
        v = v.copy()
        v[:, :3] += (x, y, z)
        stars.append((v, i))
    offsets = np.cumsum([0] + [len(v) for v, _ in stars[:-1]])
    return (np.concatenate([v for v, _ in stars]), np.concatenate([i + o for (_, i), o in zip(stars, offsets)]).astype(np.uint32))
CLOUD_SHAPES = (dict(front=((-1.5, 0.35, 0.75), (-0.55, 0.75, 1.05), (0.6, 0.85, 1.1), (1.55, 0.4, 0.75)), front_bottom=0.0), dict(front=((-1.8, 0.3, 0.7), (-0.9, 0.7, 0.95), (0.15, 0.95, 1.15), (1.25, 0.6, 0.9), (2.05, 0.3, 0.6)), front_bottom=0.0), dict(front=((-1.2, 0.35, 0.7), (-0.2, 0.75, 1.0), (0.95, 0.45, 0.8)), front_bottom=0.0))
CLOUD_BACK_LAYER = T(0.3, 0.42, -0.17) @ S(1.1, 1.1, 0.8)

def _mesh(world, name, make):
    """Registra la malla una sola vez (con `world.Mesh`, como paper_house: las pruebas lo parchean)."""
    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(make())
    return name

def meshes(world):
    """Crea (una vez) todas las mallas del cielo y devuelve sus nombres (guardados en el mundo)."""
    names = getattr(world, '_sky_meshes', None)
    if names is not None:
        if all((name in world.meshes for name in names.values())):
            return names
    names = dict(sun_rays=_mesh(world, 'sky_sun_rays', lambda: rays(12, 2.15, 1.3, 0.05)), sun_disk=_mesh(world, 'sky_sun_disk', lambda: scalloped_disk(1.28, 16, 0.08, 0.06)), moon=_mesh(world, 'sky_moon', lambda: crescent(1.38, 1.12, 0.72, 0.3, 0.06)), stars=_mesh(world, 'sky_stars', star_field))
    for k, shape in enumerate(CLOUD_SHAPES):
        names[f'cloud_{k}'] = _mesh(world, f'sky_cloud_{k}', lambda s=shape: cloud(s['front'], s['front_bottom'], 0.1))
    world._sky_meshes = names
    return names

def _smooth(e0, e1, x):
    u = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return u * u * (3 - 2 * u)

def light_body(state):
    """(es_de_día, x, y, z, giro de canto) del astro que da la luz direccional (posición base, sin flotar)."""
    angle = getattr(state, 'sun_angle', 0.8)
    height = getattr(state, 'sun_height', 0.85)
    hour = getattr(state, 'hour', 11.0) % 24
    day = 6 <= hour < 18
    lift = min(max((height - 0.22) / 1.08, -0.1), 1.4)
    x = ORBIT_X + ORBIT_RX * cos(angle)
    y = ORBIT_Y0 + (ORBIT_Y1 - ORBIT_Y0) * lift
    to_switch = min(abs(hour - 6), abs(hour - 18), 24 - abs(hour - 6))
    turn = (1 - _smooth(0.0, 0.7, to_switch)) * pi / 2
    return (day, x, y, ORBIT_Z, turn)

def night_amount(state):
    """0 de día, 1 de noche cerrada (sigue la paleta de State.set_hour: 19-21 y 5-7)."""
    hour = getattr(state, 'hour', 11.0) % 24
    return max(_smooth(18.6, 20.6, hour), 1 - _smooth(4.6, 6.6, hour))

def _facing(eye, x, z, limit=0.9):
    """Giro en y para que el recorte mire a la cámara (acotado: sigue siendo un decorado de frente)."""
    if eye is None:
        return 0.0
    yaw = atan2(float(eye[0]) - x, float(eye[2]) - z)
    return min(max(yaw, -limit), limit)

@lru_cache(maxsize=None)
def _loop(cloud_data):
    """Puntos de control de los dos tramos del bucle de una nube (relativos a su centro)."""
    shape, cx, cy, cz, s, reach, period, phase = cloud_data
    h, d = (0.45 * s, CLOUD_DEPTH)
    p0, p1, p2, p3 = ((-reach, 0.0, 0.0), (-0.4 * reach, h, d), (0.4 * reach, -h, d), (reach, 0.2 * h, 0.0))
    back1 = tuple((2 * a - b for a, b in zip(p3, p2)))
    back2 = tuple((2 * a - b for a, b in zip(p0, p1)))
    return ((p0, p1, p2, p3), (p3, back1, back2, p0))

def cloud_path(cloud_data, t):
    """Posición de una nube en su bucle: dos tramos de Bézier cúbica unidos sin quiebre (como las mariposas,
    pero de ida por delante y de vuelta por detrás, así da la vuelta sin saltos) más un leve vaivén vertical."""
    shape, cx, cy, cz, s, reach, period, phase = cloud_data
    u = (t / period + phase) % 1 * 2
    second = int(u >= 1)
    points = _loop(cloud_data)[second]
    u -= second
    w = 1 - u
    k = (w * w * w, 3 * w * w * u, 3 * w * u * u, u * u * u)
    x, y, z = (sum((c * p[i] for c, p in zip(k, points))) for i in range(3))
    return (cx + x, cy + y + 0.15 * sin(0.41 * t + 7 * phase), cz + z)

def _card(x, y, z, yaw, roll, s):
    """T(x, y, z) @ R(yaw, 'y') @ R(roll, 'z') @ S(s) en una sola matriz (se arma muchas veces por cuadro)."""
    cy, sy, cr, sr = (cos(yaw), sin(yaw), cos(roll), sin(roll))
    return np.array([[cy * cr * s, -cy * sr * s, sy * s, x], [sr * s, cr * s, 0.0, y], [-sy * cr * s, sy * sr * s, cy * s, z], [0.0, 0.0, 0.0, 1.0]], np.float32)

def build(world, t, opening, eye, state):
    names = meshes(world)
    grow = _smooth(0.35, 1.0, opening)
    if grow < 0.02:
        return
    hx, hy, hz = HINGE
    rig = T(hx, hy, hz) @ S(grow) @ T(-hx, -hy, -hz) if grow < 0.999 else None

    def place(m):
        return m if rig is None else rig @ m
    world._group = 'cielo'
    props = dict(cast=False, sky=True)
    night = night_amount(state)
    day, x, y, z, turn = light_body(state)
    edge = turn / (pi / 2)
    y += FLOAT_HEIGHT * sin(t * 0.55) - SWITCH_SINK * edge
    rock = 0.05 * sin(t * 0.43)
    face = place(T(x, y, z)) @ R(_facing(eye, x, z) + turn) @ R(rock, 'z') @ S(SUN_SCALE if day else MOON_SCALE)
    if edge > 0.97:
        pass
    elif day:
        sway = 0.09 * sin(t * 0.7)
        world.add(names['sun_rays'], face @ R(t * 0.04 + sway, 'z'), SUN_COLORS['back'], emit=0.75, **props)
        world.add(names['sun_rays'], face @ T(0, 0, 0.07) @ R(pi / 12 - sway, 'z') @ S(0.8, 0.8, 1), SUN_COLORS['front'], emit=0.85, **props)
        world.add(names['sun_disk'], face @ T(0, 0, 0.14), SUN_COLORS['disk'], emit=0.9, **props)
        world.add(names['sun_disk'], face @ T(0, 0, 0.2) @ R(0.1, 'z') @ S(0.67, 0.67, 0.7), SUN_COLORS['core'], emit=1.0, **props)
    else:
        moon = face @ R(-0.35 + 2 * rock, 'z')
        world.add(names['moon'], moon @ T(0.02, 0.02, -0.06) @ S(1.12, 1.12, 0.8), MOON_COLORS['back'], emit=0.35, material=4, rough=0.4, **props)
        world.add(names['moon'], moon @ T(0, 0, 0.03), MOON_COLORS['front'], emit=0.6, **props)
    if night > 0.01:
        world.add(names['stars'], place(T(0, (1 - night) * 16.0 + 0.12 * sin(t * 0.5), 0)), STAR_COLOR, emit=0.55 * night, material=4, rough=0.35, **props)
    glow = 0.45 - 0.29 * night
    for k, cloud_data in enumerate(CLOUDS):
        shape, s = (cloud_data[0], cloud_data[4])
        px, py, pz = cloud_path(cloud_data, t)
        roll = 0.05 * sin(0.29 * t + k * 1.7)
        lean = 0.12 * sin(0.23 * t + k)
        base = place(_card(px, py, pz, _facing(eye, px, pz, 0.6) + lean, roll, s))
        back = names[f'cloud_{(shape + 1) % len(CLOUD_SHAPES)}']
        world.add(back, base @ CLOUD_BACK_LAYER, CLOUD_BACK, emit=glow * 0.8, **props)
        world.add(names[f'cloud_{shape}'], base, CLOUD_FRONT, emit=glow, **props)
