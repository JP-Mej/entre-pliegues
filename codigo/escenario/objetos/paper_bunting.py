"Banderines de papel sobre un cordel ."
from math import atan2, cos, pi, sin
import numpy as np
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, translate as T
from escenario.naturaleza.paper_flowers import join, tube
from geometria.paper_geometry import bake
from escenario.edificios.paper_house import _mesh
COUNT, FIRST, STEP = (9, -2.6, 0.65)
LENGTH, WIDTH = (0.43, 0.48)
PAPER_T, DECO_T = (0.008, 0.004)
WRAP = 0.018
FLAP = 0.07
TEETH, TOOTH = (16, 0.009)
THREAD_R, TWIST_R, TWIST = (0.0065, 0.0055, 0.07)
THREAD = (0.93, 0.88, 0.76)
DECO = (0.98, 0.95, 0.86)

def tie_points(west, east, top, sag):
    """Curva del cordel (la de antes): parábola de la punta del poste oeste al farol."""
    mid, half = ((west + east) / 2, (east - west) / 2)
    return lambda x: top - sag * (1 - ((x - mid) / half) ** 2)

def _twisted(path, turns_per_m=1 / TWIST, closed=False):
    """Dos hebras de hilo retorcidas alrededor de `path` (n, 3), con marcos por transporte paralelo."""
    path = np.asarray(path, np.float64)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = np.r_[0.0, np.cumsum(seg)]
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    ref = np.array([0.0, 1.0, 0.0]) if abs(tangent[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(tangent[0], ref)
    strands = [[], []]
    for k in range(len(path)):
        normal = normal - tangent[k] * (normal @ tangent[k])
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent[k], normal)
        a = 2 * pi * length[k] * turns_per_m
        for s, strand in enumerate(strands):
            w = a + s * pi
            strand.append(path[k] + TWIST_R * (cos(w) * normal + sin(w) * binormal))
    return join(*(tube(np.array(s), THREAD_R, 6, closed) for s in strands))

def _resample(points, step):
    """Puntos a lo largo de una polilínea cada `step` (para que la torsión se vea pareja)."""
    points = np.asarray(points, np.float64)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = np.linspace(0, length[-1], max(int(length[-1] / step), 2) + 1)
    return np.column_stack([np.interp(s, length, points[:, k]) for k in range(3)])

def _lashing(center, half, end, y_end, turns=2.6, drop=0.02):
    """Vueltas de amarre alrededor de un poste cuadrado (medio ancho `half`): espiral de esquinas redondeadas que
    termina en el ángulo `end` (en el plano x-z) a la altura `y_end`; las vueltas anteriores van más abajo."""
    r = 1.08 * (half + THREAD_R + TWIST_R + 0.003)
    a = end - np.linspace(2 * pi * turns, 0, int(64 * turns))
    sq = lambda v: np.sign(v) * np.abs(v) ** 0.3
    x, z = (center[0] + r * sq(np.cos(a)), center[1] + r * sq(np.sin(a)))
    y = y_end - drop * (end - a) / (2 * pi)
    return np.column_stack((x, y, z))

def cord_mesh(west, east, top, sag, gz, west_half, lamp):
    """Cordel tendido más las vueltas de amarre al poste oeste y al poste del farol (lamp = x, z, medio ancho).
    El tramo tendido sigue la curva de antes; sólo sus extremos se desvían unos centímetros hacia el amarre."""
    cord = tie_points(west, east, top, sag)
    lx, lz, lhalf = lamp
    west_wrap = _lashing((west, gz), west_half, 0.0, cord(west + west_half))
    lamp_end = atan2(gz - lz, -lhalf)
    lamp_wrap = _lashing((lx, lz), lhalf, lamp_end, cord(lx - lhalf))
    a, b = (west_wrap[-1], lamp_wrap[-1])
    xs = np.linspace(a[0], b[0], 160)
    s = (xs - a[0]) / (b[0] - a[0])
    span = np.column_stack((xs, cord(xs) + (1 - s) * (a[1] - cord(a[0])) + s * (b[1] - cord(b[0])), a[2] + s * (b[2] - a[2])))
    return join(_twisted(_resample(span, 0.01)), _twisted(_resample(west_wrap, 0.01)), _twisted(_resample(lamp_wrap, 0.01)))

def _pinked(a, b, teeth, depth):
    """Borde de tijera de picos de a hacia b (sin b): dientes que salen a la derecha de a->b."""
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    d = b - a
    out = np.array([d[1], -d[0]]) / np.linalg.norm(d)
    points = []
    for k in range(teeth):
        points.append(tuple(a + d * k / teeth))
        points.append(tuple(a + d * (k + 0.5) / teeth + out * depth))
    return points

def _sheet_outline():
    """Contorno de la tira en el plano de la hoja: X a lo largo del banderín (punta en -LENGTH, doblez desde 0),
    Y a lo ancho. Antihorario."""
    w, top = (WIDTH / 2, 3 * WRAP + FLAP)
    tip = (-LENGTH, 0.0)
    return _pinked(tip, (0.0, -w), TEETH, TOOTH) + [(0.0, -w), (top, -w + 0.02), (top, w - 0.02)] + _pinked((0.0, w), tip, TEETH, TOOTH)

def _fold():
    """Pliegues (X = 0, WRAP, 2 WRAP, 3 WRAP) en valle de 45° cada uno (hacia +Z): medio octógono que abraza el cordel."""
    creases = [((c, -1.0), (c, 1.0)) for c in (0.0, WRAP, 2 * WRAP, 3 * WRAP)]
    return (creases, kit.fold_frames(creases, [-pi / 4] * 4))
CORD_CENTER = (WRAP * (cos(pi / 4) - 1.2071067811865475), 0.0, WRAP * 2.414213562373095 / 2)

def _to_local():
    """Hoja -> banderín: el cordel en el origen, a lo largo de x, y el triángulo colgando hacia -y."""
    return R(pi / 2, 'z') @ T(*-np.array(CORD_CENTER))

def _decorations(kind):
    """Adorno de papel crema en el plano de la hoja (sobre la cara del triángulo)."""
    w = WIDTH / 2
    if kind == 0:
        k = 0.5
        return [kit.sheet([(-LENGTH * (1 - k * 0.35) + 0.0, 0.0), (-0.11, -w * k), (-0.11, w * k)], DECO_T)]
    if kind == 1:
        dots = ((-0.16, -0.085), (-0.16, 0.085), (-0.28, 0.0))
        return [kit.sheet([(x + 0.038 * cos(a), y + 0.038 * sin(a)) for a in np.linspace(0, 2 * pi, 14, endpoint=False)], DECO_T) for x, y in dots]
    x0, x1 = (-0.2, -0.13)
    y0, y1 = (w * (1 + x0 / LENGTH) - 0.012, w * (1 + x1 / LENGTH) - 0.012)
    return [kit.sheet([(x0, -y0), (x1, -y1), (x1, y1), (x0, y0)], DECO_T)]

def pennant_meshes(kind):
    """(banderín doblado, adorno a ambas caras) en el sistema del banderín."""
    outline = _sheet_outline()
    creases, frames = _fold()
    box = ((-LENGTH, -WIDTH / 2), (3 * WRAP + FLAP, WIDTH / 2))
    paper = kit.folded(outline, creases, frames, PAPER_T, box)
    lift = PAPER_T / 2 + DECO_T / 2 + 0.0006
    deco = bake([(m, T(0, 0, side * lift)) for m in _decorations(kind) for side in (1, -1)])
    local = _to_local().astype(np.float32)
    return (bake([(paper, local)]), bake([(deco, local)]))

def build(world, west, east, top, sag, gz, west_half, lamps, colors):
    """Cordel con sus amarres y los banderines (estáticos). El extremo este se ata al farol de `lamps` (x, y, z)
    más cercano a (east, gz); colors: los tres colores de papel de antes."""
    from escenario.objetos.paper_lantern import POLE_HALF
    lx, _, lz = min(lamps, key=lambda p: (p[0] - east) ** 2 + (p[2] - gz) ** 2)
    _mesh(world, 'bunting_cord', cord_mesh(west, east, top, sag, gz, west_half, (lx, lz, POLE_HALF)))
    world.add('bunting_cord', np.eye(4, dtype=np.float32), THREAD, material=5)
    for kind in range(3):
        if f'bunting_pennant_{kind}' not in world.meshes:
            paper, deco = pennant_meshes(kind)
            _mesh(world, f'bunting_pennant_{kind}', paper)
            _mesh(world, f'bunting_deco_{kind}', deco)
    cord = tie_points(west, east, top, sag)
    rng = np.random.default_rng(7)
    for i in range(COUNT):
        x = FIRST + i * STEP
        slope = atan2(cord(x + 0.01) - cord(x - 0.01), 0.02)
        swing = rng.uniform(-0.16, 0.16)
        m = T(x, float(cord(x)), gz) @ R(slope, 'z') @ R(swing, 'x')
        kind = i // 3 % 3
        world.add(f'bunting_pennant_{kind}', m, colors[i % 3], material=1)
        world.add(f'bunting_deco_{kind}', m, DECO, material=1, cast=False)
