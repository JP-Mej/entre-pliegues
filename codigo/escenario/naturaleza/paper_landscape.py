"Construye la cordillera en capas y la loma de cartulina."
from math import pi
import numpy as np
import geometria.paper_kit as kit
from escenario.landscape import HILL_X, HILL_Z, hill_rise
from geometria.math3d import rotate as R, translate as T
from escenario.edificios.paper_house import _mesh
CREAM = (0.97, 0.9, 0.71)
KRAFT = (0.78, 0.62, 0.42)
HAZE = ((0.57, 0.74, 0.75), (0.6, 0.76, 0.78))
FOOTHILL = ((0.3, 0.55, 0.45), (0.4, 0.62, 0.48))
SNOW = (0.92, 0.95, 0.98)
SNOW_CORE = (1.0, 0.99, 0.97)
BASE_Y = 0.02
SHEET = 0.05
PAGE_BACK = -10.88
MOUNTAINS = ((-16, 5, (0.29, 0.57, 0.53), -9.2, True), (-10, 7, (0.34, 0.64, 0.61), -10.3, True), (-3, 5, (0.49, 0.7, 0.57), -9.2, True), (5, 7, (0.36, 0.62, 0.62), -10.3, True), (13, 6, (0.27, 0.56, 0.58), -10.5, False), (18, 4, (0.47, 0.65, 0.53), -9.75, True))
HALF_WIDTH = {13: (3.4, 4.0)}
HILL_LAYERS = 14
HILL_TOP = 0.7
HILL_TONES = 4

def _mix(a, b, t):
    return tuple((float(x * (1 - t) + y * t) for x, y in zip(a, b)))

def _tent(rng, px, ph, left, right, soft=False):
    """Pico con laderas quebradas: para cada lado, puntos (distancia, altura) desde la cima hasta el pie.
    soft: colina redondeada (perfil coseno) en lugar de quiebres."""
    sides = []
    for reach in (left, right):
        if soft:
            sides.append([(reach * t, ph * np.cos(pi / 2 * t) ** 2) for t in np.linspace(0, 1, 13)])
            continue
        t1, t2 = (rng.uniform(0.16, 0.3), rng.uniform(0.5, 0.68))
        y1 = 1 - t1 * rng.uniform(0.85, 1.25)
        y2 = min(y1 - 0.08, rng.uniform(0.3, 0.48))
        sides.append([(0.0, ph), (t1 * reach, y1 * ph), (t2 * reach, y2 * ph), (reach, 0.0)])
    return (px, sides)

def _tent_height(tent, x):
    px, (left, right) = tent
    side, d = (left, px - x) if x < px else (right, x - px)
    for (d0, y0), (d1, y1) in zip(side, side[1:]):
        if d <= d1:
            return y0 + (y1 - y0) * (d - d0) / max(d1 - d0, 1e-09)
    return 0.0

def _simplify(points, tolerance):
    """Douglas-Peucker: deja los quiebres de la ladera como cortes de tijera rectos."""
    if len(points) < 3:
        return points
    a, b = (np.asarray(points[0]), np.asarray(points[-1]))
    d = b - a
    n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-09)
    dist = [abs(float((np.asarray(p) - a) @ n)) for p in points]
    k = int(np.argmax(dist))
    if dist[k] <= tolerance:
        return [points[0], points[-1]]
    return _simplify(points[:k + 1], tolerance)[:-1] + _simplify(points[k:], tolerance)

def ridge(rng, left, right, peaks, crags=0.05, soft=False):
    "Línea de cumbres de x = -left a x = right: envolvente de picos quebrados con pequeñas melladuras."
    tents = [_tent(rng, peaks[0][0], peaks[0][1], peaks[0][0] + left, right - peaks[0][0], soft)]
    for px, ph in peaks[1:]:
        reach = ph * (rng.uniform(3.5, 4.5) if soft else rng.uniform(1.25, 1.55))
        tents.append(_tent(rng, px, ph, min(reach, px + left), min(reach, right - px), soft))
    xs = np.linspace(-left, right, int((left + right) / 0.02) + 1)
    xs = np.unique(np.concatenate([xs, [p[0] for p in peaks]]))
    heights = [max((_tent_height(t, x) for t in tents)) for x in xs]
    line = _simplify([(float(x), float(y)) for x, y in zip(xs, heights)], 0.02 if soft else 0.012)
    tops = [px for px, ph in peaks if abs(max((_tent_height(t, px) for t in tents)) - ph) < 1e-06]
    rough = [line[0]]
    for a, b in zip(line, line[1:]):
        a, b = (np.asarray(a), np.asarray(b))
        length = float(np.linalg.norm(b - a))
        if length > 0.7 and min(a[1], b[1]) > 0.25 and (not soft):
            n = np.array([-(b - a)[1], (b - a)[0]]) / length
            rough.append(tuple(a + (b - a) * rng.uniform(0.35, 0.65) + n * rng.uniform(-crags, crags * 0.6)))
        rough.append(tuple(b))
        continue
    return ([(float(x), float(y)) for x, y in rough], tops)

def _height_on(line, x):
    xs = [p[0] for p in line]
    return float(np.interp(x, xs, [p[1] for p in line]))

def _crosses_once(polygon, a, b):
    """La recta a->b corta el contorno exactamente dos veces (una entrada y una salida)."""
    d = np.subtract(b, a)
    sides = [np.sign(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) for p in polygon]
    sides = [s for s in sides if s]
    return sum((s != t for s, t in zip(sides, sides[1:] + sides[:1]))) == 2

def creases(rng, line, tops, polygon):
    """Pliegues de la capa: monte por cada cima y valle por la quebrada entre dos cimas.

    Devuelve [(abajo, arriba)] de izquierda a derecha y el signo de cada uno (+1 monte, -1 valle)."""
    marks = [(x, 1) for x in tops]
    for x0, x1 in zip(tops, tops[1:]):
        inner = [p for p in line if x0 < p[0] < x1]
        if inner:
            marks.append((min(inner, key=lambda p: p[1])[0], -1))
    marks.sort()
    result, signs = ([], [])
    for x, sign in marks:
        y = _height_on(line, x)
        for lean in (rng.uniform(-0.16, 0.16) if sign > 0 else rng.uniform(-0.06, 0.06), 0.0):
            bottom, top = ((x + lean * y, 0.0), (x, y))
            if _crosses_once(polygon, bottom, top) and (not result or bottom[0] > result[-1][0][0] + 0.3):
                break
        else:
            continue
        if signs and signs[-1] == sign:
            continue
        result.append((bottom, top))
        signs.append(sign)
    return (result, signs)

def snow_caps(rng, line, tops, depth, core=False):
    """Láminas de nieve rasgada sobre las cimas: siguen la cresta y terminan en un borde roto con lenguas."""
    caps = []
    for px in tops:
        ph = _height_on(line, px)
        drop = depth * ph
        k = min(range(len(line)), key=lambda i: abs(line[i][0] - px))
        ends = []
        for step, cut in ((-1, ph - drop * rng.uniform(0.85, 1.15)), (1, ph - drop * rng.uniform(0.85, 1.15))):
            i = k
            while 0 <= i + step < len(line) and line[i + step][1] > cut:
                i += step
            if not 0 <= i + step < len(line):
                break
            (x0, y0), (x1, y1) = (line[i], line[i + step])
            t = (y0 - cut) / max(y0 - y1, 1e-09)
            ends.append((i, (x0 + (x1 - x0) * t, cut)))
        if len(ends) < 2:
            continue
        (il, left), (ir, right) = ends
        top = [left] + line[il:ir + 1] + [right]
        torn = kit.torn_edge(left, right, rng, step=0.08, rough=0.05 if core else 0.03, sway=-(0.2 if core else 0.14) * drop)
        torn = [(x, min(y, _height_on(line, x) - 0.03)) for x, y in torn]
        caps.append(top[::-1] + torn)
        continue
    return caps

def _layer(world, name, line, origin, color, frames=None, cuts=(), snow=(), keep=None, **props):
    "Coloca una capa (cresta + base) y su nieve; frames/cuts: pliegues (ninguno = lámina plana). keep: recta (abajo, arriba) en coordenadas de la capa; sólo queda lo de su izquierda ."
    polygon = kit.ccw([(line[0][0], 0.0), (line[-1][0], 0.0)] + line[::-1])
    if keep is not None:
        polygon = kit.ccw(kit.clip_halfplane(polygon, *keep))
        snow = tuple(((tuple((c for c in caps if kit.clip_halfplane(*(c, *keep)) == [tuple(map(float, p)) for p in c])), lift, tone) for caps, lift, tone in snow))
    box = (np.min(polygon, 0), np.max(polygon, 0))
    frames = frames if frames is not None else [np.eye(4)]
    mesh = _mesh(world, name, kit.folded(polygon, list(cuts), frames, SHEET, box))
    world.add(mesh, origin, color, **props)
    for k, (caps, lift, tone) in enumerate(snow):
        for j, cap in enumerate(caps):
            piece = _mesh(world, f'{name}_nieve{k}{j}', kit.folded(cap, list(cuts), frames, 0.014, None, lift))
            world.add(piece, origin, tone, cast=False)

def _fold_fit(cuts, signs, polygon, budget, angle=0.34):
    """Marcos de los pliegues con el mayor ángulo que deja la capa dentro de `budget` de profundidad."""
    if not cuts:
        return ([np.eye(4)], 0.0)
    while True:
        angles = [2 * angle * s for s in signs]
        frames = kit.fold_frames(cuts, angles, -angle * signs[0])
        z = []
        for k, f in enumerate(frames):
            face = polygon
            if k > 0:
                face = kit.clip_halfplane(face, *cuts[k - 1], keep_left=False)
            if k < len(cuts) and len(face) >= 3:
                face = kit.clip_halfplane(face, *cuts[k], keep_left=True)
            if len(face) >= 3:
                p = np.c_[np.asarray(face), np.zeros(len(face)), np.ones(len(face))]
                z.extend((p @ np.asarray(f).T)[:, 2])
            continue
        if max(z) - min(z) <= budget or angle < 0.08:
            return (frames, -(max(z) + min(z)) / 2)
        angle *= 0.9

def mountains(world):
    """Cordillera de pliegues: tres capas de cartulina por montaña (ver el docstring del módulo)."""
    cleft = _cleft()
    for index, (x, h, color, depth, foothills) in enumerate(MOUNTAINS):
        world._group = f'montaña {x}'
        keep = {part: tuple(((px - x, py) for px, py in line)) for part, line in cleft.get(x, {}).items()}
        rng = np.random.default_rng(310 + index)
        left, right = HALF_WIDTH.get(x, (4.0, 4.0))
        side = 1 if index % 2 else -1
        back_z = max(depth - 0.38, PAGE_BACK + SHEET / 2 + 0.01)
        line, tops = ridge(rng, left + 0.3, right + 0.3, [(-side * 0.7, h), (side * 2.3, h * rng.uniform(0.62, 0.74))])
        caps = ((snow_caps(rng, line, tops, 0.15, core=True), SHEET / 2 + 0.008, SNOW_CORE), (snow_caps(rng, line, tops, 0.12), SHEET / 2 + 0.022, SNOW))
        _layer(world, f'montaña_{x}_fondo', line, T(x, BASE_Y, back_z), HAZE[index % 2], snow=caps)
        brace_depth = min(0.3, back_z - SHEET / 2 - PAGE_BACK)
        if brace_depth > 0.12:
            brace = _mesh(world, f'montaña_{x}_escuadra', kit.sheet([(0, 0), (brace_depth, 0), (0, _height_on(line, 0) * 0.4)], 0.03))
            for bx in (-0.9, 0.9):
                world.add(brace, T(x + bx, BASE_Y, back_z - SHEET / 2) @ R(pi / 2, 'y'), KRAFT, cast=False)
        peaks = [(0.0, h * 0.9), (side * rng.uniform(1.7, 2.1), h * rng.uniform(0.55, 0.66)), (-side * rng.uniform(2.2, 2.6), h * rng.uniform(0.3, 0.4))]
        line, tops = ridge(rng, left, right, peaks)
        polygon = kit.ccw([(line[0][0], 0.0), (line[-1][0], 0.0)] + line[::-1])
        cuts, signs = creases(rng, line, tops, polygon)
        frames, shift = _fold_fit(cuts, signs, polygon, 0.3)
        big = [px for px in tops if _height_on(line, px) > 0.6 * h]
        caps = ((snow_caps(rng, line, big, 0.15, core=True), SHEET / 2 + 0.01, SNOW_CORE), (snow_caps(rng, line, big, 0.12), SHEET / 2 + 0.026, SNOW))
        _layer(world, f'montaña_{x}', line, T(x, BASE_Y, depth + shift), color, frames, cuts, caps, keep.get('main'), inspect=True)
        if not foothills:
            continue
        front_z = depth + 0.4
        hills = [(side * rng.uniform(0.6, 1.2), h * 0.4), (-side * rng.uniform(1.6, 2.2), h * rng.uniform(0.26, 0.32)), (side * rng.uniform(2.6, 3.0), h * rng.uniform(0.2, 0.26))]
        line, tops = ridge(rng, left + 0.2, right + 0.2, hills, soft=True)
        _layer(world, f'montaña_{x}_estribaciones', line, T(x, BASE_Y, front_z), FOOTHILL[index % 2], keep=keep.get('foothills'))
        tab = _mesh(world, 'kit_glue_tab', kit.glue_tab())
        for tx in np.linspace(-1.8, 1.8, 4):
            if 'foothills' in keep and tx + 0.2 > keep['foothills'][0][0]:
                continue
            else:
                world.add(tab, T(x + tx, 0.012, front_z + SHEET / 2) @ R(pi / 2, 'x'), KRAFT, cast=False)

def _cleft():
    """Rectas de la hendidura por donde baja el río, si está el agua de papel (paper_waterfall.CLEFT)."""
    import escenario.world as world_module
    if not getattr(world_module, 'PAPER_WATER', False):
        return {}
    from escenario.naturaleza.paper_waterfall import CLEFT
    return CLEFT

def contour(level, samples=96, rng=None, rise=hill_rise, center=None, reach=(4.0, 2.5)):
    "Curva de nivel de `rise` alrededor de la cima (por defecto la loma), en coordenadas locales (dx, dz)."
    cx, cz = center or (HILL_X, HILL_Z)
    points = []
    phase = rng.uniform(0, 2 * pi, 2) if rng is not None else (0.0, 0.0)
    for a in np.linspace(0, 2 * pi, samples, endpoint=False):
        dx, dz = (reach[0] * np.cos(a), reach[1] * np.sin(a))
        lo, hi = (0.0, 1.0)
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if rise(cx + mid * dx, cz + mid * dz) >= level else (lo, mid)
        cut = 1 - 0.012 * (1.6 + np.sin(3 * a + phase[0]) + 0.6 * np.sin(7 * a + phase[1])) if rng is not None else 1
        points.append((float(lo * cut * dx), float(lo * cut * dz)))
        continue
    return points

def hill(world):
    """Loma de capas de cartón verde apiladas como curvas de nivel (ver el docstring del módulo)."""
    world._group = 'loma'
    step = HILL_TOP / HILL_LAYERS
    rng = np.random.default_rng(77)
    low, high = ((0.45, 0.66, 0.35), (0.66, 0.8, 0.45))
    box = ((-4.0, -2.5), (4.0, 2.5))
    for k in range(1, HILL_LAYERS):
        level = k * step
        points = [(dx, -dz) for dx, dz in contour(level, rng=rng)]
        if abs(kit._signed_area(points)) < 0.02:
            continue
        mesh = _mesh(world, f'loma_capa_{k}', kit.silhouette(points, step, box))
        tone = _mix(low, high, (k - 1) * HILL_TONES // (HILL_LAYERS - 1) / (HILL_TONES - 1))
        world.add(mesh, T(HILL_X, 0.08 + (k - 0.5) * step, HILL_Z) @ R(-pi / 2, 'x'), tone, inspect=True)

def knoll(world):
    "Colinita del molino : capas de cartón verde como la loma, pero chica y con la cima plana (`landscape.knoll_rise`), donde apoya el poste del molino. Usa los mismos tonos que la loma: no suma lotes."
    from escenario.landscape import KNOLL_RX, KNOLL_RZ, KNOLL_TOP, KNOLL_X, KNOLL_Z, knoll_rise
    world._group = 'colinita'
    step = HILL_TOP / HILL_LAYERS
    layers = int(round(KNOLL_TOP / step))
    rng = np.random.default_rng(79)
    low, high = ((0.45, 0.66, 0.35), (0.66, 0.8, 0.45))
    box = ((-KNOLL_RX, -KNOLL_RZ), (KNOLL_RX, KNOLL_RZ))
    for k in range(1, layers + 1):
        level = min(k * step, KNOLL_TOP - 1e-06)
        points = [(dx, -dz) for dx, dz in contour(level, rng=rng, rise=knoll_rise, center=(KNOLL_X, KNOLL_Z), reach=(KNOLL_RX, KNOLL_RZ))]
        mesh = _mesh(world, f'colinita_capa_{k}', kit.silhouette(points, step, box))
        tone = _mix(low, high, (k - 1) * HILL_TONES // layers / (HILL_TONES - 1))
        world.add(mesh, T(KNOLL_X, 0.08 + (k - 0.5) * step, KNOLL_Z) @ R(-pi / 2, 'x'), tone, inspect=True)
