"Construye el césped, las losas y los caminos de cartulina del pueblo."
from math import pi, sin
import numpy as np
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from geometria.math3d import rotate as R, scale as S, translate as T
CREAM = (0.97, 0.9, 0.71)
GRASS = (0.65, 0.77, 0.38)
LAWNS = (dict(outline=((-18, 8), (-12, 9), (-4, 8), (-2, 3), (-3, -6), (-9, -9), (-18, -7)), top=GRASS, under=(0.47, 0.63, 0.31), shift=(-0.1, 0.12), seed=11), dict(outline=((34.2, -8.2), (27, -8.9), (20, -8.4), (13, -9), (5, -8), (3, -3), (4, 6), (10, 9), (20, 8.6), (27, 9), (34.2, 8.3)), top=(0.71, 0.8, 0.43), under=(0.52, 0.67, 0.33), shift=(0.12, -0.1), seed=12))
FIBER = (0.96, 0.95, 0.86)
UNDER_Y, FIBER_Y, TOP_Y = ((0.01, 0.034), (0.034, 0.045), (0.045, 0.068))
TUFT_GREENS = ((0.4, 0.61, 0.3), (0.33, 0.54, 0.29), (0.58, 0.7, 0.31))
TUFT_STEP = 1.3
TUFT_VARIANTS = 4
PATH_TONES = ((0.95, 0.81, 0.56), (0.93, 0.77, 0.52), (0.96, 0.85, 0.63), (0.9, 0.78, 0.57))
BANK_TONES = ((0.9, 0.82, 0.6), (0.86, 0.78, 0.57), (0.93, 0.86, 0.66))
CASTLE_TONES = (CREAM, (0.94, 0.86, 0.66), (0.98, 0.93, 0.79))
SIDE_TONES = ((0.93, 0.83, 0.62), (0.89, 0.79, 0.6), (0.95, 0.88, 0.7))
PLAZA_TONES = ((0.92, 0.84, 0.69), (0.87, 0.79, 0.66), (0.95, 0.89, 0.76), (0.83, 0.76, 0.65))
PLAZA_JOINT = (0.74, 0.62, 0.45)
EXPLANADE_TONES = ((0.97, 0.95, 0.88), (0.93, 0.91, 0.84), (0.99, 0.97, 0.92))
EXPLANADE_JOINT = (0.82, 0.76, 0.64)
BASE_Y = (0.069, 0.085)
KRAFT = (0.72, 0.57, 0.38)
FLAP = (0.99, 0.95, 0.84)
STONE_VARIANTS = 6

def _mesh(world, name, data):
    """Registra la malla una sola vez. Se crea con `world.Mesh` (no `renderer.Mesh`) para respetar la malla de
    CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh)."""
    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def _flat(y):
    """Lámina del kit (plano XY, normal +Z) tendida en el suelo: x -> x del mundo, y -> -z, normal -> +y."""
    return T(0, y, 0) @ R(-pi / 2, 'x')

def _xz_to_sheet(points):
    return [(x, -z) for x, z in points]

def lawns(world, paper=True):
    if not paper:
        return flat_lawns(world)
    for index, lawn in enumerate(LAWNS):
        rng = np.random.default_rng(lawn['seed'])
        base = kit.rounded_outline(_xz_to_sheet(lawn['outline']), 0.9)
        center = base.mean(0)
        uv = (base.min(0), base.max(0))
        under = kit.ragged_outline(base, rng, step=0.2, torn=0.0, cut=0.13, cut_step=1.1, offset=0.3, center=center)
        under += np.array(lawn['shift']) * (1, -1)
        top = kit.ragged_outline(base, rng, step=0.09, torn=0.07, cut=0.12, cut_step=1.4, center=center)
        fiber = kit.ragged_outline(top, rng, step=0.09, torn=0.05, offset=0.06, center=center)
        for layer, outline, (y0, y1), color in (('under', under, UNDER_Y, lawn['under']), ('fiber', fiber, FIBER_Y, FIBER), ('top', top, TOP_Y, lawn['top'])):
            name = _mesh(world, f'ground_lawn_{index}_{layer}', kit.star_sheet(outline, y1 - y0, center, uv))
            world.add(name, _flat((y0 + y1) / 2), color)
        continue
    tufts(world)

def flat_lawns(world):
    "Construye dos islas lisas de césped de cartulina."
    lawn = pg.cutout([(-18, -8), (-12, -9), (-4, -8), (-2, -3), (-3, 6), (-9, 9), (-18, 7)])
    import escenario.world as world_module
    world.meshes['lawn'] = world_module.Mesh(lawn)
    world.add('lawn', T(0, 0.035, 0) @ R(-pi / 2, 'x'), GRASS)
    world.add('lawn', T(1, 0.04, 0) @ R(pi, 'y') @ R(-pi / 2, 'x'), (0.71, 0.8, 0.43))

def _inside(outline, x, z, margin):
    """Punto dentro del polígono XZ y a más de `margin` de su borde."""
    a = np.asarray(outline, np.float64)
    b = np.roll(a, -1, 0)
    d = b - a
    p = np.array([x, z])
    t = np.clip(((p - a) * d).sum(1) / (d * d).sum(1), 0, 1)
    if np.min(np.linalg.norm(p - a - t[:, None] * d, axis=1)) < margin:
        return False
    crosses = (a[:, 1] > z) != (b[:, 1] > z)
    with np.errstate(divide='ignore', invalid='ignore'):
        hit = x < a[:, 0] + (z - a[:, 1]) * d[:, 0] / d[:, 1]
    return bool(np.count_nonzero(crosses & hit) % 2)

def tuft_free(world, x, z):
    """¿Se puede poner una mata de hierba en (x, z) sin tapar caminos, puertas, agua ni zonas de juego?"""
    from escenario.collisions import blocked
    from escenario.landscape import on_hill
    from escenario.map_layout import reserved_access, river_blocks
    from escenario.village_layout import houses_in_order
    if not any((_inside(lawn['outline'], x, z, 0.6) for lawn in LAWNS)):
        return False
    if reserved_access(x, z) or river_blocks(x, z, 0.9) or blocked(world.obstacles, x, z):
        return False
    if on_hill(x, z, 0.4):
        return False
    for _, h in houses_in_order():
        if abs(x - h['x']) < h['width'] / 2 + 0.6:
            if h['z'] - 2.3 < z < h['z'] + 2.9:
                return False
    return True

def _tuft_mesh(rng):
    """Mata de hierba: tres tiras en flecos, abiertas en abanico alrededor del centro."""
    parts = []
    turn = rng.uniform(0, 2 * pi)
    for k in range(3):
        n = int(rng.integers(4, 7))
        heights = rng.uniform(0.09, 0.22, n) * (1.15 if k == 0 else 1.0)
        saw = rng.uniform(-0.03, 0.03)
        lean = saw + rng.uniform(-0.02, 0.02, n)
        strip = kit.fringe(rng.uniform(0.2, 0.3), 0.022, heights, lean, 0.012)
        model = R(turn + k * 2.09 + rng.uniform(-0.3, 0.3)) @ T(0, 0, rng.uniform(0.02, 0.05)) @ R(rng.uniform(0.12, 0.38), 'x')
        parts.append((strip, model))
        continue
    return pg.bake(parts)

def tufts(world):
    rng = np.random.default_rng(23)
    names = [_mesh(world, f'ground_tuft_{k}', _tuft_mesh(rng)) for k in range(TUFT_VARIANTS)]
    for gx in np.arange(-17.6, 34, TUFT_STEP):
        for gz in np.arange(-8.8, 9, TUFT_STEP):
            x = float(gx + rng.uniform(-0.42, 0.42) * TUFT_STEP)
            z = float(gz + rng.uniform(-0.42, 0.42) * TUFT_STEP)
            pick, color, yaw, size = (rng.integers(TUFT_VARIANTS), rng.integers(len(TUFT_GREENS)), rng.uniform(0, 2 * pi), rng.uniform(0.8, 1.25))
            if not tuft_free(world, x, z):
                continue
            world.add(names[pick], T(x, TOP_Y[1] - 0.006, z) @ R(yaw) @ S(size), TUFT_GREENS[color])

def _rotate_axis(axis, angle):
    """Rotación 4x4 alrededor de un eje unitario que pasa por el origen (Rodrigues)."""
    a = np.asarray(axis, np.float64)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = np.eye(3) + sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return m

def _stone_outline(rng):
    """Silueta de piedra de papel en radio ~1: pocas tijeretadas rectas con las puntas apenas romas."""
    corners = int(rng.integers(8, 12))
    angles = (np.arange(corners) + rng.uniform(-0.3, 0.3, corners)) * 2 * pi / corners
    radii = rng.uniform(0.86, 1.07, corners)
    pts = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    nxt = np.roll(pts, -1, 0)
    return np.stack((0.8 * pts + 0.2 * nxt, 0.2 * pts + 0.8 * nxt), 1).reshape(-1, 2)

def _stone_meshes(world, rng, k):
    "Mallas de la variante k (silueta unitaria, grosor real): cartón de base, papel de arriba y la versión con la esquina doblada (papel recortado + solapa)."
    outline = _stone_outline(rng)
    lip = outline * rng.uniform(1.05, 1.1) + rng.uniform(-0.05, 0.05, 2)
    base = _mesh(world, f'ground_stone_{k}_base', pg.bake([(kit.star_sheet(lip, 0.03, (0, 0)), T(0, 0, -0.0125))]))
    top = _mesh(world, f'ground_stone_{k}_top', pg.bake([(kit.star_sheet(outline, 0.026, (0, 0)), T(0, 0, 0.0145))]))
    angle = rng.uniform(0, 2 * pi)
    d = np.array([np.cos(angle), np.sin(angle)])
    limit = float((outline @ d).max()) - rng.uniform(0.34, 0.42)
    keep, piece = kit.clip_outline(outline, d, limit)
    folded = piece - 2 * (piece @ d - limit)[:, None] * d
    hinge = np.array([*d * limit, 0.0335])
    fold = T(*hinge) @ _rotate_axis((-d[1], d[0], 0), 0.1) @ T(*-hinge) @ T(0, 0, 0.0335)
    cut = _mesh(world, f'ground_stone_{k}_cut', pg.bake([(kit.star_sheet(keep, 0.026), T(0, 0, 0.0145))]))
    flap = _mesh(world, f'ground_stone_{k}_flap', pg.bake([(kit.star_sheet(folded, 0.012), fold)]))
    return (base, top, cut, flap)

def _stone(world, variants, index, frame, sx, sy, tones, dog_ear=False):
    base, top, cut, flap = variants[index % len(variants)]
    m = frame @ S(sx, sy, 1)
    world.add(base, m, KRAFT)
    tone = tones[(index * 7 + index // 3) % len(tones)]
    if dog_ear:
        world.add(cut, m, tone)
        world.add(flap, m, FLAP)
        return
    world.add(top, m, tone)

def paths(world, paper=True):
    if not paper:
        return flat_paths(world)
    from escenario.map_layout import avenue_stones, path_stones, river_banks, side_stones
    rng = np.random.default_rng(31)
    variants = [_stone_meshes(world, rng, k) for k in range(STONE_VARIANTS)]
    for i, (x, z, heading) in enumerate(path_stones(True)):
        frame = T(x, 0.1, z) @ R(-pi / 2, 'x') @ R(0.15 * sin(x)) @ R(0.35 * sin(3.7 * i) - heading, 'z')
        _stone(world, variants, i, frame, 0.65, 0.45, PATH_TONES, dog_ear=i % 5 == 2)
    import escenario.world as world_module
    if world_module.PAPER_ROCKS:
        import escenario.naturaleza.paper_rocks as paper_rocks
        from escenario.map_layout import RIVER_END
        open_ends = world_module.PAPER_WATER
        paper_rocks.river_rim(world, lambda x, z: abs(z - 2.4) < 1.25 or (open_ends and abs(z) > RIVER_END + 0.02))
    else:
        for i, (x, z, yaw) in enumerate(river_banks()):
            frame = T(x, 0.13, z) @ R(yaw) @ R(-pi / 2, 'x') @ R(0.3 * sin(2.3 * i), 'z')
            size = 0.92 + 0.14 * sin(1.7 * i)
            _stone(world, variants, i + 3, frame, 0.23 * size, 0.32 * size, BANK_TONES)
    for i, frame in enumerate(_castle_frames(avenue_stones(), 0.085)):
        _stone(world, variants, i + 1, frame @ R(0.2 * sin(2.9 * i), 'z'), 0.4, 0.3, CASTLE_TONES, dog_ear=i == 4)
    stones = side_stones()
    for i, frame in enumerate(_castle_frames([(x, z) for x, z, _ in stones], 0.085)):
        heading = stones[i][2]
        _stone(world, variants, i + 2, frame @ R(pi / 2 - heading + 0.25 * sin(5.3 * i), 'z'), 0.32, 0.25, SIDE_TONES, dog_ear=i % 7 == 3)
    plaza(world, variants)
    explanade(world)

def _castle_frames(path, lift=0.15):
    """Marco de cada losa apoyada en la pendiente de las lomas: x local hacia +x, y local hacia -z y la normal
    hacia arriba. `lift`: altura del marco sobre el suelo llano."""
    from escenario.landscape import hill_rise
    frames = []
    for x, z in path:
        e = 0.03
        dx = (hill_rise(x + e, z) - hill_rise(x - e, z)) / (2 * e)
        dz = (hill_rise(x, z + e) - hill_rise(x, z - e)) / (2 * e)
        normal = np.array([-dx, 1.0, -dz])
        normal /= np.linalg.norm(normal)
        right = np.array([1.0, dx, 0.0])
        right /= np.linalg.norm(right)
        frame = T(x, lift + hill_rise(x, z), z)
        frame[:3, :3] = np.column_stack((right, np.cross(normal, right), normal))
        frames.append(frame)
        continue
    return frames

def _base_sheet(world, name, outline, rng, color):
    """Cartulina de base recortada a tijera (contorno XZ), tendida bajo las losetas: hace de junta."""
    sheet = kit.ragged_outline(_xz_to_sheet(outline), rng, step=0.12, torn=0.0, cut=0.05, cut_step=0.7)
    mesh = _mesh(world, name, kit.star_sheet(sheet, BASE_Y[1] - BASE_Y[0]))
    world.add(mesh, _flat(sum(BASE_Y) / 2), color, material=2)

def plaza(world, variants):
    """Empedrado de la plaza central: anillos de losetas de papel alrededor de la fuente. Cada anillo es una
    elipse que pasa del círculo del pilón a la elipse de la plaza; las losetas se traban entre anillos."""
    from escenario.village_layout import FOUNTAIN_RADIUS, PLAZA, PLAZA_RADII
    cx, cz = PLAZA
    rx, rz = PLAZA_RADII
    rng = np.random.default_rng(41)
    angles = np.linspace(0, 2 * pi, 64, endpoint=False)
    _base_sheet(world, 'ground_plaza_base', [(cx + rx * np.cos(a), cz + rz * np.sin(a)) for a in angles], rng, PLAZA_JOINT)
    inner = FOUNTAIN_RADIUS + 0.08
    spacing = 0.3
    index = 0
    for k, s in enumerate((0.2, 0.5, 0.8)):
        a, b = (inner + s * (rx - inner), inner + s * (rz - inner))
        perimeter = pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
        count = int(round(perimeter / 0.5))
        for i in range(count):
            t = 2 * pi * (i + 0.5 * (k % 2)) / count + rng.uniform(-0.02, 0.02)
            x, z = (cx + a * np.cos(t), cz + b * np.sin(t))
            tangent = np.array([-a * np.sin(t), b * np.cos(t)])
            tangent /= np.linalg.norm(tangent)
            radial = spacing * np.hypot((rx - inner) * np.cos(t), (rz - inner) * np.sin(t))
            frame = T(x, 0.105, z) @ R(-pi / 2, 'x') @ R(float(np.arctan2(-tangent[1], tangent[0])), 'z')
            _stone(world, variants, index + 3, frame, perimeter / count * 0.42, radial * 0.42, PLAZA_TONES, dog_ear=index % 11 == 5)
            index += 1
            continue
        continue

def explanade(world):
    """Explanada clara delante del museo: losas cuadradas de cartulina en cuadrícula sobre su base."""
    from escenario.village_layout import EXPLANADE
    x0, x1, z0, z1 = EXPLANADE
    rng = np.random.default_rng(43)
    _base_sheet(world, 'ground_explanade_base', kit.rounded_outline(((x0, z0), (x1, z0), (x1, z1), (x0, z1)), 0.25), rng, EXPLANADE_JOINT)
    columns, rows = (6, 3)
    w, d = ((x1 - x0) / columns, (z1 - z0) / rows)
    tiles = []
    for k in range(3):
        corners = [(sx * 0.46 + rng.uniform(-0.015, 0.015), sy * 0.46 + rng.uniform(-0.015, 0.015)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        tiles.append(_mesh(world, f'ground_explanade_tile_{k}', kit.sheet(corners, 0.026)))
    for j in range(rows):
        for i in range(columns):
            x, z = (x0 + (i + 0.5) * w, z0 + (j + 0.5) * d)
            frame = T(x, 0.098, z) @ R(-pi / 2, 'x') @ R(rng.uniform(-0.03, 0.03), 'z') @ S(w * 0.97, d * 0.97, 1)
            world.add(tiles[(i + 2 * j) % 3], frame, EXPLANADE_TONES[(i * 2 + j) % 3], material=1)

def flat_paths(world):
    "Construye caminos con discos de papel."
    from escenario.edificios.castle_layout import PATH
    from escenario.map_layout import path_stones, river_banks
    for x, z in path_stones():
        world.disk(T(x, 0.1, z) @ R(-pi / 2, 'x') @ R(0.15 * sin(x)), 0.65, 0.45, (0.95, 0.81, 0.56))
    for x, z, yaw in river_banks():
        world.disk(T(x, 0.13, z) @ R(yaw) @ R(-pi / 2, 'x'), 0.23, 0.32, (0.9, 0.82, 0.6))
    for frame in _castle_frames(PATH):
        world.disk(frame, 0.43, 0.31, CREAM)
