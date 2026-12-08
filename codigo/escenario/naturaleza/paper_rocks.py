"Rocas de papel plegado : poliedros de pocas caras, como una piedra de papercraft."
from math import cos, pi, sin
import numpy as np
from geometria.math3d import rotate as R, scale as S, translate as T
CREAM = (0.97, 0.9, 0.71)
TONES = ((0.7, 0.68, 0.62), (0.6, 0.61, 0.6), (0.76, 0.7, 0.58), (0.55, 0.59, 0.63), (0.66, 0.6, 0.52))
SHADES = {'top': 1.12, 'mid': 0.95, 'low': 0.8}
VARIANTS = 8
LAWN_TOP = 0.068

def _mesh(world, name, data):
    """Registra la malla una sola vez. Se crea con `world.Mesh` (no `renderer.Mesh`) para respetar la malla de
    CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh)."""
    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def ground_top(x, z):
    """Altura de la cara de arriba del suelo plano en (x, z): el pasto de papel o la hoja del libro (y = 0).
    Usa los mismos contornos de las islas de pasto que paper_ground (sin su borde rasgado)."""
    from escenario.naturaleza.paper_ground import LAWNS
    for lawn in LAWNS:
        a = np.asarray(lawn['outline'], np.float64)
        b = np.roll(a, -1, 0)
        crosses = (a[:, 1] > z) != (b[:, 1] > z)
        with np.errstate(divide='ignore', invalid='ignore'):
            hit = x < a[:, 0] + (z - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        if np.count_nonzero(crosses & hit) % 2:
            return LAWN_TOP
    return 0.0

def _ring(rng, count, radius, jitter, height, height_jitter, turn=0.0, center=(0.0, 0.0)):
    """Anillo de `count` puntos alrededor del eje (ángulos y radios algo desparejos), ordenado por ángulo."""
    angles = (np.arange(count) + turn + rng.uniform(-jitter, jitter, count)) * 2 * pi / count
    radii = radius * rng.uniform(0.86, 1.12, count)
    ys = height + rng.uniform(-height_jitter, height_jitter, count)
    points = np.column_stack((center[0] + radii * np.cos(angles), ys, center[1] + radii * np.sin(angles)))
    return (points, angles % (2 * pi))

def _stitch(a, angles_a, b, angles_b):
    """Triángulos entre dos anillos de distinta cantidad de puntos, avanzando por el ángulo menor."""
    order_a, order_b = (np.argsort(angles_a), np.argsort(angles_b))
    a, b = (a[order_a], b[order_b])
    ext_a = np.r_[angles_a[order_a], angles_a[order_a][0] + 2 * pi]
    ext_b = np.r_[angles_b[order_b], angles_b[order_b][0] + 2 * pi]
    na, nb = (len(a), len(b))
    i = j = 0
    triangles = []
    while i < na or j < nb:
        if j >= nb or (i < na and ext_a[i + 1] <= ext_b[j + 1]):
            triangles.append((a[i % na], a[(i + 1) % na], b[j % nb]))
            i += 1
        else:
            triangles.append((a[i % na], b[(j + 1) % nb], b[j % nb]))
            j += 1
    return triangles

def _fan(ring, angles, apex):
    order = np.argsort(angles)
    ring = ring[order]
    return [(apex, p, q) for p, q in zip(ring, np.roll(ring, -1, 0))]

def rock_faces(rng):
    """Triángulos (en el mundo de la roca, radio ~1, base en y=0) de una roca facetada al azar."""
    sides = int(rng.integers(5, 8))
    height = rng.uniform(0.55, 0.95)
    bottom, angles_bottom = _ring(rng, sides, 0.82, 0.22, 0.0, 0.0)
    middle, angles_middle = _ring(rng, sides, 1.0, 0.2, height * rng.uniform(0.38, 0.55), height * 0.08, turn=0.5)
    lean = rng.uniform(-0.18, 0.18, 2)
    top_count = max(3, sides - int(rng.integers(2, 4)))
    top, angles_top = _ring(rng, top_count, rng.uniform(0.38, 0.55), 0.2, height * 0.9, height * 0.1, turn=rng.uniform(0, 1), center=lean)
    apex = np.array([lean[0] * 1.2, height * rng.uniform(0.98, 1.06), lean[1] * 1.2])
    apex[1] = max(apex[1], top[:, 1].max() + height * 0.05)
    triangles = _stitch(bottom, angles_bottom, middle, angles_middle)
    triangles += _stitch(middle, angles_middle, top, angles_top)
    if rng.uniform() < 0.5:
        cap = top.mean(0)
        cap[1] = top[:, 1].max() + height * 0.02
        triangles += _fan(top, angles_top, cap)
    else:
        triangles += _fan(top, angles_top, apex)
    triangles += _fan(bottom, angles_bottom, np.array([0.0, 0.0, 0.0]))
    return triangles

def rock_meshes(rng):
    """Mallas (top, mid, low) de una roca: cada cara con su normal plana y su textura proyectada en su plano.
    Las caras se reparten en tres hojas de tono: las que miran arriba, y las laterales al azar en dos tonos."""
    faces = rock_faces(rng)
    center = np.mean([p for tri in faces for p in tri], 0) * (1, 0.6, 1)
    groups = {'top': [], 'mid': [], 'low': []}
    for tri in faces:
        a, b, c = (np.asarray(p, np.float64) for p in tri)
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if size < 1e-09:
            continue
        normal /= size
        if normal @ ((a + b + c) / 3 - center) < 0:
            b, c, normal = (c, b, -normal)
        if normal[1] > 0.55:
            key = 'top'
        else:
            key = 'mid' if rng.uniform() < 0.55 else 'low'
        tangent = (b - a) / np.linalg.norm(b - a)
        bitangent = np.cross(normal, tangent)
        for p in (a, b, c):
            groups[key].append((*p, *normal, (p - a) @ tangent * 0.8 + 0.5, (p - a) @ bitangent * 0.8 + 0.5))
        continue
    meshes = {}
    for key, rows in groups.items():
        if rows:
            vertices = np.array(rows, np.float32)
            meshes[key] = (vertices, np.arange(len(vertices), dtype=np.uint32))
    return meshes

def variants(world):
    """Registra VARIANTS rocas distintas (siempre las mismas) y devuelve sus nombres de malla por hoja."""
    rng = np.random.default_rng(57)
    result = []
    for k in range(VARIANTS):
        result.append({key: _mesh(world, f'paper_rock_{k}_{key}', data) for key, data in rock_meshes(rng).items()})
    return result

def place(world, rocks, index, x, y, z, size, yaw, tone, squash=1.0, tilt=(0.0, 0.0)):
    """Una roca de la variante `index`, base apoyada en y (algo hundida), radio ~size."""
    model = T(x, y, z) @ R(yaw) @ R(tilt[0], 'x') @ R(tilt[1], 'z') @ S(size, size * squash, size)
    for key, name in rocks[index % len(rocks)].items():
        world.add(name, model, tuple((min(1.0, c * SHADES[key]) for c in tone)), material=1)

def river_rim(world, skip=lambda x, z: False):
    """Orillas del río: una hilera continua de rocas facetadas sentadas sobre el canto del agua (mitad dentro,
    mitad en la orilla), con alguna roca apilada o piedrita suelta."""
    from escenario.collisions import blocked
    from escenario.map_layout import RIVER_END, river_banks, river_center, river_width
    rocks = variants(world)
    rng = np.random.default_rng(73)
    banks = river_banks()
    for i, (x, z, yaw) in enumerate(banks):
        nx, nz, _ = banks[(i + 1) % len(banks)]
        for k, t in enumerate((0.0, 0.5)):
            px, pz = (x + (nx - x) * t, z + (nz - z) * t)
            cz = float(np.clip(pz, -RIVER_END, RIVER_END))
            cx = float(river_center(cz))
            inward = np.array([cx - px, cz - pz])
            inward /= max(float(np.linalg.norm(inward)), 1e-09)
            edge = float(river_width(cz)) if abs(pz) <= RIVER_END else float(river_width(RIVER_END))
            size = rng.uniform(0.19, 0.29)
            turn, squash = (rng.uniform(0, 2 * pi), rng.uniform(0.6, 0.9))
            tilt = (rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12))
            tone = TONES[int(rng.integers(len(TONES)))]
            roll, jitter = (rng.uniform(), rng.uniform(-0.05, 0.05))
            rx, rz = np.array([cx, cz]) - inward * (edge + size * 0.35 + jitter)
            rx, rz = (float(rx), float(rz))
            if skip(rx, rz) or blocked(world.obstacles, rx, rz):
                continue
            index = 2 * i + k
            place(world, rocks, index, rx, ground_top(rx, rz) - 0.03, rz, size, yaw + turn, tone, squash, tilt)
            if roll < 0.1 and size > 0.24:
                place(world, rocks, index + 3, rx, ground_top(rx, rz) + size * squash * 0.5, rz, size * 0.5, turn, TONES[(index + 1) % len(TONES)], 0.9)
                continue
            if roll > 0.85:
                out = np.array([rx, rz]) - inward * (size + 0.1)
                place(world, rocks, index + 5, float(out[0]), ground_top(rx, rz) - 0.02, float(out[1]), size * 0.4, turn, TONES[(index + 2) % len(TONES)], 0.8)
            continue
        continue

def _clusters():
    """Grupitos de rocas sueltas {nombre: [(x, z, tamaño), ...]}: al pie de piezas que ya bloquean el paso y en
    orillas no caminables. Las rocas de un mismo grupo se pueden tocar (están apiladas a propósito)."""
    from escenario.collisions import CRATES, LAMPS, MARKERS
    from escenario.map_layout import river_center
    groups = {}
    for x, _, z in LAMPS:
        groups[f'rocas farol {x},{z}'] = [(x + 0.36, z - 0.2, 0.12), (x - 0.12, z - 0.36, 0.08), (x - 0.34, z + 0.3, 0.1)]
    for x, z in MARKERS:
        groups[f'rocas estrella {x},{z}'] = [(x - 0.5, z - 0.14, 0.16), (x - 0.27, z - 0.22, 0.1), (x + 0.55, z + 0.12, 0.12)]
    x, z = CRATES[0]
    groups['rocas cajas'] = [(x - 0.66, z - 0.3, 0.2), (x - 0.55, z + 0.14, 0.11)]
    groups['rocas río'] = [(float(river_center(z)) + side * (2.05 + size), z, size) for z, side, size in ((-7.6, -1, 0.24), (-7.7, 1, 0.2))]
    return groups

def decorative_free(world, x, z, size):
    "La roca no tapa caminos, agua ni la loma, y no estorba al personaje: o queda dentro del margen de choque de una pieza vecina (el personaje nunca llega a pisarla) o fuera de la zona caminable del pueblo."
    from escenario.collisions import PLAYER_RADIUS
    from escenario.landscape import on_hill
    from escenario.map_layout import in_plaza, path_distance, river_blocks
    if path_distance(x, z) < 0.7 + size or in_plaza(x, z, 0.3) or river_blocks(x, z, 0.25 + size):
        return False
    if on_hill(x, z, 0.4):
        return False
    sheltered = any((o.blocks(x, z, PLAYER_RADIUS - size - 0.05) for o in world.obstacles))
    outside = not (-18.5 < x < 34.5 and -7 < z < 9.7)
    return sheltered or outside

def scatter(world):
    rocks = variants(world)
    rng = np.random.default_rng(73)
    i = 0
    for group, spots in _clusters().items():
        world._group = group
        for x, z, size in spots:
            yaw, tone, squash = (rng.uniform(0, 2 * pi), TONES[int(rng.integers(len(TONES)))], rng.uniform(0.8, 1.1))
            tilt = tuple(rng.uniform(-0.1, 0.1, 2))
            i += 1
            if decorative_free(world, x, z, size):
                place(world, rocks, i + 2, x, ground_top(x, z) - 0.025, z, size, yaw, tone, squash, tilt)
