"Construye el agua en capas, la espuma y la vegetación de las orillas."
from math import atan2, cos, pi, sin
import numpy as np
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from escenario.map_layout import RIVER_END, RIVER_RADIUS, river_center
from geometria.math3d import rotate as R, scale as S, translate as T
LAYERS = (('shallow', 1.36, 0.035, 0.005, 0.04, (0.55, 0.83, 0.83), 0.45), ('mid', 1.04, 0.05, 0.04, 0.051, (0.22, 0.64, 0.76), 0.3), ('deep', 0.56, 0.05, 0.051, 0.062, (0.11, 0.41, 0.62), 0.23))
WATER_TOP = LAYERS[-1][4]
FOAM = (0.98, 0.95, 0.86)
FOAM_Y = (0.041, 0.0545)
CURRENT = (0.8, 0.94, 0.95)
CURRENT_Y = (0.0625, 0.0655)
GLINT = (1.0, 0.99, 0.93)
GLINT_Y = (0.0657, 0.0672)
REED_GREENS = ((0.36, 0.57, 0.29), (0.53, 0.68, 0.32))
CATTAIL = (0.47, 0.29, 0.16)
PAD_GREENS = ((0.33, 0.58, 0.31), (0.47, 0.68, 0.35))
PETAL = (0.97, 0.64, 0.76)
FLOWER_HEART = (1.0, 0.8, 0.3)
LITTLE_FISH = (0.74, 0.62, 0.5)
PAD_Y = (0.052, 0.068)
REEDS = ((-6.0, -1, 'agua'), (-3.6, 1, 'agua'), (-0.3, -1, 'agua'), (5.9, -1, 'agua'), (7.9, 1, 'agua'), (-6.2, 1, 'tierra'), (-2.3, -1, 'tierra'), (6.9, -1, 'tierra'), (5.0, 1, 'tierra'))
REED_RADIUS = 0.13
LILIES = ((-7.6, 1, True), (6.6, -1, True), (7.45, 1, False))
STONES = ((-8.3, 1, 0.17), (5.4, -1, 0.15))
SMALL_FISH = ((-1.9, -1, 0.4, 0.3), (7.6, -1, -0.3, 0.26))

def _mesh(world, name, data):
    """Registra la malla una sola vez. Se crea con `world.Mesh` (no `renderer.Mesh`) para respetar la malla de
    CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh)."""
    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def slope(z):
    """Pendiente dx/dz del eje del río."""
    return 0.1894736842105263 * cos(z * 6 / 19) if abs(z) < RIVER_END else 0.0

def frame(z, dx):
    """Punto del río a `dx` del eje (medido en x, como river_width) y ejes (a lo largo, a lo ancho) del cauce."""
    along = np.array([slope(z), 1.0])
    along /= np.linalg.norm(along)
    across = np.array([along[1], -along[0]])
    return (np.array([float(river_center(z)) + dx, z]), along, across)

def edge(z):
    """Medio ancho del agua en z (se angosta al fondo, hacia la cascada)."""
    return course(z)[1]
BACK_END = -9.36
FRONT_END = 10.9
FOOT_HALF = 0.42

def _smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)

def course(z):
    """(centro, medio ancho) del cauce en z. En el pueblo es el de map_layout; al fondo sigue derecho y se angosta
    hasta el pie de la cascada; al frente sigue derecho hasta el borde de la página (sin puntas redondas)."""
    if z < -RIVER_END:
        s = _smooth((-RIVER_END - z) / (-RIVER_END - BACK_END))
        return (float(river_center(-RIVER_END)), RIVER_RADIUS - (RIVER_RADIUS - FOOT_HALF) * s)
    return (float(river_center(z)), RIVER_RADIUS)

def _banks(zs):
    cw = np.array([course(float(z)) for z in zs])
    return (cw[:, 0], cw[:, 1] / RIVER_RADIUS)

def _orient(tris, loops):
    """Pasa triángulos y contornos del plano XZ del mundo a la hoja del kit (x, -z): triángulos antihorarios,
    contornos (puntos, es_hueco) antihorarios por fuera y horarios en los huecos."""
    sheet_tris = []
    for tri in tris:
        a, b, c = [(float(p[0]), -float(p[1])) for p in tri]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-12:
            continue
        sheet_tris.append((a, b, c) if area > 0 else (a, c, b))
    sheet_loops = []
    for points, hole in loops:
        loop = [(float(p[0]), -float(p[1])) for p in points]
        if (kit._signed_area(loop) > 0) == hole:
            loop = loop[::-1]
        sheet_loops.append(loop)
    return (sheet_tris, sheet_loops)

def lay(tris, loops, y0, y1, uv_box=None):
    """Lámina de papel tendida en el suelo entre y0 e y1, con caras y contornos dados en XZ del mundo."""
    sheet_tris, sheet_loops = _orient(tris, loops)
    data = kit.extrude(sheet_tris, sheet_loops, y1 - y0, uv_box)
    return pg.bake([(data, T(0, (y0 + y1) / 2, 0) @ R(-pi / 2, 'x'))])

def ribbon(points, widths):
    """Cinta recortada a lo largo de una polilínea XZ con el ancho dado en cada punto: (triángulos, contorno)."""
    p = np.asarray(points, np.float64)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-09)
    n = np.column_stack((d[:, 1], -d[:, 0]))
    half = np.asarray(widths, np.float64)[:, None] / 2
    left, right = (p + n * half, p - n * half)
    tris = []
    for k in range(len(p) - 1):
        tris += [(left[k], right[k], right[k + 1]), (left[k], right[k + 1], left[k + 1])]
    return (tris, [list(right) + list(left[::-1])])

def layer(radius, amplitude, y0, y1, seed, swell=0.0):
    """Una capa de agua: el cauce a `radius` del eje (escalado donde se angosta) con los bordes ondulados a tijera,
    del pie de la cascada al borde de la página; `swell` hace que el ancho cambie a lo largo del río."""
    rng = np.random.default_rng(seed)
    zs = np.linspace(BACK_END, FRONT_END, int((FRONT_END - BACK_END) / 0.1) + 1)
    center, k = _banks(zs)
    phases = rng.uniform(0, 2 * pi, 4)
    width = radius * (1 + swell * np.sin(zs * 0.55 + phases[2]) * (0.7 + 0.3 * np.sin(zs * 1.7 + phases[3])))
    sides = []
    for sign, phase in ((1, phases[0]), (-1, phases[1])):
        wave = amplitude * (0.65 * np.sin(zs / 1.35 * 2 * pi + phase) + 0.35 * np.sin(zs / 0.47 * 2 * pi + 1.7 * phase))
        sides.append(np.column_stack((center + sign * (width + wave) * k, zs)))
    right, left = sides
    tris = []
    for i in range(len(zs) - 1):
        tris += [(right[i], right[i + 1], left[i + 1]), (right[i], left[i + 1], left[i])]
    loop = np.vstack((right, left[::-1]))
    box = ((float(loop[:, 0].min()), -float(zs[-1])), (float(loop[:, 0].max()), -float(zs[0])))
    return lay(tris, [(loop, False)], y0, y1, box)

def foam_band(inner=1.06, outer=1.3, scallop=0.2, depth=0.065):
    """Tiras de festón por los bordes del agua: por fuera, bajo las rocas; por dentro, ondas redondas hacia el
    centro. Corren abiertas de la cascada de la montaña al borde de la página."""
    zs = np.arange(BACK_END + 0.06, FRONT_END + 1e-06, scallop / 7)
    center, k = _banks(zs)
    bumps = np.abs(np.sin((zs - zs[0]) / scallop * pi)) ** 0.8
    parts = []
    for sign in (1, -1):
        inside = np.column_stack((center + sign * (inner - depth * bumps) * k, zs))
        outside = np.column_stack((center + sign * outer * k, zs))
        tris = []
        for i in range(len(zs) - 1):
            tris += [(outside[i], outside[i + 1], inside[i + 1]), (outside[i], inside[i + 1], inside[i])]
        parts.append((lay(tris, [(np.vstack((outside, inside[::-1])), False)], *FOAM_Y), np.eye(4)))
    return pg.bake(parts)

def scallop_disc(center, radius, bumps=9, depth=0.25, steps=5):
    """Copo de espuma: disco con el borde en festón (contorno en XZ)."""
    points = []
    for k in range(bumps * steps):
        a = 2 * pi * k / (bumps * steps)
        r = radius * (1 - depth + depth * abs(sin(a * bumps / 2)) ** 0.6)
        points.append((center[0] + r * cos(a), center[1] + r * sin(a)))
    return points

def disc_sheet(points, y0, y1, center):
    """Lámina en estrella respecto de `center` tendida entre y0 e y1 (puntos en XZ)."""
    tris = [(center, a, b) for a, b in zip(points, points[1:] + points[:1])]
    return lay(tris, [(points, False)], y0, y1)

def _place(shape, z, dx, turn=0.0):
    """Lleva una forma local (u a lo largo del cauce, v a lo ancho) al punto (z, dx) del río."""
    origin, along, across = frame(z, dx)
    c, s = (cos(turn), sin(turn))
    out = []
    for u, v in shape:
        u, v = (c * u - s * v, s * u + c * v)
        out.append(origin + along * u + across * v)
    return np.array(out)

def current_strokes(rng):
    """Trazos de corriente (líneas, comas y rizos) en XZ del mundo: lista de (triángulos, contornos)."""
    from escenario.naturaleza.paper_river import SPOTS, JUMP
    avoid = []
    for sx, sz, heading in SPOTS:
        p = np.array([sx + float(river_center(sz)), sz])
        d = np.array([sin(heading), cos(heading)])
        avoid += [(p, 0.6), (p + d * JUMP, 0.6)]
    from escenario.collisions import VILLAGE_OBSTACLES
    for o in VILLAGE_OBSTACLES:
        if o.name == 'Barco plegado':
            avoid.append((np.array([o.x, o.z]), max(o.hx, o.hz) + 0.25))
    for z, side, size in STONES:
        avoid.append((stone_spot(z, side), size * 2.2))
    shapes = []
    z = -7.7
    k = 0
    while z < 7.8:
        kind = ('line', 'line', 'comma', 'line', 'curl')[k % 5]
        dx = float(rng.uniform(-0.42, 0.42))
        if not 1.45 < z < 3.35:
            if kind == 'line':
                length, bow = (float(rng.uniform(0.55, 1.05)), float(rng.uniform(-0.06, 0.06)))
                us = np.linspace(-length / 2, length / 2, 14)
                shape = [(u, bow * (1 - (2 * u / length) ** 2)) for u in us]
                widths = [0.05 * max(sin(pi * i / 13), 0.0) ** 0.7 + 0.004 for i in range(14)]
            elif kind == 'comma':
                length, curl = (float(rng.uniform(0.35, 0.5)), float(rng.choice((-1, 1))) * 0.12)
                us = np.linspace(0, length, 12)
                shape = [(u, curl * (u / length) ** 2) for u in us]
                widths = [0.075 * (1 - i / 11) ** 1.2 + 0.004 for i in range(12)]
            else:
                turns, r0 = (1.6 * pi, float(rng.uniform(0.1, 0.14)))
                hand = float(rng.choice((-1, 1)))
                angles = np.linspace(0, turns, 26)
                shape = [(r0 * (1 - 0.6 * a / turns) * sin(a), hand * r0 * (1 - (1 - 0.6 * a / turns) * cos(a))) for a in angles]
                shape = [(-0.22, 0.0), (-0.11, 0.0)] + shape
                widths = [0.006, 0.02] + [0.034 * (1 - 0.65 * a / turns) for a in angles]
            points = _place(shape, z, dx, float(rng.uniform(-0.12, 0.12)))
            if all((np.min(np.linalg.norm(points - p, axis=1)) > r for p, r in avoid)):
                tris, loops = ribbon(points, widths)
                shapes.append((tris, [(loop, False) for loop in loops]))
                if kind == 'comma':
                    head = points[0]
                    ring = [(head[0] + 0.04 * cos(a), head[1] + 0.04 * sin(a)) for a in np.linspace(0, 2 * pi, 12, endpoint=False)]
                    shapes.append(([(head, a, b) for a, b in zip(ring, ring[1:] + ring[:1])], [(ring, False)]))
        z += float(rng.uniform(0.3, 0.5))
        k += 1
    return shapes

def glints(rng, count=11):
    """Destellos: estrellitas de cuatro puntas, quietas, repartidas por el agua."""
    shapes = []
    for k in range(count):
        z = -7.5 + 15 * (k + rng.uniform(0.2, 0.8)) / count
        if 1.4 < z < 3.4:
            continue
        x, zz = frame(z, float(rng.uniform(-0.75, 0.75)))[0]
        r = float(rng.uniform(0.05, 0.08))
        turn = float(rng.uniform(0, pi / 2))
        ring = [(x + (r if i % 2 == 0 else r * 0.22) * cos(turn + i * pi / 4), zz + (r if i % 2 == 0 else r * 0.22) * sin(turn + i * pi / 4)) for i in range(8)]
        shapes.append(((x, zz), ring))
    return shapes

def reed_spot(z, side, where):
    dx = edge(z) - 0.48 if where == 'agua' else 2.0
    return frame(z, side * dx)[0]

def lily_spot(z, side):
    return frame(z, side * 0.62)[0]

def stone_spot(z, side):
    return frame(z, side * (edge(z) - 0.5))[0]

def _blade(height, width, lean, thickness=0.008, steps=8):
    """Hoja de junco: cinta que se afina hacia la punta y se curva hacia un lado (en el plano XY)."""
    ts = np.linspace(0, 1, steps)
    points = [(lean * t * t, height * t) for t in ts]
    widths = [width * (1 - t) ** 0.8 + 0.003 for t in ts]
    tris, loops = ribbon(points, widths)
    return kit.extrude(*_orient_xy(tris, loops), thickness)

def _orient_xy(tris, loops):
    out = []
    for a, b, c in tris:
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) > 1e-12:
            out.append((tuple(a), tuple(b), tuple(c)) if area > 0 else (tuple(a), tuple(c), tuple(b)))
    loops = [[tuple(p) for p in (loop if kit._signed_area(loop) > 0 else loop[::-1])] for loop in loops]
    return (out, loops)

def reed_clump(rng, x, y, z, big):
    """Mata de juncos y espadañas: hojas en dos verdes y cabezas de espadaña (lista por color)."""
    greens, heads = (([], []), [])
    blades = int(rng.integers(9, 12)) if big else int(rng.integers(7, 10))
    for k in range(blades):
        a = 2 * pi * k / blades + rng.uniform(-0.3, 0.3)
        r = rng.uniform(0.02, REED_RADIUS - 0.04)
        height = rng.uniform(0.42, 0.8) * (1.1 if big else 0.9)
        blade = _blade(height, rng.uniform(0.04, 0.058), rng.uniform(0.05, 0.2) * rng.choice((-1, 1)))
        m = T(x + r * cos(a), y, z + r * sin(a)) @ R(rng.uniform(0, 2 * pi)) @ R(rng.uniform(-0.08, 0.08), 'z')
        greens[k % 2].append((blade, m))
        continue
    for k in range(int(rng.integers(1, 3)) if big else 1):
        a = rng.uniform(0, 2 * pi)
        px, pz = (x + 0.05 * cos(a), z + 0.05 * sin(a))
        height = rng.uniform(0.62, 0.82)
        lean = rng.uniform(-0.06, 0.06)
        stem = _blade(height + 0.07, 0.016, lean, 0.008, 6)
        base = T(px, y, pz) @ R(rng.uniform(0, pi))
        greens[0].append((stem, base))
        head = [(0.03 * cos(t), 0.085 * sin(t)) for t in np.linspace(0, 2 * pi, 14, endpoint=False)]
        top = base @ T(lean * ((height - 0.1) / (height + 0.07)) ** 2, height - 0.1, 0)
        for turn in (0, pi / 2):
            heads.append((kit.sheet(head, 0.01), top @ R(turn)))
        continue
    return (greens, heads)

def lily_cluster(rng, cx, cz, flower):
    """Grupito de nenúfares (hojas con la muesca, en dos verdes) y, si toca, una flor de pétalos levantados."""
    pads, petals, hearts = (([], []), [], [])
    count = int(rng.integers(2, 4))
    spots = []
    for k in range(count):
        for _ in range(20):
            r = rng.uniform(0.12, 0.18)
            a = rng.uniform(0, 2 * pi)
            d = 0.0 if k == 0 else rng.uniform(0.2, 0.27)
            px, pz = (cx + d * cos(a), cz + d * sin(a))
            if all((np.hypot(px - qx, pz - qz) > r + qr + 0.015 for qx, qz, qr in spots)):
                break
        spots.append((px, pz, r))
        notch = rng.uniform(0, 2 * pi)
        outline = [(0.0, 0.0)]
        for t in np.linspace(0.3, 2 * pi - 0.3, 26):
            outline.append((r * cos(notch + t), r * sin(notch + t)))
        outline = [(px + 0.12 * r * cos(notch) + u, pz + 0.12 * r * sin(notch) + v) for u, v in outline]
        center = (px - 0.3 * r * cos(notch), pz - 0.3 * r * sin(notch))
        pads[k % 2].append(disc_sheet(outline, *PAD_Y, center))
        if flower and k == 0:
            heart = T(px - 0.25 * r * cos(notch), PAD_Y[1], pz - 0.25 * r * sin(notch))
            petal = kit.sheet([(0, 0), (0.032, 0.055), (0, 0.11), (-0.032, 0.055)], 0.008)
            for ring, tilt, size, turn in ((8, 0.5, 1.0, 0.0), (6, 1.05, 0.78, 0.3)):
                for j in range(ring):
                    m = heart @ R(turn + j * 2 * pi / ring) @ R(tilt, 'x') @ R(-pi / 2, 'x') @ S(size)
                    petals.append((petal, m))
            star = [((0.032 if i % 2 == 0 else 0.018) * cos(i * pi / 6), (0.032 if i % 2 == 0 else 0.018) * sin(i * pi / 6)) for i in range(12)]
            hearts.append((kit.star_sheet(star, 0.012), heart @ T(0, 0.008, 0) @ R(-pi / 2, 'x')))
        continue
    return (pads, petals, hearts)

def little_fish(z, side, heading, size):
    """Pececito recortado bajo la superficie: cuerpo y cola, tendido sobre la capa turquesa."""
    from escenario.naturaleza.paper_river import FISH_BODY, FISH_TAIL
    p, along, _ = frame(z, side * 0.66)
    yaw = atan2(-along[1], along[0]) + heading
    y = LAYERS[1][4] + 0.0016
    m = T(p[0], y, p[1]) @ R(yaw) @ R(-pi / 2, 'x') @ S(size, size, 1)
    return pg.bake([(kit.star_sheet(FISH_BODY, 0.003), m), (kit.star_sheet(FISH_TAIL, 0.003, (-0.5, 0)), m)])

def stones():
    """Las piedras del río son rocas de paper_rocks: sólo están con PAPER_ROCKS (si no, ni piedras ni su espuma)."""
    import escenario.world as world_module
    return STONES if world_module.PAPER_ROCKS else ()

def obstacles():
    """Huellas (nombre, x, z, radio) de lo sólido que agrega el río de papel: matas de juncos y piedras."""
    result = [('Juncos del río', *map(float, reed_spot(z, side, where)), REED_RADIUS + 0.02) for z, side, where in REEDS]
    result += [('Piedra del río', *map(float, stone_spot(z, side)), size * 1.05) for z, side, size in stones()]
    return result

def _meshes(world):
    if 'water_layer_deep' in world.meshes:
        return
    for k, (name, radius, amplitude, y0, y1, _, _) in enumerate(LAYERS):
        _mesh(world, f'water_layer_{name}', layer(radius, amplitude, y0, y1, 90 + k, 0.28 if name == 'deep' else 0.0))
    rng = np.random.default_rng(91)
    foam = [(foam_band(), np.eye(4))]
    from escenario.naturaleza.paper_river import BRIDGE_Z, SIDE_Z
    for dz in (-SIDE_Z - 0.05, 0.0, SIDE_Z + 0.05):
        for side in (-1, 1):
            p = frame(BRIDGE_Z + dz, side * 1.17)[0]
            foam.append((disc_sheet(scallop_disc(p, 0.17 + 0.03 * (dz == 0)), FOAM_Y[0], FOAM_Y[1] + 0.001, tuple(p)), np.eye(4)))
    _mesh(world, 'water_foam', pg.bake(foam))
    strokes = [(lay(*(tris, loops, *CURRENT_Y)), np.eye(4)) for tris, loops in current_strokes(rng)]
    _mesh(world, 'water_currents', pg.bake(strokes))
    _mesh(world, 'water_glints', pg.bake([(disc_sheet(*(ring, *GLINT_Y, c)), np.eye(4)) for c, ring in glints(rng)]))
    from escenario.naturaleza.paper_rocks import ground_top
    greens, heads = (([], []), [])
    for z, side, where in REEDS:
        x, zz = reed_spot(z, side, where)
        y = 0.03 if where == 'agua' else ground_top(x, zz) - 0.01
        g, h = reed_clump(rng, x, y, zz, where == 'agua')
        greens[0].extend(g[0])
        greens[1].extend(g[1])
        heads.extend(h)
    for k in (0, 1):
        _mesh(world, f'water_reeds_{k}', pg.bake(greens[k]))
    _mesh(world, 'water_cattails', pg.bake(heads))
    pads, petals, hearts = (([], []), [], [])
    for z, side, flower in LILIES:
        cx, cz = lily_spot(z, side)
        p, f, h = lily_cluster(rng, cx, cz, flower)
        pads[0].extend(p[0])
        pads[1].extend(p[1])
        petals.extend(f)
        hearts.extend(h)
    for k in (0, 1):
        _mesh(world, f'water_pads_{k}', pg.bake([(pad, np.eye(4)) for pad in pads[k]]))
    _mesh(world, 'water_petals', pg.bake(petals))
    _mesh(world, 'water_flower_hearts', pg.bake(hearts))
    rings = [(disc_sheet(scallop_disc(stone_spot(z, side), size * 1.55, 8), LAYERS[1][4] + 0.0005, WATER_TOP + 0.003, tuple(stone_spot(z, side))), np.eye(4)) for z, side, size in STONES]
    _mesh(world, 'water_stone_foam', pg.bake(rings))
    _mesh(world, 'water_little_fish', pg.bake([(little_fish(*f), np.eye(4)) for f in SMALL_FISH]))

def water(world):
    "Construye las tres capas de agua sobre la página del río."
    _meshes(world)
    for name, _, _, _, _, color, rough in LAYERS:
        world.add(f'water_layer_{name}', np.eye(4, dtype=np.float32), color, material=3, rough=rough)

def build(world):
    """Lo que se pega sobre el agua y en la orilla (estático). Se llama al final de static_build, cuando las rocas
    de la orilla ya están puestas y nada más consulta los obstáculos."""
    _meshes(world)
    eye = np.eye(4, dtype=np.float32)
    world._group = 'libro'
    world.add('water_foam', eye, FOAM, cast=False)
    world.add('water_glints', eye, GLINT, cast=False)
    world.add('water_currents', eye, CURRENT, cast=False)
    import escenario.naturaleza.paper_waterfall as paper_waterfall
    paper_waterfall.build(world)
    world._group = 'juncos del río'
    world.add('water_reeds_0', eye, REED_GREENS[0], inspect=True)
    world.add('water_reeds_1', eye, REED_GREENS[1])
    world.add('water_cattails', eye, CATTAIL)
    world._group = 'nenúfares'
    world.add('water_pads_0', eye, PAD_GREENS[0], cast=False, inspect=True)
    world.add('water_pads_1', eye, PAD_GREENS[1], cast=False)
    world.add('water_petals', eye, PETAL)
    world.add('water_flower_hearts', eye, FLOWER_HEART, cast=False)
    world._group = 'pececitos del río'
    world.add('water_little_fish', eye, LITTLE_FISH, cast=False)
    if not stones():
        return
    world._group = 'piedras del río'
    world.add('water_stone_foam', eye, FOAM, cast=False)
    import escenario.naturaleza.paper_rocks as paper_rocks
    rocks = paper_rocks.variants(world)
    for k, (z, side, size) in enumerate(STONES):
        x, zz = stone_spot(z, side)
        paper_rocks.place(world, rocks, 3 + 2 * k, float(x), 0.02, float(zz), size, 1.3 * k + 0.4, paper_rocks.TONES[(2 * k + 1) % len(paper_rocks.TONES)], 0.62)

def animated(world, t):
    """La única malla animada del agua: las tiras que bajan por las cascadas (paper_waterfall)."""
    import escenario.naturaleza.paper_waterfall as paper_waterfall
    paper_waterfall.animated(world, t)
