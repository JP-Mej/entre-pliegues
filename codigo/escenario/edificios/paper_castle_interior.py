"Construye el interior del castillo con piezas de cartulina agrupadas en mallas."

from functools import lru_cache
from math import (atan2, cos, pi, sin, sqrt)
import numpy as np
import geometria.geometry as geo
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from escenario.edificios.castle_layout import (STAIR_BOTTOM, STAIR_COUNT, STAIR_TOP, UPPER)
from escenario.edificios.castle_wing_layout import CORRIDOR_BACK, CORRIDOR_FRONT, CORRIDOR_EXTENSION, ROOMS, WALLS
from geometria.math3d import (rotate as R, scale as S, segment, translate as T)
from escenario.edificios.paper_castle import (BLOCK_DEPTH, CORAL, CUBE, DARK, GAP, GLOW, GOLD, HIGH_STONE, IRON, MORTAR, ROOF_RED, ROOF_TEAL, STONE, TALUD, TEAL, TOOTH, TRIM, WINDOW_EMIT, WOOD, ZOCALO, _Parts, _banner, _block, _face, _lancet, _torch, _tower, _wall, _window)
from escenario.edificios.paper_house import _lay_on_roof, _mesh
FLOOR = 0.1
WOOD_LIGHT = (0.43, 0.28, 0.17)
SKY_GLASS = (0.34, 0.55, 0.59)
SCALE_DETAIL = 1.6
COURSE_IN = 0.28
ASHLAR = dict(block=(0.42, 0.75), course=COURSE_IN)

def _key(color):
    return tuple((round(float(c), 4) for c in color))

STAR_MESH, LEAF_MESH, TORUS = pg.star(), pg.leaf(), geo.torus()
PANE = pg.cutout([(0, 0), (cos(-pi / 8), sin(-pi / 8)), (cos(pi / 8), sin(pi / 8))])
FOLD = {(_key(ZOCALO[0]), 1): (ZOCALO[1], 1), (_key(STONE[0]), 1): (STONE[1], 1), (_key(HIGH_STONE[1]), 1): (HIGH_STONE[0], 1), (_key(TALUD), 2): (ZOCALO[2], 1), (_key(DARK), 1): (WOOD, 6), (_key(IRON), 6): (WOOD, 6), (_key(MORTAR), 2): (WOOD, 6), (_key(GOLD), 5): (GOLD, 4), (_key(TRIM), 1): (TRIM, 2)}
for _tone in *ZOCALO, *STONE, *HIGH_STONE:
    FOLD.setdefault((_key(_tone), 2), (_tone, 1))

class _InteriorParts(_Parts):
    '''Piezas de `paper_castle` con la paleta plegada (FOLD) antes de agruparlas por color y material.'''

    def add(self, data, m, color, **props):
        for _ in range(3):
            target = FOLD.get((_key(color), props.get('material', 1)))
            if target is None:
                break
            color, props = target[0], dict(props, material=target[1])
        super().add(data, m, color, **props)


@lru_cache(maxsize=None)
def _tile_strip(length, height, scallops, depth):
    '''Hilera de tejas festoneadas para los faldones largos (menos pasos por onda que la de los conos).'''

    return kit.scalloped_strip(length, height, scallops, depth, 0.02, 4)

def _local_u(m, x, z):
    '''Coordenada a lo largo de un muro (eje x local de `m`) de un punto del plano XZ.'''

    m = np.asarray(m, np.float64)
    return float((np.array((x, 0.0, z)) - m[:3, 3]) @ m[:3, 0])

def _frame(x, z, hx, hz, out, y0=FLOOR):
    '''Base de un muro con el alma (x, z, hx, hz): centro inferior, x a lo largo y z hacia `out` (+1/-1 en el eje
    delgado). Devuelve (m, ancho, grosor).'''

    if hx >= hz:
        return T(x, y0, z) @ _face(pi / 2 if out > 0 else -pi / 2), 2 * hx, 2 * hz
    return T(x, y0, z) @ _face(0.0 if out > 0 else pi), 2 * hz, 2 * hx

def _crest(p, m, w, h, t, merlon=0.75):
    '''Adarve de cartulina y parapeto almenado centrado sobre el muro (se ve desde ambos lados).'''

    p.box(m @ T(0, h + 0.03, 0), (w + 0.02, 0.06, t + 0.12), TRIM, material=2)
    p.add(kit.battlement(round(w, 3), 0.5, max(3, int(round(w / merlon))), 0.22, 0.1), m @ T(0, h + 0.05, 0), HIGH_STONE[1])

def _cornice(p, m, w, h, t):
    p.box(m @ T(0, h + 0.03, 0), (w + 0.02, 0.06, t + 0.1), TRIM, material=2)

def _talud(p, m, w, t):
    '''Talud oscuro al pie de la cara exterior (z local positiva).'''

    p.add(_block(), m @ T(0, 0.26, t / 2) @ R(-0.32, 'x') @ T(0, 0, 0.06) @ S(w, 0.62, 0.12), TALUD, material=2)

def _jambs(p, m, half, spring, depth, long=0.32, short=0.2):
    '''Jambas de sillares largos y cortos alternados a ambos lados de un vano; `m` en el centro inferior.'''

    n = max(1, int(round(spring / COURSE_IN)))
    ch = spring / n
    for i in range(n):
        bw = short if i % 2 else long
        for side in (-1, 1):
            p.add(_block(), m @ T(side * (half + bw / 2), (i + 0.5) * ch, 0) @ S(bw - GAP, ch - GAP, depth), TRIM if i % 2 else HIGH_STONE[2])

def _voussoirs(p, m, r0, r1, spring, depth, count=11):
    '''Arco de dovelas en abanico, macizas de cara a cara, con la clave más grande.'''

    for i in range(count):
        a0, a1 = pi * i / count + 0.012, pi * (i + 1) / count - 0.012
        rr = r1 + (0.12 if i == count // 2 else 0)
        pts = [(r0 * cos(a1), r0 * sin(a1)), (r0 * cos(a0), r0 * sin(a0)), (rr * cos(a0), rr * sin(a0)), (rr * cos(a1), rr * sin(a1))]
        color = HIGH_STONE[2] if i == count // 2 else TRIM if i % 2 else HIGH_STONE[1]
        p.add(kit.sheet(pts[::-1], depth), m @ T(0, spring, 0), color, material=2)
        continue

def _arch_exclude(half, spring, r_out, jamb=0.32, extra=()):
    '''Exclusión de sillares alrededor de un portal (jambas y dovelas) y de rectángulos `extra`.'''

    def exclude(y0, y1):
        out = [(a - 0.035, b + 0.035) for a, b, c, d in extra if c - 0.035 < y1 if d + 0.035 > y0]
        if y0 < spring - 1e-6:
            return out + [(-half - jamb, half + jamb)]
        dy = y0 - spring
        if dy < r_out + 0.06:
            hw = sqrt((r_out + 0.06) ** 2 - dy * dy)
            out.append((-hw, hw))
        return out

    return exclude

def _arch_wall(p, m, w, h, half, spring, t, depth=None, ring=0.3, count=9):
    '''Muro con portal de medio punto: alma recortada, sillares en ambas caras, jambas y dovelas.'''

    depth = depth or t
    core = kit.arch_wall(w, h, half + 0.02, spring, t, 14)
    _wall(p, m, w, h, float(m[(1, 3)]), thickness=t, top=False, core=core, exclude=_arch_exclude(half, spring, half + ring), **ASHLAR)
    _jambs(p, m, half, spring, depth)
    _voussoirs(p, m, half, half + ring, spring, depth + 0.04, count)

def _inner_window(p, m, w, h):
    '''Ventana ojival vista desde dentro: marco, vidrio de día con parteluz y alféizar. `m` en la base.'''

    p.add(_lancet(round(w + 0.09, 3), round(h + 0.08, 3)), m @ T(0, -0.04, 0.012), TRIM)
    p.add(_lancet(round(w, 3), round(h, 3)), m @ T(0, 0, 0.03), SKY_GLASS, material=3, emit=0.13, cast=False)
    p.box(m @ T(0, h * 0.45, 0.05), (0.022, h * 0.9, 0.012), IRON, material=6)
    p.box(m @ T(0, h * 0.42, 0.05), (w, 0.018, 0.012), IRON, material=6)
    p.box(m @ T(0, -0.045, 0.04), (w + 0.14, 0.045, 0.08), TRIM, material=2)

def _torch_on(p, x, y, z, phi):
    '''Antorcha de `paper_castle` colgada en la cara de un muro que mira hacia `phi`.'''

    _torch(p, T(x, y, z) @ _face(phi) @ T(0, 0, BLOCK_DEPTH) @ S(SCALE_DETAIL))

def _roof_tiles(p, M, w, d, th, side, colors, row=0.28, scallop=0.34, **props):
    '''Hileras de tejas festoneadas sobre un faldón (caja `M` de w x th x d inclinada, alero en x = side * w/2),
    del alero a la cumbrera; cada hilera tapa el arranque de la siguiente.'''

    rows = max(2, int(round(w / row)))
    step = w / rows
    strip = _tile_strip(round(d + 0.1, 3), round(step * 1.5, 3), max(1, int(round(d / scallop))), round(step * 0.42, 3))
    for j in range(rows):
        lay = M @ T(side * (w / 2 - j * step), th / 2 + 0.012 + 0.004 * j, 0) @ _lay_on_roof(side)
        p.add(strip, lay, colors[j % 2], **props)

def _slab_point(M, x, y):
    v = np.asarray(M, np.float64) @ np.array((x, y, 0.0, 1.0))
    return float(v[0]), float(v[1])

def _patio_walls(p):
    for side in (-1, 1):
        for a, b in ((-7.75, 3.6), (5.8, 7.75)):
            m, w, t = _frame(side * 7.65, (a + b) / 2, 0.13, (b - a) / 2, -side)
            _wall(p, m, w, 4.4, FLOOR, thickness=t, top=False, **ASHLAR)
            _crest(p, m, w, 4.4, t)
        m, w, t = _frame(side * 7.65, 4.7, 0.13, 1.1, -side)
        _arch_wall(p, m, w, 4.4, 0.9, 2.0, t, depth=0.36)
        _crest(p, m, w, 4.4, t)
        _torch_on(p, side * 7.52, 2.5, 2.5, pi if side > 0 else 0.0)
    m, w, t = _frame(0, -7.75, 7.75, 0.125, 1)
    rose_y, rose_r = 4.3 - FLOOR, 0.98
    def rose(y0, y1):
        dy = max(0.0, y0 - rose_y, rose_y - y1)
        return [(-sqrt(rose_r ** 2 - dy * dy), sqrt(rose_r ** 2 - dy * dy))] if dy < rose_r else []

    _wall(p, m, w, 4.9, FLOOR, thickness=t, top=False, exclude=rose, **ASHLAR)
    _crest(p, m, w, 4.9, t)

def _front_gate(p):
    '''Portal hacia el pueblo: barbacana con dovelas, rastrillo levantado y matacanes entre lienzos con talud.'''

    half, spring, t = 1.27, 2.25, 0.42
    m = T(0, FLOOR, 7.55)
    core = kit.arch_wall(3.9, 4.2, half + 0.02, spring, t, 16)
    _wall(p, m, 3.9, 4.2, FLOOR, thickness=t, machicolations=True, merlons=7, core=core, exclude=_arch_exclude(half, spring, half + 0.38), **ASHLAR)
    _jambs(p, m, half, spring, t + 0.04, 0.34, 0.22)
    _voussoirs(p, m, half, half + 0.38, spring, t + 0.08, 11)
    grid = m @ T(0, 0, 0.05)
    for x in np.linspace(-half + 0.1, half - 0.1, 10):
        p.box(grid @ T(float(x), 3.45, 0), (0.07, 1.0, 0.06), WOOD, material=6)
        p.add(TOOTH, grid @ T(float(x), 2.95, 0) @ S(1.6), IRON, material=6)
    for y in (3.12, 3.34, 3.56):
        p.box(grid @ T(0, y, 0.04), (2 * half + 0.1, 0.06, 0.035), WOOD, material=6)
    for side in (-1, 1):
        x0, x1 = side * 1.95, side * 7.5
        cx, length = (x0 + x1) / 2, abs(x1 - x0)
        mw = T(cx, FLOOR, 7.55)
        slits = [(o - 0.05, o + 0.05, 1.15, 2.0) for o in (-1.2, 0.9)]
        _talud(p, mw, length, 0.28)
        _wall(p, mw, length, 3.2, FLOOR, slits, thickness=0.28, machicolations=True, **ASHLAR)
        for x in (3.0, 5.2):
            _torch_on(p, side * x, 2.0, 7.408, -pi / 2)

def _towers(p):
    for sx in (-1, 1):
        for sz in (-1, 1):
            inward, outward = atan2(-sz, -sx), atan2(sz, sx)
            _tower(p, sx * 7.05, sz * 7.0, 0.78, 5.05, ROOF_TEAL, crown=True, cone_h=2.3, cone_r=0.82, talud=0.55, base_y=FLOOR, flag=(CORAL if sx < 0 else TEAL, 0.3 * sx), windows=[(inward, 3.25, 0.26, 0.6), (outward, 3.25, 0.26, 0.6)], slits=[(inward, 1.45, 0.6), (outward, 1.6, 0.6)])

def _hall_front(p):
    '''Entrada al salón: lienzos con almenas, jambas de sillares, arco de dovelas y el hastial bajo el tejado.'''

    for side in (-1, 1):
        m = T(side * 2.9, FLOOR, -0.55)
        _wall(p, m, 2.8, 3.2, FLOOR, thickness=0.28, top=False, **ASHLAR)
        _crest(p, m, 2.8, 3.2, 0.28, 0.6)
        _banner(p, T(side * 3.1, 3.62, -0.37) @ S(1.9), CORAL if side < 0 else TEAL, 0.92)
        _torch_on(p, side * 4.05, 2.3, -0.408, pi / 2)
    m = T(0, FLOOR, -0.55)
    for side in (-1, 1):
        p.box(m @ T(side * 1.365, 1.35, 0), (0.23, 2.7, 0.36), MORTAR, material=2)
    _jambs(p, m, 1.23, 2.7, 0.4, 0.27, 0.27)
    _voussoirs(p, m, 1.23, 1.62, 2.7, 0.4, 11)
    g = T(0, 4.445, -0.55)
    _wall(p, g, 8.6, 1.35, 4.445, thickness=0.28, top=False, **ASHLAR)
    p.box(g @ T(0, 0.03, 0), (8.7, 0.08, 0.36), TRIM, material=2)

def _hall_roof(p):
    '''Tejado de dos faldones con tejas festoneadas, caballete y hastiales de cartulina.'''

    slabs = []
    for side in (-1, 1):
        M = T(side * 2.12, 6.16, -4.12) @ R(-side * 0.19, 'z')
        _roof_tiles(p, M, 4.35, 7.05, 0.16, side, ROOF_RED, ceiling=True)
        slabs.append(M)
    rx, ry = _slab_point(slabs[1], -2.175, 0.08)
    p.box(T(0, ry + 0.05, -4.12), (0.34, 0.1, 7.2), ROOF_RED[1], ceiling=True)
    _, top = _slab_point(slabs[1], -2.175, -0.08)
    p.add(kit.sheet([(-4.2, 5.795), (4.2, 5.795), (0, top - 0.02)], 0.06), T(0, 0, -0.55), HIGH_STONE[1])
    p.add(kit.sheet([(-4.3, 5.0), (4.3, 5.0), (4.3, 5.62), (0, top - 0.02), (-4.3, 5.62)], 0.06), T(0, 0, -7.7), HIGH_STONE[1])

def _rail(p, start, end, spacing=0.3):
    '''Baranda de palitos: balaústres finos, pasamanos y travesaño medio de madera de papel.'''

    a, b = np.asarray(start, float), np.asarray(end, float)
    n = max(2, int(np.linalg.norm(b - a) / spacing) + 1)
    for u in np.linspace(0, 1, n):
        q = a + (b - a) * u
        p.box(T(*(q + [0, 0.45, 0])), (0.04, 0.9, 0.04), WOOD, material=6)
    for k in a, b:
        p.box(T(*(k + [0, 0.5, 0])), (0.085, 1.0, 0.085), WOOD, material=6)
        p.box(T(*(k + [0, 1.03, 0])), (0.11, 0.06, 0.11), GOLD, material=4)
    p.add(CUBE, segment(a + [0, 0.92, 0], b + [0, 0.92, 0], 0.06), WOOD, material=6)
    p.add(CUBE, segment(a + [0, 0.45, 0], b + [0, 0.45, 0], 0.03), WOOD_LIGHT, material=6)

def _gallery(p):
    '''Galería en U de tablas sobre postes con zapatas, barandas de palitos y escalera de piedra.'''

    decks = [((6.0, -3.95), (2.3, 5.0)), ((0.0, -5.52), (14.3, 1.78)), ((-6.0, -2.4), (2.3, 8.0))]
    for (x, z), (w, d) in decks:
        p.box(T(x, 2.59, z), (w, 0.22, d), WOOD, material=6)
    for i, x in enumerate(np.arange(-7.010000000000001, 7.15, 0.28)):
        p.box(T(float(x), 2.708, -5.52), (0.25, 0.016, 1.74), WOOD_LIGHT if i % 2 else WOOD, material=6)
    for x, z0, z1 in ((6.0, -4.63, -1.45), (-6.0, -4.63, 1.6)):
        for i, z in enumerate(np.arange(z0 + 0.14, z1, 0.28)):
            p.box(T(x, 2.708, float(z)), (2.26, 0.016, 0.25), WOOD_LIGHT if i % 2 else WOOD, material=6)
    for side in (-1, 1):
        for z in (-4.7, -2.4, 0.6):
            if side == 1 and z > 0:
                continue
            x = side * 5.05
            p.box(T(x, 1.34, z), (0.2, 2.46, 0.2), WOOD, material=6)
            p.box(T(x, 2.41, z), (0.2, 0.14, 0.64), WOOD_LIGHT, material=6)
            p.box(T(x, 0.17, z), (0.24, 0.14, 0.24), STONE[1])
    depth = (STAIR_BOTTOM - STAIR_TOP) / STAIR_COUNT
    for i in range(STAIR_COUNT):
        top = 0.1 + (UPPER - 0.13) * (i + 1) / STAIR_COUNT
        z = STAIR_BOTTOM - depth * (i + 0.5)
        p.box(T(6.0, (0.1 + top) / 2, z), (2.1, top - 0.1, depth + 0.002), STONE[int(p.rng.integers(3))])
        p.box(T(6.0, top + 0.006, z + depth / 2 - 0.03), (2.1, 0.014, 0.06), TRIM, material=2)
    _rail(p, (7.14, UPPER, STAIR_TOP), (7.14, UPPER, -6.06))
    _rail(p, (-6.30, UPPER, -6.41), (6.30, UPPER, -6.41))
    _rail(p, (4.82, UPPER, STAIR_TOP), (4.82, UPPER, -4.62))
    _rail(p, (-4.82, UPPER, 1.58), (-4.82, UPPER, -4.62))
    _rail(p, (-4.82, UPPER, -4.62), (4.82, UPPER, -4.62))
    _rail(p, (-7.14, UPPER, 1.58), (-4.82, UPPER, 1.58))
    _rail(p, (4.87, 0.13, STAIR_BOTTOM), (4.87, UPPER, STAIR_TOP))
    _rail(p, (7.13, 0.13, STAIR_BOTTOM), (7.13, UPPER, STAIR_TOP))

def _hall_posts(p):
    '''Postes de madera del salón que sostienen las lámparas (en el lugar de los pilares del recorrido).'''

    for x in (-3.6, 3.6):
        p.box(T(x, 0.2, -4.1), (0.46, 0.2, 0.46), STONE[0])
        p.box(T(x, 0.34, -4.1), (0.36, 0.08, 0.36), TRIM, material=2)
        p.box(T(x, 1.8, -4.1), (0.22, 2.86, 0.22), WOOD, material=6)
        for y in (0.9, 2.6):
            p.box(T(x, y, -4.1), (0.25, 0.05, 0.25), WOOD_LIGHT, material=6)
        p.box(T(x, 3.26, -4.1), (0.34, 0.08, 0.34), TRIM, material=2)
        p.box(T(x, 3.31, -4.1), (0.12, 0.05, 0.12), IRON, material=6)
        continue

def _wall_side(x, z, hx, hz):
    """Hacia dónde mira la cara 'exterior' de cada muro de las alas y si da afuera (lleva talud)."""

    if hx < hz:
        return 1 if x > 0 else -1, abs(abs(x) - 14.9) < 0.01
    if abs(z + 10.0) < 0.01:
        return (1, False)
    return 1 if z in (5.8, 2.9, -4.1) else -1, True

def _wing_walls(p):
    windows = {}
    for key, x, z, _ in ROOMS:
        y = 3.8 if key == 'library' else 2.6
        windows.setdefault(1 if x > 0 else -1, []).extend(((z + dz, y) for dz in (-1.85, 0.0, 1.85)))
    for x, z, hx, hz, h in WALLS:
        out, exterior = _wall_side(x, z, hx, hz)
        m, w, t = _frame(x, z, hx, hz, out)
        extra = []
        if abs(abs(x) - 14.9) < 0.01:
            side = 1 if x > 0 else -1
            for wz, wy in windows[side]:
                u = _local_u(m, x, wz)
                extra.append((u - 0.37, u + 0.37, wy - 0.77 - FLOOR - 0.06, wy + 0.77 - FLOOR + 0.01))
            if side < 0:
                extra.append((_local_u(m, x, -2.1), _local_u(m, x, 2.1), 0.5, 1.45))
                extra[-1] = min(extra[-1][:2]), max(extra[-1][:2]), 0.5, 1.45
        if abs(x - 12.75) < 0.01 and abs(z + 4.1) < 0.01:
            u = _local_u(m, 12.75, z)
            extra.append((u - 1.32, u + 1.32, 0.7, 2.3))
        _wall(p, m, w, h, FLOOR, thickness=t, top=False, extra=extra, **ASHLAR)
        if h < 4.6:
            _crest(p, m, w, h, t)
        else:
            _cornice(p, m, w, h, t)
        if exterior:
            _talud(p, m, w, t)
        continue
    p.box(T(-14.762, 1.075, 0.0), (0.012, 0.92, 4.16), WOOD_LIGHT, material=6)
    for y in (0.6, 1.55):
        p.box(T(-14.758, y, 0.0), (0.02, 0.06, 4.24), TRIM, material=2)
    for side, items in windows.items():
        for wz, wy in items:
            base = wy - 0.77
            inner = T(side * 14.77 - side * 0.002, base, wz) @ _face(pi if side > 0 else 0.0)
            _inner_window(p, inner @ T(0, 0, BLOCK_DEPTH * 0.2), 0.72, 1.54)
            outer = T(side * 15.03, wy - 0.55, wz) @ _face(0.0 if side > 0 else pi)
            _window(p, outer, 0.5, 1.1)

def _wing_doors(p):
    for side in (-1, 1):
        for z in (0.0, -7.0):
            m, w, t = _frame(side * 10.6, z, 0.13, 1.1, side)
            _arch_wall(p, m, w, 5.0, 0.9, 2.0, t, depth=0.36)
            _cornice(p, m, w, 5.0, t)

def _wing_roofs(p):
    for side in (-1, 1):
        M = T(side * 9.125, 4.57, -3.0 - CORRIDOR_EXTENSION / 2)
        _roof_tiles(p, M, 2.95, 17.6 + CORRIDOR_EXTENSION, 0.15, side, ROOF_RED, row=0.3, scallop=0.42, ceiling=True)
    for key, x, z, _ in ROOMS:
        slabs = []
        for side in (-1, 1):
            M = T(x + side * 1.08, 5.28, z) @ R(-side * 0.2, 'z')
            _roof_tiles(p, M, 2.25, 6.04, 0.15, side, ROOF_RED, ceiling=True)
            slabs.append(M)
        _, ry = _slab_point(slabs[1], -1.125, 0.075)
        p.box(T(x, ry + 0.05, z), (0.3, 0.1, 6.15), ROOF_RED[1], ceiling=True)

SLAB = (0.48, 0.26, 0.18)

def _roof_frames(p):
    '''Tableros de los techos con vigas, colgantes de las lámparas, aro del rosetón y tapices del pasillo.'''

    for side in (-1, 1):
        p.box(T(side * 2.12, 6.16, -4.12) @ R(-side * 0.19, 'z'), (4.35, 0.16, 7.05), SLAB, material=2, ceiling=True)
        p.box(T(side * 9.125, 4.57, -3.0 - CORRIDOR_EXTENSION / 2), (2.95, 0.15, 17.6 + CORRIDOR_EXTENSION), SLAB, material=2, ceiling=True)
        for z in (4.0, 1.0, -2.0, -5.0, -8.0, -11.0, -12.6):
            p.box(T(side * 9.125, 4.4, z), (2.95, 0.16, 0.14), WOOD, material=6)
        for j, z in enumerate((1.4, -2.0, -5.4, -8.9)):
            art = T(side * 7.82, 1.35, z) @ R(side * pi / 2)
            p.box(art, (1.3, 1.15, 0.09), WOOD, material=6)
            p.box(art @ T(0, 0, 0.055), (1.14, 0.99, 0.04), TRIM, material=2)
            color, material = [(CORAL, 5), (TEAL, 5), (GOLD, 4)][j % 3]
            p.add(STAR_MESH if j % 2 else LEAF_MESH, art @ T(0, -0.34 if j % 2 == 0 else 0, 0.09) @ S(0.28, 0.34, 1), color, material=material)
            continue
        continue
    for z in (-0.8, -2.8, -4.8, -7.2):
        p.box(T(0, 5.72, z), (8.5, 0.17, 0.15), WOOD, material=6)
    p.box(T(0, 5.1, -6.4), (0.045, 0.7, 0.045), WOOD, material=6)
    p.add(TORUS, T(0, 4.3, -7.54) @ R(pi / 2, 'x') @ S(0.88), TRIM, material=2)
    for i in range(8):
        glass, emit = (GLOW, WINDOW_EMIT) if i % 2 else (SKY_GLASS, 0.13)
        p.add(PANE, T(0, 4.3, -7.58) @ R(i * pi / 4, 'z') @ S(0.86, 0.86, 1), glass, material=3, emit=emit, cast=False)
    for key, x, z, _ in ROOMS:
        for side in (-1, 1):
            p.box(T(x + side * 1.08, 5.28, z) @ R(-side * 0.2, 'z'), (2.25, 0.15, 6.04), SLAB, material=2, ceiling=True)
        p.box(T(x, 4.15, z), (0.035, 1.7, 0.035), WOOD, material=6)

def _flagstones(p, x0, x1, z0, z1, skip=(lambda x, z: False)):
    z = z0
    while z1 - z > 0.2:
        d = float(p.rng.uniform(0.46, 0.62))
        if z1 - (z + d) < 0.3:
            d = z1 - z
        x = x0 + float(p.rng.uniform(0, 0.3))
        if x - x0 > 0.2:
            x = x0
        while x1 - x > 0.2:
            bw = float(p.rng.uniform(0.5, 0.85))
            if x1 - (x + bw) < 0.3:
                bw = x1 - x
            cx, cz = x + bw / 2, z + d / 2
            if not skip(cx, cz):
                lift = float(p.rng.uniform(0.009, 0.016))
                p.box(T(cx, FLOOR + lift / 2, cz), (bw - 0.035, lift, d - 0.035), HIGH_STONE[int(p.rng.integers(3))])
            x += bw
        z += d

def _floor(p):
    def court(x, z):
        if 4.85 < x < 7.15:
            if -1.6 < z < 4.4:
                return True
        if abs(x) < 0.72:
            if 2.4 < z < 5.3:
                return True
        return any(((x - cx) ** 2 + (z - cz) ** 2 < 0.6400000000000001 for cx in (-7.05, 7.05) for cz in (-7.0, 7.0)))

    _flagstones(p, -7.5, 7.5, -7.6, 7.4, court)
    for side in (-1, 1):
        a, b = sorted((side * 7.8, side * 10.45))
        _flagstones(p, a, b, CORRIDOR_BACK + 0.15, 5.65)
    _flagstones(p, -7.8, 7.8, CORRIDOR_BACK + 0.15, CORRIDOR_FRONT - 0.15)

def _bake(world, parts, label, group):
    world._group = group
    for i, ((color, props), pieces) in enumerate(parts.groups.items()):
        name = _mesh(world, f'castle_interior_{label}_{i}', pg.bake(pieces))
        world.add(name, np.eye(4, dtype=np.float32), color, **dict(props))

def build(world):
    '''Arquitectura del interior del castillo (reemplaza la de cartón liso si `world.PAPER_CASTLE_INTERIOR`).'''

    arch = _InteriorParts(23)
    _patio_walls(arch)
    _front_gate(arch)
    _towers(arch)
    _hall_front(arch)
    _hall_roof(arch)
    _gallery(arch)
    _hall_posts(arch)
    _wing_walls(arch)
    _wing_doors(arch)
    _wing_roofs(arch)
    _roof_frames(arch)
    floor = _InteriorParts(29)
    _floor(floor)
    _bake(world, arch, 'arq', 'arquitectura castillo')
    _bake(world, floor, 'suelo', 'suelo castillo')
