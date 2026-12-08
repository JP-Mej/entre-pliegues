"Construye la geometría y el plegado del castillo exterior de cartulina."
from functools import lru_cache
from math import cos, pi, sin, sqrt, tan
import numpy as np
import geometria.geometry as geo
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from escenario.edificios.castle_layout import BASE, PLATFORM_BACK, PLATFORM_FRONT, PLATFORM_HALF, VILLAGE_CASTLE_SCALE, VILLAGE_X, VILLAGE_Z
from geometria.math3d import rotate as R, scale as S, translate as T
from escenario.edificios.paper_house import _mesh
ZOCALO = ((0.47, 0.36, 0.25), (0.53, 0.41, 0.29), (0.42, 0.32, 0.22))
STONE = ((0.8, 0.67, 0.48), (0.74, 0.61, 0.43), (0.85, 0.73, 0.54))
HIGH_STONE = ((0.92, 0.83, 0.65), (0.87, 0.77, 0.58), (0.96, 0.9, 0.75))
MORTAR = (0.34, 0.25, 0.17)
TALUD = (0.4, 0.3, 0.21)
TRIM = (0.97, 0.91, 0.76)
KRAFT = (0.78, 0.62, 0.42)
WOOD = (0.36, 0.23, 0.14)
IRON = (0.2, 0.17, 0.15)
DARK = (0.13, 0.1, 0.08)
GLOW = (1.0, 0.74, 0.36)
FLAME = ((1.0, 0.55, 0.18), (1.0, 0.86, 0.42))
GOLD = (1.0, 0.7, 0.22)
CORAL, TEAL = ((0.89, 0.3, 0.22), (0.12, 0.58, 0.57))
ROOF_RED = ((0.82, 0.27, 0.2), (0.7, 0.2, 0.15))
ROOF_TEAL = ((0.17, 0.52, 0.54), (0.12, 0.41, 0.44))
ROOF_SLATE = ((0.3, 0.4, 0.58), (0.23, 0.31, 0.47))
SIDES = 12
COURSE = 0.2
GAP = 0.026
BLOCK_DEPTH = 0.035
WINDOW_EMIT = 0.75
CUBE = geo.cube()

@lru_cache(maxsize=None)
def _block():
    """Sillar: cartulina unitaria (x, y en [-.5, .5], grosor 1) con los cantos del corte."""
    return kit.extrude(kit._rect_tris(-0.5, 0.5, -0.5, 0.5), [[(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]], 1.0)

@lru_cache(maxsize=None)
def _prism(sides, r0, r1, h, phase):
    """Prisma (o tronco de pirámide) de `sides` caras planas, base en y = 0 y tapa arriba; UV propia por cara."""
    verts, idx = ([], [])
    ring = [(cos(phase + k * 2 * pi / sides), sin(phase + k * 2 * pi / sides)) for k in range(sides + 1)]
    for (ax, az), (bx, bz) in zip(ring, ring[1:]):
        pts = [(ax * r0, 0, az * r0), (bx * r0, 0, bz * r0), (bx * r1, h, bz * r1), (ax * r1, h, az * r1)]
        n = np.cross(np.subtract(pts[2], pts[0]), np.subtract(pts[1], pts[0]))
        mid = np.array(((ax + bx) / 2, 0, (az + bz) / 2))
        n = n / np.linalg.norm(n) * (1 if n @ mid > 0 else -1)
        s = len(verts)
        verts += [(*p, *n, *uv) for p, uv in zip(pts, ((0, 0), (1, 0), (1, 1), (0, 1)))]
        idx += [s + i for tri in kit._facing(pts, n) for i in tri]
        if r1 <= 0:
            continue
        top = [(0, h, 0), (ax * r1, h, az * r1), (bx * r1, h, bz * r1)]
        s = len(verts)
        verts += [(*p, 0, 1, 0, 0.5 + p[0] / r1 / 2, 0.5 + p[2] / r1 / 2) for p in top]
        idx += [s + i for tri in kit._facing(top, (0, 1, 0)) for i in tri]
        continue
    return (np.array(verts, np.float32), np.array(idx, np.uint32))

@lru_cache(maxsize=None)
def _shingles(width, height, scallops, depth):
    return kit.scalloped_strip(width, height, scallops, depth, 0.02)

@lru_cache(maxsize=None)
def _cone_mesh(radius, height, phase):
    return kit.cone_shell(radius, height, SIDES, 0.03, phase)

@lru_cache(maxsize=None)
def _battlement(length, height, merlons, notch):
    return kit.battlement(length, height, merlons, notch, 0.08)

@lru_cache(maxsize=None)
def _lancet(width, height):
    return kit.lancet(width, height, 0.03)

@lru_cache(maxsize=None)
def _arch_sheet(half_width, spring):
    return kit.sheet(kit.arch_outline(half_width, spring, 10), 0.02)
PENNANT = kit.silhouette([(0, 0), (0.42, -0.03), (0.3, -0.11), (0.42, -0.19), (0, -0.22)], 0.015)
BANNER = kit.silhouette([(-0.18, 0), (0.18, 0), (0.18, -0.95), (0, -0.78), (-0.18, -0.95)], 0.02)
STAR = pg.star()
TOOTH = kit.sheet([(-0.03, 0), (0.03, 0), (0, -0.1)], 0.03)
GLUE_TAB = kit.glue_tab()

def _face(phi):
    """Giro que lleva +Z local a la dirección `phi` del plano XZ (0 = +X, pi/2 = +Z, el frente)."""
    return R(pi / 2 - phi, 'y')

class _Parts:
    """Piezas del castillo en coordenadas locales (origen en la puerta), agrupadas por color y propiedades para
    hornearlas en pocas mallas."""

    def __init__(self, seed=11):
        self.groups = {}
        self.rng = np.random.default_rng(seed)

    def add(self, data, m, color, **props):
        props.setdefault('material', 1)
        key = (tuple((round(float(c), 4) for c in color)), tuple(sorted(props.items())))
        self.groups.setdefault(key, []).append((data, np.asarray(m, np.float32)))

    def box(self, m, size, color, **props):
        self.add(CUBE, m @ S(*size), color, **props)

    def stone(self, y):
        """Tono de un sillar según su altura: el zócalo oscuro abajo y la piedra más clara arriba."""
        palette = ZOCALO if y < 0.62 else STONE if y < 2.35 else HIGH_STONE
        return palette[int(self.rng.integers(3))]

def _rects(openings, margin=0.035):
    """Exclusión de huecos rectangulares (x0, x1, y0, y1) para `_ashlar`."""

    def exclude(y0, y1):
        return [(a - margin, b + margin) for a, b, c, d in openings if c - margin < y1 if d + margin > y0]
    return exclude

def _ashlar(p, m, w, h, base_y, exclude=None, y0=0.0, block=(0.24, 0.42), course=COURSE):
    "Sillares de cartulina sobre la cara de un muro."
    y, row = (y0, 0)
    while y < h - 0.06:
        ch = min(course, h - y)
        free = [(-w / 2, w / 2)]
        for a, b in exclude(y, y + ch) if exclude else []:
            free = [part for f0, f1 in free for part in ((f0, min(f1, a)), (max(f0, b), f1)) if part[1] - part[0] > 0.04]
        for f0, f1 in free:
            x = f0
            first = True
            while f1 - x > 0.04:
                bw = float(p.rng.uniform(*block))
                if first and row % 2:
                    bw *= 0.5
                first = False
                if f1 - (x + bw) < block[0] * 0.55:
                    bw = f1 - x
                cx, cy = (x + bw / 2, y + ch / 2)
                lift = BLOCK_DEPTH * float(p.rng.uniform(0.8, 1.25))
                p.add(_block(), m @ T(cx, cy, lift / 2) @ S(bw - GAP, ch - GAP, lift), p.stone(base_y + cy))
                x += bw
            continue
        y += ch
        row += 1

def _wall(p, m, w, h, base_y, holes=(), extra=(), thickness=0.2, back=True, top=True, machicolations=False, merlons=None, exclude=None, core=None, block=(0.24, 0.42), course=COURSE):
    "Lienzo de muralla: alma de cartón con los `holes` recortados (saeteras), sillares en ambas caras salvo en los huecos y en `extra` (ventanas y puertas sobrepuestas), adarve y parapeto almenado; con matacanes, el parapeto vuela sobre una fila de canecillos."
    data = core if core is not None else kit.wall(w, h, list(holes), thickness)
    p.add(data, m, MORTAR, material=2)
    ex = exclude or _rects(list(holes) + list(extra))
    _ashlar(p, m @ T(0, 0, thickness / 2), w, h - (0.16 if machicolations else 0), base_y, ex, block=block, course=course)
    if back:
        _ashlar(p, m @ R(pi, 'y') @ T(0, 0, thickness / 2), w, h, base_y, lambda a, b: [(-x1, -x0) for x0, x1 in ex(a, b)], block=block, course=course)
    if not top:
        return
    p.box(m @ T(0, h + 0.03, 0), (w, 0.06, thickness + 0.1), TRIM, material=2)
    count = merlons or max(3, int(round(w / 0.34)))
    if machicolations:
        for x in np.linspace(-w / 2 + 0.1, w / 2 - 0.1, max(2, int(w / 0.2))):
            p.box(m @ T(float(x), h - 0.08, thickness / 2 + 0.07), (0.07, 0.16, 0.14), HIGH_STONE[0], material=2)
        p.box(m @ T(0, h - 0.08, thickness / 2 + 0.006), (w, 0.16, 0.012), DARK, material=1)
        p.add(_battlement(round(w, 3), 0.44, count, 0.17), m @ T(0, h - 0.02, thickness / 2 + 0.13), HIGH_STONE[1])
        p.box(m @ T(0, h - 0.02, thickness / 2 + 0.07), (w, 0.035, 0.16), TRIM, material=2)
        return
    p.add(_battlement(round(w, 3), 0.38, count, 0.16), m @ T(0, h + 0.02, thickness / 2 - 0.04), HIGH_STONE[1])

def _glue_tabs(p, m, w, count):
    for x in np.linspace(-w / 2 + 0.25, w / 2 - 0.25, count):
        p.add(GLUE_TAB, m @ T(float(x), 0.012, 0.02) @ R(pi / 2, 'x'), KRAFT, cast=False)

def _window(p, m, w, h):
    """Ventana ojival encendida: marco de cartulina, vidrio cálido con parteluz y alféizar. `m` en la base."""
    p.add(_lancet(round(w + 0.09, 3), round(h + 0.08, 3)), m @ T(0, -0.04, 0.012), TRIM)
    p.add(_lancet(round(w, 3), round(h, 3)), m @ T(0, 0, 0.03), GLOW, material=3, emit=WINDOW_EMIT, cast=False)
    p.box(m @ T(0, h * 0.45, 0.05), (0.022, h * 0.9, 0.012), IRON, material=6)
    p.box(m @ T(0, h * 0.42, 0.05), (w, 0.018, 0.012), IRON, material=6)
    p.box(m @ T(0, -0.045, 0.04), (w + 0.14, 0.045, 0.08), TRIM, material=2)

def _banner(p, m, color, length=1.0):
    """Estandarte colgante de tela con una estrella dorada; `m` en el centro de la barra de arriba."""
    p.box(m @ T(0, 0.02, 0.02), (0.46, 0.035, 0.035), WOOD, material=6)
    for side in (-1, 1):
        p.box(m @ T(side * 0.24, 0.02, 0.02), (0.05, 0.05, 0.05), GOLD, material=4)
    p.add(BANNER, m @ T(0, 0, 0.03) @ S(1, length, 1), color, material=5)
    p.box(m @ T(0, -0.12, 0.042), (0.36, 0.03, 0.006), GOLD, material=5)
    p.add(STAR, m @ T(0, -0.4 * length, 0.05) @ S(0.1, 0.1, 0.3), GOLD, material=4)

def _torch(p, m):
    """Antorcha de pared: soporte de hierro, copa y llama de papel encendida. `m` en el muro, z afuera."""
    p.box(m @ T(0, 0, 0.08), (0.035, 0.035, 0.16), IRON, material=6)
    p.box(m @ T(0, -0.1, 0.02), (0.06, 0.2, 0.025), IRON, material=6)
    p.add(_prism(6, 0.045, 0.065, 0.1, 0.0), m @ T(0, -0.02, 0.17), IRON, material=6)
    for k, (color, w, h, emit) in enumerate(((FLAME[0], 0.12, 0.26, 1.6), (FLAME[1], 0.07, 0.16, 2.2))):
        for turn in (0, pi / 2):
            p.add(_lancet(w, h), m @ T(0, 0.07, 0.17) @ R(turn + k * 0.4, 'y') @ T(0, 0, 0.004 * k), color, material=3, emit=emit, cast=False)

def _cone(p, m, radius, height, colors, flag=None):
    """Chapitel cónico de papel plegado cubierto de hileras de tejas festoneadas (como los tejados de las casas),
    con remate dorado y banderín. `m` en el centro de la base."""
    phase = pi / 2 - pi / SIDES
    p.add(_cone_mesh(round(radius, 3), round(height, 3), phase), m, colors[1])
    apex = np.array((0.0, height, 0.0))
    ring = [np.array((radius * cos(phase + k * 2 * pi / SIDES), 0.0, radius * sin(phase + k * 2 * pi / SIDES))) for k in range(SIDES + 1)]
    mid0 = (ring[0] + ring[1]) / 2
    slant = float(np.linalg.norm(apex - mid0))
    rows = max(2, int(slant * 0.78 / 0.17))
    step = slant * 0.78 / rows
    base_w = float(np.linalg.norm(ring[1] - ring[0]))
    for a, b in zip(ring, ring[1:]):
        mid = (a + b) / 2
        up = (apex - mid) / slant
        along = (b - a) / np.linalg.norm(b - a)
        out = np.cross(along, up)
        if out @ mid < 0:
            along = -along
            out = -out
        for j in range(rows):
            s = j * step
            width = base_w * (1 - s / slant) + 0.02
            frame = np.eye(4, dtype=np.float32)
            frame[:3, 0], frame[:3, 1], frame[:3, 2] = (along, up, out)
            frame[:3, 3] = mid + up * s + out * (0.012 + 0.005 * j)
            strip = _shingles(round(width, 3), round(step * 1.5, 3), max(1, int(round(width / 0.11))), round(step * 0.42, 3))
            p.add(strip, m @ frame, colors[j % 2])
        continue
    p.add(_prism(8, 0.045, 0.0, 0.16, 0.0), m @ T(0, height - 0.03, 0), GOLD, material=4)
    if flag is not None:
        p.box(m @ T(0, height + 0.3, 0), (0.025, 0.55, 0.025), WOOD, material=6)
        p.add(PENNANT, m @ T(0.012, height + 0.55, 0) @ R(flag[1], 'y'), flag[0], material=5)

pass
pass

def _tower(p, x, z, r, h, roof, crown=False, windows=(), slits=(), talud=0.5, cone_h=1.5, base_y=0.0, flag=None, cone_r=None):
    """Torre redonda de papel plegado: talud oscuro, cordón, hiladas de sillares trabadas, ventanas encendidas,
    canecillos y, arriba, un cono de tejas (con corona almenada si `crown`). windows: (phi, y, ancho, alto)."""
    base = T(x, base_y, z)
    phase = pi / 2 - pi / SIDES
    d = r * cos(pi / SIDES)
    if talud:
        p.add(_prism(SIDES, round(r + 0.13, 3), round(r + 0.01, 3), round(talud, 3), phase), base, TALUD, material=2)
        p.add(_prism(SIDES, round(r + 0.045, 3), round(r + 0.045, 3), 0.07, phase), base @ T(0, talud, 0), TRIM, material=2)
    p.add(_prism(2 * SIDES, round(d - 0.004, 3), round(d - 0.004, 3), round(h, 3), 0.0), base, MORTAR, material=2)
    holes = [(phi, y - 0.05, y + hh + 0.08, (ww / 2 + 0.05) / r) for phi, y, ww, hh in windows]
    holes += [(phi, y - 0.04, y + hh + 0.04, 0.06 / r) for phi, y, hh in slits]
    start = talud + 0.07 if talud else 0.0
    bw = 2 * d * tan(pi / SIDES)
    courses = max(1, int(round((h - 0.1 - start) / COURSE)))
    ch = (h - 0.1 - start) / courses
    for c in range(courses):
        y0 = start + c * ch
        ph = phase + c % 2 * pi / SIDES
        for k in range(SIDES):
            phi = ph + (k + 0.5) * 2 * pi / SIDES
            if any((abs((phi - wphi + pi) % (2 * pi) - pi) < pi / SIDES + half and (a < y0 + ch and b > y0) for wphi, a, b, half in holes)):
                continue
            lift = BLOCK_DEPTH * float(p.rng.uniform(0.8, 1.3))
            p.add(_block(), base @ T(d * cos(phi), y0 + ch / 2, d * sin(phi)) @ _face(phi) @ T(0, 0, lift / 2) @ S(bw - GAP, ch - GAP, lift), p.stone(base_y + y0 + ch / 2))
    for phi, y, ww, hh in windows:
        _window(p, base @ T(d * cos(phi), y, d * sin(phi)) @ _face(phi), ww, hh)
    for phi, y, hh in slits:
        m = base @ T(d * cos(phi), y, d * sin(phi)) @ _face(phi)
        p.box(m @ T(0, hh / 2, 0.01), (0.05, hh, 0.02), DARK, material=1)
        p.box(m @ T(0, hh * 0.6, 0.012), (0.14, 0.045, 0.02), DARK, material=1)
        for side in (-1, 1):
            p.box(m @ T(side * 0.05, hh / 2, 0.02), (0.035, hh + 0.06, 0.03), TRIM, material=2)
    for k in range(SIDES):
        phi = phase + (k + 0.5) * 2 * pi / SIDES
        p.box(base @ T((d + 0.05) * cos(phi), h - 0.08, (d + 0.05) * sin(phi)) @ _face(phi), (0.08, 0.16, 0.12), HIGH_STONE[0], material=2)
    if crown:
        rc = r + 0.11
        p.add(_prism(SIDES, round(rc, 3), round(rc, 3), 0.22, phase), base @ T(0, h, 0), HIGH_STONE[2], material=2)
        p.add(_prism(SIDES, round(rc + 0.02, 3), round(rc + 0.02, 3), 0.04, phase), base @ T(0, h + 0.22, 0), TRIM, material=2)
        dc = rc * cos(pi / SIDES)
        for k in range(0, SIDES, 2):
            phi = phase + (k + 0.5) * 2 * pi / SIDES
            p.box(base @ T((dc - 0.05) * cos(phi), h + 0.35, (dc - 0.05) * sin(phi)) @ _face(phi), (2 * dc * sin(pi / SIDES) * 0.95, 0.22, 0.1), HIGH_STONE[1], material=2)
        _cone(p, base @ T(0, h + 0.05, 0), cone_r or r * 0.86, cone_h, roof, flag)
    else:
        p.add(_prism(SIDES, round(r + 0.07, 3), round(r + 0.07, 3), 0.07, phase), base @ T(0, h, 0), TRIM, material=2)
        _cone(p, base @ T(0, h + 0.07, 0), cone_r or r + 0.2, cone_h, roof, flag)

def _bartizan(p, m, r, h, roof, cone_h, flag=None):
    """Garita volada en la esquina de un muro: ménsula cónica invertida, cuerpo de sillares y conito."""
    p.add(_prism(SIDES, 0.03, round(r + 0.02, 3), 0.42, pi / 2 - pi / SIDES), m @ T(0, -0.42, 0), HIGH_STONE[0], material=2)
    p.add(_prism(SIDES, round(r + 0.04, 3), round(r + 0.04, 3), 0.05, pi / 2 - pi / SIDES), m @ T(0, -0.02, 0), TRIM, material=2)
    p.add(_prism(SIDES, round(r, 3), round(r, 3), round(h, 3), pi / 2 - pi / SIDES), m, HIGH_STONE[0], material=2)
    for y in np.arange(COURSE, h - 0.05, COURSE):
        p.add(_prism(SIDES, round(r + 0.006, 3), round(r + 0.006, 3), 0.014, pi / 2 - pi / SIDES), m @ T(0, float(y), 0), STONE[1], material=2)
    d = r * cos(pi / SIDES)
    p.box(m @ T(0, h * 0.45, d + 0.005), (0.04, h * 0.4, 0.02), DARK)
    _cone(p, m @ T(0, h, 0), r + 0.09, cone_h, roof, flag)
GATE_HALF, GATE_SPRING = (0.75, 1.15)
VOUSSOIR = (0.77, 1.03)

def _gatehouse(p):
    """Barbacana: muro del portal con dovelas, rastrillo levantado, pasadizo y la luz del patio al fondo."""
    w, h, thick = (2.5, 2.7, 0.3)
    m = T(0, 0, 0)
    core = kit.arch_wall(w, h, GATE_HALF, GATE_SPRING, thick, 14)

    def exclude(y0, y1):
        if y0 < GATE_SPRING:
            return [(-GATE_HALF - 0.2, GATE_HALF + 0.2)]
        dy = max(y0 - GATE_SPRING, 0)
        if dy >= VOUSSOIR[1] + 0.1:
            return []
        half = sqrt((VOUSSOIR[1] + 0.1) ** 2 - dy * dy)
        return [(-half, half)]
    _wall(p, m, w, h, 0.0, thickness=thick, machicolations=True, merlons=7, exclude=exclude, core=core)
    front = thick / 2
    for i, y in enumerate(np.arange(0, GATE_SPRING - 0.05, COURSE)):
        bw = 0.2 if i % 2 else 0.3
        for side in (-1, 1):
            p.add(_block(), m @ T(side * (GATE_HALF + bw / 2), float(y) + COURSE / 2, front + 0.025) @ S(bw - GAP, COURSE - GAP, 0.05), TRIM if i % 2 else HIGH_STONE[2])
    count = 11
    for i in range(count):
        a0, a1 = (pi * i / count + 0.012, pi * (i + 1) / count - 0.012)
        r0, r1 = (VOUSSOIR[0], VOUSSOIR[1] + (0.1 if i == count // 2 else 0))
        pts = [(r0 * cos(a1), r0 * sin(a1)), (r0 * cos(a0), r0 * sin(a0)), (r1 * cos(a0), r1 * sin(a0)), (r1 * cos(a1), r1 * sin(a1))]
        color = (0.98, 0.86, 0.55) if i == count // 2 else TRIM if i % 2 else HIGH_STONE[1]
        p.add(kit.sheet(pts[::-1], 0.06), m @ T(0, GATE_SPRING, front + 0.03), color, material=2)
        continue
    grid = m @ T(0, 0, 0.02)
    for x in np.linspace(-GATE_HALF + 0.08, GATE_HALF - 0.08, 8):
        p.box(grid @ T(float(x), 1.92, 0), (0.045, 0.9, 0.04), WOOD, material=6)
        p.add(TOOTH, grid @ T(float(x), 1.47, 0), IRON, material=6)
    for y in (1.6, 1.82, 2.04):
        p.box(grid @ T(0, y, 0.025), (2 * GATE_HALF + 0.1, 0.04, 0.025), WOOD, material=6)
    for side in (-1, 1):
        p.box(m @ T(side * (GATE_HALF + 0.06), 1.0, -0.6), (0.12, 2.0, 0.9), (0.3, 0.23, 0.16), material=2)
    p.box(m @ T(0, 2.0, -0.6), (2 * GATE_HALF + 0.24, 0.1, 0.9), (0.24, 0.18, 0.13), material=2)
    for i, z in enumerate(np.arange(0.12, -1.06, -0.16)):
        p.box(m @ T(0, 0.012, float(z)), (2 * GATE_HALF - 0.02, 0.024, 0.14), WOOD if i % 2 else (0.43, 0.28, 0.17), material=6)

def _keep(p):
    """Torre del homenaje escalonada: cuerpo bajo con garitas, cuerpo alto y torreón con chapitel."""
    z, w, d, h = (-1.95, 2.1, 1.0, 4.05)
    for face, (ox, oz, phi, length) in enumerate([(0, d / 2, pi / 2, w), (0, -d / 2, -pi / 2, w), (w / 2, 0, 0, d), (-w / 2, 0, pi, d)]):
        m = T(ox, 0, z + oz) @ _face(phi)
        windows = [(-0.62, 3.3, 0.2, 0.44), (0.62, 3.3, 0.2, 0.44)] if face == 0 else [(0, 3.3, 0.2, 0.44)]
        openings = [(x - ww / 2, x + ww / 2, y, y + hh) for x, y, ww, hh in windows]
        _ashlar(p, m, length, h - 0.16, 0.0, _rects(openings))
        for x, y, ww, hh in windows:
            _window(p, m @ T(x, y, 0), ww, hh)
        p.box(m @ T(0, h - 0.08, 0.006), (length, 0.16, 0.012), DARK)
        for x in np.linspace(-length / 2 + 0.1, length / 2 - 0.1, max(2, int(length / 0.2))):
            p.box(m @ T(float(x), h - 0.08, 0.07), (0.07, 0.16, 0.14), HIGH_STONE[0], material=2)
        p.add(_battlement(round(length + 0.2, 3), 0.4, max(3, int(round(length / 0.34))), 0.16), m @ T(0, h - 0.02, 0.13), HIGH_STONE[1])
        continue
    p.box(T(0, h / 2, z), (w - 0.01, h, d - 0.01), MORTAR, material=2)
    p.box(T(0, h - 0.02, z), (w + 0.1, 0.04, d + 0.1), TRIM, material=2)
    _banner(p, T(0, 3.88, z + d / 2 + 0.04), CORAL, 1.05)
    for side in (-1, 1):
        _bartizan(p, T(side * (w / 2 + 0.02), 3.5, z + d / 2 + 0.02), 0.2, 0.78, ROOF_RED, 0.8, (GOLD, -0.3 * side))
    w2, d2, h2 = (1.4, 0.7, 1.0)
    p.box(T(0, h + h2 / 2, z), (w2 - 0.01, h2, d2 - 0.01), MORTAR, material=2)
    for face, (ox, oz, phi, length) in enumerate([(0, d2 / 2, pi / 2, w2), (0, -d2 / 2, -pi / 2, w2), (w2 / 2, 0, 0, d2), (-w2 / 2, 0, pi, d2)]):
        m = T(ox, h, z + oz) @ _face(phi)
        windows = [(-0.3, 0.25, 0.18, 0.42), (0.3, 0.25, 0.18, 0.42)] if face == 0 else []
        openings = [(x - ww / 2, x + ww / 2, y, y + hh) for x, y, ww, hh in windows]
        _ashlar(p, m, length, h2, h, _rects(openings), block=(0.2, 0.34))
        for x, y, ww, hh in windows:
            _window(p, m @ T(x, y, 0), ww, hh)
        p.add(_battlement(round(length + 0.1, 3), 0.36, max(3, int(round(length / 0.3))), 0.15), m @ T(0, h2 + 0.02, 0.0), HIGH_STONE[2])
        continue
    p.box(T(0, h + h2 + 0.03, z), (w2 + 0.1, 0.06, d2 + 0.1), TRIM, material=2)
    _tower(p, 0, z, 0.36, 0.55, ROOF_TEAL, talud=0.0, cone_h=1.85, base_y=h + h2, flag=(CORAL, 0.4), cone_r=0.52, windows=[(pi / 2, 0.14, 0.14, 0.26)])

def _castle(p):
    _gatehouse(p)
    for side in (-1, 1):
        _tower(p, side * 1.25, -0.12, 0.42, 3.15, ROOF_TEAL, crown=True, cone_h=1.45, slits=[(pi / 2 + side * 0.5, 1.05, 0.45)], windows=[(pi / 2, 2.25, 0.16, 0.34)], flag=(GOLD, -0.2 * side))
        tower_front = T(side * 1.25, 0, -0.12)
        d = 0.42 * cos(pi / SIDES)
        _banner(p, tower_front @ T(0, 2.05, d + 0.06), CORAL if side < 0 else TEAL, 0.95)
        phi = pi / 2 + side * pi / 5
        _torch(p, tower_front @ T(d * cos(phi), 1.45, d * sin(phi)) @ _face(phi) @ T(0, 0, BLOCK_DEPTH))
        x0, x1 = (side * 1.25, side * 3.0)
        cx, length = ((x0 + x1) / 2, abs(x1 - x0))
        m = T(cx, 0, -0.22)
        slits = [(o - 0.035, o + 0.035, 0.7, 1.22) for o in (-0.25, 0.4)]
        p.add(_block(), m @ T(0, 0.2, 0.1) @ R(-0.32, 'x') @ T(0, 0, 0.05) @ S(length, 0.48, 0.1), TALUD, material=2)
        _wall(p, m, length, 1.85, 0.0, slits, machicolations=True)
        for a, b, y0, y1 in slits:
            p.box(m @ T((a + b) / 2, (y0 + y1) / 2, -0.12), (0.12, y1 - y0 + 0.06, 0.02), DARK, cast=False)
        _glue_tabs(p, m @ T(0, 0, 0.25), length - 0.4, 3)
        _wall(p, T(side * 2.95, 0, -0.68) @ _face(0 if side > 0 else pi), 1.0, 1.85, 0.0)
        _bartizan(p, T(side * 3.0, 1.5, -0.1), 0.22, 0.78, ROOF_RED, 0.9, (TEAL, 0.3 * side))
        continue
    m = T(0, 0, -1.15)
    windows = [(-1.75, 2.0, 0.2, 0.44), (-0.95, 2.0, 0.2, 0.44), (0.95, 2.0, 0.2, 0.44), (1.75, 2.0, 0.2, 0.44)]
    openings = [(x - ww / 2, x + ww / 2, y, y + hh) for x, y, ww, hh in windows]
    door = (-0.45, 0.45, 0.0, 1.2)
    _wall(p, m, 5.1, 2.85, 0.0, extra=openings + [door], machicolations=True)
    for x, y, ww, hh in windows:
        _window(p, m @ T(x, y, 0.1), ww, hh)
    p.add(_arch_sheet(0.45, 0.78), m @ T(0, 0, 0.112), (1.0, 0.66, 0.32), material=3, emit=0.7, cast=False)
    p.add(_arch_sheet(0.53, 0.78), m @ T(0, 0, 0.104), TRIM, material=2)
    for side in (-1, 1):
        _tower(p, side * 2.55, -1.15, 0.5, 3.45, ROOF_RED, cone_h=2.0, windows=[(pi / 2, 2.55, 0.2, 0.46), (pi / 2 + side * (pi / 2 - 0.35), 1.6, 0.18, 0.4)], slits=[(pi / 2, 1.15, 0.42)], flag=(CORAL, 0.25 * side))
    _keep(p)
    for side in (-1, 1):
        _tower(p, side * 1.47, -2.02, 0.34, 4.7, ROOF_SLATE, crown=True, cone_h=1.65, cone_r=0.31, windows=[(pi / 2, 3.75, 0.14, 0.32)], slits=[(pi / 2, 2.6, 0.4)], flag=(GOLD, 0.3 * side))
        _wall(p, T(side * 2.55, 0, -1.72) @ _face(0 if side > 0 else pi), 1.1, 2.6, 0.0, back=False)
        _tower(p, side * 2.55, -2.25, 0.3, 3.0, ROOF_TEAL, talud=0.4, cone_h=1.25)
    _wall(p, T(0, 0, -2.3) @ _face(-pi / 2), 5.1, 2.6, 0.0, back=False)

def _assemble(world):
    """Hornea el castillo (una vez por mundo) en una malla por color y material."""
    cache = getattr(world, '_paper_castle', None)
    if cache is None:
        parts = _Parts()
        _castle(parts)
        cache = []
        for i, ((color, props), pieces) in enumerate(parts.groups.items()):
            name = _mesh(world, f'paper_castle_{i}', pg.bake(pieces))
            cache.append((name, color, dict(props)))
        world._paper_castle = cache
    return cache

def build(w, opening, t=0.0):
    """Castillo del pueblo (reemplaza a `castle.build_village_castle` si `world.PAPER_CASTLE`)."""
    from escenario.edificios.castle import drawbridge
    root = T(VILLAGE_X, BASE, VILLAGE_Z) @ R(-(1 - opening) * pi * 0.49, 'x')
    k = VILLAGE_CASTLE_SCALE
    body = root @ S(k)
    w._group = 'suelo castillo'
    front, back, half = (PLATFORM_FRONT, PLATFORM_BACK, PLATFORM_HALF)
    w.box_matrix(root @ T(0, -0.44, (front - back) / 2), (2 * half, 0.86, front + back), (0.54, 0.39, 0.24), material=2)
    w.box_matrix(root @ T(0, -0.055, (front - back) / 2 + 0.075), (2 * half + 0.2, 0.11, front + back + 0.15), TRIM, material=1)
    w._group = 'castillo exterior'
    for name, color, props in _assemble(w):
        w.add(name, body, color, **props)
    w._group = 'suelo castillo'
    drawbridge(w, root)
