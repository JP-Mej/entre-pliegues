"Construye la galería de origami, la sala de mapas y el mobiliario del trono."
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin, tan
import numpy as np
import geometria.paper_kit as kit
from escenario.edificios.castle_wing_layout import DOOR_POSTS, PROPS, PROPS_EAST, WALLS
from geometria.math3d import rotate as R, scale as S, segment, translate as T
from escenario.personaje.origami_dragon import _emit_array, _sheet
from escenario.edificios.paper_castle import FLAME, GLOW, GOLD, TRIM, WOOD, _prism
from salas.paper_interiors import FLAT, _Parts, _ball, _card, _circle, _commit, _frustum, _ring, _sil, _sparkle, _valance
PAPER_CASTLE_EAST = True
FLOOR_TOP = 0.134
ORIGAMI = (12.75, 0.0)
MAPS = (12.75, -7.0)
IN_X = (10.765, 14.735)
WALL_FACE = 0.184
EYE = np.eye(4, dtype=np.float32)
WOOD_LIGHT = (0.43, 0.28, 0.17)
IRON = (0.2, 0.17, 0.15)
METAL = (0.78, 0.83, 0.86)
RED, DARK, ORANGE = ((0.8, 0.24, 0.14), (0.55, 0.14, 0.1), (0.95, 0.52, 0.27))
INNER, IVORY = ((0.99, 0.89, 0.72), (0.97, 0.93, 0.8))
TEAL_A, TEAL_B = ((0.17, 0.52, 0.54), (0.12, 0.41, 0.44))
CORAL, TEAL_CLOTH = ((0.89, 0.3, 0.22), (0.12, 0.58, 0.57))
CARPET = (0.79, 0.36, 0.23)
STONE, STONE_LIGHT, STONE_DARK = ((0.85, 0.73, 0.54), (0.92, 0.83, 0.65), (0.74, 0.61, 0.43))
GREEN_A, GREEN_B = ((0.42, 0.64, 0.32), (0.3, 0.51, 0.26))
PINK = (0.96, 0.6, 0.7)
BLUE = (0.32, 0.56, 0.78)
STRAW_A, STRAW_B = ((0.82, 0.75, 0.5), (0.77, 0.7, 0.45))

def _flag():
    return PAPER_CASTLE_EAST

@lru_cache(maxsize=None)
def _flame_mesh(w, h):
    return kit.lancet(w, h, 0.006)

@lru_cache(maxsize=None)
def _gable():
    """Prisma triangular unitario (tejado a dos aguas): triángulo en x-y extruido en z."""
    return kit.sheet([(-0.5, 0.0), (0.5, 0.0), (0.0, 1.0)], 1.0)

@lru_cache(maxsize=None)
def _ogive(half, spring, rise, steps=8):
    """Contorno de arco apuntado: jambas de alto `spring`, flecha `rise` y luz 2 * half (lámina de grosor 1)."""
    r = (half * half + rise * rise) / (2 * half)
    cx = half - r
    top = atan2(rise, -cx)
    right = [(cx + r * cos(a), spring + r * sin(a)) for a in np.linspace(0, top, steps)]
    left = [(-x, y) for x, y in reversed(right[:-1])]
    return kit.silhouette([(-half, 0.0), (half, 0.0)] + right + left, 1.0)

@lru_cache(maxsize=None)
def _outline(points, thickness=1.0):
    return kit.silhouette(list(points), thickness)

def _flame(p, m, k=1.0):
    """Llama de papel encendida: dos láminas en cruz, la de afuera naranja y el corazón amarillo."""
    for i, (color, w, h, emit) in enumerate(((FLAME[0], 0.055, 0.12, 1.6), (FLAME[1], 0.03, 0.075, 2.2))):
        for turn in (0.0, pi / 2):
            p.add(_flame_mesh(round(w * k, 4), round(h * k, 4)), m @ R(turn + i * 0.4) @ T(0, 0, 0.003 * i), color, material=3, emit=emit, cast=False)

def _candle(p, x, y, z, h=0.15, r=0.026, dish=True, k=1.0):
    """Vela de papel marfil en su platillo dorado, con la llama encima."""
    if dish:
        p.add(_circle(), T(x, y + 0.006, z) @ FLAT @ S(r * 2.4, r * 2.4, 0.012), GOLD, material=4)
    p.add(_frustum(8, r, r * 0.9, h), T(x, y + 0.012, z), IVORY)
    p.box((x, y + 0.012 + h + 0.012, z), (0.006, 0.024, 0.006), IRON, material=6)
    _flame(p, T(x, y + 0.012 + h + 0.012, z), k)

def _disc(p, x, top, z, r, t, color, **props):
    p.add(_circle(28), T(x, top - t / 2, z) @ FLAT @ S(r, r, t), color, **props)

def _plaque(p, m, chip, w=0.3, h=0.17):
    """Cartelito: marco dorado, cartulina marfil, renglones de tinta y una muestra del papel. `m` en el centro."""
    p.card(m @ T(0, 0, 0.006), w, h, 0.012, GOLD, material=4)
    p.card(m @ T(0, 0, 0.014), w - 0.04, h - 0.04, 0.006, IVORY)
    for k, lw in enumerate((0.15, 0.1, 0.13)):
        p.card(m @ T(-0.035 - (0.15 - lw) / 2, 0.035 - k * 0.035, 0.019), lw, 0.013, 0.004, IRON, material=6)
    p.card(m @ T(0.085, 0, 0.019), 0.05, 0.05, 0.004, chip)

def _table(p, F, w, d, top, top_color=WOOD_LIGHT, legs=WOOD):
    """Mesa de tablero grueso, faldón y patas torneadas (frustos y nudos). `F` en el centro, a nivel del suelo."""
    p.boxm(F @ T(0, top - 0.03, 0), (w, 0.06, d), top_color, material=6)
    p.boxm(F @ T(0, top - 0.11, 0), (w - 0.14, 0.1, d - 0.14), legs, material=6)
    h = top - 0.06 - 0.13
    for sx in (-1, 1):
        for sz in (-1, 1):
            leg = F @ T(sx * (w / 2 - 0.11), 0.13, sz * (d / 2 - 0.11))
            p.add(_frustum(8, 0.065, 0.065, 0.05), leg, legs, material=6)
            p.add(_frustum(8, 0.045, 0.06, h - 0.05), leg @ T(0, 0.05, 0), legs, material=6)
            p.add(_ball(), leg @ T(0, h * 0.42, 0) @ S(0.075, 0.055, 0.075), legs, material=6)
    for sz in (-1, 1):
        p.boxm(F @ T(0, 0.26, sz * (d / 2 - 0.11)), (w - 0.22, 0.04, 0.04), legs, material=6)

def _bench(p, F, length, h=0.4, depth=0.32):
    """Banco: asiento de tablas sobre dos patas recortadas con un arco y un travesaño. Largo en x local."""
    p.boxm(F @ T(0, h - 0.025, 0), (length, 0.05, depth), WOOD_LIGHT, material=6)
    p.boxm(F @ T(0, h - 0.07, depth / 2 - 0.03), (length - 0.1, 0.05, 0.025), WOOD, material=6)
    hl = round(h - 0.18, 3)
    leg = _outline(((-0.14, 0.0), (-0.07, 0.0), (-0.04, 0.07), (0.04, 0.07), (0.07, 0.0), (0.14, 0.0), (0.11, hl), (-0.11, hl)))
    for u in (-length / 2 + 0.16, length / 2 - 0.16):
        p.add(leg, F @ T(u, 0.13, 0) @ R(pi / 2) @ S(depth / 0.32, 1, 0.04), WOOD, material=6)
    p.boxm(F @ T(0, 0.27, 0), (length - 0.3, 0.04, 0.04), WOOD, material=6)

def _candelabrum(p, x, z, h=1.45, color=GOLD, mat=4, yaw=0.0, y0=0.13, span=0.26):
    """Candelabro de pie: pie escalonado, fuste con nudos, brazo de tres velas (la del centro más alta)."""
    F = T(x, y0, z) @ R(yaw)
    p.add(_frustum(8, 0.19, 0.12, 0.06), F, color, material=mat)
    p.add(_frustum(8, 0.07, 0.04, 0.06), F @ T(0, 0.06, 0), color, material=mat)
    p.add(_frustum(8, 0.03, 0.026, h - 0.2), F @ T(0, 0.12, 0), color, material=mat)
    for y in (h * 0.42, h - 0.14):
        p.add(_ball(), F @ T(0, y, 0) @ S(0.05, 0.045, 0.05), color, material=mat)
    p.boxm(F @ T(0, h - 0.08, 0), (2 * span + 0.05, 0.03, 0.03), color, material=mat)
    for u in (-span, 0.0, span):
        p.boxm(F @ T(u, h - 0.08 + 0.05, 0), (0.024, 0.1, 0.024), color, material=mat)
        top = F @ T(u, h + 0.02 + (0.06 if u == 0 else 0), 0)
        q = top[:3, 3]
        p.add(_frustum(8, 0.05, 0.03, 0.03), T(*q) @ T(0, -0.03, 0), color, material=mat)
        _candle(p, float(q[0]), float(q[1]) - 0.012, float(q[2]), h=0.16, dish=False)

def _slab_bottom(x, xc):
    """Altura de la cara de abajo del tablero del techo de una sala (dos faldones inclinados 0,20 rad)."""
    s = 1.0 if x >= xc else -1.0
    cx = xc + s * 1.08
    return 5.28 - s * (x - cx) * tan(0.2) - 0.075 / cos(0.2)

class _Fold:
    """Facetas planas de papel con grosor (como `origami_dragon`): cada faceta en su tono y los cantos claros."""

    def __init__(self, thickness=0.022, edge=INNER):
        self.tris = {}
        self.thickness = thickness
        self.edge = edge

    def facet(self, color, *points):
        pts = [np.asarray(q, float) for q in points]
        faces = [(0, k, k + 1) for k in range(1, len(pts) - 1)]
        normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if np.linalg.norm(normal) < 1e-09:
            return
        front, back, edges = _sheet(pts, faces, self.thickness, normal)
        self.tris.setdefault(color, []).extend(front + back)
        self.tris.setdefault(self.edge, []).extend(edges)

    def mirror(self, color, *points):
        """La faceta y su espejo respecto del plano z = 0 (figuras simétricas)."""
        self.facet(color, *points)
        self.facet(color, *[(x, y, -z) for x, y, z in points])

    def bake(self):
        return {color: _emit_array(np.asarray(tris, float).reshape(-1, 3, 3), 1.6) for color, tris in self.tris.items()}

def _crane(f, a=RED, b=DARK):
    """Grulla: cuerpo en rombo, alas con su pliegue de monte, cuello y cola finos y la cabeza doblada."""
    N, Tl, Bf, Bb = ((0.2, 0.3, 0), (-0.2, 0.3, 0), (0.07, 0, 0), (-0.07, 0, 0))
    for s in (-1, 1):
        side = (0, 0.24, s * 0.13)
        f.facet(a if s > 0 else b, N, side, Bf)
        f.facet(b if s > 0 else a, side, Bb, Bf)
        f.facet(a if s > 0 else b, Tl, Bb, side)
        f.facet(b, N, Tl, side)
        wf, wb, wm, wt = ((0.15, 0.31, s * 0.03), (-0.15, 0.31, s * 0.03), (0, 0.35, s * 0.07), (-0.1, 0.5, s * 0.92))
        f.facet(a, wf, wt, wm)
        f.facet(b, wm, wt, wb)
        neck_tip, tail_tip = ((0.6, 0.78, 0), (-0.64, 0.7, 0))
        f.facet(a if s > 0 else b, (0.12, 0.3, s * 0.03), (0.24, 0.13, 0), neck_tip)
        f.facet(a if s > 0 else b, (-0.12, 0.3, s * 0.03), (-0.24, 0.13, 0), tail_tip)
        f.facet(b if s > 0 else a, (0.57, 0.79, s * 0.024), (0.63, 0.82, 0), (0.76, 0.69, 0))
        continue

def _frog(f, a=GREEN_A, b=GREEN_B):
    """Rana saltarina: lomo facetado, ojos en pirámide, patas delanteras abiertas y traseras plegadas en zeta."""
    Fp, H, Ap, Bp = ((0.4, 0.07, 0), (0.28, 0.17, 0), (0.02, 0.25, 0), (-0.34, 0.02, 0))
    for s in (-1, 1):
        Sp = (0.02, 0.0, s * 0.25)
        f.facet(a, Fp, H, Sp)
        f.facet(b, H, Ap, Sp)
        f.facet(a, Ap, Bp, Sp)
        e0, e1, e2, apex = ((0.2, 0.14, s * 0.05), (0.29, 0.135, s * 0.05), (0.245, 0.13, s * 0.13), (0.245, 0.245, s * 0.09))
        f.facet(b, e0, e1, apex)
        f.facet(a, e1, e2, apex)
        f.facet(a, e2, e0, apex)
        f.facet(b, (0.18, 0.035, s * 0.13), (0.37, 0, s * 0.32), (0.1, 0, s * 0.22))
        hip, knee, heel, toe = ((-0.22, 0.05, s * 0.13), (-0.02, 0.19, s * 0.31), (-0.12, 0, s * 0.37), (-0.47, 0, s * 0.34))
        f.facet(a, hip, knee, heel)
        f.facet(b, hip, heel, toe)
        continue

def _boat(f, a=TEAL_A, b=TEAL_B):
    """Barco de papel: casco de dos trapecios, proa y popa, y la vela central en tienda."""
    for s in (-1, 1):
        f.facet(a, (-0.5, 0.22, s * 0.03), (0.5, 0.22, s * 0.03), (0.28, 0, s * 0.12), (-0.28, 0, s * 0.12))
        f.facet(b, (-0.26, 0.21, s * 0.03), (0.26, 0.21, s * 0.03), (0, 0.64, 0))
        f.facet(b, (s * 0.5, 0.22, -0.03), (s * 0.5, 0.22, 0.03), (s * 0.28, 0, 0.12), (s * 0.28, 0, -0.12))
        f.facet(a, (s * 0.26, 0.21, -0.03), (s * 0.26, 0.21, 0.03), (0, 0.64, 0))
    f.facet(b, (-0.28, 0, -0.12), (0.28, 0, -0.12), (0.28, 0, 0.12), (-0.28, 0, 0.12))

def _fish(f, a=IVORY, b=RED):
    """Pez koi: cuerpo en rombo inflado, cola partida, aletas dorsal y pectorales y ojos de tinta."""
    N, Tp, Bt, Tb = ((0.42, 0.26, 0), (0, 0.46, 0), (0, 0.06, 0), (-0.3, 0.26, 0))
    for s in (-1, 1):
        C = (0.06, 0.26, s * 0.09)
        f.facet(a, N, Tp, C)
        f.facet(b, Tp, Tb, C)
        f.facet(a, Tb, Bt, C)
        f.facet(b, Bt, N, C)
        f.facet(b, (0.12, 0.19, s * 0.07), (0.02, 0.15, s * 0.085), (-0.04, 0.05, s * 0.21))
        n = np.cross(np.subtract(Tp, N), np.subtract(C, N))
        n = n / np.linalg.norm(n) * (1 if n[2] * s > 0 else -1) * 0.016
        c = np.array(N) * 0.62 + np.array(Tp) * 0.23 + np.array(C) * 0.15 + n
        f.facet(IRON, c + (0.025, 0, 0), c + (-0.015, 0.022, 0), c + (-0.015, -0.022, 0))
        continue
    f.facet(b, Tb, (-0.55, 0.5, 0.03), (-0.44, 0.26, 0))
    f.facet(a, Tb, (-0.44, 0.26, 0), (-0.55, 0.02, -0.03))
    f.facet(b, (0.08, 0.45, 0), (-0.17, 0.37, 0), (-0.07, 0.58, 0))

def _lotus(f):
    """Flor de loto: hoja octogonal plegada en dos verdes, tres coronas de pétalos con nervio y la cápsula."""
    ring = [(0.55 * cos(k * pi / 4 + pi / 8), 0.0, 0.55 * sin(k * pi / 4 + pi / 8)) for k in range(8)]
    for k in range(8):
        f.facet(GREEN_A if k % 2 else GREEN_B, (0, 0.035, 0), ring[k], ring[(k + 1) % 8])
    for count, r0, h, w, tilt, phase, color in ((8, 0.12, 0.44, 0.15, 1.0, 0.0, PINK), (8, 0.08, 0.4, 0.13, 0.62, pi / 8, PINK), (6, 0.04, 0.32, 0.1, 0.28, 0.0, INNER)):
        for k in range(count):
            phi = phase + k * 2 * pi / count
            m = T(r0 * cos(phi), 0.03, r0 * sin(phi)) @ R(pi / 2 - phi) @ R(tilt, 'x')
            pts = [m @ np.array((*q, 1.0)) for q in ((0, 0, 0), (-w, h * 0.45, -0.05), (0, h, 0), (w, h * 0.45, -0.05))]
            pts = [q[:3] for q in pts]
            f.facet(color, pts[0], pts[2], pts[1])
            f.facet(color, pts[0], pts[3], pts[2])
        continue
    for k in range(6):
        a0, a1 = (k * pi / 3, (k + 1) * pi / 3)
        f.facet(GREEN_A if k % 2 else GREEN_B, (0.05 * cos(a0), 0.03, 0.05 * sin(a0)), (0.05 * cos(a1), 0.03, 0.05 * sin(a1)), (0.08 * cos(a1), 0.16, 0.08 * sin(a1)), (0.08 * cos(a0), 0.16, 0.08 * sin(a0)))
    f.facet(GREEN_A, *[(0.08 * cos(k * pi / 3), 0.16, 0.08 * sin(k * pi / 3)) for k in range(6)])

def _fox(f, a=ORANGE, b=RED, c=INNER):
    """Zorro sentado: lomo en tienda, pecho blanco, cabeza piramidal con orejas y hocico y la cola enroscada."""
    Nk, Tb = ((0.1, 0.36, 0), (-0.24, 0.1, 0))
    for s in (-1, 1):
        Ff, Bf = ((0.14, 0, s * 0.09), (-0.2, 0, s * 0.13))
        f.facet(a, Nk, Ff, Bf)
        f.facet(b, Nk, Bf, Tb)
        Sn, Cs, Es, Bk, Tp = ((0.33, 0.4, 0), (0.12, 0.37, s * 0.1), (0.05, 0.62, s * 0.085), (-0.01, 0.44, 0), (0.12, 0.5, 0))
        f.facet(a, Sn, Tp, Cs)
        f.facet(b, Tp, Es, Cs)
        f.facet(a, Es, Bk, Cs)
        f.facet(c, Tp, Bk, Es)
    f.facet(c, Nk, (0.14, 0, -0.09), (0.14, 0, 0.09))
    f.facet(c, (0.33, 0.4, 0), (0.12, 0.37, -0.1), (0.12, 0.37, 0.1))
    f.facet(DARK, (0.335, 0.405, 0), (0.3, 0.42, -0.025), (0.3, 0.42, 0.025))
    T1, T2, T3 = ((-0.32, 0, 0.1), (-0.1, 0.02, 0.28), (-0.15, 0.14, 0.13))
    f.facet(b, Tb, T1, T3)
    f.facet(a, T3, T1, T2)
    f.facet(c, T2, (0.05, 0, 0.33), (-0.03, 0.08, 0.27))

def _butterfly(f, a=ORANGE, b=DARK):
    """Mariposa monarca: alas delanteras y traseras levantadas en V, cada una con su pliegue, cuerpo y antenas."""

    def wing(points, s, lift, color):
        f.facet(color, *[(u, v * sin(lift), s * (0.02 + v * cos(lift))) for u, v in points])
    for s in (-1, 1):
        wing(((0.1, 0), (0.44, 0.46), (0.2, 0.5)), s, 0.75, a)
        wing(((0.1, 0), (0.2, 0.5), (-0.02, 0.48), (-0.04, 0)), s, 0.75, b)
        wing(((-0.04, 0), (-0.1, 0.4), (-0.4, 0.3)), s, 0.55, a)
        wing(((-0.04, 0), (-0.4, 0.3), (-0.26, 0.02)), s, 0.55, b)
        f.facet(IRON, (0.18, 0.0, 0), (0, 0.04, s * 0.03), (-0.32, 0, 0))
        f.facet(IRON, (0.15, 0.02, s * 0.008), (0.32, 0.17, s * 0.09), (0.15, 0.035, s * 0.012))
FIGURES = {'crane': _crane, 'frog': _frog, 'boat': _boat, 'fish': _fish, 'lotus': _lotus, 'fox': _fox, 'butterfly': _butterfly}

@lru_cache(maxsize=None)
def figure(name):
    """Mallas de una figura por papel, en unidades de diseño (una vez por proceso)."""
    f = _Fold()
    FIGURES[name](f)
    return f.bake()

@lru_cache(maxsize=None)
def _tinted_crane(a, b):
    f = _Fold()
    _crane(f, a, b)
    return f.bake()

def _place(p, meshes, m):
    for color, data in meshes.items():
        p.add(data, m, color)

def _tatami(p):
    """Tatamis de 1 x 1,83 con ribetes oscuros en los lados largos y un umbral de madera en la puerta."""
    p.group = 'suelo castillo'
    x0, z0 = (IN_X[0], -2.735)
    w, d = ((IN_X[1] - IN_X[0]) / 4, 1.8233333333333333)
    for i in range(4):
        for j in range(3):
            x, z = (x0 + (i + 0.5) * w, z0 + (j + 0.5) * d)
            p.flat(x, FLOOR_TOP, z, w - 0.012, d - 0.012, 0.014, STRAW_A if (i + j) % 2 else STRAW_B, material=5)
            for k in range(1, 6):
                p.flat(x, FLOOR_TOP + 0.001, z - d / 2 + k * d / 6, w - 0.1, 0.006, 0.003, STRAW_B if (i + j) % 2 else STRAW_A, material=5)
            for sx in (-1, 1):
                p.flat(x + sx * (w / 2 - 0.035), FLOOR_TOP + 0.002, z, 0.05, d - 0.02, 0.006, TEAL_B)
        continue
    p.flat(10.61, FLOOR_TOP - 0.002, 0.0, 0.34, 1.8, 0.012, WOOD_LIGHT, material=6)

def _pedestal(p, x, z, yaw, chip, top=0.86, w=0.54):
    """Peana: zócalo de madera, filete dorado, cuerpo acanalado de cartulina, cornisa, tapa y cartelito."""
    F = T(x, 0, z) @ R(yaw)
    p.boxm(F @ T(0, 0.175, 0), (w + 0.14, 0.09, w + 0.14), WOOD, material=6)
    p.boxm(F @ T(0, 0.235, 0), (w + 0.06, 0.03, w + 0.06), GOLD, material=4)
    body = top - 0.25 - 0.075
    p.boxm(F @ T(0, 0.25 + body / 2, 0), (w, body, w), TEAL_B)
    for k in range(4):
        face = F @ R(k * pi / 2)
        for u in np.linspace(-w / 2 + 0.07, w / 2 - 0.07, 5):
            p.card(face @ T(float(u), 0.25 + body / 2, w / 2 + 0.006), 0.035, body - 0.08, 0.012, TRIM, material=2)
    p.boxm(F @ T(0, top - 0.0575, 0), (w + 0.08, 0.04, w + 0.08), GOLD, material=4)
    p.boxm(F @ T(0, top - 0.0185, 0), (w + 0.03, 0.037, w + 0.03), TRIM, material=2)
    _plaque(p, F @ T(0, top - 0.2, w / 2 + 0.012), chip)
    return F

def _water(p, x, z, w, d, top):
    """Agua de papel: lámina azul con hileras de olas festoneadas de espuma."""
    p.flat(x, top + 0.012, z, w, d, 0.012, BLUE)
    for k, dz in enumerate(np.linspace(-d / 2 + 0.08, d / 2 - 0.08, 4)):
        wave = _valance(round(w - 0.1 - 0.08 * (k % 2), 3), 0.02, 9 + k % 2, 0.02)
        p.add(wave, T(x, top + 0.012 + 0.022, z + float(dz)) @ R(pi, 'z') @ S(1, 1, 0.01), INNER)

def _water_case(p):
    """Vitrina baja del agua bajo el diagrama: mueble de madera, bandeja de agua, el barco y el pez saltando."""
    p.group = 'vitrina del agua'
    x, z, w, d, top = (12.75, -2.4, 2.1, 0.52, 0.62)
    p.box((x, 0.175, z), (w + 0.06, 0.09, d + 0.06), WOOD, material=6)
    p.box((x, (0.22 + top - 0.04) / 2, z), (w, top - 0.04 - 0.22, d), WOOD_LIGHT, material=6)
    for u in (-0.7, 0.0, 0.7):
        p.box((x + u, 0.41, z + d / 2 + 0.008), (0.62, 0.26, 0.016), WOOD, material=6)
        p.box((x + u + 0.24, 0.41, z + d / 2 + 0.025), (0.03, 0.07, 0.02), GOLD, material=4)
    p.box((x, top - 0.02, z), (w + 0.08, 0.04, d + 0.08), TRIM, material=2)
    for side in (-1, 1):
        p.box((x, top + 0.03, z + side * (d / 2 - 0.01)), (w, 0.06, 0.02), GOLD, material=4)
        p.box((x + side * (w / 2 - 0.01), top + 0.03, z), (0.02, 0.06, d), GOLD, material=4)
    _water(p, x, z, w - 0.04, d - 0.04, top)
    _place(p, figure('boat'), T(12.25, top + 0.008, z) @ R(0.35) @ S(0.52))
    fx = 13.35
    p.box((fx, top + 0.05, z), (0.012, 0.07, 0.012), IRON, material=6)
    p.boxm(T(fx, top + 0.26, z), (0.012, 0.42, 0.012), IRON, material=6)
    _place(p, figure('fish'), T(fx, top + 0.47, z) @ R(-0.25) @ R(0.32, 'z') @ T(0, -0.0372, 0) @ S(0.62))
    for u, chip in ((-0.7, TEAL_A), (0.7, RED)):
        _plaque(p, T(x + u, 0.41, z + d / 2 + 0.016), chip, 0.26, 0.14)

def _diagram(p):
    """Diagrama de pliegues en la pared norte: patrón de la base de pájaro y seis pasos de la grulla."""
    p.group = 'diagrama de pliegues'
    W, H = (2.9, 1.5)
    M = T(12.75, 2.2, -2.9 + WALL_FACE)
    p.card(M @ T(0, 0, 0.02), W + 0.14, H + 0.14, 0.04, WOOD, material=6)
    p.card(M @ T(0, 0, 0.045), W, H, 0.012, IVORY)
    top = M @ T(0, 0, 0.052)
    p.card(top @ T(0, H / 2 - 0.1, 0), 1.2, 0.11, 0.004, RED)
    for k, lw in enumerate((0.5, 0.3)):
        p.card(top @ T(-0.25 + k * 0.5, H / 2 - 0.1, 0.004), lw, 0.025, 0.003, IVORY)
    C = top @ T(-0.82, -0.07, 0)
    a = 0.55
    p.polyline(C, [(-a, -a), (a, -a), (a, a), (-a, a)], 0.014, 0.003, IRON, closed=True, material=6)

    def dashed(q0, q1, color):
        q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
        n = max(2, int(np.linalg.norm(q1 - q0) / 0.07))
        for k in range(n):
            if k % 2 == 0:
                p.stroke(C, q0 + (q1 - q0) * k / n, q0 + (q1 - q0) * (k + 1) / n, 0.012, 0.003, color)
    for q0, q1 in (((-a, -a), (a, a)), ((-a, a), (a, -a))):
        dashed(q0, q1, TEAL_B)
    for q0, q1 in (((-a, 0), (a, 0)), ((0, -a), (0, a))):
        p.stroke(C, q0, q1, 0.012, 0.003, RED)
    p.polyline(C, [(0, -a), (a, 0), (0, a), (-a, 0)], 0.011, 0.003, RED, closed=True)
    k = a * tan(pi / 8)
    for sx in (-1, 1):
        for sy in (-1, 1):
            corner = (sx * a, sy * a)
            dashed(corner, (sx * k, 0), TEAL_B)
            dashed(corner, (0, sy * k), TEAL_B)
    shapes = [((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)), ((-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5)), ((0, -0.5), (0.36, 0), (0, 0.5), (-0.36, 0)), ((0, -0.5), (0.2, 0.1), (0, 0.5), (-0.2, 0.1)), ((0, -0.3), (0.12, -0.05), (0.48, 0.38), (0.1, 0.05), (0, 0.24), (-0.1, 0.05), (-0.48, 0.38), (-0.12, -0.05)), ((0, -0.12), (0.18, 0.0), (0.5, 0.42), (0.42, 0.48), (0.2, 0.14), (0, 0.2), (-0.42, 0.02), (-0.18, -0.02))]
    for i, shape in enumerate(shapes):
        cx, cy = (0.05 + i % 3 * 0.5, 0.22 - i // 3 * 0.56)
        cell = top @ T(cx, cy, 0)
        p.polyline(cell, [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)], 0.008, 0.003, TRIM, closed=True, material=2)
        p.add(_outline(tuple(shape)), cell @ T(0, 0.01, 0.003) @ S(0.3, 0.3, 0.004), RED if i < 5 else ORANGE)
        for dot in range(i + 1):
            p.add(_circle(), cell @ T(-0.17 + dot * 0.035, -0.17, 0.004) @ S(0.011, 0.011, 0.003), IRON, material=6)
        if i % 3 < 2:
            p.stroke(cell, (0.21, 0), (0.28, 0), 0.012, 0.003, IRON, material=6)
            p.add(_outline(((0, -0.025), (0.035, 0), (0, 0.025))), cell @ T(0.28, 0, 0.001) @ S(1, 1, 0.003), IRON, material=6)
        continue

def _andon(p, x, z, h=1.05, w=0.3):
    """Andón: lámpara de pie de papel encendido sobre un bastidor de madera con travesaños."""
    p.group = f'andón {x:g},{z:g}'
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((x + sx * w / 2, 0.13 + h / 2, z + sz * w / 2), (0.035, h, 0.035), WOOD, material=6)
    for y in (0.3, 0.13 + h - 0.03):
        for sx in (-1, 1):
            p.box((x + sx * w / 2, y, z), (0.03, 0.03, w), WOOD, material=6)
            p.box((x, y, z + sx * w / 2), (w, 0.03, 0.03), WOOD, material=6)
    y0, y1 = (0.32, 0.13 + h - 0.05)
    for k in range(4):
        face = T(x, (y0 + y1) / 2, z) @ R(k * pi / 2)
        p.card(face @ T(0, 0, w / 2 - 0.004), w - 0.03, y1 - y0, 0.006, GLOW, material=3, emit=0.75, cast=False)
        for y in (-0.2, 0.12):
            p.card(face @ T(0, y, w / 2 + 0.004), w - 0.03, 0.014, 0.008, WOOD, material=6)
    p.box((x, 0.13 + h + 0.01, z), (w + 0.08, 0.025, w + 0.08), WOOD, material=6)
    p.group = 'recinto'

def _lantern(p, x, z):
    """Farol de papel colgado del poste del techo, alrededor de la bombilla de la sala (castle_wings.lights)."""
    p.group = 'arquitectura castillo'
    y = 2.92
    for r0, r1, h in ((0.24, 0.34, 0.18), (0.34, 0.34, 0.24), (0.34, 0.24, 0.18)):
        p.add(_frustum(14, r0, r1, h, False), T(x, y, z), GLOW, material=3, emit=0.75, cast=False)
        p.add(_ring(1.0, 0.03), T(x, y, z) @ S(r0), IRON, material=6)
        y += h
    p.add(_ring(1.0, 0.03), T(x, y, z) @ S(0.24), IRON, material=6)
    p.add(_frustum(10, 0.25, 0.07, 0.06), T(x, y, z), IRON, material=6)
    p.box((x, y + 0.07, z), (0.03, 0.14, 0.03), IRON, material=6)
    p.card(T(x, 3.1799999999999997, z) @ R(0.4) @ T(0, 0, 0.345), 0.1, 0.16, 0.004, RED)
    p.group = 'recinto'

def _hanging_cranes(p):
    """Grullas de colores colgadas de hilos desde el techo (lejos del farol y por encima de las figuras)."""
    cranes = ((11.55, -1.45, 2.65, 0.6, (RED, DARK)), (11.75, 1.35, 3.05, -0.9, (TEAL_A, TEAL_B)), (12.45, -2.0, 3.25, 2.1, (ORANGE, RED)), (13.35, 1.75, 2.75, 1.3, (GREEN_A, GREEN_B)), (13.55, -0.85, 3.15, -2.2, (PINK, RED)), (12.35, 1.95, 2.55, 0.2, (IVORY, INNER)), (13.95, 0.45, 2.95, 2.8, (BLUE, TEAL_B)), (11.35, 0.15, 3.35, -0.4, (ORANGE, DARK)))
    for i, (x, z, y, yaw, tones) in enumerate(cranes):
        p.group = f'grulla colgada {i}'
        k = 0.22
        _place(p, _tinted_crane(*tones), T(x, y, z) @ R(yaw) @ S(k))
        top = _slab_bottom(x, ORIGAMI[0]) - 0.02
        back = y + 0.31 * k
        p.box((x, (back + top) / 2, z), (0.006, top - back, 0.006), IVORY)
    p.group = 'recinto'

def origami_room(world):
    p = _Parts(31)
    _tatami(p)
    exhibits = ((14.2, -1.75, -pi / 2, 'frog', GREEN_A, 0.78, -2.3), (14.2, 0.0, -pi / 2, 'crane', RED, 0.42, 1.15), (14.2, 1.75, -pi / 2, 'lotus', PINK, 0.5, 0.0), (11.55, 2.25, pi, 'fox', ORANGE, 0.8, 1.75), (12.95, 2.25, pi, 'butterfly', ORANGE, 0.62, 1.2))
    for x, z, yaw, name, chip, k, turn in exhibits:
        p.group = f'origami {name}'
        top = 0.86
        _pedestal(p, x, z, yaw, chip, top)
        if name == 'butterfly':
            p.add(_frustum(10, 0.09, 0.08, 0.03), T(x, top, z), WOOD, material=6)
            p.box((x, top + 0.2, z), (0.012, 0.36, 0.012), IRON, material=6)
            _place(p, figure(name), T(x, top + 0.38, z) @ R(turn) @ R(-0.25, 'x') @ S(k))
            continue
        _place(p, figure(name), T(x, top + 0.001, z) @ R(turn) @ S(k))
        continue
    _water_case(p)
    _diagram(p)
    for z in (-2.42, 2.42):
        _andon(p, 11.0, z)
    _lantern(p, *ORIGAMI)
    _hanging_cranes(p)
    _commit(world, 'castle_east_origami', p)

def _planks(p):
    """Tablas de madera en dos tonos, con juntas escalonadas, y una alfombra verde azulada bajo la mesa."""
    p.group = 'suelo castillo'
    x0, x1, z0, z1 = (IN_X[0], IN_X[1], -9.735, -4.265)
    n = 12
    w = (x1 - x0) / n
    rng = np.random.default_rng(41)
    for i in range(n):
        x = x0 + (i + 0.5) * w
        cut = float(rng.uniform(z0 + 1.2, z1 - 1.2))
        for a, b in ((z0, cut), (cut, z1)):
            tone = WOOD_LIGHT if (i + (a > z0)) % 2 else WOOD
            p.flat(x, FLOOR_TOP, (a + b) / 2, w - 0.014, b - a - 0.012, 0.014, tone, material=6)
    p.flat(10.61, FLOOR_TOP - 0.002, -7.0, 0.34, 1.8, 0.012, WOOD_LIGHT, material=6)
    p.flat(12.8, FLOOR_TOP + 0.004, -7.0, 2.95, 2.35, 0.008, TEAL_CLOTH, material=5)
    p.flat(12.8, FLOOR_TOP + 0.007, -7.0, 2.75, 2.15, 0.006, TRIM, material=2)
    p.flat(12.8, FLOOR_TOP + 0.01, -7.0, 2.65, 2.05, 0.006, TEAL_CLOTH, material=5)

def _maquette(p, F):
    """Maqueta de papel sobre la mesa: loma con el castillo almenado, el río con su puente y el pueblo."""
    p.boxm(F @ T(0, 0.015, 0), (2.0, 0.03, 1.42), TRIM, material=2)
    p.boxm(F @ T(0, 0.0375, 0), (1.92, 0.015, 1.34), GREEN_A)
    y = 0.045
    river = [(-0.16, 0.67), (-0.04, 0.36), (-0.14, 0.08), (0.0, -0.22), (-0.08, -0.48), (0.0, -0.67)]
    p.polyline(F @ T(0, y + 0.004, 0) @ FLAT, [(a, -b) for a, b in river], 0.13, 0.008, BLUE)
    p.boxm(F @ T(-0.08, y + 0.03, -0.07) @ R(-0.25), (0.36, 0.02, 0.12), WOOD_LIGHT, material=6)
    for u in (-0.06, 0.06):
        p.boxm(F @ T(-0.08, y + 0.05, -0.07) @ R(-0.25) @ T(0, 0, u), (0.36, 0.03, 0.01), WOOD, material=6)
    hill = F @ T(0.55, y, -0.02)
    p.add(_frustum(8, 0.46, 0.33, 0.08, True, pi / 8), hill, GREEN_B)
    base = hill @ T(0, 0.08, 0)
    p.boxm(base @ T(0, 0.01, 0), (0.52, 0.02, 0.52), STONE_DARK)
    for k in range(4):
        side = base @ R(k * pi / 2) @ T(0, 0.02, 0.22)
        p.add(kit.battlement(0.44, 0.13, 5, 0.04, 0.03), side, STONE)
    for sx in (-1, 1):
        for sz in (-1, 1):
            tower = base @ T(sx * 0.22, 0.02, sz * 0.22)
            p.add(_prism(8, 0.055, 0.055, 0.2, 0.0), tower, STONE_LIGHT)
            p.add(kit.cone_shell(0.075, 0.13, 8, 0.01), tower @ T(0, 0.2, 0), RED)
    keep = base @ T(0.03, 0.02, -0.03)
    p.boxm(keep @ T(0, 0.14, 0), (0.18, 0.28, 0.16), STONE_LIGHT)
    p.add(kit.cone_shell(0.15, 0.17, 4, 0.01, pi / 4), keep @ T(0, 0.28, 0), TEAL_A)
    p.boxm(keep @ T(0, 0.47, 0), (0.008, 0.06, 0.008), IRON, material=6)
    p.add(_outline(((0, 0), (0.06, -0.015), (0, -0.03))), keep @ T(0.004, 0.5, 0) @ S(1, 1, 0.004), RED)
    p.boxm(base @ T(-0.225, 0.07, 0), (0.012, 0.1, 0.1), IRON, material=6)
    houses = ((-0.75, 0.42, 0.3, IVORY, RED), (-0.52, 0.52, -0.2, STONE_LIGHT, TEAL_A), (-0.66, 0.12, 0.1, IVORY, TEAL_A), (-0.42, 0.2, 0.5, STONE_LIGHT, RED), (-0.8, -0.22, -0.1, IVORY, RED), (-0.5, -0.32, 0.3, STONE_LIGHT, RED), (-0.7, -0.52, 0.0, IVORY, TEAL_A))
    for hx, hz, yaw, wall, roof in houses:
        h = F @ T(hx, y, hz) @ R(yaw)
        p.boxm(h @ T(0, 0.045, 0), (0.13, 0.09, 0.1), wall)
        p.add(_gable(), h @ T(0, 0.09, 0) @ S(0.15, 0.07, 0.12) @ T(0, 0, -0.5), roof)
        p.boxm(h @ T(0, 0.03, 0.051), (0.03, 0.05, 0.004), WOOD, material=6)
    for tx, tz in ((-0.3, 0.62), (-0.28, -0.12), (-0.9, 0.05), (-0.88, 0.55), (-0.32, -0.58), (0.25, 0.55), (0.85, 0.5), (0.88, -0.5), (0.25, -0.55), (0.3, 0.1)):
        tree = F @ T(tx, y, tz)
        p.boxm(tree @ T(0, 0.02, 0), (0.015, 0.04, 0.015), WOOD, material=6)
        p.add(_frustum(6, 0.045, 0.0, 0.12, True), tree @ T(0, 0.035, 0), GREEN_B)
    p.polyline(F @ T(0, y + 0.002, 0) @ FLAT, [(-0.45, 0.05), (-0.25, 0.07), (0.1, 0.1), (0.3, 0.02)], 0.035, 0.004, INNER)
    for px, pz in ((-0.62, 0.25), (0.55, -0.3), (-0.08, -0.07)):
        p.boxm(F @ T(px, y + 0.05, pz), (0.006, 0.1, 0.006), METAL, material=4)
        p.add(_ball(), F @ T(px, y + 0.105, pz) @ S(0.018), RED)

def _rolled(p, m, length, r=0.03, paper=IVORY, ribbon=RED):
    """Mapa enrollado: cilindro de papel a lo largo de y local, con la espiral del borde y una cinta."""
    p.add(_frustum(12, r, r, length), m, paper)
    for y in (0.0, length):
        p.add(_circle(12), m @ T(0, y, 0) @ FLAT @ S(r * 0.6, r * 0.6, 0.004) @ T(0, 0, 0), INNER if paper == IVORY else IVORY)
    p.add(_ring(1.0, 0.18), m @ T(0, length * 0.5, 0) @ S(r * 1.08), ribbon)

def _desk(p):
    """Escritorio del cartógrafo contra la pared sur, con casillero de mapas enrollados."""
    p.group = 'escritorio de mapas'
    x, z, w, d, top = (12.75, -9.4, 1.9, 0.6, 0.72)
    F = T(x, 0, z)
    _table(p, F, w, d, top)
    back = z - d / 2 + 0.07
    p.box((x, top + 0.29, back - 0.06), (w - 0.04, 0.58, 0.02), WOOD, material=6)
    for y in (top + 0.01, top + 0.29, top + 0.57):
        p.box((x, y, back), (w - 0.04, 0.02, 0.14), WOOD, material=6)
    for k in range(5):
        p.box((x - (w - 0.04) / 2 + k * (w - 0.04) / 4, top + 0.29, back), (0.02, 0.56, 0.14), WOOD, material=6)
    for k in range(4):
        for row, y in enumerate((top + 0.02, top + 0.3)):
            cx = x - (w - 0.04) / 2 + (k + 0.5) * (w - 0.04) / 4
            for j, du in enumerate((-0.08, 0.0, 0.08)[:2 + (k + row) % 2]):
                _rolled(p, T(cx + du, y + 0.035 + 0.002 * j, -9.67) @ R(pi / 2, 'x'), 0.2, 0.032, IVORY if (j + k) % 2 else INNER, RED if (j + row) % 2 else TEAL_B)
    mx, mz = (x - 0.3, z + 0.06)
    p.flat(mx, top + 0.006, mz, 0.78, 0.44, 0.006, IVORY)
    for sx in (-1, 1):
        _rolled(p, T(mx + sx * 0.41, top + 0.028, mz - 0.25) @ R(pi / 2, 'x'), 0.5, 0.028, IVORY, IVORY)
    m = T(mx, top + 0.0095, mz) @ FLAT
    p.polyline(m, [(-0.3, 0.1), (-0.18, 0.16), (-0.05, 0.1), (0.05, 0.15), (0.2, 0.08), (0.32, 0.14)], 0.012, 0.002, TEAL_B)
    p.add(_outline(((-0.3, -0.18), (-0.1, -0.15), (0.0, -0.05), (-0.12, 0.04), (-0.28, 0.0))), m @ S(1, 1, 0.002), GREEN_A)
    p.add(_circle(), m @ T(0.18, -0.08, 0) @ S(0.07, 0.05, 0.002), BLUE)
    for k in range(6):
        p.stroke(m, (-0.2 + k * 0.07, -0.05 + 0.02 * sin(k)), (-0.17 + k * 0.07, -0.04 + 0.02 * sin(k + 0.5)), 0.01, 0.002, RED)
    hinge = np.array((mx + 0.12, top + 0.2, mz + 0.02))
    for u in (-0.07, 0.07):
        p.add(_card(), segment(hinge, (mx + 0.12 + u, top + 0.01, mz + 0.02), 0.012) @ S(1, 1, 1), METAL, material=4)
    p.add(_ball(), T(*hinge) @ S(0.02), GOLD, material=4)
    p.box((hinge[0], hinge[1] + 0.03, hinge[2]), (0.008, 0.04, 0.008), GOLD, material=4)
    bx, bz = (x + 0.35, z + 0.1)
    p.add(_frustum(16, 0.11, 0.11, 0.035), T(bx, top, bz), GOLD, material=4)
    _disc(p, bx, top + 0.04, bz, 0.095, 0.006, IVORY)
    p.add(_sil(_sparkle(0.3)), T(bx, top + 0.043, bz) @ FLAT @ S(0.17, 0.17, 0.003), TEAL_B)
    p.add(_sil(_sparkle(0.3)), T(bx, top + 0.045, bz) @ FLAT @ R(pi / 4, 'z') @ S(0.11, 0.11, 0.003), RED)
    p.add(_outline(((0, -0.075), (0.012, 0), (0, 0.075), (-0.012, 0))), T(bx, top + 0.05, bz) @ FLAT @ R(0.5, 'z') @ S(1, 1, 0.004), IRON, material=6)
    p.add(_ring(1.0, 0.08), T(bx, top + 0.042, bz) @ S(0.105), GOLD, material=4)
    feather = _outline(((0, 0), (0.012, 0.05), (0.03, 0.16), (0.022, 0.24), (0, 0.28), (-0.018, 0.2), (-0.02, 0.1)))
    for k, (ix, iz) in enumerate(((x + 0.68, z - 0.12), (x + 0.55, z - 0.16))):
        p.add(_frustum(8, 0.045, 0.035, 0.06), T(ix, top, iz), IRON, material=6)
        p.add(_frustum(8, 0.02, 0.022, 0.02), T(ix, top + 0.06, iz), GOLD, material=4)
        quill = T(ix, top + 0.05, iz) @ R(0.6 + k * 1.7) @ R(0.35, 'z')
        p.box((ix, top + 0.07, iz), (0.004, 0.04, 0.004), IVORY)
        p.add(feather, quill @ T(0, 0.02, 0) @ S(1, 1, 0.004), IVORY if k == 0 else INNER)
        p.add(_card(), quill @ T(0, 0.1, 0) @ S(0.004, 0.2, 0.004), IRON, material=6)
        continue
    _candle(p, x - 0.82, top, z + 0.08, h=0.17)
    p.group = 'recinto'

def _plan_chest(p):
    """Cajonera de planos contra la pared este, con mapas enrollados y uno a medio desenrollar."""
    p.group = 'cajonera de planos'
    x, z, d, l, h = (14.42, -7.0, 0.52, 1.7, 0.92)
    p.box((x, 0.17, z), (d + 0.04, 0.08, l + 0.04), WOOD, material=6)
    p.box((x, 0.13 + (h - 0.13) / 2 + 0.04, z), (d, h - 0.13 - 0.04, l), WOOD_LIGHT, material=6)
    p.box((x, h - 0.01, z), (d + 0.06, 0.04, l + 0.06), WOOD, material=6)
    for row in range(4):
        for col in (-1, 1):
            cy = 0.3 + row * 0.15
            cz = z + col * l / 4
            p.box((x - d / 2 - 0.006, cy, cz), (0.012, 0.13, l / 2 - 0.05), WOOD, material=6)
            p.box((x - d / 2 - 0.022, cy, cz), (0.02, 0.025, 0.12), GOLD, material=4)
    for k, (dz, paper, ribbon) in enumerate(((-0.55, IVORY, RED), (-0.35, INNER, TEAL_B), (0.45, IVORY, TEAL_B))):
        _rolled(p, T(x - 0.05 + 0.1 * (k % 2), h + 0.042, z + dz) @ R(pi / 2, 'z') @ T(0, -0.22, 0), 0.44, 0.032, paper, ribbon)
    p.flat(x - 0.04, h + 0.016, z + 0.08, 0.44, 0.5, 0.006, IVORY)
    p.box((x - d / 2 - 0.036, h - 0.14, z + 0.08), (0.006, 0.3, 0.5), IVORY)
    _rolled(p, T(x - d / 2 - 0.055, h - 0.3, z - 0.17) @ R(pi / 2, 'x') @ T(0, 0, 0), 0.5, 0.03, IVORY, IVORY)
    m = T(x - d / 2 - 0.04, h - 0.14, z + 0.08) @ R(-pi / 2)
    p.polyline(m, [(-0.2, 0.08), (-0.1, 0.12), (0, 0.06), (0.1, 0.1), (0.2, 0.04)], 0.01, 0.002, TEAL_B)
    p.add(_outline(((-0.15, -0.12), (0.05, -0.1), (0.1, -0.02), (-0.08, 0.0))), m @ S(1, 1, 0.002), GREEN_A)
    p.group = 'recinto'

def _barrel(p):
    """Barril de duelas con mapas enrollados de pie, en la esquina noreste."""
    p.group = 'barril de mapas'
    x, z = (14.4, -4.68)
    p.add(_frustum(12, 0.21, 0.25, 0.3), T(x, 0.13, z), WOOD_LIGHT, material=6)
    p.add(_frustum(12, 0.25, 0.22, 0.3), T(x, 0.43, z), WOOD_LIGHT, material=6)
    for y, r in ((0.2, 0.227), (0.43, 0.252), (0.66, 0.224)):
        p.add(_ring(1.0, 0.035), T(x, y, z) @ S(r), IRON, material=6)
    for k in range(7):
        a = k * 2 * pi / 7
        r = 0.12 if k else 0.0
        tilt = 0.26 if k else 0.0
        root = T(x + r * cos(a), 0.18, z + r * sin(a)) @ R(-a) @ R(tilt, 'z')
        _rolled(p, root, 0.78 + 0.09 * (k % 3) + (0.12 if k == 0 else 0.0), 0.034, IVORY if k % 2 else INNER, (RED, TEAL_B, GOLD)[k % 3])
    p.group = 'recinto'

def _mural(p):
    """Mapa mural del libro: el pueblo y el castillo en dos páginas, con río, camino, montes y rosa de los vientos."""
    p.group = 'mapa mural'
    M = T(12.75, 1.6, -4.235) @ R(pi)
    p.card(M @ T(0, 0, 0.03), 2.62, 1.58, 0.06, WOOD, material=6)
    p.card(M @ T(0, 0, 0.065), 2.42, 1.38, 0.012, IVORY)
    page = M @ T(0, 0, 0.073)
    for sx in (-1, 1):
        p.card(page @ T(sx * 0.58, -0.02, 0), 1.12, 1.18, 0.004, INNER)
    p.card(page @ T(0, -0.02, 0.003), 0.018, 1.2, 0.004, WOOD, material=6)
    q = page @ T(0, 0, 0.004)
    p.polyline(q, [(-0.45, 0.58), (-0.38, 0.3), (-0.52, 0.05), (-0.4, -0.2), (-0.5, -0.45), (-0.42, -0.6)], 0.06, 0.003, BLUE)
    for hx, hy, roof in ((-0.95, 0.35, RED), (-0.8, 0.42, TEAL_A), (-0.88, 0.12, RED), (-0.7, 0.2, RED), (-0.95, -0.15, TEAL_A), (-0.72, -0.08, RED), (-0.82, -0.35, RED)):
        p.card(q @ T(hx, hy, 0), 0.08, 0.07, 0.003, STONE)
        p.add(_outline(((-0.06, 0), (0.06, 0), (0, 0.06))), q @ T(hx, hy + 0.035, 0.001) @ S(1, 1, 0.003), roof)
    for tx, ty in ((-0.25, 0.45), (-0.2, 0.1), (-0.3, -0.3), (-0.62, 0.48), (-0.6, -0.5), (-0.15, -0.48), (-1.0, 0.52)):
        p.add(_circle(), q @ T(tx, ty, 0) @ S(0.04, 0.04, 0.003), GREEN_A)
        p.add(_circle(), q @ T(tx + 0.012, ty + 0.012, 0.001) @ S(0.022, 0.022, 0.003), GREEN_B)
    p.card(q @ T(-0.58, 0.48, 0.002), 0.34, 0.09, 0.003, TRIM, material=2)
    p.card(q @ T(-0.58, 0.48, 0.004), 0.24, 0.02, 0.002, IRON, material=6)
    for mx, h in ((0.35, 0.32), (0.55, 0.4), (0.78, 0.3), (1.0, 0.36)):
        p.add(_outline(((-0.17, 0), (0.17, 0), (0, h))), q @ T(mx, 0.28, 0) @ S(1, 1, 0.003), STONE_DARK)
        p.add(_outline(((-0.05, 0), (0.05, 0), (0, 0.1))), q @ T(mx, 0.28 + h - 0.1, 0.001) @ S(1, 1, 0.003), IVORY)
    p.add(_circle(), q @ T(0.66, -0.18, 0) @ S(0.36, 0.14, 0.003), GREEN_A)
    cx, cy = (0.66, -0.12)
    p.card(q @ T(cx, cy + 0.06, 0.001), 0.3, 0.12, 0.003, STONE)
    for u in (-0.15, 0.15, 0.0):
        hh = 0.2 if u else 0.26
        p.card(q @ T(cx + u, cy + hh / 2, 0.002), 0.07, hh, 0.003, STONE_LIGHT)
        p.add(_outline(((-0.05, 0), (0.05, 0), (0, 0.09))), q @ T(cx + u, cy + hh, 0.003) @ S(1, 1, 0.003), RED)
    route = [(-0.66, 0.02), (-0.45, -0.05), (-0.2, 0.0), (0.1, -0.08), (0.35, -0.12), (0.52, -0.1)]
    pts = np.array(route)
    for k in range(len(pts) - 1):
        a, b = (pts[k], pts[k + 1])
        for j in range(3):
            p.stroke(q @ T(0, 0, 0.002), a + (b - a) * j / 3, a + (b - a) * (j + 0.5) / 3, 0.018, 0.003, RED)
    rose = q @ T(0.98, -0.42, 0.001)
    p.add(_sil(_sparkle(0.3)), rose @ S(0.2, 0.2, 0.003), GOLD, material=4)
    p.add(_sil(_sparkle(0.3)), rose @ T(0, 0, 0.002) @ R(pi / 4, 'z') @ S(0.12, 0.12, 0.003), TEAL_B)
    p.add(_ring(1.0, 0.06), rose @ R(pi / 2, 'x') @ S(0.07), IRON, material=6)
    p.group = 'recinto'

def _chandelier(p, x, z, y=2.98, r=0.5, candles=6):
    """Araña de hierro: aro con velas colgado de cadenas del poste del techo, alrededor de la bombilla."""
    p.group = 'arquitectura castillo'
    p.add(_ring(1.0, 0.05), T(x, y, z) @ S(r), IRON, material=6)
    p.add(_ring(1.0, 0.1), T(x, y - 0.05, z) @ S(0.12), IRON, material=6)
    for k in range(candles):
        a = k * 2 * pi / candles
        cx, cz = (x + r * cos(a), z + r * sin(a))
        p.add(_frustum(8, 0.055, 0.035, 0.035), T(cx, y + 0.01, cz), IRON, material=6)
        _candle(p, cx, y + 0.03, cz, h=0.13, dish=False)
        p.add(_card(), segment((x + 0.55 * r * cos(a), y - 0.045, z + 0.55 * r * sin(a)), (cx, y, cz), 0.02) @ S(1, 1, 1), IRON, material=6)
        continue
    for k in range(3):
        a = k * 2 * pi / 3 + 0.5
        p.add(_card(), segment((x + r * cos(a), y + 0.01, z + r * sin(a)), (x, 3.32, z), 0.012), IRON, material=6)
    p.group = 'recinto'

def maps_room(world):
    p = _Parts(43)
    _planks(p)
    p.group = 'mesa de mapas'
    F = T(12.8, 0, -7.0)
    _table(p, F, 2.25, 1.65, 0.7)
    _maquette(p, F @ T(0, 0.7, 0))
    _rolled(p, T(13.75, 0.73, -7.55) @ R(pi / 2, 'x') @ T(0, -0.24, 0), 0.48, 0.03, IVORY, RED)
    _desk(p)
    _plan_chest(p)
    _barrel(p)
    _mural(p)
    for x, z in ((11.05, -9.42), (14.42, -9.4)):
        p.group = f'candelabro {x:g},{z:g}'
        _candelabrum(p, x, z, 1.35, IRON, 6, yaw=pi / 4 if x < 12 else -pi / 4, span=0.2)
    _chandelier(p, *MAPS)
    _commit(world, 'castle_east_maps', p)
HALL_TABLES = (-3.05, 3.05)
HALL_PROPS = ((-3.05, -2.3, 0.84, 1.16), (3.05, -2.3, 0.84, 1.16))

def _throne(p):
    """Trono tallado en cartón: estrado de dos peldaños, asiento con faldón festoneado, respaldo apuntado en tres
    capas (madera, filete dorado y terciopelo), brazos con voluta, pináculos y cresta con estrella."""
    p.group = 'trono castillo'
    z0 = -3.45
    p.box((0, 0.2, z0), (2.8, 0.14, 2.1), STONE)
    p.box((0, 0.34, -3.6), (2.2, 0.14, 1.65), STONE_LIGHT)
    for w, d, y, z in ((2.8, 2.1, 0.27, z0), (2.2, 1.65, 0.41, -3.6)):
        p.box((0, y - 0.012, z + d / 2 - 0.02), (w + 0.01, 0.024, 0.05), TRIM, material=2)
        for sx in (-1, 1):
            p.box((sx * (w / 2 - 0.02), y - 0.012, z), (0.05, 0.024, d + 0.01), TRIM, material=2)
    p.box((0, 0.2, z0 + 1.05 + 0.006), (0.9, 0.14, 0.012), CARPET, material=5)
    p.box((0, 0.276, -2.5875), (0.9, 0.012, 0.375), CARPET, material=5)
    p.box((0, 0.34, -2.769), (0.9, 0.14, 0.012), CARPET, material=5)
    p.box((0, 0.416, -2.9475), (0.9, 0.012, 0.345), CARPET, material=5)
    seat = T(0, 0.41, -3.55)
    p.boxm(seat @ T(0, 0.19, 0), (1.3, 0.38, 0.8), WOOD_LIGHT, material=6)
    p.add(_valance(1.2, 0.08, 8, 0.07), seat @ T(0, 0.3, 0.41) @ S(1, 1, 0.02), GOLD, material=4)
    p.card(seat @ T(0, 0.17, 0.408), 1.05, 0.16, 0.012, TRIM, material=2)
    for u in (-0.36, 0.0, 0.36):
        p.add(_sil(_sparkle(0.42)), seat @ T(u, 0.17, 0.42) @ S(0.13, 0.13, 0.012), GOLD, material=4)
    p.boxm(seat @ T(0, 0.42, 0.03), (1.18, 0.08, 0.72), CORAL, material=5)
    p.boxm(seat @ T(0, 0.42, 0.39), (1.2, 0.02, 0.02), GOLD, material=4)
    back = T(0, 0.41, -3.98)
    p.add(_ogive(0.68, 1.55, 0.78), back @ S(1, 1, 0.09), WOOD_LIGHT, material=6)
    p.add(_ogive(0.58, 1.55, 0.7), back @ T(0, 0.3, 0.052) @ S(1, 1, 0.02), GOLD, material=4)
    p.add(_ogive(0.5, 1.52, 0.64), back @ T(0, 0.34, 0.068) @ S(1, 1, 0.02), CORAL, material=5)
    for k, y in enumerate((0.85, 1.35, 1.85)):
        p.add(_sil(_sparkle(0.42)), back @ T(0, y, 0.085) @ S(0.16, 0.16, 0.012), GOLD, material=4)
    crown = ((-0.3, 0), (0.3, 0), (0.34, 0.22), (0.2, 0.1), (0.1, 0.26), (0, 0.12), (-0.1, 0.26), (-0.2, 0.1), (-0.34, 0.22))
    p.add(_outline(crown), back @ T(0, 2.3, 0.0) @ S(1, 1, 0.05), GOLD, material=4)
    p.add(_sil(_sparkle(0.38)), back @ T(0, 2.68, 0) @ S(0.32, 0.32, 0.05), GOLD, material=4)
    for sx in (-1, 1):
        post = T(sx * 0.74, 0.41, -3.98)
        p.boxm(post @ T(0, 0.85, 0), (0.11, 1.7, 0.11), WOOD, material=6)
        p.add(_frustum(4, 0.09, 0.09, 0.06, True, pi / 4), post @ T(0, 1.7, 0), GOLD, material=4)
        p.add(_frustum(4, 0.07, 0.0, 0.3, True, pi / 4), post @ T(0, 1.76, 0), WOOD_LIGHT, material=6)
        p.add(_ball(), post @ T(0, 2.08, 0) @ S(0.05), GOLD, material=4)
        continue
    arm = ((0.0, 0.0), (0.82, 0.0), (0.82, 0.66), (0.24, 0.66), (0.16, 0.7), (0.06, 0.66), (0.0, 0.58), (0.02, 0.48), (0.1, 0.44), (0.12, 0.3), (0.06, 0.14))
    for sx in (-1, 1):
        m = T(sx * 0.7, 0.41, -3.12) @ R(pi / 2) @ T(0, 0, 0)
        p.add(_outline(arm), m @ S(1, 1, 0.1), WOOD_LIGHT, material=6)
        for side in (-1, 1):
            p.add(_circle(), m @ T(0.1, 0.57, side * 0.056) @ S(0.055, 0.055, 0.012), GOLD, material=4)
            p.add(_valance(0.6, 0.03, 5, 0.03), m @ T(0.5, 0.62, side * 0.056) @ S(1, 1, 0.012), GOLD, material=4)
        continue

def _feast_table(p, x):
    """Mesa larga del banquete con dos bancos, camino de mesa, platos, copas, frutero y candelabro."""
    side = 1 if x > 0 else -1
    p.group = f'mesa del salón {x:g}'
    z, length, width, top = (-2.3, 2.3, 0.8, 0.66)
    F = T(x, 0, z) @ R(pi / 2)
    _table(p, F, length, width, top)
    runner = CORAL if side < 0 else TEAL_CLOTH
    p.boxm(F @ T(0, top + 0.003, 0), (length - 0.1, 0.006, 0.3), runner, material=5)
    for sx in (-1, 1):
        p.add(_valance(0.3, 0.03, 4, 0.05), F @ T(sx * (length / 2 + 0.005), top - 0.03, 0) @ R(pi / 2) @ S(1, 1, 0.006), runner, material=5)
    for b in (-1, 1):
        _bench(p, F @ T(0, 0, b * (width / 2 + 0.27)), length - 0.2)
    for k in range(4):
        u = -0.84 + k * 0.56
        for b in (-1, 1):
            _disc(p, x + b * 0.25, top + 0.012, z + u, 0.1, 0.01, TRIM, material=2)
            _disc(p, x + b * 0.25, top + 0.016, z + u, 0.06, 0.006, IVORY)
            gx, gz = (x + b * 0.25 - b * 0.02, z + u + 0.15)
            p.add(_frustum(8, 0.03, 0.03, 0.012), T(gx, top, gz), GOLD, material=4)
            p.box((gx, top + 0.05, gz), (0.012, 0.08, 0.012), GOLD, material=4)
            p.add(_frustum(8, 0.02, 0.038, 0.07), T(gx, top + 0.09, gz), GOLD, material=4)
            continue
        continue
    fz = z + 0.55
    p.add(_frustum(10, 0.05, 0.13, 0.06), T(x, top, fz), METAL, material=4)
    for k, (dx, dz, color) in enumerate(((-0.05, -0.03, ORANGE), (0.05, 0.02, RED), (0, 0.06, ORANGE), (0.02, -0.06, RED), (0, 0, ORANGE))):
        p.add(_ball(), T(x + dx, top + 0.09 + (0.04 if k == 4 else 0), fz + dz) @ S(0.045), color)
    p.add(_frustum(8, 0.1, 0.05, 0.04), T(x, top, z - 0.45), GOLD, material=4)
    p.box((x, top + 0.2, z - 0.45), (0.025, 0.34, 0.025), GOLD, material=4)
    p.boxm(T(x, top + 0.36, z - 0.45) @ R(pi / 2), (0.4, 0.022, 0.022), GOLD, material=4)
    for u in (-0.18, 0.0, 0.18):
        cz = z - 0.45 + u
        p.add(_frustum(8, 0.04, 0.028, 0.03), T(x, top + 0.37, cz), GOLD, material=4)
        _candle(p, x, top + 0.4 - 0.012, cz, h=0.17 if u == 0 else 0.14, dish=False)

def _hall_carpet(p):
    """Alfombra roja del arco del salón al estrado, con ribetes dorados y rombos."""
    p.group = 'senderos'
    z0, z1 = (-0.45, -2.4)
    p.flat(0, FLOOR_TOP + 0.004, (z0 + z1) / 2, 1.2, z0 - z1, 0.008, CARPET, material=5)
    for sx in (-1, 1):
        p.flat(sx * 0.52, FLOOR_TOP + 0.007, (z0 + z1) / 2, 0.05, z0 - z1 - 0.04, 0.004, GOLD, material=4)
    for k in range(4):
        z = z0 - 0.3 - k * 0.45
        p.add(_sil(((0, -0.5), (0.5, 0), (0, 0.5), (-0.5, 0))), T(0, FLOOR_TOP + 0.009, z) @ FLAT @ S(0.22, 0.3, 0.004), TRIM, material=2)

def hall_room(world):
    world.items = [o for o in world.items if o.get('group') != 'trono castillo']
    p = _Parts(47)
    _throne(p)
    for x in (-1.65, 1.65):
        p.group = 'trono castillo'
        _candelabrum(p, x, -3.05, 1.6, GOLD, 4)
    for x in HALL_TABLES:
        _feast_table(p, x)
    _hall_carpet(p)
    _commit(world, 'castle_east_hall', p)

def _drop_old_floor(world, color):
    "Retira el piso liso cubierto por los tatamis o las tablas."
    color = tuple(color)
    world.items = [o for o in world.items if not (o.get('group') == 'suelo castillo' and tuple(o.get('color', ())) == color)]

def origami(world):
    """castle_wings.origami: True si armó la galería nueva (con la bandera apagada no hace nada)."""
    if not _flag():
        return False
    from escenario.edificios.castle_wings import PALETTES
    _drop_old_floor(world, PALETTES['origami'])
    origami_room(world)
    world._group = 'arquitectura castillo'
    return True

def maps(world):
    if not _flag():
        return False
    from escenario.edificios.castle_wings import PALETTES
    _drop_old_floor(world, PALETTES['maps'])
    maps_room(world)
    world._group = 'arquitectura castillo'
    return True

def hall(world):
    """castle.CastleRoom.static_build: mobiliario del salón del trono."""
    if not _flag():
        return
    group = world._group
    hall_room(world)
    world._group = group

def walkable(x, z, radius):
    """castle_wing_layout.wing_walkable para x > 10,6 (salas del ala este) con los muebles nuevos."""
    if not (10.35 < x < 14.9 and (-2.9 < z < 2.9 or -9.9 < z < -4.1)):
        return False
    for cx, cz, hx, hz, *_ in (*WALLS, *DOOR_POSTS, *(q for q in PROPS if q[0] < 0), *PROPS_EAST):
        if hypot(max(abs(x - cx) - hx, 0.0), max(abs(z - cz) - hz, 0.0)) < radius:
            return False
    return True

def hall_blocked(x, z, margin=0.27):
    """castle_layout.walkable: mesas y bancos del salón (el trono y los candelabros quedan en su bloque)."""
    if not _flag():
        return False
    return any((abs(x - cx) < hx + margin and abs(z - cz) < hz + margin for cx, cz, hx, hz in HALL_PROPS))
