"Construye la armería, la biblioteca y el pasillo de tapices del castillo."
from functools import lru_cache
from math import atan2, cos, pi, sin
import numpy as np
import geometria.paper_geometry as pg
import salas.paper_interiors as PI
import geometria.paper_kit as kit
from escenario.edificios.castle_wing_layout import ROOMS, CORRIDOR_BACK, CORRIDOR_FRONT
from geometria.math3d import rotate as R, scale as S, segment, translate as T
from escenario.edificios.paper_castle import BANNER, BLOCK_DEPTH, CORAL, FLAME, GLOW, GOLD, HIGH_STONE, IRON, STAR, STONE, TEAL, TRIM, WOOD, ZOCALO, _banner, _face, _lancet, _torch
from escenario.edificios.paper_castle_interior import SCALE_DETAIL, WOOD_LIGHT
from salas.paper_interiors import CUBE, FLAT, _ball, _circle, _commit, _frustum, _ring, _sil
FL = 0.137
METAL = (0.7, 0.77, 0.8)
SHIELD = (0.78, 0.83, 0.86)
DARK = (0.18, 0.23, 0.24)
EDGE = (0.32, 0.21, 0.14)
CARD = (0.77, 0.57, 0.33)
CREAM = (0.97, 0.9, 0.71)
RED, WTEAL, WGOLD = ((0.76, 0.26, 0.2), (0.16, 0.49, 0.48), (0.95, 0.7, 0.25))
PURPLE, OCHRE, BLUE, BROWN = ((0.48, 0.36, 0.6), (0.83, 0.65, 0.3), (0.29, 0.4, 0.53), (0.63, 0.42, 0.23))
BOOKS = (RED, WTEAL, PURPLE, OCHRE, BLUE, BROWN)
LIGHT_SILVER = (0.93, 0.95, 0.97)
DARK_SILVER = (0.5, 0.55, 0.6)
BURLAP = (0.79, 0.68, 0.49)
RUNNER = (0.79, 0.36, 0.23)
ROOMS_WEST = ('armory', 'library')
FOLD = {(IRON, 6): (WOOD, 6), (GOLD, 5): (GOLD, 4)}

def enabled():
    import escenario.world as world
    return getattr(world, 'PAPER_CASTLE_WEST', False)

class _Parts(PI._Parts):
    """Colector de `paper_interiors` que acepta matrices en `box` (como el de `paper_castle`)."""

    def add(self, data, m, color, **props):
        props.setdefault('material', 1)
        target = FOLD.get((tuple(color), props['material']))
        if target:
            color, props = (target[0], dict(props, material=target[1]))
        super().add(data, m, color, **props)

    def box(self, p, size, color, **props):
        m = np.asarray(p, np.float32) if np.ndim(p) == 2 else T(*p)
        self.add(CUBE, m @ S(*size), color, **props)

@lru_cache(maxsize=None)
def _rod_mesh(sides=8):
    """Prisma de `sides` caras, radio 1 y alto 1 centrado en el origen (para `segment`)."""
    return pg.bake([(_frustum(sides, 1.0, 1.0, 1.0, True), T(0, -0.5, 0))])

def _rod(p, a, b, r, color, sides=8, **props):
    p.add(_rod_mesh(sides), segment(np.asarray(a, float), np.asarray(b, float), r), color, **props)

def _wall_at(x, y, z, phi, d=0.0):
    """Marco en la cara de un muro: x a lo largo, y hacia arriba, z hacia `phi` (hacia la sala)."""
    return T(x, y, z) @ _face(phi) @ T(0, 0, d)

def _flame(p, m, k=1.0):
    """Llama de papel encendido (dos lancetas cruzadas de dos tonos) con la base en `m`."""
    for i, (color, w, h, emit) in enumerate(((FLAME[0], 0.06, 0.13, 1.6), (FLAME[1], 0.034, 0.08, 2.2))):
        for turn in (0.0, pi / 2):
            p.add(_lancet(round(w * k, 3), round(h * k, 3)), m @ R(turn + i * 0.4) @ T(0, 0, 0.002 * i), color, material=3, emit=emit, cast=False)

def _candle(p, x, y, z, h=0.16, r=0.024):
    """Vela de papel enrollado con su pabilo y la llama."""
    _rod(p, (x, y, z), (x, y + h, z), r, CREAM, 8)
    p.box((x, y + h + 0.012, z), (0.008, 0.024, 0.008), DARK)
    _flame(p, T(x, y + h + 0.012, z))

def _candlestick(p, x, y, z, h=0.18):
    """Candelero dorado: pie redondo, astil con nudo, arandela y vela."""
    p.flat_mesh(_circle(), x, y + 0.02, z, 0.075, 0.075, 0.02, GOLD, material=4)
    _rod(p, (x, y + 0.02, z), (x, y + 0.13, z), 0.014, GOLD, 6, material=4)
    p.add(_ball(), T(x, y + 0.08, z) @ S(0.028), GOLD, material=4)
    p.flat_mesh(_circle(), x, y + 0.145, z, 0.045, 0.045, 0.015, GOLD, material=4)
    _candle(p, x, y + 0.145, z, h)

def _chandelier(p, x, z, top=3.3, ring_y=2.82, r=0.55, n=6):
    """Araña de hierro colgada del pendolón: aro con velas, rayos, aro alto y tres cadenas."""
    p.add(_ring(1.0, 0.05), T(x, ring_y, z) @ S(r), DARK)
    p.add(_ring(1.0, 0.12), T(x, ring_y + 0.22, z) @ S(0.16), DARK)
    p.add(_ball(), T(x, ring_y, z) @ S(0.06), GOLD, material=4)
    p.add(_frustum(8, 0.05, 0.0, 0.2), T(x, ring_y - 0.02, z) @ R(pi, 'x'), GOLD, material=4)
    _rod(p, (x, ring_y, z), (x, top, z), 0.014, DARK, 6)
    for k in range(n):
        a = 2 * pi * k / n
        _rod(p, (x, ring_y, z), (x + (r - 0.01) * cos(a), ring_y, z + (r - 0.01) * sin(a)), 0.011, DARK, 6)
        cx, cz = (x + r * cos(a + pi / n), z + r * sin(a + pi / n))
        p.add(_frustum(8, 0.035, 0.05, 0.04), T(cx, ring_y + 0.02, cz), GOLD, material=4)
        _candle(p, cx, ring_y + 0.06, cz, 0.13)
    for k in range(3):
        a = 2 * pi * k / 3 + 0.3
        _rod(p, (x + r * cos(a), ring_y + 0.02, z + r * sin(a)), (x, top - 0.002, z), 0.008, DARK, 4)

def _torch_on(p, x, y, z, phi, k=SCALE_DETAIL):
    """Antorcha del castillo en la cara de un muro (soporte de hierro y llama encendida)."""
    _torch(p, _wall_at(x, y, z, phi, BLOCK_DEPTH) @ S(k))

def _flagstones(p, x0, x1, z0, z1, colors, top=FL, size=(0.5, 0.8)):
    """Losas de cartulina sueltas (juntas trabadas) entre x0..x1 y z0..z1, con la cara de arriba en ~`top`."""
    z = z0
    while z1 - z > 0.15:
        d = min(float(p.rng.uniform(0.45, 0.62)), z1 - z)
        if z1 - (z + d) < 0.25:
            d = z1 - z
        x = x0 - float(p.rng.uniform(0, 0.3))
        while x1 - x > 0.1:
            w = float(p.rng.uniform(*size))
            a, b = (max(x, x0), min(x + w, x1))
            if x1 - b < 0.2:
                b = x1
            if b - a > 0.08:
                lift = float(p.rng.uniform(0.006, 0.01))
                p.box(((a + b) / 2, top - 0.008 + lift / 2, z + d / 2), (b - a - 0.03, lift, d - 0.03), colors[int(p.rng.integers(len(colors)))])
            x = b
        z += d

def _planks(p, x0, x1, z0, z1, colors, width=0.3):
    """Tablas de madera a lo largo de x (hacia la puerta), de largos sueltos."""
    z = z0
    while z < z1 - 0.05:
        d = min(width, z1 - z)
        x = x0 - float(p.rng.uniform(0, 1.6))
        while x < x1:
            length = float(p.rng.uniform(1.4, 2.6))
            a, b = (max(x, x0), min(x + length, x1))
            if b - a > 0.15:
                p.box(((a + b) / 2, FL - 0.004, z + d / 2), (b - a - 0.02, 0.008, d - 0.022), colors[int(p.rng.integers(len(colors)))], material=6)
            x += length
        z += d

def _plinth(p, x, z):
    "Construye la peana del caballero con zócalo, cuerpo acanalado y tapa."
    p.box((x, FL + 0.03, z), (1.16, 0.06, 1.06), ZOCALO[1])
    p.box((x, 0.265, z), (1.02, 0.135, 0.92), STONE[1])
    p.box((x, 0.345, z), (1.12, 0.03, 1.02), TRIM, material=2)
    for k in range(4):
        face = T(x, 0.265, z) @ R(k * pi / 2)
        half = 0.46 if k % 2 == 0 else 0.51
        span = 0.42 if k % 2 == 0 else 0.38
        for u in np.linspace(-span, span, 7):
            p.card(face @ T(u, 0, half + 0.006), 0.035, 0.11, 0.012, HIGH_STONE[0])
    plaque = T(x + 0.526, 0.265, z) @ R(pi / 2)
    p.card(plaque, 0.4, 0.11, 0.012, GOLD, material=4)
    p.card(plaque @ T(0, 0, 0.008), 0.35, 0.075, 0.006, CREAM)
    for k, w in enumerate((0.26, 0.18)):
        p.card(plaque @ T(0, 0.014 - k * 0.028, 0.012), w, 0.01, 0.003, DARK)

def _shield(p, m, tint, kind):
    """Escudo de cartulina y aluminio: aro, campo de color, banda o estrella, umbo y remaches. `m` en el tablero."""
    p.add(_circle(28), m @ T(0, 0, 0.018) @ S(0.31, 0.4, 0.03), SHIELD, material=4)
    p.add(_circle(28), m @ T(0, 0, 0.036) @ S(0.265, 0.355, 0.012), tint, material=7)
    if kind == 0:
        p.card(m @ T(0, 0, 0.045), 0.075, 0.7, 0.008, GOLD, material=4)
        p.card(m @ T(0, 0.05, 0.046), 0.52, 0.07, 0.008, GOLD, material=4)
    else:
        p.add(STAR, m @ T(0, -0.02, 0.045) @ S(0.15, 0.15, 0.2), GOLD, material=4)
    p.add(_ball(), m @ T(0, 0 if kind == 0 else -0.02, 0.05) @ S(0.055, 0.055, 0.03), SHIELD, material=4)
    for i in range(10):
        a = i * 2 * pi / 10
        p.add(_ball(), m @ T(0.285 * cos(a), 0.38 * sin(a), 0.036) @ S(0.014), SHIELD, material=4)

def _spear(p, x, y, z, length, head=METAL, tassel=RED):
    """Lanza de pie: asta, regatón, virola dorada, moharra de dos hojas cruzadas y borla."""
    top = y + length
    _rod(p, (x, y, z), (x, top, z), 0.02, EDGE, 6, material=6)
    _rod(p, (x, y, z), (x, y + 0.06, z), 0.024, DARK, 6)
    _rod(p, (x, top - 0.01, z), (x, top + 0.05, z), 0.026, GOLD, 6, material=4)
    blade = _sil(((0.0, 0.0), (0.055, 0.07), (0.035, 0.2), (0.0, 0.3), (-0.035, 0.2), (-0.055, 0.07)))
    for turn in (0.0, pi / 2):
        p.add(blade, T(x, top + 0.05, z) @ R(turn) @ S(1, 1, 0.014), head, material=4)
    for k in range(3):
        p.add(PI._leaf(), T(x, top - 0.03, z) @ R(k * 2 * pi / 3) @ R(pi, 'z') @ R(0.25, 'x') @ S(0.03, 0.06, 0.4), tassel)

def _spear_rack(p, x, z, s):
    """Armero de lanzas de pie (las lanzas de siempre ya no se apoyan en el aire)."""
    p.group = f'lanzas {s:+d}'
    p.box((x, FL + 0.03, z), (0.82, 0.06, 0.34), WOOD, material=6)
    for dx in (-0.38, 0.38):
        p.box((x + dx, (FL + 1.24) / 2, z), (0.06, 1.24 - FL, 0.06), WOOD, material=6)
        p.box((x + dx, 1.27, z), (0.08, 0.06, 0.08), GOLD, material=4)
    for y in (0.52, 1.16):
        for dz in (-0.048, 0.048):
            p.box((x, y, z + dz), (0.7, 0.05, 0.03), WOOD_LIGHT, material=6)
    for dx, length, tassel in ((-0.2, 1.82, RED), (0.0, 1.98, WTEAL), (0.2, 1.74, RED)):
        _spear(p, x + dx, FL + 0.06, z, length, tassel=tassel)

def _sword(p, m, blade=0.78):
    """Espada colgada con la punta hacia abajo: hoja, gavilanes, puño de cuero y pomo. `m` en la punta."""
    p.add(kit.sheet([(0, 0), (0.036, 0.09), (0.03, blade), (-0.03, blade), (-0.036, 0.09)], 0.018), m, METAL, material=4)
    p.card(m @ T(0, blade * 0.55, 0.011), 0.008, blade * 0.8, 0.004, SHIELD, material=4)
    p.box(m @ T(0, blade + 0.02, 0), (0.22, 0.035, 0.045), GOLD, material=4)
    _rod(p, (m @ np.array((0, blade + 0.035, 0, 1)))[:3], (m @ np.array((0, blade + 0.17, 0, 1)))[:3], 0.02, BROWN, 6, material=5)
    p.add(_ball(), m @ T(0, blade + 0.2, 0) @ S(0.036), GOLD, material=4)

def _axe(p, m, length=0.95):
    """Hacha: mango con zuncho, hoja de aluminio en media luna y punta trasera. `m` en el pie del mango."""
    _rod(p, (m @ np.array((0, 0, 0, 1)))[:3], (m @ np.array((0, length, 0, 1)))[:3], 0.022, WOOD_LIGHT, 6, material=6)
    head = _sil(((0.0, -0.06), (0.07, -0.055), (0.19, -0.16), (0.235, -0.06), (0.24, 0.03), (0.21, 0.13), (0.07, 0.06), (0.0, 0.065)))
    p.add(head, m @ T(0.01, length - 0.12, 0) @ S(1, 1, 0.024), METAL, material=4)
    p.add(_sil(((0.0, -0.04), (-0.12, 0.0), (0.0, 0.04))), m @ T(-0.01, length - 0.12, 0) @ S(1, 1, 0.02), METAL, material=4)
    p.box(m @ T(0, length - 0.12, 0), (0.06, 0.14, 0.055), DARK)
    for y in (0.08, 0.16):
        p.box(m @ T(0, y, 0), (0.05, 0.02, 0.05), BROWN, material=5)

def _helmet(p, m, kind=0, plume=RED):
    """Yelmo de aluminio con la base en `m` (frente hacia +z): cerrado con cimera (0) o cónico con nasal (1)."""
    if kind == 0:
        p.add(_frustum(10, 0.125, 0.118, 0.2), m, METAL, material=4)
        p.add(_ball(), m @ T(0, 0.2, 0) @ S(0.112, 0.09, 0.112), METAL, material=4)
        p.card(m @ T(0, 0.13, 0.117), 0.17, 0.024, 0.01, DARK)
        p.card(m @ T(0, 0.16, 0.117), 0.03, 0.12, 0.01, GOLD, material=4)
        for dx in (-0.05, -0.03, 0.03, 0.05):
            p.card(m @ T(dx, 0.07, 0.116), 0.012, 0.012, 0.008, DARK)
        for k in range(3):
            p.add(PI._leaf(), m @ T(0, 0.26, -0.02) @ R(-0.5 + k * 0.18, 'x') @ S(0.05, 0.09, 0.3), plume)
    else:
        p.add(_ring(1.0, 0.1), m @ T(0, 0.025, 0) @ S(0.128), GOLD, material=4)
        p.add(_frustum(8, 0.128, 0.0, 0.27), m, METAL, material=4)
        p.card(m @ T(0, 0.05, 0.122), 0.035, 0.16, 0.01, METAL, material=4)
        p.add(_ball(), m @ T(0, 0.27, 0) @ S(0.02), GOLD, material=4)

def _wall_rack(p):
    """Armero de pared en el muro norte: tablero, clavijas, dos espadas, hacha, maza y repisa de yelmos."""
    p.group = 'armero de pared'
    x, z = (-11.36, -2.7)
    m = _wall_at(x, FL, z, pi / 2)
    p.box(m @ T(0, 1.25, 0.025), (1.0, 1.3, 0.045), WOOD_LIGHT, material=6)
    for y in (0.62, 1.88):
        p.box(m @ T(0, y, 0.05), (1.06, 0.07, 0.06), WOOD, material=6)
    for dx in (-0.47, 0.47):
        p.box(m @ T(dx, 1.25, 0.05), (0.06, 1.3, 0.06), WOOD, material=6)
    p.box(m @ T(0, 0.3, 0.03), (0.9, 0.3, 0.05), WOOD, material=6)
    for dx in (-0.33, 0.33):
        _sword(p, m @ T(dx, 0.78, 0.085), 0.8)
        for side in (-1, 1):
            peg = m @ T(dx + side * 0.07, 1.58, 0)
            _rod(p, (peg @ np.array((0, 0, 0.05, 1)))[:3], (peg @ np.array((0, 0, 0.13, 1)))[:3], 0.012, DARK, 6)
    _axe(p, m @ T(-0.04, 0.72, 0.1), 1.0)
    for dy in (0.95, 1.55):
        _rod(p, (m @ np.array((-0.075, dy, 0.05, 1)))[:3], (m @ np.array((-0.075, dy, 0.14, 1)))[:3], 0.012, DARK, 6)
    p.box(m @ T(0, 2.06, 0.15), (1.0, 0.04, 0.28), WOOD_LIGHT, material=6)
    for dx in (-0.4, 0.4):
        p.add(_sil(((0.0, 0.0), (0.24, 0.0), (0.0, -0.2))), m @ T(dx, 2.04, 0.02) @ R(-pi / 2) @ S(1, 1, 0.04), WOOD, material=6)
    _helmet(p, m @ T(-0.33, 2.08, 0.16), 0, RED)
    _helmet(p, m @ T(0.0, 2.08, 0.16), 1)
    _helmet(p, m @ T(0.33, 2.08, 0.16) @ R(-0.3), 0, RED)

def _chest(p, x, z, facing, w=0.8, d=0.44, h=0.4):
    """Cofre de madera de cartón: caja, tapa de medio cañón, flejes de hierro, cerradura y asas."""
    m = T(x, FL, z) @ R(facing)
    p.box(m @ T(0, h / 2, 0), (w, h, d), WOOD_LIGHT, material=6)
    p.add(_rod_mesh(12), m @ T(0, h, 0) @ R(pi / 2, 'z') @ S(d / 2, w, d / 2), WOOD, material=6)
    for dx in (-w * 0.32, w * 0.32):
        p.box(m @ T(dx, h / 2, 0), (0.05, h + 0.008, d + 0.012), DARK)
        p.add(_rod_mesh(12), m @ T(dx, h, 0) @ R(pi / 2, 'z') @ S(d / 2 + 0.007, 0.05, d / 2 + 0.007), DARK)
    p.box(m @ T(0, 0.025, 0), (w + 0.012, 0.05, d + 0.012), DARK)
    p.card(m @ T(0, h - 0.05, d / 2 + 0.005), 0.1, 0.13, 0.01, GOLD, material=4)
    p.card(m @ T(0, h - 0.06, d / 2 + 0.011), 0.02, 0.045, 0.004, DARK)
    for side in (-1, 1):
        p.add(_ring(1.0, 0.18), m @ T(side * (w / 2 + 0.012), h * 0.62, 0) @ R(pi / 2, 'z') @ S(0.06), DARK)

def _dummy(p, x, z):
    """Maniquí de entrenamiento: estera, pie en cruz, poste, saco de paja atado, brazos, cabeza y diana."""
    p.group = 'maniquí de entrenamiento'
    p.flat(x, FL + 0.008, z, 0.84, 0.84, 0.008, BURLAP)
    for dz in (-0.39, -0.2, 0.0, 0.2, 0.39):
        p.flat(x, FL + 0.011, z + dz, 0.82, 0.02, 0.003, CARD, material=2)
    for a in (0.0, pi / 2):
        p.box(T(x, FL + 0.045, z) @ R(a + 0.3), (0.86, 0.07, 0.12), WOOD, material=6)
    _rod(p, (x, FL + 0.08, z), (x, 1.78, z), 0.045, WOOD_LIGHT, 8, material=6)
    p.add(_frustum(10, 0.2, 0.25, 0.52), T(x, 0.86, z), BURLAP)
    p.add(_frustum(10, 0.25, 0.1, 0.14), T(x, 1.38, z), BURLAP)
    p.add(_frustum(10, 0.2, 0.08, 0.12), T(x, 0.86, z) @ R(pi, 'x'), BURLAP)
    for y, r in ((0.95, 0.212), (1.12, 0.23), (1.3, 0.245)):
        p.add(_ring(1.0, 0.05), T(x, y, z) @ S(r), CARD, material=2)
    _rod(p, (x, 1.28, z - 0.42), (x, 1.28, z + 0.42), 0.03, WOOD_LIGHT, 6, material=6)
    for side in (-1, 1):
        p.add(_frustum(8, 0.07, 0.02, 0.12), T(x, 1.28, z + side * 0.42) @ R(side * pi / 2, 'x'), BURLAP)
        p.add(_ring(1.0, 0.12), T(x, 1.28, z + side * 0.36) @ R(pi / 2, 'x') @ S(0.04), CARD, material=2)
    p.add(_ball(), T(x, 1.66, z) @ S(0.15, 0.16, 0.15), BURLAP)
    p.add(_ring(1.0, 0.1), T(x, 1.52, z) @ S(0.075), CARD, material=2)
    for a in (0.7, -0.7):
        p.card(T(x + 0.145, 1.68, z) @ R(pi / 2) @ R(a, 'z'), 0.1, 0.018, 0.01, RED)
    for k, (r, color) in enumerate(((0.15, RED), (0.105, CREAM), (0.055, RED))):
        p.add(_circle(), T(x + 0.222 + k * 0.004, 1.12, z) @ R(pi / 2) @ S(r, r, 0.006), color)

def _forge(p):
    """Mesa de forja de cartón contra el muro sur: brasero de piedra con brasas, campana, fuelle y herramientas;
    yunque sobre un tocón delante."""
    p.group = 'mesa de forja'
    x, z, w, d, top = (-11.4, 2.36, 1.0, 0.6, 0.74)
    for dx in (-w / 2 + 0.05, w / 2 - 0.05):
        for dz in (-d / 2 + 0.05, d / 2 - 0.05):
            p.box((x + dx, (FL + top) / 2, z + dz), (0.07, top - FL, 0.07), WOOD, material=6)
    p.box((x, top - 0.03, z), (w, 0.06, d), CARD, material=2)
    p.box((x, top - 0.08, z), (w - 0.06, 0.04, d - 0.06), WOOD, material=6)
    p.box((x, 0.3, z), (w - 0.08, 0.03, d - 0.08), CARD, material=2)
    for k in range(3):
        p.add(_frustum(4, 0.09, 0.065, 0.045, phase=pi / 4), T(x - 0.25 + k * 0.14, 0.315, z - 0.05) @ S(1, 1, 0.55), GOLD, material=4)
    p.add(_frustum(8, 0.13, 0.11, 0.26), T(x + 0.22, 0.315, z + 0.02), BURLAP)
    p.add(_ball(), T(x + 0.22, 0.575, z + 0.02) @ S(0.11, 0.05, 0.11), BURLAP)
    p.box((x - 0.1, top + 0.06, z + 0.02), (0.66, 0.12, 0.46), STONE[1])
    p.box((x - 0.1, top + 0.121, z + 0.02), (0.54, 0.004, 0.34), DARK)
    for i in range(14):
        cx = x - 0.1 + float(p.rng.uniform(-0.22, 0.22))
        cz = z + 0.02 + float(p.rng.uniform(-0.13, 0.13))
        hot = i % 3 != 0
        p.add(_frustum(5, 0.045, 0.015, 0.05, phase=float(p.rng.uniform(0, 1))), T(cx, top + 0.122, cz), FLAME[0] if hot else DARK, **dict(material=3, emit=1.6, cast=False) if hot else {})
    p.add(_circle(), T(x - 0.1, top + 0.127, z + 0.02) @ FLAT @ S(0.18, 0.12, 0.004), GLOW, material=3, emit=0.75, cast=False)
    p.add(_frustum(4, 0.5, 0.16, 0.5, False, pi / 4), T(x - 0.1, 1.55, z + 0.02) @ S(1.0, 1.0, 0.62), CARD, material=2)
    p.box((x - 0.1, 1.56, z + 0.02), (0.72, 0.04, 0.46), TRIM, material=2)
    p.box((x - 0.1, 2.3, z + 0.02), (0.22, 0.55, 0.16), CARD, material=2)
    p.box((x - 0.1, 2.5, (z + 0.02 + 2.72) / 2), (0.08, 0.06, 2.72 - z - 0.02), DARK)
    bx, bz = (x + 0.36, z - 0.05)
    paddle = _sil(((0.0, -0.11), (0.2, -0.09), (0.26, 0.0), (0.2, 0.09), (0.0, 0.11), (-0.05, 0.0)))
    p.add(paddle, T(bx, top + 0.006, bz) @ R(pi / 2) @ FLAT @ S(1, 1, 0.012), WOOD, material=6)
    p.add(paddle, T(bx, top + 0.08, bz) @ R(pi / 2) @ R(0.12, 'x') @ FLAT @ S(1, 1, 0.012), WOOD, material=6)
    p.box((bx, top + 0.045, bz - 0.08), (0.17, 0.06, 0.2), BROWN, material=5)
    _rod(p, (bx, top + 0.04, bz + 0.02), (bx, top + 0.04, bz + 0.14), 0.016, GOLD, 6, material=4)
    for a in (-0.1, 0.1):
        _rod(p, (x + 0.28 + a * 0.5, top + 0.01, z + 0.22), (x + 0.02 - a * 0.5, top + 0.01, z + 0.12), 0.008, DARK, 4)
    sx, sz = (-11.4, 1.7)
    _rod(p, (sx, FL, sz), (sx, 0.52, sz), 0.2, WOOD_LIGHT, 10, material=6)
    p.add(_ring(1.0, 0.05), T(sx, 0.45, sz) @ S(0.2), DARK)
    p.flat_mesh(_circle(), sx, 0.521, sz, 0.19, 0.19, 0.004, CARD, material=2)
    anvil = _sil(((-0.17, 0.0), (0.17, 0.0), (0.13, 0.035), (0.07, 0.06), (0.07, 0.13), (0.16, 0.15), (0.3, 0.205), (0.18, 0.24), (-0.2, 0.24), (-0.22, 0.2), (-0.12, 0.17), (-0.07, 0.13), (-0.07, 0.06), (-0.13, 0.035)))
    p.add(anvil, T(sx, 0.523, sz) @ R(pi / 2 + 0.3) @ S(1, 1, 0.14), DARK)
    hammer = T(sx + 0.02, 0.763, sz + 0.02) @ R(0.9)
    _rod(p, (hammer @ np.array((0, 0.02, 0, 1)))[:3], (hammer @ np.array((0.3, 0.02, 0, 1)))[:3], 0.014, WOOD_LIGHT, 6, material=6)
    p.box(hammer @ T(0.0, 0.035, 0), (0.05, 0.05, 0.11), DARK)
FAN = tuple(((round(cos(a), 3), round(sin(a), 3)) for a in np.linspace(-0.3, pi + 0.3, 9))) + ((0.0, -0.25),)
TASSET = ((-0.5, 0.0), (0.5, 0.0), (0.44, -1.0), (-0.44, -1.0))
TABARD = ((-0.1, 0.0), (0.1, 0.0), (0.125, -0.4), (0.07, -0.46), (0.025, -0.4), (-0.025, -0.46), (-0.07, -0.4), (-0.125, -0.46), (-0.125, -0.4))
HEATER = tuple([(round(-0.26 * (1 - t * t), 4), round(0.34 - 0.68 * t, 4)) for t in np.linspace(0, 1, 9)] + [(round(0.26 * (1 - t * t), 4), round(0.34 - 0.68 * t, 4)) for t in np.linspace(1, 0, 9)[1:]])
CREST = ((-0.15, 0.0), (0.13, 0.0), (0.11, 0.05), (0.03, 0.085), (-0.07, 0.08), (-0.13, 0.05))

@lru_cache(maxsize=None)
def _taper_mesh(sides, r0, r1):
    """Tronco de prisma centrado (alto 1 en y) de radio r0 abajo y r1 arriba, para `segment(a, b, 1)`."""
    return pg.bake([(_frustum(sides, r0, r1, 1.0, True), T(0, -0.5, 0))])

def _limb(p, a, b, r0, r1, color, sides=8, **props):
    p.add(_taper_mesh(sides, round(r0, 4), round(r1, 4)), segment(np.asarray(a, float), np.asarray(b, float), 1.0), color, **props)

def _pt(m, x, y, z):
    return (np.asarray(m, float) @ np.array((x, y, z, 1.0)))[:3]

def _fan(p, m, r=0.085):
    """Abanico de codal o rodillera: media rueda de cartulina con el canto doblado detrás y nervios."""
    p.add(_sil(FAN), m @ S(r, r, 0.012), METAL, material=4)
    p.add(_sil(FAN), m @ T(0, 0, -0.008) @ S(r * 1.14, r * 1.14, 0.006), DARK)
    for a in (0.45, 1.15, 1.99, 2.69):
        p.card(m @ R(a, 'z') @ T(r * 0.48, 0, 0.008), r * 0.78, 0.008, 0.004, DARK)
    p.add(_ball(), m @ T(0, 0, 0.008) @ S(0.014), GOLD, material=4)

def _gauntlet(p, e, w):
    """Guantelete articulado: puño acampanado, tres lamas sobre la mano y el puño cerrado."""
    d = (w - e) / np.linalg.norm(w - e)
    _limb(p, w, w + d * 0.08, 0.058, 0.072, METAL, material=4)
    _limb(p, w + d * 0.074, w + d * 0.084, 0.077, 0.077, DARK, 8)
    for k in range(3):
        a, b = (w + d * (0.085 + 0.028 * k), w + d * (0.115 + 0.028 * k))
        _limb(p, a, b, 0.05 - 0.003 * k, 0.047 - 0.003 * k, METAL, 6, material=4)
        _limb(p, b - d * 0.004, b + d * 0.004, 0.052 - 0.003 * k, 0.052 - 0.003 * k, DARK, 6)
    fist = w + d * 0.19
    p.add(_ball(), T(*fist) @ S(0.052, 0.046, 0.055), METAL, material=4)
    return fist

def _arm(p, m, side, shoulder, elbow, wrist):
    """Brazo: brazal, codal con su abanico, antebrazo y guantelete. Devuelve el centro del puño."""
    s, e, w = (_pt(*(m, *q)) for q in (shoulder, elbow, wrist))
    _limb(p, s, e, 0.066, 0.058, METAL, material=4)
    _limb(p, e, w, 0.058, 0.05, METAL, material=4)
    p.add(_ball(), T(*e) @ S(0.07), METAL, material=4)
    _fan(p, m @ T(elbow[0] + side * 0.072, elbow[1], elbow[2]) @ R(side * pi / 2), 0.08)
    return _gauntlet(p, e, w)

def _plate_ring(p, m, r0, r1, h, color, sides=10, rim=True, phase=0.0, sz=1.0):
    """Lama de anillo (tronco abierto) con el canto doblado claro abajo y la junta oscura arriba."""
    p.add(_frustum(sides, r0, r1, h, False, phase), m @ S(1, 1, sz), color, material=4)
    if rim:
        p.add(_ring(1.0, 0.07), m @ S(r0 + 0.002, r0 + 0.002, (r0 + 0.002) * sz), LIGHT_SILVER, material=4)
        p.add(_ring(1.0, 0.05), m @ T(0, h, 0) @ S(r1, r1, r1 * sz), DARK)

def _pauldron(p, m, side):
    """Hombrera ancha: cúpula facetada y cuatro lamas curvas que se solapan hacia el brazo, en dos tonos de plata."""
    sm = m @ T(side * 0.29, 1.38, 0) @ R(-side * 0.55, 'z')
    p.add(_frustum(10, 0.15, 0.09, 0.06), sm, METAL, material=4)
    p.add(_frustum(10, 0.09, 0.0, 0.04), sm @ T(0, 0.06, 0), SHIELD, material=4)
    p.add(_ring(1.0, 0.07), sm @ S(0.152), LIGHT_SILVER, material=4)
    for k in range(4):
        r1 = 0.15 + 0.016 * k
        y = -0.045 * (k + 1)
        _plate_ring(p, sm @ T(0, y, 0), r1 + 0.012, r1, 0.05, (DARK_SILVER, METAL)[k % 2])
        p.add(_ball(), sm @ T(0, y + 0.025, r1 + 0.008) @ S(0.012), GOLD, material=4)

def _leg(p, m, side, dz):
    """Pierna: escarpe de lamas, greba, rodillera con abanico y quijote."""
    fx = side * 0.15
    foot = m @ T(fx, 0, dz) @ R(-side * 0.12)
    p.box(foot @ T(0, 0.014, 0.05), (0.14, 0.028, 0.3), DARK)
    for k in range(3):
        r = 0.066 - 0.007 * k
        p.add(_rod_mesh(8), foot @ T(0, 0.06, -0.05 + k * 0.065) @ R(pi / 2, 'z') @ S(0.045, 0.13 - 0.012 * k, r), METAL, material=4)
        p.add(_ball(), foot @ T(side * (0.064 - 0.006 * k), 0.075, -0.05 + k * 0.065) @ S(0.011), GOLD, material=4)
    p.add(_ball(), foot @ T(0, 0.045, 0.155) @ S(0.055, 0.04, 0.075), METAL, material=4)
    p.add(_ball(), m @ T(fx, 0.1, dz - 0.02) @ S(0.07, 0.06, 0.075), METAL, material=4)
    _limb(p, _pt(m, fx, 0.1, dz - 0.01), _pt(m, fx, 0.47, dz + 0.01), 0.068, 0.084, METAL, material=4)
    for y, r in ((0.13, 0.07), (0.45, 0.083)):
        p.add(_ring(1.0, 0.08), m @ T(fx, y, dz) @ S(r), LIGHT_SILVER, material=4)
    p.card(m @ T(fx, 0.29, dz + 0.085) @ R(-0.04, 'x'), 0.012, 0.3, 0.006, SHIELD, material=4)
    p.add(_ball(), m @ T(fx, 0.51, dz + 0.03) @ S(0.088, 0.078, 0.085), METAL, material=4)
    _fan(p, m @ T(fx + side * 0.085, 0.51, dz + 0.02) @ R(side * pi / 2), 0.085)
    hip, knee = (_pt(m, side * 0.13, 0.82, 0), _pt(m, fx, 0.55, dz + 0.01))
    for k in range(3):
        a = knee + (hip - knee) * (k / 3 - 0.02)
        b = knee + (hip - knee) * ((k + 1) / 3 + 0.04)
        r0, r1 = (0.086 + 0.008 * k, 0.094 + 0.008 * k)
        _limb(p, a, b, r0, r1, (METAL, SHIELD, METAL)[k], 10, material=4)
        _limb(p, a - (b - a) * 0.02, a + (b - a) * 0.06, r0 + 0.006, r0 + 0.006, LIGHT_SILVER, 10, material=4)

def _heater_shield(p, m, field):
    """Escudo de cartulina en punta: alma de aluminio, campo de color, banda y estrella doradas, umbo, remaches."""
    p.add(_sil(HEATER), m @ S(1.07, 1.06, 0.03), SHIELD, material=4)
    p.add(_sil(HEATER), m @ T(0, 0, 0.021) @ S(1, 1, 0.012), field, material=5)
    p.card(m @ T(0, 0.23, 0.03), 0.5, 0.05, 0.006, GOLD, material=4)
    p.add(STAR, m @ T(0, -0.02, 0.03) @ S(0.12, 0.12, 0.15), GOLD, material=4)
    p.add(_ball(), m @ T(0, -0.02, 0.036) @ S(0.04, 0.04, 0.02), SHIELD, material=4)
    for x, y in HEATER[::2]:
        p.add(_ball(), m @ T(x * 0.99, y * 0.98, 0.024) @ S(0.012), GOLD, material=4)

def _paper_knight(p, root, tabard, field):
    "Caballero de papercraft sobre su peana (`root` en la cara de arriba, mirando a +z): placas de aluminio con cantos doblados, remaches y juntas; sobreveste de tela con la estrella; espada apoyada con la mano en el pomo, vaina al cinto y escudo en punta en el brazo izquierdo."
    m = root
    for side, dz in ((-1, -0.03), (1, 0.05)):
        _leg(p, m, side, dz)
    for k, (y, r) in enumerate(((0.83, 0.205), (0.87, 0.192), (0.91, 0.18))):
        _plate_ring(p, m @ T(0, y, 0), r + 0.012, r, 0.05, (METAL, DARK_SILVER, METAL)[k], 8, phase=pi / 2, sz=0.78)
    p.add(_ring(1.0, 0.14), m @ T(0, 0.975, 0) @ S(0.18, 0.3, 0.1404), BROWN, material=5)
    p.box(m @ T(0, 0.975, 0.1684), (0.075, 0.06, 0.014), GOLD, material=4)
    p.box(m @ T(0, 0.975, 0.1764), (0.04, 0.03, 0.006), DARK)
    for side in (-1, 1):
        tm = m @ T(side * 0.17, 0.85, 0.155) @ R(side * 0.35) @ R(-0.1, 'x')
        for k in range(3):
            p.add(_sil(TASSET), tm @ T(0, -k * 0.07, 0.008 * k) @ S(0.13 - 0.006 * k, 0.085, 0.014), METAL, material=4)
            p.card(tm @ T(0, -k * 0.07 - 0.082, 0.008 * k + 0.008), 0.11, 0.008, 0.004, DARK)
            p.add(_ball(), tm @ T(0, -k * 0.07 - 0.02, 0.008 * k + 0.008) @ S(0.01), GOLD, material=4)
        continue
    for face, z in ((0.0, 0.215), (pi, 0.2)):
        fm = m @ R(face) @ T(0, 0.94, z)
        p.add(_sil(TABARD), fm @ S(1, 1, 0.012), tabard, material=5)
        p.card(fm @ T(0, -0.012, 0.008), 0.2, 0.02, 0.004, GOLD, material=4)
        if face == 0.0:
            p.add(STAR, fm @ T(0, -0.2, 0.009) @ S(0.07, 0.07, 0.1), GOLD, material=4)
    torso = ((0.955, 0.172), (1.04, 0.205), (1.14, 0.25), (1.24, 0.262), (1.33, 0.235), (1.43, 0.15))
    for k, ((y0, r0), (y1, r1)) in enumerate(zip(torso, torso[1:])):
        p.add(_frustum(8, r0, r1, y1 - y0, False, pi / 2), m @ T(0, y0, 0) @ S(1, 1, 0.86), SHIELD if k == 0 else METAL, material=4)
    for (y0, r0), (y1, r1) in zip(torso[1:], torso[2:]):
        p.add(_frustum(8, r0 * 0.99, r1 * 0.99, y1 - y0, False, pi / 2), m @ T(0, y0, -0.004) @ S(1, 1, 0.84), DARK_SILVER, material=4)
    for y, r in ((0.955, 0.174), (1.04, 0.207), (1.425, 0.152)):
        p.add(_ring(1.0, 0.06), m @ T(0, y, 0) @ S(r, r, r * 0.86), LIGHT_SILVER, material=4)
    p.add(_ring(1.0, 0.05), m @ T(0, 1.05, 0) @ S(0.21, 0.21, 0.18059999999999998), DARK)
    ridge = [_pt(m, 0, y, r * 0.86 + 0.004) for y, r in torso]
    for a, b in zip(ridge, ridge[1:]):
        _limb(p, a, b, 0.009, 0.009, LIGHT_SILVER, 4, material=4)
    for a in np.linspace(0.3, pi - 0.3, 9):
        p.add(_ball(), m @ T(0.207 * cos(a), 1.06, 0.17801999999999998 * sin(a) + 0.004) @ S(0.012), GOLD, material=4)
    for k, (r0, r1) in enumerate(((0.15, 0.125), (0.13, 0.108))):
        _plate_ring(p, m @ T(0, 1.42 + 0.042 * k, 0), r0, r1, 0.05, (DARK_SILVER, METAL)[k], 8, phase=pi / 2)
    for side in (-1, 1):
        _pauldron(p, m, side)
    fist = _arm(p, m, -1, (-0.31, 1.31, 0.0), (-0.38, 1.03, 0.07), (-0.18, 1.05, 0.26))
    local = np.linalg.solve(np.asarray(m, float), np.array((*fist, 1.0)))[:3]
    sx, sz = (float(local[0]), float(local[2]))
    blade = 0.79
    sword = m @ T(sx, 0.004, sz)
    p.add(kit.sheet([(0, 0), (0.036, 0.09), (0.03, blade), (-0.03, blade), (-0.036, 0.09)], 0.018), sword, METAL, material=4)
    p.card(sword @ T(0, blade * 0.55, 0.011), 0.008, blade * 0.8, 0.004, SHIELD, material=4)
    p.box(sword @ T(0, blade + 0.018, 0), (0.26, 0.036, 0.045), GOLD, material=4)
    _limb(p, _pt(sword, 0, blade + 0.036, 0), _pt(sword, 0, blade + 0.2, 0), 0.02, 0.02, BROWN, 6, material=5)
    p.add(_ball(), sword @ T(0, blade + 0.225, 0) @ S(0.034), GOLD, material=4)
    _arm(p, m, 1, (0.31, 1.31, 0.0), (0.39, 1.02, 0.03), (0.36, 0.89, 0.2))
    shield = m @ T(0.42, 0.86, 0.42) @ R(0.3) @ R(-0.06, 'x')
    _heater_shield(p, shield, field)
    for y in (0.12, -0.1):
        p.box(shield @ T(-0.02, y * 0.5, -0.05), (0.18, 0.03, 0.07), BROWN, material=5)
    top, tip = (_pt(m, 0.2, 0.95, -0.08), _pt(m, 0.27, 0.26, -0.24))
    _limb(p, top, tip, 0.034, 0.026, BROWN, 6, material=5)
    _limb(p, top, top + (tip - top) * 0.1, 0.039, 0.039, GOLD, 6, material=4)
    _limb(p, tip - (tip - top) * 0.1, tip, 0.031, 0.02, GOLD, 6, material=4)
    hm = m @ T(0, 1.5, 0.01)
    skull = ((0.0, 0.138), (0.05, 0.152), (0.12, 0.158), (0.19, 0.148), (0.24, 0.122), (0.28, 0.085), (0.305, 0.04), (0.315, 0.0))
    for k, ((y0, r0), (y1, r1)) in enumerate(zip(skull, skull[1:])):
        p.add(_frustum(12, r0, r1, y1 - y0, k == 0), hm @ T(0, y0, 0), (METAL, SHIELD)[k % 2], material=4)
    p.add(_ring(1.0, 0.07), hm @ T(0, 0.004, 0) @ S(0.139), LIGHT_SILVER, material=4)
    p.add(_frustum(12, 0.163, 0.163, 0.022, False), hm @ T(0, 0.148, 0), DARK)
    p.add(_frustum(12, 0.166, 0.16, 0.03, False), hm @ T(0, 0.17, 0), METAL, material=4)
    p.add(_ring(1.0, 0.1), hm @ T(0, 0.17, 0) @ S(0.166), LIGHT_SILVER, material=4)
    beak = hm @ T(0, 0.085, 0.07) @ R(pi / 2, 'x') @ S(1, 1, 0.62)
    p.add(_frustum(8, 0.125, 0.0, 0.17, True, pi / 8), beak, METAL, material=4)
    p.add(_frustum(8, 0.127, 0.1, 0.03, False, pi / 8), beak, LIGHT_SILVER, material=4)
    _limb(p, _pt(hm, 0, 0.14, 0.14), _pt(hm, 0, 0.085, 0.24), 0.007, 0.007, GOLD, 4, material=4)
    for s in (-1, 1):
        for k in range(3):
            for j in range(2):
                p.add(_ball(), hm @ T(s * (0.02 + 0.016 * j), 0.06 - 0.022 * k, 0.17 - 0.02 * j) @ S(0.011, 0.008, 0.008), DARK)
        p.add(_ball(), hm @ T(s * 0.16, 0.1, 0) @ S(0.02), GOLD, material=4)
        p.add(_ball(), hm @ T(s * 0.147, 0.03, -0.06) @ S(0.012), GOLD, material=4)
        continue
    p.add(_sil(CREST), hm @ T(0, 0.29, 0) @ R(-pi / 2) @ S(1, 1, 0.022), GOLD, material=4)
    for k in range(7):
        color = tabard if k % 2 == 0 else CREAM
        p.card(hm @ T(0, 0.36, -0.03) @ R((k - 3) * 0.14) @ R(-0.55 - 0.05 * abs(k - 3), 'x') @ T(0, 0.17, 0), 0.026, 0.34, 0.006, color, **{'material': 5} if color is tabard else {})

def _banners(p, z, phi, colors):
    for x, color in zip((-13.55, -12.45), colors):
        _banner(p, _wall_at(x, 4.1, z, phi, BLOCK_DEPTH + 0.012) @ S(1.6), color, 1.0)

def armory(w):
    """Armería: losas, caballeros en peanas, escudos, armeros, cofres, yelmos, estandartes, maniquí y forja."""
    p = _Parts(31)
    p.group = 'suelo castillo'
    _flagstones(p, -14.74, -10.76, -2.74, 2.74, (STONE[1], STONE[2], ZOCALO[1], STONE[1]))
    for z, tabard, field in ((-1.65, TEAL, CORAL), (1.65, CORAL, TEAL)):
        w._group = p.group = f'armadura {z}'
        _plinth(p, -13.65, z)
        _paper_knight(p, T(-13.65, 0.36, z) @ R(pi / 2), tabard, field)
    p.group = 'armas de la armería'
    for i, (z, tint) in enumerate(((-1.7, RED), (-0.55, WTEAL), (0.55, WGOLD), (1.7, RED))):
        _shield(p, _wall_at(-14.745, 1.0, z, 0.0), tint, i % 2)
    for s in (-1, 1):
        _spear_rack(p, -12.4, s * 2.38, s)
        p.group = f'cofre {s:+d}'
        _chest(p, -14.25, s * 2.47, 0.0 if s < 0 else pi)
    _wall_rack(p)
    _dummy(p, -12.05, -1.2)
    _forge(p)
    p.group = 'arquitectura castillo'
    _banners(p, -2.77, pi / 2, (CORAL, TEAL))
    _banners(p, 2.77, -pi / 2, (TEAL, CORAL))
    for z in (-1.95, 1.95):
        _torch_on(p, -10.73, 2.2, z, pi)
    _chandelier(p, -12.75, 0.0)
    _commit(w, 'castillo_oeste_armeria', p)
    w._group = 'arquitectura castillo'

def _book(p, m, w, h, d, color, rng):
    """Libro de pie (centro en `m`, lomo hacia +z): tapas de tela, bandas doradas o tejuelo de papel."""
    p.box(m, (w, h, d), color, material=5)
    kind = rng.random()
    if kind < 0.5:
        for y in (-h * 0.36, h * 0.3, h * 0.38):
            p.box(m @ T(0, y, d / 2 + 0.002), (w + 0.002, 0.012, 0.006), GOLD, material=4)
    elif kind < 0.85:
        p.box(m @ T(0, h * 0.12, d / 2 + 0.002), (w * 0.72, min(0.07, h * 0.16), 0.005), CREAM)
        p.box(m @ T(0, -h * 0.38, d / 2 + 0.002), (w + 0.002, 0.016, 0.006), GOLD, material=4)

def _book_row(p, root, x0, x1, y0, clear, depth, rng):
    """Una hilera de libros en un estante entre x0 y x1 (marco de la estantería, frente hacia +z)."""
    x = x0
    while x < x1 - 0.05:
        roll = rng.random()
        if roll < 0.07 and x1 - x > 0.34:
            w = float(rng.uniform(0.22, 0.28))
            y = y0
            for _ in range(int(rng.integers(2, 5))):
                bh, bd = (float(rng.uniform(0.035, 0.06)), float(rng.uniform(0.17, 0.24)))
                bw = w - float(rng.uniform(0, 0.05))
                m = root @ T(x + w / 2, y + bh / 2, depth - 0.04 - bd / 2) @ R(float(rng.uniform(-0.06, 0.06)))
                p.box(m, (bw, bh, bd), BOOKS[int(rng.integers(6))], material=5)
                p.box(m @ T(0.004, 0, 0), (bw - 0.004, bh - 0.012, bd - 0.012), CREAM)
                y += bh
                continue
            x += w + 0.02
        elif roll < 0.1 and x1 - x > 0.2:
            cx = x + 0.08
            base = root @ T(cx, y0, depth * 0.55)
            if rng.random() < 0.5:
                for y in (0.0, 0.17):
                    p.add(_circle(), base @ T(0, y + 0.01, 0) @ FLAT @ S(0.055, 0.055, 0.02), WOOD, material=6)
                p.add(_frustum(8, 0.045, 0.008, 0.075), base @ T(0, 0.02, 0), CREAM)
                p.add(_frustum(8, 0.008, 0.045, 0.075), base @ T(0, 0.095, 0), CREAM)
                for a in (0.0, pi):
                    p.box(base @ R(a) @ T(0.047, 0.095, 0), (0.008, 0.17, 0.008), WOOD, material=6)
            else:
                p.add(_frustum(8, 0.04, 0.07, 0.08), base, TEAL, material=5)
                p.add(_frustum(8, 0.07, 0.03, 0.07), base @ T(0, 0.08, 0), TEAL, material=5)
                p.add(_ring(1.0, 0.12), base @ T(0, 0.08, 0) @ S(0.07), GOLD, material=4)
            x += 0.17
        else:
            w = float(rng.uniform(0.045, 0.1))
            h = float(min(clear - 0.03, rng.uniform(0.62, 0.95) * clear))
            d = float(rng.uniform(0.2, depth - 0.07))
            if x + w > x1:
                break
            _book(p, root @ T(x + w / 2, y0 + h / 2, depth - 0.025 - d / 2), w, h, d, BOOKS[int(rng.integers(6))], rng)
            x += w + float(rng.uniform(0, 0.006))
    gap = x1 - x
    w, h, a = (0.06, float(min(clear - 0.03, 0.8 * clear)), 0.22)
    if gap > w * cos(a) + h * sin(a) + 0.01 and rng.random() < 0.8:
        cx = x + w / 2 * cos(a) + h / 2 * sin(a) + 0.003
        cy = y0 + w / 2 * sin(a) + h / 2 * cos(a)
        d = depth - 0.1
        _book(p, root @ T(cx, cy, depth - 0.025 - d / 2) @ R(a, 'z'), w, h, d, BOOKS[int(rng.integers(6))], rng)

def _bookcase(p, root, width, depth, height, bays, rows, rng, crown=True):
    """Estantería: zócalo, costados, divisiones, fondo, baldas con canto, coronación y libros.
    `root` al pie del mueble, en el centro del fondo; x a lo largo, z hacia la sala."""
    t = 0.05
    plinth = 0.12
    p.box(root @ T(0, plinth / 2, depth / 2), (width - 0.02, plinth, depth - 0.03), WOOD, material=6)
    for side in (-1, 1):
        p.box(root @ T(side * (width / 2 - t / 2), height / 2, depth / 2), (t, height, depth), WOOD_LIGHT, material=6)
    inner = width - 2 * t
    bay = (inner - (bays - 1) * t) / bays
    for k in range(1, bays):
        x = -inner / 2 + k * bay + (k - 0.5) * t
        p.box(root @ T(x, (plinth + height - t) / 2, depth / 2 - 0.005), (t * 0.8, height - t - plinth, depth - 0.03), WOOD_LIGHT, material=6)
    p.box(root @ T(0, (plinth + height) / 2, 0.012), (inner, height - plinth, 0.024), WOOD, material=6)
    levels = np.linspace(plinth, height - t, rows + 1)
    for y in levels[1:-1]:
        p.box(root @ T(0, y, depth / 2), (inner, 0.035, depth - 0.02), WOOD_LIGHT, material=6)
        p.box(root @ T(0, y, depth - 0.004), (inner, 0.05, 0.012), WOOD, material=6)
    p.box(root @ T(0, height - t / 2, depth / 2), (width, t, depth), WOOD_LIGHT, material=6)
    if crown:
        p.box(root @ T(0, height + 0.03, depth / 2 + 0.01), (width + 0.08, 0.06, depth + 0.05), TRIM, material=2)
        p.box(root @ T(0, height + 0.075, depth / 2), (width + 0.02, 0.03, depth + 0.01), WOOD, material=6)
        strip = PI._valance(round(width, 3), 0.05, max(3, int(width / 0.25)), 0.04)
        p.add(strip, root @ T(0, height - 0.05, depth + 0.008) @ S(1, 1, 0.012), GOLD, material=4)
    for r in range(rows):
        y0 = levels[r] + (0.0175 if r else 0.0)
        clear = levels[r + 1] - 0.0175 - y0
        for b in range(bays):
            x0 = -inner / 2 + b * (bay + t)
            _book_row(p, root, x0 + 0.012, x0 + bay - 0.012, y0, clear, depth, rng)

def _ladder(p, z, foot_x=-13.62, top_x=-14.165, top_y=2.53):
    """Escalera de biblioteca colgada de la barra de latón de la estantería."""
    a, b = (np.array((foot_x, FL, 0.0)), np.array((top_x, top_y, 0.0)))
    length = float(np.linalg.norm(b - a))
    for dz in (-0.22, 0.22):
        p.add(CUBE, segment(a + (0, 0, z + dz), b + (0, 0, z + dz), 1.0) @ S(0.03, 1, 0.06), WOOD_LIGHT, material=6)
        p.box((top_x - 0.008, top_y + 0.03, z + dz), (0.035, 0.09, 0.05), GOLD, material=4)
        p.box((foot_x, FL + 0.015, z + dz), (0.07, 0.03, 0.08), WOOD, material=6)
    for k in range(1, int(length / 0.3) + 1):
        q = a + (b - a) * (k * 0.3 / length)
        _rod(p, (q[0], q[1], z - 0.22), (q[0], q[1], z + 0.22), 0.018, WOOD, 6, material=6)

def _reading_table(p):
    """Mesa de lectura (misma huella): tablero con canto, patas torneadas, travesaños, libro abierto, pila de
    libros, tintero con pluma, pergamino y dos candeleros."""
    p.group = 'mesa de lectura'
    x, z, top = (-12.65, -7.0, 0.68)
    p.box((x, top - 0.025, z), (1.4, 0.05, 0.95), WOOD_LIGHT, material=6)
    p.box((x, top - 0.075, z), (1.26, 0.08, 0.82), WOOD, material=6)
    for dx in (-0.6, 0.6):
        for dz in (-0.38, 0.38):
            _rod(p, (x + dx, FL, z + dz), (x + dx, top - 0.1, z + dz), 0.04, WOOD, 8, material=6)
            p.add(_ball(), T(x + dx, 0.38, z + dz) @ S(0.055, 0.07, 0.055), WOOD_LIGHT, material=6)
    for dz in (-0.38, 0.38):
        p.box((x, 0.24, z + dz), (1.16, 0.05, 0.04), WOOD, material=6)
    p.box((x, 0.24, z), (0.04, 0.05, 0.72), WOOD, material=6)
    book = T(x + 0.05, top, z + 0.02) @ R(0.12)
    p.box(book @ T(0, 0.006, 0), (0.62, 0.012, 0.42), PURPLE, material=5)
    for side in (-1, 1):
        page = book @ T(side * 0.15, 0.025, 0) @ R(side * 0.07, 'z')
        p.box(page, (0.28, 0.03, 0.38), CREAM)
        for k in range(5):
            p.box(page @ T(0, 0.0155, -0.12 + k * 0.055), (0.2, 0.002, 0.012), DARK)
    p.add(PI._leaf(), book @ T(0.02, 0.041, 0.19) @ R(pi / 2, 'x') @ S(0.015, 0.06, 0.3), CORAL, material=5)
    y = top
    for k, (bw, bh, bd, color) in enumerate(((0.34, 0.06, 0.25, BLUE), (0.3, 0.05, 0.23, RED), (0.26, 0.055, 0.2, OCHRE))):
        m = T(x - 0.48, y + bh / 2, z - 0.22) @ R(0.15 - k * 0.2)
        p.box(m, (bw, bh, bd), color, material=5)
        p.box(m @ T(0.004, 0, 0), (bw - 0.004, bh - 0.012, bd - 0.012), CREAM)
        y += bh
    p.add(_frustum(8, 0.045, 0.03, 0.07), T(x + 0.45, top, z - 0.26), DARK)
    p.add(_ring(1.0, 0.25), T(x + 0.45, top + 0.07, z - 0.26) @ S(0.03), GOLD, material=4)
    feather = _sil(((0.0, 0.0), (0.03, 0.08), (0.035, 0.2), (0.012, 0.3), (-0.015, 0.22), (-0.025, 0.1)))
    p.add(feather, T(x + 0.45, top + 0.05, z - 0.26) @ R(0.5) @ R(-0.45, 'z') @ S(1, 1, 0.006), CREAM)
    _rod(p, (x - 0.2, top + 0.028, z + 0.39), (x + 0.2, top + 0.028, z + 0.36), 0.028, CREAM, 10)
    p.add(_ring(1.0, 0.2), T(x, top + 0.028, z + 0.375) @ R(pi / 2, 'z') @ R(0.1) @ S(0.03), CORAL, material=5)
    for cx, cz in ((x - 0.55, z + 0.3), (x + 0.52, z + 0.28)):
        _candlestick(p, cx, top, cz, 0.2)

def _chair(p, x, z, facing):
    """Silla de cartón: patas, asiento, cojín, respaldo de dos travesaños."""
    m = T(x, FL, z) @ R(facing)
    seat = 0.46
    for dx in (-0.18, 0.18):
        for dz in (-0.17, 0.17):
            top = 1.02 if dz < 0 else seat
            p.box(m @ T(dx, top / 2, dz), (0.045, top, 0.045), WOOD, material=6)
    p.box(m @ T(0, seat + 0.02, 0), (0.44, 0.04, 0.42), WOOD_LIGHT, material=6)
    p.box(m @ T(0, seat + 0.06, 0.01), (0.38, 0.045, 0.36), CORAL, material=5)
    for y in (0.72, 0.92):
        p.box(m @ T(0, y, -0.17), (0.36, 0.07, 0.025), WOOD_LIGHT, material=6)
    for dz in (-0.17, 0.17):
        p.box(m @ T(0, 0.16, dz), (0.34, 0.03, 0.03), WOOD, material=6)

def _lectern(p, x, z, phi):
    """Atril: pie en cruz, columna con anillos, pupitre inclinado con reborde y un libro abierto con cinta."""
    p.group = 'atril'
    m = T(x, FL, z) @ _face(phi)
    for a in (pi / 4, -pi / 4):
        p.box(m @ R(a) @ T(0, 0.03, 0), (0.6, 0.06, 0.09), WOOD, material=6)
    p.add(_frustum(8, 0.07, 0.05, 0.86), m @ T(0, 0.06, 0), WOOD_LIGHT, material=6)
    for y in (0.12, 0.5, 0.9):
        p.add(_ring(1.0, 0.25), m @ T(0, y, 0) @ S(0.065), GOLD, material=4)
    desk = m @ T(0, 1.0, 0) @ R(0.42, 'x')
    p.box(desk, (0.58, 0.035, 0.44), WOOD, material=6)
    p.box(desk @ T(0, 0.035, 0.2), (0.58, 0.04, 0.03), WOOD_LIGHT, material=6)
    p.box(m @ T(0, 0.96, -0.02), (0.12, 0.1, 0.16), WOOD, material=6)
    p.box(desk @ T(0, 0.025, 0), (0.5, 0.014, 0.36), RED, material=5)
    for side in (-1, 1):
        page = desk @ T(side * 0.12, 0.045, -0.005) @ R(side * 0.06, 'z')
        p.box(page, (0.22, 0.026, 0.33), CREAM)
        for k in range(6):
            p.box(page @ T(0, 0.0135, -0.12 + k * 0.045), (0.16, 0.002, 0.01), DARK)
    tip = (desk @ np.array((0.0, 0.05, 0.2, 1.0)))[:3]
    p.add(PI._leaf(), T(*tip) @ _face(phi) @ T(0, 0, 0.03) @ R(pi, 'z') @ S(0.016, 0.07, 0.2), CORAL, material=5)

def _globe(p, x, z):
    """Globo terráqueo: pie de tres patas, aro del horizonte, meridiano dorado y continentes de papel."""
    p.group = 'globo terráqueo'
    cy, r = (1.02, 0.27)
    for k in range(3):
        a = k * 2 * pi / 3 + 0.4
        foot = (x + 0.3 * cos(a), FL, z + 0.3 * sin(a))
        ring = (x + 0.34 * cos(a), cy - 0.02, z + 0.34 * sin(a))
        p.box((foot[0], FL + 0.02, foot[2]), (0.07, 0.04, 0.07), WOOD, material=6)
        _rod(p, foot, ring, 0.022, WOOD_LIGHT, 6, material=6)
    p.add(_ring(1.0, 0.12), T(x, 0.42, z) @ S(0.3), WOOD, material=6)
    p.add(_ring(1.0, 0.13), T(x, cy, z) @ S(0.345, 0.6, 0.345), WOOD, material=6)
    tilt = T(x, cy, z) @ R(0.41, 'x')
    p.add(_ring(1.0, 0.07), tilt @ R(pi / 2, 'z') @ S(r + 0.03), GOLD, material=4)
    for s in (-1, 1):
        _rod(p, (tilt @ np.array((0, s * (r - 0.01), 0, 1)))[:3], (tilt @ np.array((0, s * (r + 0.05), 0, 1)))[:3], 0.012, GOLD, 6, material=4)
    p.add(_ball(), tilt @ S(r), BLUE, material=5)
    land = ((0.0, -0.5), (0.35, -0.3), (0.5, 0.1), (0.2, 0.5), (-0.25, 0.4), (-0.5, 0.05), (-0.3, -0.35))
    for lat, lon, size in ((0.5, 0.3, 0.13), (-0.2, 0.8, 0.11), (0.2, 2.2, 0.15), (-0.5, 2.9, 0.1), (0.65, 4.0, 0.11), (-0.1, 4.9, 0.12), (0.1, 5.7, 0.09)):
        n = np.array((cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon)))
        yaw, pitch = (atan2(n[0], n[2]), -np.arcsin(n[1]))
        p.add(_sil(land), tilt @ R(yaw) @ R(pitch, 'x') @ T(0, 0, r - 0.004) @ S(size, size * 0.8, 0.01), OCHRE, material=5)
        continue

def _scroll_rack(p):
    """Casillero de pergaminos contra el muro norte, con pergaminos atados y un candelero encima."""
    p.group = 'casillero de pergaminos'
    m = _wall_at(-12.5, FL, -4.3, -pi / 2)
    w, h, d = (1.1, 1.24, 0.3)
    p.box(m @ T(0, h / 2, 0.012), (w, h, 0.024), WOOD, material=6)
    for x in np.linspace(-w / 2 + 0.025, w / 2 - 0.025, 4):
        p.box(m @ T(float(x), h / 2, d / 2), (0.04, h, d), WOOD_LIGHT, material=6)
    levels = np.linspace(0.05, h - 0.02, 4)
    for y in levels:
        p.box(m @ T(0, float(y), d / 2), (w, 0.04, d), WOOD_LIGHT, material=6)
    p.box(m @ T(0, h + 0.02, d / 2 + 0.01), (w + 0.06, 0.04, d + 0.04), TRIM, material=2)
    cell = (w - 0.04) / 3
    for i in range(3):
        for j in range(3):
            cx = -w / 2 + 0.02 + cell * (i + 0.5)
            y0 = float(levels[j]) + 0.02
            for k in range(int(p.rng.integers(3, 6))):
                rr = float(p.rng.uniform(0.028, 0.04))
                sx = cx + float(p.rng.uniform(-cell / 2 + 0.06, cell / 2 - 0.06))
                sy = y0 + rr + k // 3 * 0.07
                a = m @ np.array((sx, sy, 0.03, 1))
                b = m @ np.array((sx + float(p.rng.uniform(-0.02, 0.02)), sy, d + 0.02, 1))
                _rod(p, a[:3], b[:3], rr, CREAM if k % 3 else BURLAP, 8)
                tie = m @ T(sx, sy, d - 0.06) @ R(pi / 2, 'x') @ S(rr + 0.004)
                p.add(_ring(1.0, 0.2), tie, CORAL if k % 2 else WTEAL, material=5)
                continue
            continue
        continue
    top = (m @ np.array((0.3, h + 0.04, d / 2, 1)))[:3]
    _candlestick(p, top[0], top[1], top[2], 0.16)

def library(w):
    """Biblioteca: tablas, alfombra, estanterías llenas, escalera, mesa con velas, sillas, atril, globo y
    pergaminos."""
    p = _Parts(37)
    rng = np.random.default_rng(11)
    p.group = 'suelo castillo'
    _planks(p, -14.74, -10.76, -9.74, -4.26, (WOOD_LIGHT, WOOD, WOOD_LIGHT))
    x, z = (-12.65, -7.0)
    p.flat(x, FL + 0.006, z, 2.8, 2.0, 0.006, CORAL, material=5)
    p.flat(x, FL + 0.009, z, 2.5, 1.7, 0.003, GOLD, material=4)
    p.flat(x, FL + 0.011, z, 2.4, 1.6, 0.003, WTEAL, material=5)
    p.flat_mesh(_sil(PI._diamond()), x, FL + 0.013, z, 1.3, 0.9, 0.003, CORAL, material=5)
    p.flat_mesh(_sil(PI._diamond()), x, FL + 0.015, z, 0.5, 0.34, 0.003, GOLD, material=4)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.flat_mesh(_sil(PI._diamond()), x + sx * 1.0, FL + 0.013, z + sz * 0.62, 0.22, 0.22, 0.003, GOLD, material=4)
    fringe = kit.fringe(2.0, 0.02, [0.07] * 24, None, 0.004)
    for side in (-1, 1):
        p.add(fringe, T(x + side * 1.4, FL + 0.004, z) @ R(-side * pi / 2) @ FLAT, CREAM)
    p.group = 'estantería de la biblioteca'
    _bookcase(p, _wall_at(-14.7, FL, -7.0, 0.0), 4.36, 0.46, 2.62, 3, 5, rng)
    _rod(p, (-14.2, 2.53, -9.12), (-14.2, 2.53, -4.88), 0.016, GOLD, 8, material=4)
    for zz in (-9.12, -7.0, -4.88):
        p.box((-14.225, 2.53, zz), (0.06, 0.03, 0.02), GOLD, material=4)
    _ladder(p, -8.35)
    p.group = 'estantería baja'
    _bookcase(p, _wall_at(-13.0, FL, -9.7, pi / 2), 1.9, 0.36, 1.84, 2, 3, rng)
    top = FL + 1.84 + 0.09
    _globe_small = T(-13.55, top, -9.52)
    p.add(_frustum(8, 0.06, 0.05, 0.04), _globe_small, GOLD, material=4)
    p.add(_ball(), _globe_small @ T(0, 0.15, 0) @ S(0.11), CREAM)
    p.add(_ring(1.0, 0.08), _globe_small @ T(0, 0.15, 0) @ R(0.4, 'x') @ S(0.12), GOLD, material=4)
    for k, color in enumerate((BLUE, RED)):
        m = T(-12.55, top + 0.03 + k * 0.06, -9.5) @ R(0.1 - k * 0.25)
        p.box(m, (0.32, 0.06, 0.22), color, material=5)
        p.box(m @ T(0.004, 0, 0), (0.316, 0.048, 0.208), CREAM)
    _candlestick(p, -12.55, top + 0.12, -9.5, 0.15)
    _reading_table(p)
    p.group = 'silla sur'
    _chair(p, -12.65, -7.85, 0.0)
    p.group = 'silla norte'
    _chair(p, -12.65, -6.15, pi)
    _lectern(p, -11.45, -9.0, 3 * pi / 4)
    _globe(p, -13.75, -4.92)
    _scroll_rack(p)
    p.group = 'arquitectura castillo'
    for zz in (-8.9, -5.1):
        _torch_on(p, -10.73, 2.2, zz, pi)
    _chandelier(p, -12.75, -7.0)
    _commit(w, 'castillo_oeste_biblioteca', p)
    w._group = 'arquitectura castillo'
SOUTH_Z, NORTH_Z = (CORRIDOR_BACK + 0.13, CORRIDOR_FRONT - 0.13)

def _crescent():
    outer = [(0.45 * cos(a), 0.45 * sin(a)) for a in np.linspace(pi / 3, 5 * pi / 3, 14)]
    inner = [(0.2 + 0.34 * cos(a), 0.34 * sin(a)) for a in np.linspace(3 * pi / 2 - 0.25, pi / 2 + 0.25, 10)]
    return tuple(((round(a, 4), round(b, 4)) for a, b in outer + inner))
MOTIFS = {'dragon': ((-0.5, -0.02), (-0.42, 0.04), (-0.32, 0.03), (-0.22, 0.06), (-0.12, 0.1), (-0.06, 0.13), (-0.18, 0.2), (-0.34, 0.26), (-0.22, 0.31), (-0.3, 0.42), (-0.16, 0.38), (-0.14, 0.52), (-0.04, 0.4), (0.02, 0.5), (0.06, 0.3), (0.1, 0.2), (0.16, 0.24), (0.22, 0.34), (0.26, 0.42), (0.24, 0.52), (0.3, 0.46), (0.38, 0.47), (0.5, 0.42), (0.48, 0.37), (0.36, 0.36), (0.3, 0.3), (0.26, 0.18), (0.24, 0.06), (0.28, -0.06), (0.32, -0.16), (0.36, -0.2), (0.24, -0.2), (0.2, -0.08), (0.1, -0.04), (-0.04, -0.06), (-0.06, -0.2), (-0.02, -0.22), (-0.16, -0.22), (-0.18, -0.08), (-0.28, -0.04), (-0.38, -0.06), (-0.46, -0.1)), 'castle': ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.35), (0.42, 0.35), (0.42, 0.28), (0.34, 0.28), (0.34, 0.35), (0.26, 0.35), (0.26, 0.1), (0.16, 0.1), (0.16, 0.32), (0.0, 0.5), (-0.16, 0.32), (-0.16, 0.1), (-0.26, 0.1), (-0.26, 0.35), (-0.34, 0.35), (-0.34, 0.28), (-0.42, 0.28), (-0.42, 0.35), (-0.5, 0.35)), 'tree': ((-0.06, -0.5), (0.06, -0.5), (0.06, -0.32), (0.4, -0.32), (0.16, -0.05), (0.32, -0.05), (0.1, 0.2), (0.24, 0.2), (0.0, 0.5), (-0.24, 0.2), (-0.1, 0.2), (-0.32, -0.05), (-0.16, -0.05), (-0.4, -0.32), (-0.06, -0.32)), 'sun': tuple(((round((0.5 if i % 2 == 0 else 0.3) * cos(i * pi / 8), 4), round((0.5 if i % 2 == 0 else 0.3) * sin(i * pi / 8), 4)) for i in range(16))), 'moon': _crescent(), 'ship': ((-0.45, -0.12), (0.45, -0.12), (0.32, -0.36), (-0.32, -0.36))}

def _motif(p, m, kind, size, color, accent):
    """Motivo central del tapiz recortado en papel (y algún detalle de otro color encima)."""
    p.add(_sil(MOTIFS[kind]), m @ S(size, size, 0.008), color, **_props(color))
    if kind == 'castle':
        p.add(_sil(tuple(kit.arch_outline(0.09, 0.1, 8))), m @ T(0, -0.5 * size, 0.006) @ S(size, size, 0.006), accent, **_props(accent))
        p.add(BANNER, m @ T(0, 0.5 * size + 0.16, 0.006) @ R(-pi / 2, 'z') @ S(0.6, 0.4, 0.3), accent, **_props(accent))
    elif kind == 'sun':
        p.add(_circle(), m @ T(0, 0, 0.006) @ S(size * 0.2, size * 0.2, 0.006), accent, **_props(accent))
    elif kind == 'ship':
        p.add(_sil(((-0.02, -0.1), (0.3, -0.1), (-0.02, 0.45))), m @ T(0, 0, 0.006) @ S(size, size, 0.006), accent, **_props(accent))
        p.add(_sil(((-0.06, -0.1), (-0.06, 0.38), (-0.34, -0.1))), m @ T(0, 0, 0.006) @ S(size, size, 0.006), accent, **_props(accent))
        p.box(m @ T(-0.04 * size, 0.17 * size, 0.004), (0.02, 0.58 * size, 0.006), WOOD, material=6)
    elif kind == 'moon':
        for sx, sy, k in ((0.3, 0.3, 0.1), (0.38, -0.15, 0.07), (0.1, -0.42, 0.06), (-0.42, 0.4, 0.05)):
            p.add(STAR, m @ T(sx * size, sy * size, 0.004) @ S(k * size, k * size, 0.1), accent, **_props(accent))
    elif kind == 'dragon':
        p.add(_circle(), m @ T(0.38 * size, 0.42 * size, 0.006) @ S(0.018 * size), accent, **_props(accent))
    elif kind == 'tree':
        p.add(_circle(), m @ T(0, -0.52 * size, -0.0035) @ S(0.36 * size, 0.06 * size, 0.001), BROWN, material=5)
        bird = _sil(((-0.5, 0.0), (-0.2, 0.25), (0.0, 0.05), (0.2, 0.25), (0.5, 0.0), (0.2, 0.12), (0.0, -0.08), (-0.2, 0.12)))
        for sx, sy, k in ((-0.34, 0.36, 0.15), (0.32, 0.24, 0.12)):
            p.add(bird, m @ T(sx * size, sy * size, 0.004) @ S(k * size, k * size, 0.006), accent, **_props(accent))

def _props(color):
    return dict(material={GOLD: 4, CREAM: 1, HIGH_STONE[2]: 1, RED: 5, WTEAL: 5, CORAL: 5, OCHRE: 5, PURPLE: 5, BLUE: 5, BROWN: 5, TEAL: 5, TRIM: 2}.get(color, 1))

def _tapestry(p, m, W, H, cloth, border, field, kind, motif, accent):
    "Tapiz completo colgado de su barra: soportes de hierro, barra con remates, dobladillo, paño con borde y campo, motivo recortado, esquineras y flecos en punta con borlas."
    for side in (-1, 1):
        p.box(m @ T(side * (W / 2 + 0.06), 0, 0.07), (0.04, 0.05, 0.14), DARK)
        p.box(m @ T(side * (W / 2 + 0.06), -0.05, 0.02), (0.06, 0.14, 0.03), DARK)
    a, b = ((m @ np.array((-W / 2 - 0.16, 0, 0.12, 1)))[:3], (m @ np.array((W / 2 + 0.16, 0, 0.12, 1)))[:3])
    _rod(p, a, b, 0.024, WOOD, 8, material=6)
    for q in (a, b):
        p.add(_ball(), T(*q) @ S(0.045), GOLD, material=4)
    p.box(m @ T(0, -0.03, 0.12), (W, 0.1, 0.06), cloth, **_props(cloth))
    p.card(m @ T(0, -0.06 - H / 2, 0.085), W, H, 0.014, cloth, **_props(cloth))
    bw = min(0.1, W * 0.06)
    inset = 0.07
    inner_w, inner_h = (W - 2 * inset, H - 2 * inset)
    for y in (inner_h / 2 - bw / 2, -inner_h / 2 + bw / 2):
        p.card(m @ T(0, -0.06 - H / 2 + y, 0.095), inner_w, bw, 0.006, border, **_props(border))
    for x in (inner_w / 2 - bw / 2, -inner_w / 2 + bw / 2):
        p.card(m @ T(x, -0.06 - H / 2, 0.095), bw, inner_h, 0.006, border, **_props(border))
    fw, fh = (inner_w - 2 * bw - 0.08, inner_h - 2 * bw - 0.08)
    center = m @ T(0, -0.06 - H / 2, 0.1)
    p.card(center, fw, fh, 0.004, field, **_props(field))
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.add(_sil(PI._diamond()), center @ T(sx * (fw / 2 - 0.1), sy * (fh / 2 - 0.1), 0.004) @ S(0.12, 0.12, 0.004), border, **_props(border))
    _motif(p, center @ T(0, 0.02, 0.006), kind, min(fw, fh) * 0.78, motif, accent)
    teeth = max(4, int(round(W / 0.22)))
    strip = PI._valance(round(W, 3), 0.08, teeth, 0.14, True)
    p.add(strip, m @ T(0, -0.06 - H, 0.085) @ S(1, 1, 0.014), cloth, **_props(cloth))
    for k in range(teeth):
        tx = -W / 2 + (k + 0.5) * W / teeth
        tip = m @ T(tx, -0.06 - H - 0.14, 0.085)
        p.box(tip @ T(0, -0.025, 0), (0.008, 0.05, 0.008), border, **_props(border))
        p.add(_frustum(6, 0.02, 0.006, 0.07), tip @ T(0, -0.05, 0) @ R(pi, 'x'), border, **_props(border))

def _niche(p, m, W=0.92, spring=1.05, sill=0.9, depth=0.4):
    """Hornacina de piedra adosada al muro: pie, repisa, jambas, arco de dovelas y fondo en sombra. `m` al pie
    del muro (x a lo largo, z hacia el pasillo); devuelve el marco de la repisa (centro, cara de arriba)."""
    hw = W / 2 - 0.14
    p.box(m @ T(0, (sill - 0.1) / 2, depth / 2 - 0.06), (W - 0.3, sill - 0.1, depth - 0.14), STONE[1])
    p.box(m @ T(0, sill - 0.05, depth / 2 + 0.025), (W + 0.06, 0.1, depth + 0.03), TRIM, material=2)
    p.box(m @ T(0, sill - 0.13, depth / 2 - 0.03), (W - 0.16, 0.06, depth - 0.08), HIGH_STONE[0])
    p.add(_sil(tuple(kit.arch_outline(hw, spring, 10))), m @ T(0, sill, 0.055) @ S(1, 1, 0.02), ZOCALO[2])
    courses = 4
    for i in range(courses):
        y0 = sill + i * spring / courses
        for side in (-1, 1):
            bw = 0.16 if i % 2 else 0.13
            p.box(m @ T(side * (hw + bw / 2), y0 + spring / courses / 2, depth / 2 + 0.005), (bw - 0.01, spring / courses - 0.012, depth), TRIM if i % 2 else HIGH_STONE[0], material=2 if i % 2 else 1)
    count = 7
    for i in range(count):
        a0, a1 = (pi * i / count + 0.01, pi * (i + 1) / count - 0.01)
        r0, r1 = (hw, hw + (0.17 if i == count // 2 else 0.14))
        pts = [(r0 * cos(a1), r0 * sin(a1)), (r0 * cos(a0), r0 * sin(a0)), (r1 * cos(a0), r1 * sin(a0)), (r1 * cos(a1), r1 * sin(a1))]
        p.add(kit.sheet(pts[::-1], depth), m @ T(0, sill + spring, depth / 2 + 0.005), HIGH_STONE[0] if i % 2 else TRIM, material=1 if i % 2 else 2)
        continue
    return m @ T(0, sill, depth / 2 + 0.03)

def _vase(p, m, colors):
    """Jarrón de papel plegado en ocho caras, a franjas de dos tonos, con asas."""
    profile = ((0.0, 0.07), (0.03, 0.1), (0.16, 0.15), (0.28, 0.135), (0.38, 0.085), (0.44, 0.06), (0.5, 0.085))
    for k, ((y0, r0), (y1, r1)) in enumerate(zip(profile, profile[1:])):
        p.add(_frustum(8, r0, r1, y1 - y0, k == 0, pi / 8), m @ T(0, y0, 0), colors[k % 2], **_props(colors[k % 2]))
    p.add(_ring(1.0, 0.12), m @ T(0, 0.5, 0) @ S(0.085), GOLD, material=4)
    for side in (-1, 1):
        p.add(_ring(1.0, 0.16), m @ T(side * 0.12, 0.36, 0) @ R(pi / 2, 'x') @ S(0.05, 0.07, 0.05), GOLD, material=4)

def _armor_bust(p, m):
    """Busto de armadura: peana, pie, peto, gola, hombreras y yelmo con cimera."""
    p.add(_frustum(8, 0.12, 0.1, 0.06, True, pi / 8), m, WOOD, material=6)
    _rod(p, (m @ np.array((0, 0.06, 0, 1)))[:3], (m @ np.array((0, 0.3, 0, 1)))[:3], 0.03, WOOD, 6, material=6)
    p.add(_frustum(10, 0.11, 0.15, 0.3), m @ T(0, 0.3, 0) @ S(1, 1, 0.8), METAL, material=4)
    p.add(_frustum(10, 0.15, 0.09, 0.06), m @ T(0, 0.6, 0) @ S(1, 1, 0.8), METAL, material=4)
    p.add(_ring(1.0, 0.25), m @ T(0, 0.64, 0) @ S(0.08), GOLD, material=4)
    for side in (-1, 1):
        p.add(_ball(), m @ T(side * 0.15, 0.58, 0) @ S(0.08, 0.06, 0.08), METAL, material=4)
    p.card(m @ T(0, 0.45, 0.116), 0.03, 0.22, 0.01, GOLD, material=4)
    _helmet(p, m @ T(0, 0.66, 0) @ S(0.9), 0, RED)

def _bench(p, m, length=1.5):
    """Banco de pasillo: caballetes recortados, asiento, travesaño, cojín con botones. `m` al pie, z hacia el
    pasillo (el fondo del banco junto al muro)."""
    d, h = (0.38, 0.44)
    leg = _sil(((-0.17, 0.0), (-0.1, 0.0), (-0.04, 0.08), (0.04, 0.08), (0.1, 0.0), (0.17, 0.0), (0.17, h - 0.04), (-0.17, h - 0.04)))
    for side in (-1, 1):
        p.add(leg, m @ T(side * (length / 2 - 0.14), 0, d / 2) @ R(pi / 2) @ S(1, 1, 0.05), WOOD, material=6)
    p.box(m @ T(0, h - 0.02, d / 2), (length, 0.04, d), WOOD_LIGHT, material=6)
    p.box(m @ T(0, 0.16, d / 2), (length - 0.34, 0.05, 0.05), WOOD, material=6)
    p.box(m @ T(0, h + 0.03, d / 2 + 0.01), (length - 0.12, 0.06, d - 0.08), CORAL, material=5)
    for k in range(4):
        p.add(_ball(), m @ T(-length * 0.3 + k * length * 0.2, h + 0.06, d / 2 + 0.01) @ S(0.018, 0.008, 0.018), GOLD, material=4)

def corridor(w):
    """Pasillo de las tapicerías (z < -9,9): tapices, hornacinas con jarrones y bustos, bancos, antorchas y
    alfombra corrida."""
    if not enabled():
        return
    p = _Parts(41)
    p.group = 'suelo castillo'
    z = (SOUTH_Z + NORTH_Z) / 2
    p.flat(0.0, 0.126, z, 17.4, 1.12, 0.008, RUNNER, material=5)
    for dz in (-0.49, 0.49):
        p.flat(0.0, 0.1285, z + dz, 17.3, 0.035, 0.003, GOLD, material=4)
    for x in np.arange(-7.8, 7.9, 1.2):
        p.flat_mesh(_sil(PI._diamond()), float(x), 0.1285, z, 0.3, 0.3, 0.003, CREAM)
    fringe = kit.fringe(1.12, 0.02, [0.08] * 10, None, 0.004)
    for side in (-1, 1):
        p.add(fringe, T(side * 8.7, 0.1225, z) @ R(-side * pi / 2) @ FLAT, CREAM)
    south = lambda x, y: _wall_at(x, y, SOUTH_Z, pi / 2, 0.05)
    north = lambda x, y: _wall_at(x, y, NORTH_Z, -pi / 2, 0.05)
    p.group = 'arquitectura castillo'
    hangings = ((south, -9.125, 2.0, 2.6, WTEAL, GOLD, CREAM, 'dragon', RED, GOLD), (south, -5.6, 1.5, 2.3, RED, TRIM, OCHRE, 'tree', WTEAL, CORAL), (south, 0.0, 2.2, 2.7, PURPLE, GOLD, BLUE, 'castle', HIGH_STONE[2], CORAL), (south, 5.6, 1.5, 2.3, BLUE, GOLD, CREAM, 'sun', GOLD, CORAL), (south, 9.125, 2.0, 2.6, BROWN, TRIM, WTEAL, 'ship', BROWN, CREAM), (north, -5.6, 1.5, 2.2, CORAL, GOLD, BLUE, 'moon', CREAM, GOLD), (north, 0.0, 1.9, 2.3, WTEAL, GOLD, OCHRE, 'dragon', CORAL, CREAM), (north, 5.6, 1.5, 2.2, PURPLE, TRIM, CREAM, 'tree', RED, GOLD))
    for wall, x, W, H, cloth, border, field, kind, motif, accent in hangings:
        top = 3.95 if wall is south else 3.75
        _tapestry(p, wall(x, top), W, H, cloth, border, field, kind, motif, accent)
    shelves = []
    for wall, x in ((south, -2.8), (south, 2.8), (north, -2.8), (north, 2.8)):
        p.group = 'arquitectura castillo'
        shelves.append((wall, x, _niche(p, wall(x, FL - 0.03))))
    for wall, x, shelf in shelves:
        p.group = f"{('jarrón' if wall is south else 'busto')} {x:+.1f}"
        if wall is south:
            _vase(p, shelf @ T(0, 0.002, 0), (TEAL, GOLD) if x < 0 else (CORAL, GOLD))
        else:
            _armor_bust(p, shelf @ T(0, 0.002, 0))
    for x in (-5.6, 0.0, 5.6):
        p.group = f'banco {x:+.1f}'
        _bench(p, _wall_at(x, 0.118, NORTH_Z, -pi / 2, 0.06))
    p.group = 'arquitectura castillo'
    for x in (-7.35, -1.55, 1.55, 7.35):
        _torch_on(p, x, 2.9, SOUTH_Z, pi / 2, 1.2)
    for x in (-4.2, 4.2):
        _torch_on(p, x, 2.9, NORTH_Z, -pi / 2, 1.2)
    _commit(w, 'castillo_oeste_pasillo', p)
    w._group = 'arquitectura castillo'

def lights(w, power):
    """Quita la bombilla desnuda de la armería y la biblioteca: ahí la luz sale de la araña de velas (la luz
    puntual de `scene_lighting` sigue en el mismo sitio)."""
    if not enabled():
        return
    sphere = w.meshes.get('sphere')
    centers = [(x, z) for key, x, z, _ in ROOMS if key in ROOMS_WEST]

    def bare(o):
        if o['mesh'] is not sphere:
            return False
        t = o['model'][:3, 3]
        return abs(t[1] - 3.25) < 0.0001 and any((abs(t[0] - x) < 0.0001 and abs(t[2] - z) < 0.0001 for x, z in centers))
    w.items = [o for o in w.items if not bare(o)]
