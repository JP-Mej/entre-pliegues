"""Castillo de cartón: fachada en el pueblo y recinto continuo de dos alturas."""
from math import sin, cos, pi, atan2
import numpy as np
import escenario.world as _world
from escenario.world import PaperWorld, CREAM, EDGE, CORAL, GOLD, TEAL
from geometria.math3d import translate as T, rotate as R, scale as S
from escenario.edificios.castle_layout import VILLAGE_X, VILLAGE_Z, BASE, BRIDGE_START, BRIDGE_END, BRIDGE_LOW, STAIR_BOTTOM, STAIR_TOP, STAIR_COUNT, UPPER, floor_height, walkable, SCALE, VILLAGE_CASTLE_SCALE, STAIR_LEFT, STAIR_RIGHT, PLAYER_RADIUS, stair_side_blocked
from escenario.edificios.castle_wing_layout import CORRIDOR_EXTENSION
CARD = (0.77, 0.57, 0.33)
LIGHT_CARD = (0.91, 0.76, 0.49)
INK = (0.32, 0.21, 0.14)

def turret(w, root, radius, height, roof=True):
    w.add('castle_tower', root @ T(0, height / 2, 0) @ S(radius, height, radius), LIGHT_CARD, material=1)
    for y in (0.15, height - 0.12):
        w.add('castle_tower', root @ T(0, y, 0) @ S(radius * 1.08, 0.12, radius * 1.08), CARD, material=2)
    if roof:
        w.add('castle_roof', root @ T(0, height, 0) @ S(radius * 1.25, height * 0.32, radius * 1.25), CORAL, material=1)
        w.box_matrix(root @ T(0, height * 1.32 + 0.24, 0), (0.035, 0.5, 0.035), EDGE, material=6)
        w.add('triangle', root @ T(0.15, height * 1.32 + 0.34, 0) @ R(-pi / 2, 'z') @ S(0.12, 0.2, 1), TEAL, material=5)
    for dx in (-0.24, 0.24):
        w.panel(root @ T(dx, height * 0.6, radius * 0.94), 0.18, height * 0.2, (0.17, 0.31, 0.34), material=3, emit=0.12)

def build_village_castle(w, opening, t=0.0):
    root = T(VILLAGE_X, BASE, VILLAGE_Z) @ R(-(1 - opening) * pi * 0.49, 'x')
    k = VILLAGE_CASTLE_SCALE
    body = root @ S(k)
    w._group = 'suelo castillo'
    w.box_matrix(root @ T(0, -0.43, 0.42 - 1.1 * k), (6.25 * k, 0.86, 2.2 * k), (0.54, 0.39, 0.24), material=2)
    w.box_matrix(root @ T(0, -0.055, 0.495 - 1.175 * k), (6.45 * k, 0.11, 2.35 * k), CREAM, material=1)
    w._group = 'castillo exterior'
    for x in (-2.35, 2.35):
        turret(w, body @ T(x, 0, -0.05), 0.65, 2.85)
    for x in (-1.85, 1.85):
        turret(w, body @ T(x, 0, -1.45), 0.48, 2.6)
    for x in (-1.46, 1.46):
        w.box_matrix(body @ T(x, 0.92, 0), (1.15, 1.84, 0.26), CARD, material=2)
    for x in (-0.83, 0.83):
        w.box_matrix(body @ T(x, 0.76, 0.03), (0.18, 1.52, 0.3), CREAM, material=1)
    w.add('castle_arch', body @ T(0, 1.5, 0.03) @ S(0.92, 0.92, 1.4), CREAM, material=1)
    w.panel(body @ T(0, 0.05, -0.2), 1.48, 1.7, (0.13, 0.16, 0.15), material=1)
    for x in (-1.65, -1.1, 1.1, 1.65):
        w.box_matrix(body @ T(x, 2.02, 0), (0.3, 0.34, 0.3), LIGHT_CARD, material=2)
    w.box_matrix(body @ T(0, 1.95, -1.25), (2.1, 3.9, 0.85), CARD, material=2)
    w.add('castle_roof', body @ T(0, 3.9, -1.25) @ S(1.48, 1.25, 0.87), (0.25, 0.49, 0.5), material=1)
    for x in (-0.6, 0, 0.6):
        w.panel(body @ T(x, 2.85, -0.8), 0.26, 0.68, (0.19, 0.4, 0.43), material=3, emit=0.12)
    w.add('castle_banner', body @ T(0, 1.95, -0.76) @ S(0.46, 0.65, 1), CORAL, material=5)
    w.add('star', body @ T(0, 2.49, -0.7) @ S(0.12), GOLD, material=4)
    w._group = 'suelo castillo'
    drawbridge(w, root)

def drawbridge(w, root):
    """Puente bajado sobre la loma: la misma pendiente sostiene al personaje (también lo usa paper_castle)."""
    length = BRIDGE_END - BRIDGE_START
    drop = BASE - BRIDGE_LOW
    slope = atan2(drop, length)
    middle = (BRIDGE_START + BRIDGE_END) / 2 - VILLAGE_Z
    deck = root @ T(0, -drop / 2 - 0.07, middle) @ R(slope, 'x')
    w.box_matrix(deck, (1.72, 0.08, length), (0.64, 0.39, 0.2), material=6)
    for z in np.linspace(-length / 2 + 0.08, length / 2 - 0.08, 12):
        w.box_matrix(deck @ T(0, 0.052, float(z)), (1.68, 0.025, 0.12), LIGHT_CARD, material=2)
    for x in (-0.9, 0.9):
        w.box_matrix(deck @ T(x, 0.32, 0), (0.035, 0.045, length), CREAM, material=1)
        for z in (-length / 2 + 0.1, length / 2 - 0.1):
            w.box_matrix(deck @ T(x, 0.18, z), (0.055, 0.4, 0.055), EDGE, material=6)

class CastleRoom(PaperWorld):
    mirrors = []

    def structures(self, opening, t):
        pass

    def static_build(self):
        self._group = 'suelo castillo'
        self.box((0, -0.24, -2.0 - CORRIDOR_EXTENSION / 2), (31.5, 0.2, 22.0 + CORRIDOR_EXTENSION), (0.2, 0.35, 0.36), material=5)
        for side in (-1, 1):
            self.box((side * 7.7, -0.035, -2.0 - CORRIDOR_EXTENSION / 2), (15.32, 0.27, 21.6 + CORRIDOR_EXTENSION), CREAM, material=1)
            for y in (-0.14, -0.1, -0.06):
                self.box((side * 7.7, y, 8.81), (15.32, 0.012, 0.025), CARD, material=2)
        self.box((0, 0.045, -2.0 - CORRIDOR_EXTENSION / 2), (0.09, 0.07, 21.6 + CORRIDOR_EXTENSION), (0.79, 0.68, 0.49), material=1)
        self._group = 'arquitectura castillo'
        paper = _world.PAPER_CASTLE_INTERIOR
        if paper:
            import escenario.edificios.paper_castle_interior as paper_castle_interior
            paper_castle_interior.build(self)
            self._group = 'arquitectura castillo'
        else:
            self.old_enclosure()
        if not paper:
            for side in (-1, 1):
                self.box_matrix(T(side * 2.12, 6.16, -4.12) @ R(-side * 0.19, 'z'), (4.35, 0.16, 7.05), (0.48, 0.26, 0.18), material=2, ceiling=True)
            for z in (-0.8, -2.8, -4.8, -7.2):
                self.box((0, 5.72, z), (8.5, 0.17, 0.15), EDGE, material=6)
            self.old_gallery()
        for x, color in ((-3.1, CORAL), (3.1, TEAL)):
            if not paper:
                self.add('castle_banner', T(x, 2.25, -0.33) @ S(0.86, 1.35, 1), color, material=5)
                self.add('star', T(x, 3.45, -0.26) @ S(0.22), GOLD, material=4)
            self.add('circle', T(x, 1.55, -0.27) @ S(0.34, 0.43, 1), (0.78, 0.83, 0.86) if paper else (0.86, 0.9, 0.91), material=4)
        self._group = 'trono castillo'
        self.box((0, 0.32, -3.45), (2.65, 0.44, 1.48), CARD, material=2)
        self.box((0, 0.7, -3.45), (1.65, 0.32, 1.18), GOLD, material=2)
        self.box((0, 1.62, -3.92), (1.78, 2.15, 0.18), CARD, material=2)
        self.box((0, 1.64, -3.8), (1.35, 1.8, 0.09), CORAL, material=5)
        self.add('star', T(0, 2.48, -3.72) @ S(0.29), GOLD, material=4)
        for x in (-0.92, 0.92):
            self.box((x, 1.12, -3.48), (0.18, 0.3, 1.25), LIGHT_CARD, material=2)
        self._group = 'arquitectura castillo'
        if not paper:
            for i in range(8):
                a = i * pi / 4
                self.add('castle_pane', T(0, 4.3, -7.58) @ R(a, 'z') @ S(0.86, 0.86, 1), [CORAL, TEAL, GOLD, (0.55, 0.4, 0.72)][i % 4], material=3, emit=0.3)
            self.add('torus', T(0, 4.3, -7.54) @ R(pi / 2, 'x') @ S(0.88), CREAM, material=2)
            for x in (-3.6, 3.6):
                self.box((x, 2.7, -4.1), (0.08, 1.7, 0.08), EDGE, material=6)
            self.box((0, 5.1, -6.4), (0.045, 0.7, 0.045), EDGE, material=6)
        self._group = 'senderos'
        self.box((0, 0.116, 3.85), (1.25, 0.018, 2.7), (0.79, 0.36, 0.23), material=5)
        from escenario.edificios.castle_wings import build
        build(self)
        from geometria.castle_sculpture import build as sculpture
        sculpture(self)
        import escenario.edificios.paper_castle_east as paper_castle_east
        paper_castle_east.hall(self)

    def old_enclosure(self):
        "Construye murallas, torres y portales de cartón liso."
        for side in (-1, 1):
            for a, b in ((-7.75, 3.6), (5.8, 7.75)):
                self.box((side * 7.65, 2.3, (a + b) / 2), (0.26, 4.4, b - a), CARD, material=1)
            self.box((side * 7.65, 4.52, 0), (0.38, 0.13, 15.5), LIGHT_CARD, material=2)
            for z in np.arange(-6.6, 7.0, 0.85):
                self.box((side * 7.65, 4.82, float(z)), (0.38, 0.48, 0.42), LIGHT_CARD, material=2)
        self.box((0, 2.55, -7.75), (15.5, 4.9, 0.25), CARD, material=1)
        for x in np.arange(-6.6, 7.0, 0.85):
            self.box((float(x), 5.18, -7.75), (0.44, 0.42, 0.38), LIGHT_CARD, material=2)
        for x in (-7.05, 7.05):
            for z in (-7.0, 7.0):
                turret(self, T(x, 0.1, z), 0.78, 5.05)
        self.gateway(7.55, 2.25, 1.55, front=True)
        self.gateway(-0.55, 2.7, 1.5)

    def old_gallery(self):
        "Construye la galería en U con postes, escalera y barandas."
        self.box((6.0, 2.59, -3.95), (2.3, 0.22, 5.0), LIGHT_CARD, material=2)
        self.box((0, 2.59, -5.52), (14.3, 0.22, 1.78), LIGHT_CARD, material=2)
        self.box((-6.0, 2.59, -2.4), (2.3, 0.22, 8.0), LIGHT_CARD, material=2)
        for side in (-1, 1):
            for z in (-4.7, -2.4, 0.6):
                if side == 1 and z > 0.0:
                    pass
                else:
                    self.box((side * 5.05, 1.34, z), (0.2, 2.46, 0.2), CARD, material=2)
        for i in range(STAIR_COUNT):
            depth = (STAIR_BOTTOM - STAIR_TOP) / STAIR_COUNT
            top = 0.1 + (UPPER - 0.13) * (i + 1) / STAIR_COUNT
            z = STAIR_BOTTOM - depth * (i + 0.5)
            self.box((6.0, (0.1 + top) / 2, z), (2.1, top - 0.1, depth + 0.002), LIGHT_CARD, material=2)
            self.box((6.0, top + 0.004, z + depth / 2 - 0.025), (2.08, 0.014, 0.045), (0.58, 0.36, 0.2), material=6)
        self.rail((4.82, UPPER, STAIR_TOP), (4.82, UPPER, -4.62))
        self.rail((-4.82, UPPER, 1.58), (-4.82, UPPER, -4.62))
        self.rail((-4.82, UPPER, -4.62), (4.82, UPPER, -4.62))
        self.rail((-7.14, UPPER, 1.58), (-4.82, UPPER, 1.58))
        self.rail((4.87, 0.13, STAIR_BOTTOM), (4.87, UPPER, STAIR_TOP))
        self.rail((7.13, 0.13, STAIR_BOTTOM), (7.13, UPPER, STAIR_TOP))

    def gateway(self, z, pillar_h, radius, front=False):
        outer = 7.5 if front else 4.3
        for side in (-1, 1):
            width = outer - radius
            self.box((side * (radius + width / 2), 1.7, z), (width, 3.2, 0.28), CARD, material=1)
            self.box((side * (radius * 0.91), 0.1 + pillar_h / 2, z + 0.06), (0.27, pillar_h, 0.4), CREAM, material=2)
        self.add('castle_arch', T(0, 0.1 + pillar_h, z + 0.06) @ S(radius, radius, 1.7), CREAM, material=2)
        if not front:
            self.box((0, 5.12, z), (8.6, 1.35, 0.28), CARD, material=1)

    def rail(self, start, end):
        from geometria.math3d import segment
        a = np.asarray(start, float)
        b = np.asarray(end, float)
        for u in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.7) + 1)):
            p = a + (b - a) * u
            self.box(tuple(p + [0, 0.46, 0]), (0.055, 0.9, 0.055), EDGE, material=6)
        self.add('cube', segment(a + [0, 0.9, 0], b + [0, 0.9, 0], 0.045), CARD, material=6)

    @property
    def static_drawn(self):
        "los objetos estáticos tal como salen en objects() (ya escalados); se crean una sola vez."
        if getattr(self, '_static_drawn', (None,))[0] is not self.static:
            self._static_drawn = (self.static, [dict(o, model=S(SCALE) @ o['model']) for o in self.static])
        return self._static_drawn[1]

    def objects(self, t, opening, player, eye, walk, light_preset, state=None):
        self.opening = 1.0
        self.items = list(self.static)
        self._group = 'arquitectura castillo'
        power = min(2.4, 0.7 + (state.point_power if state is not None else 1.0) * 0.28)
        for p in ((-3.6, 3.5, -4.1), (3.6, 3.5, -4.1), (0, 4.75, -6.4)):
            self.add('sphere', T(*p) @ S(0.18), GOLD, material=3, emit=power, cast=False)
        from escenario.edificios.castle_wings import lights
        lights(self, power)
        from geometria.castle_sculpture import animate as dragon_wings
        dragon_wings(self, t)
        self._group = 'senderos'
        for mesh, model, rising in (('entry_pad', T(0, 0.138, 6.28) @ S(1.65, 1.0, 1.55), False), ('entry_wisps', T(0, 0.138, 6.28), True)):
            self.add(mesh, model, CREAM, cast=False, entry_pad=True, entry_rising=rising, entry_near=float(player[2] > 5.3 * SCALE))
        transform = S(SCALE)
        self.items = self.static_drawn + [dict(o, model=transform @ o['model']) for o in self.items[len(self.static):]]
        self.character(player, eye, walk, t, state)
        return self.items

    def ground(self, x, z):
        return floor_height(x / SCALE, z / SCALE) * SCALE

    def walkable(self, x, z):
        return walkable(x / SCALE, z / SCALE)

    def can_step(self, x, z, current_y):
        height = self.ground(x, z)
        if abs(height - current_y) >= 0.2:
            return False
        x /= SCALE
        z /= SCALE
        height /= SCALE
        if stair_side_blocked(x, z):
            return False
        if height > 0.2:
            if 4.95 < x < 7.05:
                if STAIR_TOP < z < STAIR_BOTTOM:
                    return STAIR_LEFT + PLAYER_RADIUS <= x <= STAIR_RIGHT - PLAYER_RADIUS
        if height > 2.5:
            # Mantiene el cuerpo dentro de las barandillas de la galería.
            if x > 4.85 and x > 7.14 - PLAYER_RADIUS:
                return False
            if -7.4 < x < 7.4 and z < -6.41 + PLAYER_RADIUS:
                return False
            if x > 4.85 and z > -4.65 and (x < 4.85 + PLAYER_RADIUS):
                return False
            if x < -4.85 and z > -4.65:
                if x > -5.4 or z > 1.0:
                    return False
            if abs(x) < 4.85 and z > -5.24:
                return False
        return True
