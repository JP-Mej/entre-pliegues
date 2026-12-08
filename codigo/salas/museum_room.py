"Construye la sala del museo y sus muestras de materiales."
from math import cos, pi, sin
import numpy as np
import geometria.geometry as geo
import geometria.paper_kit as kit
import escenario.objetos.paper_letters as paper_letters
from escenario.collisions import Obstacle, blocked
from renderizado.materials import COLORS, NAMES
from geometria.math3d import rotate as R, scale as S, segment, translate as T
from escenario.edificios.paper_house import _mesh
from escenario.edificios.paper_museum import _prism
from salas.room_settings import CEILING_BOTTOM
from renderizado.scene_lighting import ROOM_POINTS
from salas.scenes import MirrorRoom
WALL = (0.13, 0.2, 0.26)
IVORY = (0.88, 0.83, 0.7)
KRAFT = (0.5, 0.36, 0.22)
GOLD = (0.85, 0.62, 0.26)
TILES = ((0.62, 0.5, 0.36), (0.69, 0.57, 0.42))
TEAL = (0.14, 0.3, 0.33)
RUNNER = (0.66, 0.22, 0.18)
PAPER = (0.95, 0.91, 0.8)
INK = (0.25, 0.22, 0.2)
EXHIBITS = ((1, (-6.4, 1.6), pi / 2), (2, (-6.4, -2.0), pi / 2), (3, (-3.6, -6.4), 0.0), (4, (0.0, -6.4), 0.0), (5, (3.6, -6.4), 0.0), (6, (6.4, -2.0), -pi / 2), (7, (6.4, 1.6), -pi / 2))
PEANA = 0.75
PEANA_TOP = 1.06
WALL_GAP = 1.54
TABLE_R, TABLE_TOP = (1.25, 1.0)
SPOT_RADIUS = 4.0
RAIL_Y = 6.2
FLOOR_TOP = 0.0975
VALANCE_FACE = 7.87
VALANCE_TOP = 5.61
BENCHES = (((-3.3, 3.2), -pi / 4), ((3.3, 3.2), pi / 4))
PLANTS = ((-6.75, -6.75), (6.75, -6.75))
SHAPES = ('vase', 'sphere', 'swatch', 'star')
OBSTACLES = [Obstacle(f'Peana de {NAMES[layer]}', x, z, PEANA, PEANA) for layer, (x, z), _ in EXHIBITS] + [Obstacle('Mesa de la pieza central', 0.0, 0.0, TABLE_R, TABLE_R, True)] + [Obstacle('Banco', x, z, 0.62, 0.62, True) for (x, z), _ in BENCHES] + [Obstacle('Planta de papel', x, z, 0.45, 0.45, True) for x, z in PLANTS]

def piece_matrix(meshes, state, t):
    "Coloca la pieza central sobre la mesa con su escala y rotación."
    shape = state.sample_shape
    m = R(t * 0.22 if state.rotate_sample else 0)
    if shape == 0:
        m = m @ S(1.35)
    elif shape == 1:
        m = m @ S(1.1)
    elif shape == 2:
        m = np.eye(4, dtype=np.float32)
    points = meshes[SHAPES[shape]].vertices[:, :3] @ m[:3, :3].T
    return T(0, TABLE_TOP - float(points[:, 1].min()), 0) @ m

class MuseumRoom(MirrorRoom):
    mirrors = []

    def static_build(self):
        self._enclosure()
        self._exhibits()
        self._furniture()

    def _enclosure(self):
        self._group = 'recinto'
        self.box((0, -0.18, 0), (16.5, 0.5, 16.5), (0.22, 0.17, 0.13), material=2)
        for i in range(-4, 4):
            for j in range(-4, 4):
                self.box((i * 2 + 1, 0.075, j * 2 + 1), (1.97, 0.045, 1.97), TILES[(i + j) % 2], material=1)
        self.box((0, CEILING_BOTTOM + 0.15, 0), (16.5, 0.3, 16.5), (0.8, 0.74, 0.62), material=1, ceiling=True)
        for z in (-7.65, -3.8, 3.8, 7.65):
            self.box((0, 6.4, z), (16.1, 0.24, 0.18), (0.42, 0.29, 0.18), material=6)
        for x in (-7.65, 7.65):
            self.box((x, 6.4, 0), (0.18, 0.24, 16.1), (0.42, 0.29, 0.18), material=6)
        for x in (-8.05, 8.05):
            self.box((x, 3.3, 0), (0.22, 6.6, 16.2), WALL, material=1)
        self.box((0, 3.3, -8.05), (16.3, 6.6, 0.22), WALL, material=1)
        for x in (-4.85, 4.85):
            self.box((x, 3.3, 8.05), (6.5, 6.6, 0.22), WALL, material=1)
        self.box((0, 5.55, 8.05), (3.2, 2.1, 0.22), WALL, material=1)
        self._door_leaf()
        for x in (-1.65, 1.65):
            self.box((x, 2.2, 7.94), (0.18, 4.4, 0.22), GOLD, material=7)
        self.box((0, 4.4, 7.94), (3.5, 0.22, 0.22), GOLD, material=7)
        inner = 7.93
        for sign in (-1, 1):
            self.box((sign * inner, 0.37, 0), (0.05, 0.55, 15.86), KRAFT, material=2)
            self.box((sign * inner, 0.69, 0), (0.06, 0.05, 15.86), GOLD, material=7)
            self.box((sign * inner, 5.78, 0), (0.07, 0.26, 15.86), IVORY, material=1)
            self.box((sign * (inner - 0.01), 5.62, 0), (0.07, 0.04, 15.86), GOLD, material=7)
        self.box((0, 0.37, -inner), (15.86, 0.55, 0.05), KRAFT, material=2)
        self.box((0, 0.69, -inner), (15.86, 0.05, 0.06), GOLD, material=7)
        self.box((0, 5.78, -inner), (15.86, 0.26, 0.07), IVORY, material=1)
        self.box((0, 5.62, -inner + 0.01), (15.86, 0.04, 0.07), GOLD, material=7)
        for sign in (-1, 1):
            x = sign * 4.82
            self.box((x, 0.37, inner), (6.2, 0.55, 0.05), KRAFT, material=2)
            self.box((x, 0.69, inner), (6.2, 0.05, 0.06), GOLD, material=7)
            self.box((x, 5.78, inner), (6.2, 0.26, 0.07), IVORY, material=1)
        for x in (-5.4, -1.8, 1.8, 5.4):
            self.box((x, 3.2, -inner + 0.02), (0.26, 4.9, 0.05), IVORY, material=1)
        for sign in (-1, 1):
            for z in (-4.2, -0.2, 3.4, 6.6):
                self.box((sign * (inner - 0.02), 3.2, z), (0.05, 4.9, 0.26), IVORY, material=1)
            for x in (2.3, 5.2):
                self.box((sign * x, 3.2, inner - 0.02), (0.26, 4.9, 0.05), IVORY, material=1)
        self._valance()
        self.box((0, 0.104, 4.5), (1.5, 0.012, 5.8), RUNNER, material=5)
        for x in (-0.7, 0.7):
            self.box((x, 0.112, 4.5), (0.05, 0.008, 5.8), GOLD, material=7)
        shade = _mesh(self, 'museum_pendant', _prism(12, 0.34, 0.15, 0.36))
        for x, y, z in ROOM_POINTS:
            self._group = f'lámpara {x},{z}'
            top = y + 0.5
            self.box((x, (top + CEILING_BOTTOM - 0.01) / 2, z), (0.025, CEILING_BOTTOM - 0.01 - top, 0.025), INK, material=6)
            self.add(shade, T(x, y + 0.14, z), (0.98, 0.9, 0.74), material=1, cast=False)
            self.add('torus', T(x, y + 0.14, z) @ S(0.34, 1, 0.34), GOLD, material=7, cast=False)
        self._group = 'foco museo'
        rail = _mesh(self, 'museum_rail', _ring_mesh(SPOT_RADIUS, 0.035))
        _mesh(self, 'museum_spot_shade', _shade())
        self.add(rail, T(0, RAIL_Y, 0), GOLD, material=7, cast=False)
        for k in range(4):
            a = pi / 4 + k * pi / 2
            self.box((SPOT_RADIUS * cos(a), (RAIL_Y + CEILING_BOTTOM - 0.01) / 2, SPOT_RADIUS * sin(a)), (0.03, CEILING_BOTTOM - 0.01 - RAIL_Y, 0.03), INK, material=6, cast=False)

    def _door_leaf(self):
        """La hoja de salida de siempre (y su tirador) en el sistema de su bisagra, hacia afuera de la sala."""
        import animaciones.door_animation as door_animation
        import geometria.paper_geometry as pg
        from animaciones.door_animation import ROOM_HINGE as LEAF_HINGE
        local = np.linalg.inv(LEAF_HINGE)
        cube = geo.cube()
        leaf = _mesh(self, 'museum_room_leaf', pg.bake([(cube, local @ T(0, 2.1, 8.13) @ S(3.0, 4.1, 0.16))]))
        knob = _mesh(self, 'museum_room_knob', pg.bake([(cube, local @ T(0.95, 2, 7.87) @ S(0.12, 0.12, 0.15))]))
        self.door_leaf = door_animation.Leaf([(leaf, (0.43, 0.23, 0.13), dict(material=6)), (knob, GOLD, dict(material=4))], LEAF_HINGE, -1.0, 'recinto')

    def _valance(self):
        """Festón de cartulina dorada recortada bajo la moldura, como el del frontón del museo: corre por el fondo,
        los costados y los dos tramos de la pared de la puerta, colgado delante de las pilastras."""
        self._group = 'recinto'
        face, depth, height = (VALANCE_FACE, 0.075, 0.1)
        y = VALANCE_TOP - height
        long = _mesh(self, 'museum_valance_long', kit.scalloped_strip(2 * (face - 0.03), height, 38, depth, 0.02))
        short = _mesh(self, 'museum_valance_short', kit.scalloped_strip(face - 1.81, height, 15, depth, 0.02))
        self.add(long, T(0, y, -face), GOLD, material=7)
        for sign in (-1, 1):
            self.add(long, T(sign * face, y, 0) @ R(-sign * pi / 2), GOLD, material=7)
            self.add(short, T(sign * (face + 1.78) / 2, y, face) @ R(pi), GOLD, material=7)

    def _exhibits(self):
        tab = _glue_tab(self)
        for index, (layer, (x, z), yaw) in enumerate(EXHIBITS):
            base = T(x, 0, z) @ R(yaw)
            color = COLORS[layer]
            self._group = f'peana {NAMES[layer]}'
            self.box_matrix(base @ T(0, 0.15, 0), (2 * PEANA, 0.1, 2 * PEANA), KRAFT, material=2)
            self.box_matrix(base @ T(0, 0.59, 0), (2 * PEANA - 0.25, 0.78, 2 * PEANA - 0.25), PAPER, material=1)
            self.box_matrix(base @ T(0, PEANA_TOP - 0.04, 0), (2 * PEANA, 0.08, 2 * PEANA), KRAFT, material=2)
            for px in (-0.45, 0.0, 0.45):
                self.add(tab, base @ T(px, FLOOR_TOP + 0.011, PEANA) @ R(pi / 2, 'x'), KRAFT, cast=False)
            for side in (-1, 1):
                for pz in (-0.35, 0.35):
                    self.add(tab, base @ T(side * PEANA, FLOOR_TOP + 0.011, pz) @ R(side * pi / 2) @ R(pi / 2, 'x'), KRAFT, cast=False)
            self.add('swatch', base @ T(0, PEANA_TOP, -0.36) @ S(0.6), color, material=layer, inspect=True)
            self.add('sphere', base @ T(0, PEANA_TOP + 0.4, 0.26) @ S(0.4), color, material=layer, inspect=True)
            card = base @ T(0, 0.62, PEANA - 0.125 + 0.012)
            self.box_matrix(card, (0.78, 0.36, 0.02), (0.97, 0.94, 0.85), material=1)
            self.box_matrix(card @ T(-0.24, 0, 0.012), (0.18, 0.18, 0.012), color, material=layer)
            main, _, rest = NAMES[layer].upper().partition(' ')
            _label(self, main, card @ T(0.12, 0.015, 0.019), 0.48, 0.1)
            if rest:
                _label(self, rest, card @ T(0.12, -0.125, 0.019), 0.48, 0.065)
            self._group = 'recinto'
            frame = base @ T(0, 2.25, -WALL_GAP + 0.03)
            self.box_matrix(frame @ T(0, 0.9, 0), (1.56, 1.86, 0.05), GOLD, material=7)
            self.box_matrix(frame @ T(0, 0.9, 0.03), (1.36, 1.66, 0.02), (0.96, 0.93, 0.84), material=1)
            self.panel(frame @ T(0, 0.17, 0.05), 1.12, 1.42, color, material=layer, inspect=True)
            continue

    def _furniture(self):
        self._group = 'pieza museo'
        drum = _mesh(self, 'museum_table', _prism(24, TABLE_R - 0.08, TABLE_R - 0.14, round(TABLE_TOP - 0.2, 3)))
        self.add(drum, T(0, 0.1, 0), TEAL, material=1)
        self.add(_mesh(self, 'museum_table_top', _prism(24, TABLE_R, TABLE_R, 0.08)), T(0, TABLE_TOP - 0.1, 0), GOLD, material=7)
        self.add(_mesh(self, 'museum_table_plate', _prism(24, TABLE_R - 0.1, TABLE_R - 0.1, 0.02)), T(0, TABLE_TOP - 0.02, 0), (0.93, 0.89, 0.78), material=1)
        self.add(_mesh(self, 'museum_table_foot', _prism(24, TABLE_R + 0.02, TABLE_R - 0.02, 0.08)), T(0, 0.1, 0), GOLD, material=7)
        tab = _glue_tab(self)
        for k in range(8):
            self.add(tab, R(pi / 8 + k * pi / 4) @ T(0, FLOOR_TOP + 0.011, TABLE_R + 0.01) @ R(pi / 2, 'x'), KRAFT, cast=False)
        for (x, z), yaw in BENCHES:
            self._group = f'banco {x}'
            bench = T(x, 0, z) @ R(yaw)
            self.box_matrix(bench @ T(0, 0.5, 0), (1.5, 0.09, 0.55), (0.55, 0.37, 0.22), material=6)
            self.box_matrix(bench @ T(0, 0.555, 0), (1.42, 0.02, 0.47), RUNNER, material=5)
            for side in (-1, 1):
                self.box_matrix(bench @ T(side * 0.6, 0.28, 0), (0.1, 0.36, 0.45), KRAFT, material=2)
        leaf = ((0.3, 0.55, 0.3), (0.42, 0.66, 0.34))
        for x, z in PLANTS:
            self._group = f'planta {x}'
            self.add(_mesh(self, 'museum_pot', _prism(10, 0.3, 0.38, 0.55)), T(x, 0.1, z), (0.72, 0.38, 0.25), material=2)
            self.add(_mesh(self, 'museum_soil', _prism(10, 0.33, 0.33, 0.02)), T(x, 0.62, z), (0.3, 0.21, 0.14), material=2)
            for k in range(7):
                a = k * 2 * pi / 7 + 0.3
                self.add('leaf', T(x, 0.62, z) @ R(a) @ R(-0.35 - 0.1 * (k % 2), 'x') @ S(0.34, 0.5 + 0.08 * (k % 3), 1), leaf[k % 2], material=1)
            continue

    def objects(self, t, opening, player, eye, walk, light_preset, state=None):
        self.items = list(self.static)
        if state is not None:
            self._group = 'pieza museo'
            shape = SHAPES[state.sample_shape]
            self.add(shape, piece_matrix(self.meshes, state, t), state.sample_color, material=state.sample_material, lab=True, inspect=True)
            self._spot(state)
        glow = min(state.point_power / 4, 2.0) if state is not None else 2.0
        for x, y, z in ROOM_POINTS:
            self._group = f'lámpara {x},{z}'
            self.add('sphere', T(x, y, z) @ S(0.13), (0.98, 0.86, 0.58), emit=glow, cast=False)
        self._group = 'senderos'
        near = float(player[2] > 5.3)
        self.add('entry_pad', T(0, 0.138, 6.28) @ S(1.65, 1.0, 1.55), PAPER, cast=False, entry_pad=True, entry_near=near)
        self.add('entry_wisps', T(0, 0.138, 6.28), PAPER, cast=False, entry_pad=True, entry_rising=True, entry_near=near)
        self.character(player, eye, walk, t, state)
        return self.items

    def _spot(self, state):
        """Foco colgado del riel: carro, varilla, pantalla orientada hacia la pieza y bombilla en la posición de la
        luz (la misma que usa scene_lighting para iluminar y proyectar la sombra)."""
        self._group = 'foco museo'
        a, h = (state.lamp_angle, state.lamp_height)
        light = np.array((SPOT_RADIUS * cos(a), h, SPOT_RADIUS * sin(a)))
        rail = np.array((light[0], RAIL_Y, light[2]))
        self.add('cube', T(*rail) @ R(-a) @ S(0.12, 0.1, 0.22), GOLD, material=7, cast=False)
        direction = np.array((0.0, 1.0, 0.0)) - light
        direction /= np.linalg.norm(direction)
        back = light - direction * 0.34
        self.add('cube', segment(rail - (0, 0.05, 0), back + (0, 0.05, 0), 0.03), INK, material=6, cast=False)
        self.add('museum_spot_shade', segment(light - direction * 0.04, back, 1.0), (0.93, 0.88, 0.76), material=1, cast=False)
        self.add('torus', segment(light - direction * 0.05, light - direction * 0.03, 1.0) @ S(0.2, 1, 0.2), GOLD, material=7, cast=False)
        self.add('sphere', T(*light) @ S(0.1), state.lamp_color, emit=min(state.lamp_power / 10, 3.0) + 0.4, cast=False)

    def walkable(self, x, z):
        if not (-7.45 < x < 7.45 and -7.45 < z < 7.45):
            return False
        return not blocked(OBSTACLES, x, z)

def _label(world, text, base, width, height):
    """Texto en letras de cartulina de tinta, centrado en x sobre `base` (su renglón de base), que cabe en `width`."""
    units = paper_letters.layout(text, 0.16)[1]
    size = min(height, width / units)
    paper_letters.letters(world.add, text, base, size, INK, 0.16, cast=False, mesh=lambda piece: _mesh(world, f'letra_{piece}', paper_letters.letter(piece)[0]))

def _ring_mesh(major, minor):
    return geo.torus(major, minor, 96, 8)

def _glue_tab(world):
    """Pestaña de pegado del kit (la de la escalinata del museo), compartida por peanas y mesa."""
    return _mesh(world, 'museum_glue_tab', kit.glue_tab(0.3, 0.11, 0.08))

def _shade():
    """Pantalla del foco: tronco de cono abierto adelante (boca en y = -0,5, fondo cerrado en y = 0,5), en el
    sistema unitario de `segment`."""
    v, i = _prism(16, 0.19, 0.09, 1.0)
    keep = v[i.reshape(-1, 3), 4].mean(1) > -0.5
    v = v.copy()
    v[:, 1] -= 0.5
    return (v, i.reshape(-1, 3)[keep].ravel())
