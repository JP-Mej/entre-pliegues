'Habitación de luz y jardín de curvas, con controles y geometría propios.'

from math import (sin, cos, pi, atan2)
import numpy as np
from salas.scenes import MirrorRoom, PAPER_INTERIORS
from renderizado.renderer import Mesh
from geometria.math3d import (translate as T, rotate as R, scale as S, segment, bezier)
from geometria.paper_geometry import bake
from geometria.garden_math import state_curve_points, casteljau_levels
from salas.solids_room import SolidWorkshop
LightingRoom = SolidWorkshop

class GardenRoom(MirrorRoom):
    mirrors = []
    display_positions = ((-3, -6.1), (3, -6.1))
    wall_color = (0.13, 0.3, 0.23)
    accent_color = (0.74, 0.57, 0.3)
    def static_build(self):
        if PAPER_INTERIORS:
            import salas.paper_interiors as paper_interiors
            paper_interiors.garden(self)
            self._garden_signature = None
            return
        super().static_build()
        self._group = 'recinto'
        for x in np.linspace(-6.8, 6.8, 12):
            self.box((float(x), 3.1, -7.75), (0.045, 4.5, 0.06), (0.62, 0.45, 0.26), material=6)
        for y in (1.2, 2.5, 3.8, 5.1):
            self.box((0, y, -7.7), (14.0, 0.045, 0.06), (0.62, 0.45, 0.26), material=6)
        for x in (-6.0, -3.0, 0.0, 3.0, 6.0):
            self.add('leaf', T(x, 1.6, -7.6) @ R(0.18 * sin(x), 'z') @ S(0.5, 0.92, 1), (0.38, 0.58, 0.24), material=1)
        for x in (-3, 3):
            self._group = f'exposición {x},-6.1'
            self.box((x, 0.92, -6.1), (1.75, 0.3, 1.75), (0.56, 0.32, 0.18), material=6)
            self.box((x, 1.08, -6.1), (1.5, 0.035, 1.5), (0.25, 0.2, 0.12), material=2)
        self._garden_signature = None

    def _replace_mesh(self, key, data):
        new = Mesh(data)
        if key in self.meshes:
            self.meshes[key].close()
        self.meshes[key] = new

    def _update_geometry(self, state):
        signature = state.garden_lift, state.garden_spread, state.garden_p1, state.garden_p2
        if signature == self._garden_signature:
            return
        points = state_curve_points(state)
        samples = [bezier(points, u) for u in np.linspace(0, 1, 65)]
        cube = self.meshes['cube'].vertices, self.meshes['cube'].indices
        self._replace_mesh('garden_path', bake([(cube, segment(a, b, 0.025)) for a, b in zip(samples[:-1], samples[1:])]))
        self._garden_signature = signature

    def line(self, a, b, color, radius=0.018):
        if np.linalg.norm(np.asarray(a) - b) > 1e-5:
            self.add('cube', segment(a, b, radius), color, material=7, cast=False, emit=0.15)

    def objects(self, t, opening, player, eye, walk, light_preset, state=None):
        self._update_geometry(state)
        self.items = list(self.static)
        for x, color in ((-3, (0.92, 0.4, 0.42)), (3, (0.95, 0.7, 0.24))):
            self._group = f'exposición {x},-6.1'
            self.box((x, 1.75, -6.1), (0.1, 1.3, 0.1), (0.23, 0.48, 0.24), material=1)
            root = T(x, 2.4, -6.1)
            for i in range(7):
                model = root @ R(i * 2 * pi / 7) @ R(-(1 - state.petal_open) * 1.32, 'x') @ S(0.68)
                self.add('petal', model, color, material=1, inspect=True)
            self.add('sphere', root @ S(0.23), (0.95, 0.75, 0.25), material=7)
            self.add('leaf', T(x, 1.3, -6.1) @ R(-0.6, 'z') @ S(0.35, 0.45, 1), (0.32, 0.58, 0.25), material=1)
            continue
        self._group = 'curva y construcción'
        points = state_curve_points(state)
        self.add('garden_path', np.eye(4, dtype=np.float32), (0.98, 0.82, 0.32), material=7, cast=False, emit=0.22)
        if state.garden_guides:
            for i, p in enumerate(points):
                self.add('sphere', T(*p) @ S(0.13), [(0.95, 0.48, 0.23), (0.39, 0.75, 0.91), (0.39, 0.75, 0.91), (0.95, 0.48, 0.23)][i], material=7, cast=False)
            for a, b in zip(points[:-1], points[1:]):
                self.line(a, b, (0.36, 0.7, 0.83), 0.015)
        if state.garden_construction:
            for level, color in zip(casteljau_levels(points, state.garden_t)[1:], [(0.45, 0.86, 0.66), (0.92, 0.54, 0.8), (0.98, 0.96, 0.74)]):
                for a, b in zip(level[:-1], level[1:]):
                    self.line(a, b, color, 0.025)
                for p in level:
                    self.add('sphere', T(*p) @ S(0.085), color, material=7, cast=False, emit=0.2)
        p = bezier(points, state.garden_t)
        tangent = bezier(points, min(1, state.garden_t + 0.005)) - bezier(points, max(0, state.garden_t - 0.005))
        root = T(*p) @ R(atan2(tangent[0], tangent[2]) * 0.25)
        self.add('circle', root @ S(0.06, 0.24, 1), (0.19, 0.17, 0.13), material=1)
        for side in (-1, 1):
            self.add('wing', root @ R(side * (0.55 + 0.3 * sin(t * 7)), 'y') @ S(side * 0.32, 0.48, 1), (0.95, 0.57, 0.24), material=7, inspect=True)
        glow = min(state.point_power / 4, 2.0)
        for p in ((-5.6, 4.6, 5), (5.6, 4.6, 5), (0, 5, -5)):
            self._group = f'lámpara {p[0]}' if p[0] else 'lámpara techo'
            self.add('sphere', T(*p) @ S(0.24), (0.96, 0.84, 0.56), emit=glow, cast=False)
        self.character(player, eye, walk, t, state)
        return self.items
