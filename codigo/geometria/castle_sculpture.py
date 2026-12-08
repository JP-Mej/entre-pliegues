'Diorama del dragón: papel con grosor, facetas, pliegues y apliques metálicos.'

from math import (sin, cos, pi)
import numpy as np
from geometria.math3d import (translate as T, rotate as R, scale as S, segment, bezier)
from geometria.geometry import sphere, surface
from geometria.paper_geometry import cutout

def meshes():
    def faceted(mesh):
        vs, ix = mesh
        out = []
        for tri in ix.reshape(-1, 3):
            p = vs[tri].copy()
            normal = np.cross(p[1, :3] - p[0, :3], p[2, :3] - p[0, :3])
            length = np.linalg.norm(normal)
            if length < 1e-10:
                continue
            p[:, 3:6] = normal / length
            out.extend(p)
        out = np.asarray(out, np.float32)
        return out, np.arange(len(out), dtype=np.uint32)

    data = {'craft_ellipsoid': faceted(sphere(16, 10))}
    data['craft_visor'] = surface((lambda u, v: (0.245 * sin((u - 0.5) * 2.1), (v - 0.5) * 0.035, 0.238 * cos((u - 0.5) * 2.1))), 20, 1)
    data['craft_sword'] = cutout([(-0.055, 0), (0, -0.75), (0.055, 0), (0.035, 0.15), (-0.035, 0.15)], 0.025)
    from escenario.personaje.origami_dragon import (PAPER_DRAGON, meshes as dragon_meshes, paper_meshes)
    data.update(paper_meshes() if PAPER_DRAGON else dragon_meshes())
    return data

def build(w):
    w._group = 'dragón sobre el libro'
    from escenario.personaje.origami_dragon import PAPER_DRAGON
    if PAPER_DRAGON:
        return build_paper(w)
    paper = (0.78, 0.28, 0.16)
    cream = (0.97, 0.9, 0.69)
    gold = (0.95, 0.7, 0.28)
    ink = (0.13, 0.16, 0.17)
    base = T(-2.1, 0.1, 1.6) @ R(0.38)
    w.box_matrix(base @ T(0, 0.14, 0), (2.72, 0.28, 2.08), (0.45, 0.3, 0.21), material=2)
    for y in (0.05, 0.1, 0.15, 0.2, 0.25):
        w.box_matrix(base @ T(0, y, 1.047), (2.6, 0.014, 0.025), cream, material=1)
    for side in (-1, 1):
        page = base @ T(0, 0.33, 0) @ R(side * 0.1, 'z') @ T(side * 0.61, 0, 0)
        w.box_matrix(page, (1.2, 0.12, 1.91), cream, material=1)
        w.box_matrix(page @ T(0, -0.08, 0), (1.25, 0.035, 1.97), (0.2, 0.44, 0.43), material=5)
    root = base @ T(0, 0.3, 0)
    from escenario.personaje.origami_dragon import build as dragon
    dragon(w, root)
    for x, z in ((-0.85, -0.62), (0.95, 0.67)):
        bird = base @ T(x, 0.54, z) @ R(0.5)
        w.add('triangle', bird @ S(0.075, 0.11, 1), cream, material=1)
        for side in (-1, 1):
            w.add('wing', bird @ R(side * 0.6, 'y') @ S(side * 0.1, 0.15, 1), (0.23, 0.55, 0.56), material=1)

CENTER = (-2.1, 0.1, 1.6)
YAW = 0.38
PLINTH = 0.4
PAGE_Y = 0.535
STONE = {'stone_top': (0.79, 0.75, 0.67), 'stone_mid': (0.67, 0.64, 0.57), 'stone_low': (0.56, 0.53, 0.48)}

def _stone_parts():
    from escenario.personaje.origami_dragon import _Parts, _orient
    from escenario.naturaleza.paper_rocks import rock_meshes
    rng = np.random.default_rng(23)
    parts = _Parts()
    n = 11
    rings = []
    for y, r, turn in (0.0, 1.56, 0.0), (0.21, 1.6, 0.5), (PLINTH, 1.49, 0.0):
        a = (np.arange(n) + turn + rng.uniform(-0.12, 0.12, n)) * 2 * pi / n
        rings.append(np.column_stack((r * np.cos(a), y + rng.uniform(-0.015, 0.015, n) * (y > 0), r * np.sin(a))))
    rings[2][:, 1] = PLINTH
    def put(t):
        t = tuple((np.asarray(q, float) for q in t))
        c = np.mean(t, 0)
        t = _orient(t, c - (0, c[1], 0) if abs(c[1] - PLINTH) > 1e-6 else (0, 1, 0))
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        nrm /= np.linalg.norm(nrm)
        key = 'stone_top' if nrm[1] > 0.55 else 'stone_mid' if rng.uniform() < 0.55 else 'stone_low'
        parts.put(key, [t])

    for lo, hi in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            put((lo[i], lo[j], hi[i]))
            put((lo[j], hi[j], hi[i]))
    for i in range(n):
        put(((0, PLINTH, 0), rings[2][i], rings[2][(i + 1) % n]))
    for k, a in enumerate(np.linspace(0.55, 2 * pi - 0.55, 9)):
        size = 0.22 + 0.07 * rng.uniform()
        r = 1.62
        m = T(r * sin(a), -0.02, r * cos(a)) @ R(rng.uniform(0, 2 * pi)) @ S(size, size * 0.8, size)
        for key, (v, ix) in rock_meshes(rng).items():
            parts.put({'top': 'stone_top', 'mid': 'stone_mid', 'low': 'stone_low'}[key], v[ix, :3].reshape(-1, 3, 3), m)
    return parts.bake(1.1)

def build_paper(w):
    from escenario.personaje.origami_dragon import build_paper as dragon, PAGE_TILT
    from escenario.naturaleza.paper_rocks import _mesh
    import escenario.objetos.paper_letters as paper_letters
    base = T(*CENTER) @ R(YAW)
    if not hasattr(build_paper, 'stone'):
        build_paper.stone = _stone_parts()
    for key, data in build_paper.stone.items():
        w.add(_mesh(w, 'dragon_' + key, data), base, STONE[key], material=1)
    cream = (0.97, 0.9, 0.71)
    teal = (0.2, 0.44, 0.43)
    lines = (0.86, 0.78, 0.6)
    w.box_matrix(base @ T(0, PLINTH + 0.025, 0), (2.2, 0.05, 1.62), teal, material=5)
    for side in (-1, 1):
        page = base @ T(0, PAGE_Y, 0) @ R(side * PAGE_TILT, 'z') @ T(side * 0.545, 0, 0)
        w.box_matrix(page, (1.06, 0.17, 1.54), cream, material=1)
        for y in (-0.045, 0.0, 0.045):
            for z in (-0.771, 0.771):
                w.box_matrix(page @ T(0, y, z), (1.0, 0.012, 0.004), lines, material=1)
    plate = base @ T(0, 0.2, 1.7) @ R(-0.3, 'x')
    w.box_matrix(plate, (1.0, 0.36, 0.04), (0.91, 0.76, 0.49), material=2)
    w.box_matrix(plate @ T(0, 0, -0.012), (1.08, 0.42, 0.03), (0.4, 0.26, 0.18), material=6)
    paper_letters.letters(w.add, 'DRAGÓN', plate @ T(0, -0.085, 0.024), 0.17, (1.0, 0.7, 0.22), 0.16, mesh=(lambda piece: _mesh(w, f'letra_{piece}', paper_letters.letter(piece)[0])), material=4)
    dragon(w, base @ T(0, PAGE_Y + 0.085, 0))

def animate(w, t):
    "Enganche por cuadro de castle.CastleRoom.objects : alas del dragón grande."

    from escenario.personaje.origami_dragon import PAPER_DRAGON, animate as wings
    if PAPER_DRAGON:
        wings(w, t)
