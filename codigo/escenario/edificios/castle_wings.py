'Pasillos y dependencias con mobiliario procedural y materiales diferenciados.'

from math import (pi, sin, cos)
import numpy as np
from geometria.math3d import (translate as T, rotate as R, scale as S, segment)
from escenario.edificios.castle_wing_layout import WALLS, ROOMS
CREAM = (0.97, 0.9, 0.71)
CARD = (0.77, 0.57, 0.33)
EDGE = (0.32, 0.21, 0.14)
RED = (0.76, 0.26, 0.2)
TEAL = (0.16, 0.49, 0.48)
GOLD = (0.95, 0.7, 0.25)

def doorway(w, x, z, rotation=0.0):
    root = T(x, 0.1, z) @ R(rotation)
    for side in (-1, 1):
        w.box_matrix(root @ T(side * 1.0, 1.0, 0), (0.2, 2.0, 0.36), CREAM, material=2)
    w.add('castle_arch', root @ T(0, 2.0, 0) @ S(1.1, 1.1, 1.7), CREAM, material=2)

def table(w, x, z, width, depth, height=0.63):
    w.box((x, height, z), (width, 0.09, depth), CARD, material=6)
    for dx in -width * 0.39, width * 0.39:
        for dz in -depth * 0.36, depth * 0.36:
            w.box((x + dx, (height + 0.1) / 2, z + dz), (0.09, height - 0.1, 0.09), EDGE, material=6)

def knight(w, root):
    metal = (0.7, 0.77, 0.8)
    dark = (0.18, 0.23, 0.24)
    w.box_matrix(root @ T(0, 0.83, -0.09), (0.12, 1.18, 0.16), EDGE, material=2)
    for side in (-1, 1):
        hip = side * 0.16, 0.69, 0
        knee = side * 0.2, 0.43, 0.035
        ankle = side * 0.18, 0.16, 0.04
        for a, b, r in (hip, knee, 0.105), (knee, ankle, 0.085):
            w.add('castle_tower', root @ segment(a, b, r), metal, material=4)
        w.add('craft_ellipsoid', root @ T(*knee) @ S(0.12, 0.1, 0.12), metal, material=4)
        w.add('craft_ellipsoid', root @ T(side * 0.18, 0.1, 0.12) @ S(0.14, 0.1, 0.24), metal, material=4)
        w.box_matrix(root @ T(side * 0.18, 0.025, 0.12), (0.25, 0.04, 0.34), CARD, material=2)
        shoulder = side * 0.38, 1.2, 0
        elbow = side * 0.49, 0.94, 0.035
        wrist = side * 0.43, 0.72, 0.16
        for a, b, r in (shoulder, elbow, 0.1), (elbow, wrist, 0.085):
            w.add('castle_tower', root @ segment(a, b, r), metal, material=4)
        w.add('craft_ellipsoid', root @ T(*shoulder) @ S(0.2, 0.14, 0.21), metal, material=4)
        w.add('craft_ellipsoid', root @ T(*elbow) @ S(0.11, 0.1, 0.12), GOLD, material=7)
        w.add('craft_ellipsoid', root @ T(*wrist) @ S(0.1, 0.12, 0.09), metal, material=4)
        continue
    w.box_matrix(root @ T(0, 1.01, -0.16), (0.55, 0.66, 0.065), CARD, material=2)
    w.add('craft_ellipsoid', root @ T(0, 1.02, 0) @ S(0.32, 0.38, 0.19), metal, material=4)
    for i in range(5):
        x = (i - 2) * 0.105
        w.add('castle_banner', root @ T(x, 0.48, 0.08) @ R(-x * 0.3, 'y') @ S(0.13, 0.19, 0.8), metal, material=4)
    w.add('star', root @ T(0, 1.06, 0.202) @ S(0.075), GOLD, material=7)
    w.add('torus', root @ T(0, 1.36, 0) @ S(0.18, 0.6, 0.18), CARD, material=2)
    w.add('craft_ellipsoid', root @ T(0, 1.64, 0) @ S(0.24, 0.29, 0.23), metal, material=4)
    w.add('craft_visor', root @ T(0, 1.68, 0), dark, material=1)
    for i in range(5):
        angle = (i - 2) * 0.22
        w.box_matrix(root @ T(0.225 * sin(angle), 1.52, 0.23 * cos(angle)) @ R(angle), (0.018, 0.085, 0.025), dark, material=1)
    for side in (-1, 1):
        for y in (0.86, 1.1, 1.24):
            z = 0.19 * np.sqrt(max(0.0, 0.52734375 - ((y - 1.02) / 0.38) ** 2))
            w.add('craft_ellipsoid', root @ T(side * 0.22, y, float(z)) @ S(0.017), GOLD, material=7)
        for y in (1.48, 1.78):
            z = 0.23 * np.sqrt(max(0.0, 0.4375 - ((y - 1.64) / 0.29) ** 2))
            w.add('craft_ellipsoid', root @ T(side * 0.18, y, float(z)) @ S(0.017), GOLD, material=7)
        continue
    for i in range(3):
        w.add('leaf', root @ T(0, 1.9, 0) @ R(-0.45 + i * 0.13, 'z') @ R((i - 1) * 0.18, 'y') @ S(0.08, 0.24, 1), RED, material=1)
    shield = root @ T(0.47, 0.85, 0.32) @ R(-0.1, 'z')
    w.add('circle', shield @ S(0.29, 0.4, 1), CARD, material=2)
    w.add('circle', shield @ T(0, 0, 0.035) @ S(0.25, 0.36, 1), TEAL, material=7)
    w.add('star', shield @ T(0, 0, 0.07) @ S(0.12), GOLD, material=4)
    for i in range(8):
        a = i * pi / 4
        w.add('craft_ellipsoid', shield @ T(0.26 * cos(a), 0.37 * sin(a), 0.045) @ S(0.014), metal, material=4)
    sword = root @ T(-0.47, 0.82, 0.23)
    w.add('craft_sword', sword, metal, material=4)
    w.box_matrix(sword @ T(0, 0.015, 0), (0.27, 0.035, 0.065), GOLD, material=7)
    w.box_matrix(sword @ T(0, 0.1, 0), (0.055, 0.15, 0.055), EDGE, material=6)
    w.add('craft_ellipsoid', sword @ T(0, 0.2, 0) @ S(0.045), GOLD, material=7)

def armory(w):
    import escenario.edificios.paper_castle_west as west
    if west.enabled():
        return west.armory(w)
    for z in (-1.65, 1.65):
        w._group = f'armadura {z}'
        w.box((-13.65, 0.23, z), (1.16, 0.26, 1.06), CARD, material=2)
        knight(w, T(-13.65, 0.36, z) @ R(pi / 2))
    w._group = 'armas de la armería'
    for z, tint in (-1.7, RED), (-0.55, TEAL), (0.55, GOLD), (1.7, RED):
        root = T(-14.7, 1.0, z) @ R(pi / 2)
        w.add('circle', root @ S(0.31, 0.4, 1), (0.78, 0.83, 0.86), material=4)
        w.add('star', root @ T(0, 0, 0.06) @ S(0.13), tint, material=7)
    for z in (-2.1, 2.1):
        root = T(-12.4, 0.15, z) @ R(0.12, 'z')
        w.box_matrix(root @ T(0, 0.85, 0), (0.035, 1.7, 0.035), EDGE, material=6)
        w.add('leaf', root @ T(0, 1.65, 0) @ S(0.12, 0.17, 1), (0.8, 0.87, 0.9), material=4)

def library(w):
    import escenario.edificios.paper_castle_west as west
    if west.enabled():
        return west.library(w)
    w._group = 'estantería de la biblioteca'
    root = T(-14.42, 0.1, -7.0) @ R(pi / 2)
    for x in (-2.16, 2.16):
        w.box_matrix(root @ T(x, 1.23, 0), (0.12, 2.46, 0.48), CARD, material=6)
    w.box_matrix(root @ T(0, 1.23, -0.22), (4.4, 2.46, 0.08), CARD, material=2)
    colors = [RED, TEAL, (0.48, 0.36, 0.6), (0.83, 0.65, 0.3), (0.29, 0.4, 0.53), (0.63, 0.42, 0.23)]
    rng = np.random.default_rng(11)
    for row, y in enumerate((0.1, 0.88, 1.66, 2.44)):
        w.box_matrix(root @ T(0, y, 0), (4.4, 0.09, 0.5), CARD, material=6)
        if row == 3:
            continue
        for i in range(16):
            height = float(rng.uniform(0.41, 0.66))
            x = -1.98 + i * 0.26
            book = root @ T(x, y + 0.045 + height / 2, 0.045) @ R(float(rng.uniform(-0.035, 0.035)), 'z')
            w.box_matrix(book, (0.2, height, 0.33), colors[(i + row * 2) % len(colors)], material=5)
            for dy in -height * 0.31, height * 0.31:
                w.box_matrix(book @ T(0, dy, 0.17), (0.16, 0.018, 0.015), CREAM, material=1)
        continue
    w._group = 'mesa de lectura'
    table(w, -12.65, -7.0, 1.4, 0.95, 0.63)
    opened = T(-12.65, 0.71, -7.0)
    for side in (-1, 1):
        w.box_matrix(opened @ T(side * 0.23, 0, 0) @ R(side * 0.13, 'z'), (0.44, 0.035, 0.56), CREAM, material=1)
    w.box((-12.15, 0.73, -7.28), (0.13, 0.18, 0.13), TEAL, material=3)
    w.add('leaf', T(-12.15, 0.81, -7.28) @ R(-0.35, 'z') @ S(0.045, 0.18, 1), CREAM, material=1)
    for i, tint in enumerate(colors[:3]):
        w.box((-12.98, 0.72 + i * 0.075, -7.18), (0.29, 0.065, 0.4), tint, material=5)

def origami(w):
    if __import__('escenario.edificios.paper_castle_east', fromlist=["*"]).origami(w):
        return
    for z in (-1.65, 1.65):
        w._group = f'origami expuesto {z}'
        w.box((13.7, 0.32, z), (1.2, 0.44, 1.2), TEAL, material=2)
        w.box((13.7, 0.57, z), (1.3, 0.06, 1.3), CREAM, material=1)
    root = T(13.7, 0.9, -1.65) @ R(-0.5)
    w.add('triangle', root @ S(0.25, 0.35, 1), CREAM, material=1)
    for side in (-1, 1):
        w.add('wing', root @ R(side * 0.65, 'y') @ S(side * 0.4, 0.58, 1), (0.93, 0.77, 0.46), material=1)
    w.add('triangle', root @ T(0.1, 0.5, 0.02) @ R(-0.4, 'z') @ S(0.11, 0.36, 1), CREAM, material=1)
    root = T(13.7, 0.8, 1.65) @ R(0.6)
    w.add('leaf', root @ R(-pi / 2, 'z') @ S(0.18, 0.43, 1), RED, material=1)
    w.add('triangle', root @ T(0.45, 0.2, 0) @ R(-0.25, 'z') @ S(0.15, 0.3, 1), RED, material=1)
    for side in (-1, 1):
        w.add('wing', root @ T(0, 0.15, 0) @ R(side * 0.85, 'y') @ S(side * 0.32, 0.48, 1), (0.92, 0.48, 0.23), material=1)
    for i in range(3):
        w.add('triangle', root @ T(-0.32 + i * 0.22, 0.3, 0) @ S(0.065, 0.15, 1), GOLD, material=1)

def maps(w):
    if __import__('escenario.edificios.paper_castle_east', fromlist=["*"]).maps(w):
        return
    w._group = 'mesa de mapas'
    table(w, 12.8, -7.0, 2.25, 1.65, 0.64)
    root = T(12.8, 0.72, -7.0)
    w.box_matrix(root, (2.12, 0.045, 1.52), CREAM, material=1)
    w.box_matrix(root @ T(0, 0.03, 0), (1.97, 0.025, 1.38), (0.5, 0.68, 0.36), material=1)
    w.box_matrix(root @ T(0.1, 0.05, 0), (0.18, 0.02, 1.34), (0.23, 0.61, 0.72), material=3)
    for x, z in ((-0.6, -0.34), (-0.55, 0.3), (0.53, -0.27), (0.57, 0.32)):
        w.box_matrix(root @ T(x, 0.16, z), (0.3, 0.2, 0.25), CARD, material=2)
        w.add('castle_roof', root @ T(x, 0.26, z) @ S(0.24, 0.17, 0.2), RED, material=1)
    for x in (-0.88, 0.88):
        w.add('triangle', root @ T(x, 0.06, -0.56) @ S(0.2, 0.26, 1), TEAL, material=1)
    root = T(12.75, 1.6, -4.31) @ R(pi)
    w.box_matrix(root, (2.6, 1.55, 0.1), CARD, material=2)
    w.box_matrix(root @ T(0, 0, 0.07), (2.4, 1.37, 0.04), CREAM, material=1)
    for i in range(7):
        x = -0.95 + i * 0.3
        y = 0.18 * sin(i * 0.8)
        w.add('circle', root @ T(x, y, 0.105) @ S(0.08, 0.04, 1), RED, material=7)

PALETTES = {'armory': (0.42, 0.48, 0.45), 'library': (0.64, 0.43, 0.26), 'origami': (0.66, 0.57, 0.7), 'maps': (0.78, 0.69, 0.44)}

def room_floor(w, key, x, z):
    w._group = 'suelo castillo'
    w.box((x, 0.116, z), (4.02, 0.025, 5.52), PALETTES[key], material=6 if key == 'library' else 1)
    w.box(((1 if x > 0 else -1) * 10.6, 0.127, z), (2.15, 0.016, 0.9), PALETTES[key], material=5)
    w._group = 'arquitectura castillo'

def build(w):
    import escenario.world as world
    if world.PAPER_CASTLE_INTERIOR:
        for key, x, z, _ in ROOMS:
            room_floor(w, key, x, z)
    else:
        old_architecture(w)
    armory(w)
    library(w)
    origami(w)
    maps(w)
    import escenario.edificios.paper_castle_west as paper_castle_west
    paper_castle_west.corridor(w)

def old_architecture(w):
    "Construye paredes, puertas y techos de cartón liso."

    w._group = 'arquitectura castillo'
    for x, z, hx, hz, h in WALLS:
        w.box((x, 0.1 + h / 2, z), (hx * 2, h, hz * 2), CARD, material=1)
    for side in (-1, 1):
        doorway(w, side * 7.65, 4.7, side * pi / 2)
        for z in (0.0, -7.0):
            doorway(w, side * 10.6, z, side * pi / 2)
            w.box((side * 10.6, 4.22, z), (0.26, 1.76, 2.2), CARD, material=1)
        w.box((side * 7.65, 3.96, 4.7), (0.26, 1.08, 2.2), CARD, material=1)
        w.box((side * 9.125, 4.57, -3.0), (2.95, 0.15, 17.6), (0.73, 0.58, 0.37), material=2, ceiling=True)
        for z in (4.0, 1.0, -2.0, -5.0, -8.0, -11.0):
            w.box((side * 9.125, 4.4, z), (2.95, 0.16, 0.14), EDGE, material=6)
        for j, z in enumerate((1.4, -2.0, -5.4, -8.9)):
            art = T(side * 7.82, 1.35, z) @ R(side * pi / 2)
            w.box_matrix(art, (1.3, 1.15, 0.09), EDGE, material=6)
            w.box_matrix(art @ T(0, 0, 0.055), (1.14, 0.99, 0.04), CREAM, material=1)
            w.add('star' if j % 2 else 'leaf', art @ T(0, -0.34 if j % 2 == 0 else 0, 0.09) @ S(0.28, 0.34, 1), [RED, TEAL, GOLD][j % 3], material=1)
        continue
    for key, x, z, _ in ROOMS:
        room_floor(w, key, x, z)
        for side in (-1, 1):
            w.box_matrix(T(x + side * 1.08, 5.28, z) @ R(-side * 0.2, 'z'), (2.25, 0.15, 6.04), (0.46, 0.28, 0.19), material=2, ceiling=True)
        for dz in (-1.85, 0.0, 1.85):
            window = T((1 if x > 0 else -1) * 14.73, 3.8 if key == 'library' else 2.6, z + dz) @ R((-1 if x > 0 else 1) * pi / 2)
            w.box_matrix(window, (0.9, 1.75, 0.1), CREAM, material=1)
            w.box_matrix(window @ T(0, 0, 0.07), (0.72, 1.54, 0.04), (0.34, 0.55, 0.59), material=3, emit=0.13)
        w.box((x, 4.15, z), (0.035, 1.7, 0.035), EDGE, material=6)
        continue

def lights(w, power):
    w._group = 'arquitectura castillo'
    for _, x, z, _ in ROOMS:
        w.add('sphere', T(x, 3.25, z) @ S(0.16), GOLD, material=3, emit=power, cast=False)
    for side in (-1, 1):
        for z in (3.0, -3.0, -9.0):
            w.add('sphere', T(side * 9.125, 4.1, z) @ S(0.1), GOLD, material=3, emit=power * 0.6, cast=False)
    import escenario.edificios.paper_castle_west as paper_castle_west
    paper_castle_west.lights(w, power)
