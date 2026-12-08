"Letreros de papercraft de las casas del pueblo ."

from math import (cos, pi, sin)
import numpy as np
import geometria.paper_kit as kit
import escenario.objetos.paper_letters as paper_letters
from geometria.math3d import (rotate as R, scale as S, translate as T)
from escenario.edificios.paper_house import (FRAME, STYLES, WINDOW_H, _mesh)
from escenario.village_layout import HOUSE_SIGNS
THREAD = (0.36, 0.25, 0.16)
GOLD = (1.0, 0.76, 0.33)
GAP = 0.16
FACE = 0.03
LAYER = 0.02

def build(world, root, w, h, scene):
    '''Tabla con el nombre y medallón con el icono de la casa `scene`, en coordenadas de su `root`.'''

    sign, accent = HOUSE_SIGNS[scene], STYLES[scene]['accent']
    roof_h = h * 0.45
    bottom = h * 0.55 + 0.09 + WINDOW_H + 0.09 + 0.07
    top = h + roof_h * 0.35 - 0.2 - 0.02
    reach = w / 2 * (1 - max(0.0, top + 0.07 - h) / roof_h)
    pieces, units = paper_letters.layout(sign['name'], GAP)
    rise = paper_letters.ACUTE_TOP if any((y for _, _, y in pieces)) else 1.0
    size = min(0.42, (top - bottom - 0.1) / rise, (2 * min(reach, 0.46 * w) - 0.32) / units)
    board_w, board_h = units * size + 0.32, top - bottom
    board = root @ T(0, bottom, 0)
    _board(world, board, board_w, board_h, accent)
    word = board @ T(0, (board_h - rise * size) / 2, FACE + 3 * LAYER + 0.025)
    paper_letters.letters(world.add, sign['name'], word, size, FRAME, GAP, mesh=(lambda piece: _mesh(world, f'letra_{piece}', paper_letters.letter(piece)[0])))
    _medallion(world, root, w, h, bottom, accent, sign['icon'])

def _rounded(name, world, w, h, radius, thickness=LAYER):
    '''Rectángulo de cartulina con las esquinas redondeadas, centrado en x y con la base en y = 0.'''

    key = f'{name}_{w:.3f}_{h:.3f}'
    if key not in world.meshes:
        outline = kit.rounded_outline([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)], radius)
        _mesh(world, key, kit.sheet([tuple(p) for p in outline], thickness))
    return key

def _board(world, m, w, h, accent):
    '''Tabla: cartulina crema (canto claro) con una lámina del acento encima y cuatro tachuelas doradas.'''

    world.add(_rounded('cartel_fondo', world, w, h, 0.07, 2 * LAYER), m @ T(0, 0, FACE + LAYER), FRAME)
    world.add(_rounded('cartel_lamina', world, w - 0.1, h - 0.1, 0.05), m @ T(0, 0.05, FACE + 2.5 * LAYER), accent)
    for sx in (-1, 1):
        for y in 0.025, h - 0.025:
            world.add(_unit(world, 'disk'), m @ T(sx * (w / 2 - 0.025), y, FACE + 2.5 * LAYER) @ S(0.018, 0.018, 1), GOLD, material=7)

def _medallion(world, root, w, h, board_bottom, accent, icon):
    '''Medallón con el icono, colgado de la tabla con dos hilos sobre el marco de la puerta.'''

    y0 = h * 0.53 + 0.07 + 0.035 + 0.09
    y1 = board_bottom - 0.13
    width = min(2 * (w * 0.29 - 0.46), 0.95)
    height = y1 - y0
    if icon != 'solids':
        width = min(width, height)
    base = root @ T(0, y0, 0)
    world.add(_rounded('medallon_borde', world, width, height, 0.08, 1.5 * LAYER), base @ T(0, 0, FACE + 0.75 * LAYER), accent)
    world.add(_rounded('medallon_carton', world, width - 0.08, height - 0.08, 0.06), base @ T(0, 0.04, FACE + 2 * LAYER), FRAME)
    for sx in (-1, 1):
        x = sx * width * 0.3
        world.box_matrix(root @ T(x, (y1 + board_bottom) / 2, FACE + LAYER), (0.014, board_bottom - y1 + 0.08, 0.014), THREAD, cast=False)
        world.add(_unit(world, 'disk'), base @ T(x, height - 0.035, FACE + 2.5 * LAYER) @ S(0.022, 0.022, 1), GOLD, material=7)
    center = base @ T(0, height / 2, FACE + 3 * LAYER)
    k = min(width, height) - 0.1
    {'solids': _solids, 'mirror': _mirror, 'flower': _flower}[icon](world, center, k, width - 0.1)

def _unit(world, kind):
    '''Mallas unitarias del letrero (láminas finas): disco, cuadrado, hoja, destello y caras del cubo.'''

    name = f'cartel_{kind}'
    if name in world.meshes:
        return name
    if kind == 'disk':
        data = kit.sheet([(cos(a), sin(a)) for a in np.linspace(0, 2 * pi, 32, endpoint=False)], LAYER)
    elif kind == 'square':
        data = kit.sheet([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)], LAYER)
    elif kind == 'leaf':
        data = kit.sheet([(0, 0), (0.3, 0.2), (0.39, 0.5), (0.2, 0.84), (0, 1), (-0.2, 0.84), (-0.39, 0.5), (-0.3, 0.2)], LAYER)
    elif kind == 'spark':
        data = kit.star_sheet([((1 if i % 2 == 0 else 0.28) * cos(pi / 2 + i * pi / 4), (1 if i % 2 == 0 else 0.28) * sin(pi / 2 + i * pi / 4)) for i in range(8)], LAYER, center=(0, 0))
    else:
        c, s = cos(pi / 6), sin(pi / 6)
        faces = {'cube_top': [(0, 0), (c, s), (0, 1), (-c, s)], 'cube_left': [(0, 0), (-c, s), (-c, -s), (0, -1)], 'cube_right': [(0, 0), (0, -1), (c, -s), (c, s)]}
        data = kit.sheet(faces[kind], LAYER)
    return _mesh(world, name, data)

def _layer(m, x, y, n):
    return m @ T(x, y, n * LAYER)

def _solids(world, m, k, width):
    '''Cubo, esfera y cilindro de cartulina, uno al lado del otro.'''

    s = min(k * 0.62, width * 0.29)
    step = s * 1.12
    cube = _layer(m, -step, 0, 0.5)
    for face, color in (('cube_top', (0.97, 0.62, 0.5)), ('cube_left', (0.86, 0.36, 0.27)), ('cube_right', (0.64, 0.24, 0.18))):
        world.add(_unit(world, face), cube @ S(s * 0.5, s * 0.5, 1), color)
    disk = _unit(world, 'disk')
    world.add(disk, _layer(m, 0, 0, 0.5) @ S(s * 0.48, s * 0.48, 1), (0.16, 0.5, 0.52))
    world.add(disk, _layer(m, -s * 0.16, s * 0.16, 1.5) @ S(s * 0.13, s * 0.13, 1), (0.62, 0.84, 0.8))
    cyl = _layer(m, step, 0, 0.5)
    world.add(disk, cyl @ T(0, -s * 0.34, 0) @ S(s * 0.36, s * 0.12, 1), (0.86, 0.58, 0.17))
    world.add(_unit(world, 'square'), cyl @ T(0, 0, LAYER * 0.5) @ S(s * 0.72, s * 0.68, 1), (0.96, 0.72, 0.25))
    world.add(disk, cyl @ T(0, s * 0.34, LAYER) @ S(s * 0.36, s * 0.12, 1), (0.99, 0.87, 0.55))

def _mirror(world, m, k, width):
    '''Espejo ovalado con marco dorado, reflejo en diagonal y un destello.'''

    disk = _unit(world, 'disk')
    world.add(disk, _layer(m, -0.04 * k, -0.02 * k, 0.5) @ S(0.3 * k, 0.41 * k, 1), GOLD, material=7)
    world.add(disk, _layer(m, -0.04 * k, -0.02 * k, 1.5) @ S(0.22 * k, 0.33 * k, 1), (0.8, 0.9, 0.96), material=4)
    square = _unit(world, 'square')
    for x, y, length, thin in ((-0.11, 0.05, 0.3, 0.05), (-0.0, 0.12, 0.16, 0.03)):
        world.add(square, _layer(m, x * k, y * k, 2.5) @ R(-0.7, 'z') @ S(thin * k, length * k, 1), (0.98, 0.99, 1.0))
    spark = _unit(world, 'spark')
    world.add(spark, _layer(m, 0.3 * k, 0.3 * k, 2.5) @ S(0.15 * k, 0.15 * k, 1), (1.0, 0.93, 0.62), emit=0.25)
    world.add(spark, _layer(m, 0.33 * k, -0.06 * k, 2.5) @ S(0.07 * k, 0.07 * k, 1), (1.0, 0.93, 0.62), emit=0.25)

def _flower(world, m, k, width):
    '''Flor de papel recortado: tallo, dos hojas, seis pétalos y el botón.'''

    stem_top = 0.1 * k
    world.add(_unit(world, 'square'), _layer(m, 0, (stem_top - 0.42 * k) / 2, 0.5) @ S(0.05 * k, stem_top + 0.42 * k, 1), (0.33, 0.58, 0.3))
    leaf = _unit(world, 'leaf')
    for side, y in ((-1, -0.3), (1, -0.2)):
        world.add(leaf, _layer(m, 0, y * k, 0.5) @ R(side * 1.05, 'z') @ S(0.2 * k, 0.24 * k, 1), (0.42, 0.68, 0.36))
    disk = _unit(world, 'disk')
    center = _layer(m, 0, 0.12 * k, 1.5)
    for i in range(6):
        a = i * pi / 3
        petal = center @ T(0.17 * k * cos(a), 0.17 * k * sin(a), 0) @ R(a - pi / 2, 'z') @ S(0.1 * k, 0.16 * k, 1)
        world.add(disk, petal, (0.93, 0.42, 0.58) if i % 2 == 0 else (0.97, 0.55, 0.68))
    world.add(disk, center @ T(0, 0, LAYER) @ S(0.09 * k, 0.09 * k, 1), (0.99, 0.8, 0.3))
