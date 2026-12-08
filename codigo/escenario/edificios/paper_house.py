"Construye las casas de cartulina y sus componentes articulados."

from math import atan2, pi
import numpy as np
import geometria.paper_kit as kit
import escenario.village_layout as village_layout
from geometria.math3d import (rotate as R, scale as S, translate as T)
CREAM = (0.97, 0.9, 0.71)
KRAFT = (0.78, 0.62, 0.42)
FRAME = (0.98, 0.95, 0.86)
GLASS = (0.24, 0.56, 0.63)
CHIMNEY = (0.62, 0.33, 0.26)
WINDOW_W, WINDOW_H = 0.58, 0.66
DOOR_W = 0.75
STYLES = {'lights': dict(roof='round', roof_colors=((0.76, 0.25, 0.2), (0.69, 0.21, 0.17)), roof_material=1, window='shutters', accent=(0.3, 0.55, 0.52), curtain=(0.95, 0.8, 0.72), chimney=1), 'mirrors': dict(roof='foil', roof_colors=((0.91, 0.93, 0.96), (0.82, 0.85, 0.89)), roof_material=4, window='flowers', accent=(0.55, 0.36, 0.22), curtain=(0.98, 0.95, 0.86), chimney=0), 'garden': dict(roof='pointed', roof_colors=((0.73, 0.24, 0.2), (0.62, 0.19, 0.16)), roof_material=1, window='awning', accent=(0.2, 0.45, 0.55), curtain=(0.97, 0.92, 0.8), chimney=-1)}
FLOWERS = ((0.95, 0.45, 0.55), (0.98, 0.8, 0.3), (0.97, 0.95, 0.9), (0.75, 0.45, 0.85))

def _mesh(world, name, data):
    '''Registra la malla del kit una sola vez en el mundo. Se crea con `world.Mesh` (no `renderer.Mesh`) para
    respetar la malla de CPU que usan las pruebas sin contexto OpenGL (scene_audit.CpuMesh).'''

    import escenario.world as world_module
    if name not in world.meshes:
        world.meshes[name] = world_module.Mesh(data)
    return name

def _lay_on_roof(side):
    '''Base de una tira del kit sobre el faldón: x de la tira -> fondo de la casa, y -> hacia la cumbrera,
    normal -> afuera del tejado (ejes locales de la caja del faldón).'''

    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = 0, 0, -side
    m[:3, 1] = -side, 0, 0
    m[:3, 2] = (0, 1, 0)
    return m

def build(world, x, z, w, h, color, opening, t, scene):
    style = STYLES[scene]
    world._group = f'casa {x:g}'
    root = T(x, 0.12, z) @ R(-(1 - opening) * pi * 0.49, 'x')
    door_h = h * 0.53
    windows = [(side * w * 0.29, h * 0.55) for side in (-1, 1)]
    openings = [(-DOOR_W / 2, DOOR_W / 2, 0.0, door_h + 0.02)]
    openings += [(cx - WINDOW_W / 2, cx + WINDOW_W / 2, cy + 0.09, cy + 0.09 + WINDOW_H) for cx, cy in windows]
    facade = _mesh(world, f'kit_facade_{w:.2f}_{h:.2f}', kit.wall(w, h, openings))
    world.add(facade, root, color, inspect=True)
    shade = tuple((c * 0.84 for c in color))
    for side in (-1, 1):
        side_m = root @ T(side * w / 2, 0, 0) @ R(side * opening * pi / 2)
        world.panel(side_m @ T(side * 0.8, 0, 0), 1.6, h, shade)
        world.box_matrix(root @ T(side * (w / 2 - 0.02), h / 2, 0.045), (0.09, h * 0.96, 0.012), KRAFT)
    _vestibule(world, root, door_h, h)
    for side in (-1, 1):
        world.box_matrix(root @ T(side * 0.405, door_h / 2 + 0.04, 0.145), (0.06, door_h + 0.12, 0.065), CREAM)
    world.box_matrix(root @ T(0, door_h + 0.07, 0.145), (0.87, 0.07, 0.065), CREAM)
    for k, (cx, cy) in enumerate(windows):
        reach = 2 * (abs(cx) - 0.47)
        _window(world, root @ T(cx, cy + 0.09, 0), style, k, reach)
    world.add('triangle', root @ T(0, h, 0) @ S(w / 2, h * 0.45 / 1.6, 1), (0.89, 0.3, 0.22))
    world.disk(root @ T(0, h + h * 0.45 * 0.35, 0.035), 0.2, 0.2, FRAME)
    world.disk(root @ T(0, h + h * 0.45 * 0.35, 0.05), 0.13, 0.13, GLASS, emit=0.08, material=3)
    _roof(world, root, w, h, style)
    world.box_matrix(root @ T(0, 0.07, 0.35), (1.1, 0.14, 0.6), CREAM)
    tab = _mesh(world, 'kit_glue_tab', kit.glue_tab())
    for px in np.linspace(-w / 2 + 0.3, w / 2 - 0.3, 7):
        if abs(px) > 0.75:
            world.add(tab, root @ T(px, 0.012, 0.035) @ R(pi / 2, 'x'), KRAFT, cast=False)
    if village_layout.PAPER_HOUSE_SIGNS:
        import escenario.objetos.paper_signs as paper_signs
        paper_signs.build(world, root, w, h, scene)

DARK = (0.17, 0.11, 0.065)
VESTIBULE = 0.95
HINGE = T(-0.36, 0, 0)
LEAF_W = 0.715

def _vestibule(world, root, door_h, h):
    '''Caja oscura detrás del hueco: fondo con la luz cálida, costados, techo y piso al nivel del escalón.'''

    depth, half = VESTIBULE, 0.43
    world.panel(root @ T(0, 0.02, -depth), DOOR_W + 0.2, door_h + 0.12, DARK, cast=False)
    world.panel(root @ T(0, 0.16, -depth + 0.03), 0.56, h * 0.45, (0.96, 0.65, 0.28), emit=0.9, cast=False)
    for side in (-1, 1):
        world.panel(root @ T(side * half, 0.02, -depth / 2) @ R(pi / 2), depth, door_h + 0.12, DARK, cast=False)
    world.box_matrix(root @ T(0, door_h + 0.1, -depth / 2), (2 * half, 0.04, depth), DARK, cast=False)
    world.box_matrix(root @ T(0, 0.13, -depth / 2), (2 * half, 0.02, depth), (0.3, 0.21, 0.14), cast=False)

def door_leaf(world, scene, house):
    '''Hoja de cartulina de la casa (en su color, con dos tableros y pomo), cerrada en el hueco de la fachada.
    Piezas en el sistema de la bisagra; gira hacia adentro (door_animation.Leaf, +ángulo lleva +x hacia -z).'''

    cache = world.__dict__.setdefault('_house_leaves', {})
    if scene not in cache:
        import animaciones.door_animation as door_animation
        import geometria.paper_geometry as pg
        from geometria.geometry import cube
        h, color = house['height'], house['color']
        door_h = h * 0.53
        box = lambda x, y, z, sx, sy, sz: (cube(), T(x, y, z) @ S(sx, sy, sz))
        body = [box(LEAF_W / 2 + 0.005, door_h / 2, 0, LEAF_W, door_h, 0.04)]
        boards = []
        for y0, y1 in (0.16, door_h * 0.47), (door_h * 0.55, door_h - 0.1):
            for z in (0.026, -0.026):
                boards.append(box(LEAF_W / 2 + 0.005, (y0 + y1) / 2, z, LEAF_W - 0.2, y1 - y0, 0.012))
        knob = [box(LEAF_W - 0.1, door_h * 0.5, side * 0.045, 0.055, 0.055, 0.05) for side in (-1, 1)]
        knob += [box(LEAF_W - 0.1, door_h * 0.5, side * 0.025, 0.045, 0.14, 0.012) for side in (-1, 1)]
        parts = []
        for name, pieces, tint, props in ('cuerpo', body, tuple((c * 0.8 for c in color)), {}), ('tablero', boards, color, {}), ('pomo', knob, (1.0, 0.76, 0.33), dict(material=4)):
            mesh = _mesh(world, f'kit_house_leaf_{name}_{h:.2f}', pg.bake(pieces))
            parts.append((mesh, tint, props))
        root = T(house['x'], 0.12, house['z'])
        cache[scene] = door_animation.Leaf(parts, root @ HINGE, 1.0, f'casa {house["x"]:g}')
    return cache[scene]

def _window(world, base, style, index, reach):
    '''Ventana recortada: `base` en el centro inferior del hueco, en el plano de la fachada.'''

    W, H = WINDOW_W, WINDOW_H
    world.panel(base @ T(0, -0.02, -0.075), W + 0.06, H + 0.04, GLASS, emit=0.08, material=3, cast=False)
    curtain = _mesh(world, 'kit_curtain', kit.sheet([(-0.09, 0), (0.04, 0), (0.11, 1), (-0.11, 1)], 0.015))
    for side in (-1, 1):
        world.add(curtain, base @ T(side * (W / 2 - 0.1), 0.04, -0.05) @ S(side * 1.0, H * 0.92, 1), style['curtain'], cast=False)
    world.box_matrix(base @ T(0, H / 2, 0), (0.04, H, 0.03), FRAME)
    world.box_matrix(base @ T(0, H * 0.52, 0), (W, 0.04, 0.03), FRAME)
    frame_z = kit.THICKNESS / 2 + 0.02
    for side in (-1, 1):
        world.box_matrix(base @ T(side * (W / 2 + 0.045), H / 2, frame_z), (0.09, H + 0.18, 0.04), FRAME)
    world.box_matrix(base @ T(0, H + 0.045, frame_z), (W + 0.18, 0.09, 0.04), FRAME)
    accent = style['accent']
    if style['window'] == 'flowers':
        _flower_box(world, base, accent, index, min(WINDOW_W + 0.24, reach))
        return
    world.box_matrix(base @ T(0, -0.03, 0.09), (min(W + 0.26, reach), 0.05, 0.17), FRAME)
    if style['window'] == 'shutters':
        for side in (-1, 1):
            hinge = base @ T(side * (W / 2 + 0.09), H / 2, frame_z) @ R(-side * 0.35)
            shutter = hinge @ T(side * 0.17, 0, 0)
            world.box_matrix(shutter, (0.32, H + 0.1, 0.025), accent)
            for k in (-1, 0, 1):
                world.box_matrix(shutter @ T(0, k * H * 0.28, 0.016), (0.24, 0.025, 0.01), tuple((c * 0.75 for c in accent)))
        return
    if style['window'] == 'awning':
        _awning(world, base @ T(0, H + 0.1, frame_z), W + 0.26, accent)

def _flower_box(world, base, wood, index, width):
    '''Jardinera de cartón bajo la ventana con flores de papel recortado.'''

    W = width - 0.24
    box = base @ T(0, -0.06, 0.1)
    world.box_matrix(box, (width, 0.13, 0.16), wood)
    world.box_matrix(box @ T(0, 0.07, 0), (width - 0.04, 0.02, 0.12), (0.3, 0.2, 0.12))
    rng = np.random.default_rng(7 + index)
    for k, fx in enumerate(np.linspace(-W / 2, W / 2, 5)):
        stem = box @ T(fx + rng.uniform(-0.03, 0.03), 0.09, 0.02)
        world.disk(stem @ T(-0.035, 0.03, -0.01) @ R(0.5, 'z'), 0.045, 0.025, (0.35, 0.62, 0.32))
        world.disk(stem @ T(0, 0.09 + rng.uniform(0, 0.04), 0), 0.055, 0.055, FLOWERS[k % len(FLOWERS)])
        world.disk(stem @ T(0, 0.09, 0.012), 0.02, 0.02, (0.98, 0.8, 0.3))

def _awning(world, top, width, color):
    '''Toldo de rayas: cartulina inclinada hacia afuera con el borde festoneado.'''

    tilt = top @ R(0.75, 'x')
    stripes = 6
    for k in range(stripes):
        sx = -width / 2 + (k + 0.5) * width / stripes
        world.box_matrix(tilt @ T(sx, 0, 0.16), (width / stripes, 0.018, 0.32), color if k % 2 == 0 else FRAME)
    valance = _mesh(world, f'kit_valance_{width:.2f}', kit.scalloped_strip(width, 0.05, stripes, 0.05, 0.015))
    edge = tilt @ T(0, 0, 0.32) @ R(-0.75, 'x')
    world.add(valance, edge @ T(0, -0.06, 0), color)

def _roof(world, root, w, h, style):
    roof_h = h * 0.45
    slope = atan2(roof_h, w / 2)
    width, depth = w * 0.63, 1.8
    rows = 6 if style['roof'] != 'foil' else 4
    colors, material = style['roof_colors'], style['roof_material']
    step = (width - 0.05) / (rows + 0.97)
    if style['roof'] == 'foil':
        strip = _mesh(world, f'kit_foil_{depth:.2f}_{step:.3f}', kit.scalloped_strip(depth + 0.12, step * 1.55, 1, 0.001, 0.02, 2))
    else:
        strip = _mesh(world, f'kit_shingles_{style["roof"]}_{depth:.2f}_{step:.3f}', kit.scalloped_strip(depth + 0.12, step * 1.55, 7, step * 0.42, pointed=style['roof'] == 'pointed'))
    for side in (-1, 1):
        roof = root @ T(side * w / 4, h + roof_h / 2, -0.72) @ R(-side * slope, 'z')
        world.box_matrix(roof, (width, 0.05, depth), KRAFT)
        lay = _lay_on_roof(side)
        for i in range(rows):
            u = 0.02 + (rows - 1 - i) * step
            lift = 0.06 + i * 0.006
            m = roof @ T(side * (width / 2 - u - step * 0.42), lift, 0) @ lay @ R(-0.06, 'x')
            world.add(strip, m, colors[i % 2], rough=0.9 if material != 4 else 0.35, material=material)
    for side in (-1, 1):
        cap = root @ T(0, h + roof_h + 0.05, -0.72) @ R(-side * slope, 'z') @ T(side * 0.13, 0, 0)
        world.box_matrix(cap, (0.28, 0.035, depth + 0.14), colors[1], material=material)
    if style['chimney']:
        cx = style['chimney'] * w * 0.22
        y = h + roof_h * (1 - abs(cx) / (w / 2))
        world.box_matrix(root @ T(cx, y + 0.15, -1.05), (0.3, 0.7, 0.3), CHIMNEY)
        world.box_matrix(root @ T(cx, y + 0.52, -1.05), (0.38, 0.07, 0.38), CREAM)
