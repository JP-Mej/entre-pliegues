"""Entre Pliegues: escenario original de recortes y estructuras desplegables."""
from math import sin, cos, pi, atan2
import numpy as np
import geometria.geometry as geo
import geometria.paper_geometry as pg
import renderizado.paper_edges as paper_edges
import escenario.naturaleza.paper_river as paper_river
from renderizado.renderer import Mesh
from geometria.math3d import translate as T, scale as S, rotate as R, bezier
from escenario.door_hints import door_open_angle, door_proximity
from escenario.collisions import VILLAGE_OBSTACLES, Obstacle, blocked, movement_blocked, TREES, LAMPS, MARKERS, CRATES
from escenario.landscape import HILL_X, HILL_Z, hill_rise, paper_base
from escenario.map_layout import FLOWERS, bush_spot
from escenario.village_layout import houses_in_order, house_colliders, SCULPTURE, PICNIC
CREAM = (0.97, 0.9, 0.71)
EDGE = (0.4, 0.26, 0.18)
GRASS = (0.65, 0.77, 0.38)
PAPER_HOUSES = {'garden', 'lights', 'mirrors'}
PAPER_GROUND = True
PAPER_TREES = True
PAPER_LANDSCAPE = {'mountains', 'hill'}
PAPER_RIVER = True
PAPER_WATER = True
PAPER_ROCKS = True
PAPER_LANTERNS = True
PAPER_SKY = True
PAPER_CASTLE = True
PAPER_CASTLE_INTERIOR = True
PAPER_PROPS = True
TEAL = (0.12, 0.58, 0.57)
CORAL = (0.89, 0.3, 0.22)
GOLD = (1.0, 0.7, 0.22)
PAPER_FLOWERS = True
PAPER_BUTTERFLIES = True
PAPER_BUNTING = True
PAPER_CASTLE_WEST = True
_BASE_MESHES = None

def base_meshes():
    "Calcula y reutiliza las geometrías básicas compartidas por los mundos."
    global _BASE_MESHES
    if _BASE_MESHES is None:
        _BASE_MESHES = {'cube': geo.cube(), 'circle': pg.ellipse(), 'leaf': pg.leaf(), 'star': pg.star(), 'triangle': pg.cutout([(-1, 0), (1, 0), (0, 1.6)]), 'panel': pg.cutout([(-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1)]), 'river': pg.river(), 'petal': pg.petal(), 'hill': pg.hill(), 'wing': pg.cutout([(0, 0), (1.8, 0.6), (1.1, -0.4)]), 'body': pg.cutout([(-0.45, 0), (0.45, 0), (0.34, 0.9), (-0.25, 0.9)]), 'sphere': geo.sphere(48, 32), 'vase': geo.lathe(), 'swatch': geo.surface(lambda u, v: ((u - 0.5) * 1.8, v * 2.7, 0.22 * sin(u * 4 * pi) + 0.12 * cos(v * pi)), 36, 32), 'canopy': geo.surface(lambda u, v: ((u - 0.5) * 4.2, 2.9 - 0.55 * sin(pi * u) + 0.05 * sin(v * 4 * pi), (v - 0.5) * 2.8), 32, 20), 'torus': geo.torus(), 'entry_pad': geo.surface(lambda u, v: (u - 0.5, 0.0, v - 0.5), 1, 1), 'entry_wisps': geo.surface(lambda u, v: (0.68 * cos(u * 2 * pi), v * 0.48, 0.51 * sin(u * 2 * pi)), 64, 8, True)}
    return dict(_BASE_MESHES)

class PaperWorld:
    mirrors = []

    def __init__(self):
        data = base_meshes()
        from geometria.castle_geometry import meshes as castle_meshes
        data.update(castle_meshes())
        from geometria.castle_sculpture import meshes as sculpture_meshes
        data.update(sculpture_meshes())
        from escenario.personaje.paper_character import meshes as character_meshes
        data.update(character_meshes())
        self.meshes = {k: Mesh(v) for k, v in data.items()}
        self.items = []
        self._group = 'libro'
        self.colliders = house_colliders()
        self.obstacles = list(VILLAGE_OBSTACLES) if type(self) is PaperWorld else []
        self.static_build()
        self.static = self.batch(self.items)
        self.items = []
        self.structures(1.0, 0.0)
        self.open_structures = self.batch(self.items)

    def add(self, name, m, color, **props):
        item = dict(mesh=self.meshes[name], model=m, color=color, rough=0.95, material=1, group=self._group, book_part=getattr(self, '_building_book', False))
        edge = paper_edges.classify(name, m)
        if edge is not None:
            item['paper_edge'] = edge
        item.update(props)
        self.items.append(item)

    def box(self, p, size, color, **props):
        self.add('cube', T(*p) @ S(*size), color, **props)

    def panel(self, m, w, h, color, **props):
        self.add('panel', m @ S(w, h, 1), color, **props)

    def disk(self, m, x, y, color, **props):
        self.add('circle', m @ S(x, y, 1), color, **props)

    def batch(self, objects):
        groups = {}
        for o in objects:
            key = tuple(((k, str(o.get(k))) for k in ('color', 'rough', 'metal', 'emit', 'material', 'cast', 'inspect', 'lab', 'book_part', 'ceiling', 'paper_edge')))
            groups.setdefault(key, []).append(o)
        result = []
        for group in groups.values():
            data = pg.bake([((o['mesh'].vertices, o['mesh'].indices), o['model']) for o in group])
            mesh = Mesh(data)
            self.meshes['batch' + str(len(self.meshes))] = mesh
            result.append(dict(group[0], mesh=mesh, model=np.eye(4, dtype=np.float32)))
        return result

    def static_build(self):
        from animaciones.book_geometry import build_book
        build_book(self)
        import escenario.naturaleza.paper_ground as paper_ground
        paper_ground.lawns(self, PAPER_GROUND)
        if PAPER_WATER:
            import escenario.naturaleza.paper_water as paper_water
            paper_water.water(self)
        else:
            self.add('river', T(0, 0.045, 0), (0.22, 0.66, 0.76), material=3, rough=0.23)
        self._group = 'senderos'
        paper_ground.paths(self, PAPER_GROUND)
        if 'mountains' in PAPER_LANDSCAPE:
            import escenario.naturaleza.paper_landscape as paper_landscape
            paper_landscape.mountains(self)
        for index, (x, h, c) in enumerate([] if 'mountains' in PAPER_LANDSCAPE else [(-16, 5, (0.29, 0.57, 0.53)), (-10, 7, (0.34, 0.64, 0.61)), (-3, 5, (0.49, 0.7, 0.57)), (5, 7, (0.36, 0.62, 0.62)), (13, 6, (0.27, 0.56, 0.58)), (18, 4, (0.47, 0.65, 0.53))]):
            self._group = f'montaña {x}'
            depth = -10.5 if x == 13 else -9.2 - 1.1 * (index % 2)
            self.add('triangle', T(x, 0.12, depth) @ S(4, h / 1.6, 1), c)
            self.add('triangle', T(x, 0.12, depth + 0.04) @ R(0.42, 'y') @ S(2, h / 1.6, 1), tuple((v * 0.83 for v in c)), inspect=True)
            self.add('triangle', T(x, h * 0.66, depth + 0.09) @ S(1.25, h * 0.22 / 1.6, 1), CREAM)
            continue
        rng = np.random.default_rng(42)
        for _ in range(34):
            x = float(rng.uniform(-18, 33.5))
            z = float(rng.uniform(-6, 8))
            if not bush_spot(x, z):
                continue
            if blocked(self.obstacles, x, z):
                continue
            self._group = f'arbusto {x:.2f},{z:.2f}'
            root = T(x, paper_base(x, z, 0.3, 0.18), z) @ R(float(rng.uniform(-0.4, 0.4)))
            if PAPER_TREES:
                import escenario.naturaleza.paper_trees as paper_trees
                paper_trees.bush(self, root, len(self.obstacles))
            else:
                self.add('leaf', root @ S(0.24, 0.28, 1), (0.32, 0.59, 0.35))
                self.add('leaf', root @ R(0.5, 'z') @ S(0.18, 0.2, 1), (0.47, 0.67, 0.37))
            self.obstacles.append(Obstacle('Arbusto', x, z, 0.16, 0.06))
            continue
        for x, y, z in LAMPS:
            self._group = f'farol {x},{z}'
            base = paper_base(x, z, 0.06, 0.06)
            if PAPER_LANTERNS:
                import escenario.objetos.paper_lantern as paper_lantern
                paper_lantern.build(self, x, y, z, base)
            else:
                from escenario.objetos.lantern import parts
                for name, model, color, props in parts(x, y, z, base):
                    self.add(name, model, color, **props)
        self._group = 'loma'
        if 'hill' in PAPER_LANDSCAPE:
            import escenario.naturaleza.paper_landscape as paper_landscape
            paper_landscape.hill(self)
        else:
            self.add('hill', T(HILL_X, 0.08, HILL_Z), (0.52, 0.72, 0.39), inspect=True)
        import escenario.naturaleza.paper_landscape as paper_landscape
        paper_landscape.knoll(self)
        for x, z in MARKERS:
            self._group = f'estrella {x},{z}'
            if PAPER_PROPS:
                import escenario.objetos.paper_props as paper_props
                paper_props.marker(self, x, z)
            else:
                self.box((x, 0.45, z), (0.25, 0.9, 0.15), EDGE, material=6)
                self.add('star', T(x, 1.3, z + 0.1) @ S(0.5), (0.94, 0.94, 0.98), material=4)
        if PAPER_FLOWERS:
            import escenario.naturaleza.paper_flowers as paper_flowers
            paper_flowers.stems(self, FLOWERS)
        self.craft_details()
        self.reflective_landmarks()
        import escenario.objetos.paper_plaza as paper_plaza
        paper_plaza.build(self)
        if PAPER_ROCKS:
            import escenario.naturaleza.paper_rocks as paper_rocks
            paper_rocks.scatter(self)
        if PAPER_WATER:
            import escenario.naturaleza.paper_water as paper_water
            paper_water.build(self)
            from escenario.collisions import water_obstacles
            self.obstacles += water_obstacles()

    def reflective_landmarks(self):
        self._group = 'escultura plaza'
        sx, sz = SCULPTURE
        if PAPER_PROPS:
            import escenario.objetos.paper_props as paper_props
            return paper_props.sculpture(self, sx, sz)
        self.box((sx, 0.3, sz), (1.2, 0.6, 1.1), EDGE, material=6)
        self.add('star', T(sx, 1.35, sz) @ R(0.22, 'y') @ S(0.7), (0.95, 0.96, 0.98), material=4, inspect=True)

    def craft_details(self):
        """Los mismos mapas del taller se usan en objetos de la maqueta."""
        self._group = 'toldo'
        px, pz = PICNIC
        if PAPER_PROPS:
            import escenario.objetos.paper_props as paper_props
            paper_props.picnic(self, px, pz)
            paper_props.crates(self, CRATES)
        else:
            self.add('canopy', T(px, 0.12, pz), (0.25, 0.57, 0.65), material=5, inspect=True)
            for x in (px - 2.1, px + 2.1):
                for z in (pz - 1.4, pz + 1.4):
                    self.box((x, 1.5, z), (0.13, 3, 0.13), (0.62, 0.36, 0.17), material=6)
            self.box((px, 0.65, pz), (2.6, 0.12, 1.1), (0.68, 0.43, 0.22), material=6)
            for x in (px - 1, px + 1):
                for z in (pz - 0.3, pz + 0.3):
                    self.box((x, 0.31, z), (0.12, 0.62, 0.12), EDGE, material=6)
            for (x, z), c in zip(CRATES, [(0.69, 0.48, 0.27), (0.74, 0.52, 0.3), (0.64, 0.41, 0.22)]):
                self._group = 'cajas'
                self.box((x, 0.42, z), (0.8, 0.8, 0.8), c, material=2)
                self.box((x, 0.84, z), (0.85, 0.04, 0.85), (0.79, 0.59, 0.36), material=2)
        self._group = 'guirnalda'
        if PAPER_RIVER:
            west, east, top, sag, gz = (-3.45, 3.52, 2.58, 0.3, 3.55)
            mid, half = ((west + east) / 2, (east - west) / 2)
            cord = lambda x: top - sag * (1 - ((x - mid) / half) ** 2)
            self.box((west, 1.33, gz), (0.09, 2.52, 0.09), EDGE, material=6)
            self.box((west, 0.06, gz), (0.26, 0.06, 0.26), (0.78, 0.62, 0.42), material=2)
            self.box((west, 2.62, gz), (0.16, 0.08, 0.16), GOLD, material=4)
            self.obstacles.append(Obstacle('Poste de la guirnalda', west, gz, 0.08, 0.08))
            if PAPER_BUNTING:
                import escenario.objetos.paper_bunting as paper_bunting
                paper_bunting.build(self, west, east, top, sag, gz, 0.045, LAMPS, [CORAL, TEAL, GOLD])
            xs = np.linspace(west, east, 15) if not PAPER_BUNTING else []
            for a, b in zip(xs[:-1], xs[1:]):
                ya, yb = (cord(a), cord(b))
                self.add('cube', T((a + b) / 2, (ya + yb) / 2, gz) @ R(atan2(yb - ya, b - a), 'z') @ S(float(np.hypot(b - a, yb - ya)) + 0.01, 0.025, 0.025), CREAM)
            for i in [] if PAPER_BUNTING else range(9):
                x = -2.6 + i * 0.65
                self.add('triangle', T(x, cord(x) - 0.03, gz + 0.01) @ R(pi, 'z') @ S(0.24, 0.27, 1), [CORAL, TEAL, GOLD][i % 3], material=5)
        else:
            self.box((0, 2.35, 3.55), (6, 0.035, 0.035), CREAM)
            for i in range(9):
                self.add('triangle', T(-2.7 + i * 0.65, 2.3, 3.56) @ R(pi, 'z') @ S(0.24, 0.27, 1), [CORAL, TEAL, GOLD][i % 3], material=5)
        if not PAPER_RIVER:
            paper_river.flat_boats(self)
        if type(self) is PaperWorld:
            import escenario.objetos.paper_park_props as paper_park_props
            paper_park_props.build(self)
        if type(self) is PaperWorld:
            import escenario.objetos.paper_village_props as paper_village_props
            paper_village_props.build(self)

    def house(self, x, z, w, h, color, opening, t, scene=None):
        if scene in PAPER_HOUSES:
            import escenario.edificios.paper_house as paper_house
            return paper_house.build(self, x, z, w, h, color, opening, t, scene)
        self._group = f'casa {x:g}'
        root = T(x, 0.12, z) @ R(-(1 - opening) * pi * 0.49, 'x')
        self.panel(root, w, h, color, inspect=True)
        for side in (-1, 1):
            side_m = root @ T(side * w / 2, 0, 0) @ R(side * opening * pi / 2)
            self.panel(side_m @ T(side * 0.8, 0, 0), 1.6, h, tuple((c * 0.84 for c in color)))
        self.add('triangle', root @ T(0, h, 0) @ S(w / 2, h * 0.45 / 1.6, 1), CORAL)
        roof_h = h * 0.45
        for side in (-1, 1):
            slope = atan2(roof_h, w / 2)
            roof = root @ T(side * w / 4, h + roof_h / 2, -0.72) @ R(-side * slope, 'z')
            self.box_matrix(roof, (w * 0.63, 0.09, 1.8), (0.91, 0.93, 0.96) if scene == 'mirrors' else (0.73, 0.24, 0.2), material=4 if scene == 'mirrors' else 7)
        self.panel(root @ T(0, 0.02, 0.085), 0.75, h * 0.53, (0.17, 0.11, 0.065), cast=False)
        self.panel(root @ T(0, 0.08, 0.11), 0.64, h * 0.49, (0.96, 0.65, 0.28), emit=0.9, cast=False)
        door_h = h * 0.53
        for side in (-1, 1):
            self.box_matrix(root @ T(side * 0.405, door_h / 2 + 0.04, 0.145), (0.06, door_h + 0.12, 0.065), CREAM)
        self.box_matrix(root @ T(0, door_h + 0.07, 0.145), (0.87, 0.07, 0.065), CREAM)
        for side in (-1, 1):
            win = root @ T(side * w * 0.29, h * 0.55, 0.07)
            self.panel(win, 0.74, 0.86, CREAM)
            self.panel(win @ T(0, 0.09, 0.035), 0.58, 0.66, (0.24, 0.56, 0.63), emit=0.08, material=3)
            self.box_matrix(win @ T(0, 0.42, 0.08), (0.055, 0.72, 0.025), CREAM)
            self.box_matrix(win @ T(0, 0.42, 0.08), (0.62, 0.045, 0.025), CREAM)
        self.box_matrix(root @ T(0, 0.07, 0.35), (1.1, 0.14, 0.6), CREAM)

    def house_doors(self, player, opening, t=0.0, state=None):
        key, angle = getattr(state, 'door_leaf', None) or ('', 0.0)
        for scene, house in houses_in_order():
            x, z, h = (house['x'], house['z'], house['height'])
            self._group = f'casa {x:g}'
            root = T(x, 0.12, z) @ R(-(1 - opening) * pi * 0.49, 'x')
            if scene in PAPER_HOUSES:
                import escenario.edificios.paper_house as paper_house
                leaf = paper_house.door_leaf(self, scene, house)
                turn = angle if key == scene else 0.0
                self.items.extend(leaf.items(self) if opening > 0.998 and (not turn) else leaf.items(self, turn, root @ paper_house.HINGE))
            else:
                hinge = root @ T(-0.36, 0.02, 0.16) @ R(-door_open_angle(player, x, z, opening))
                door = hinge @ T(0.36, 0, 0)
                self.panel(door, 0.72, h * 0.53, EDGE)
                self.panel(door @ T(0, 0.07, 0.035), 0.53, h * 0.47, (0.54, 0.34, 0.22))
                self.disk(door @ T(0.17, h * 0.25, 0.08), 0.045, 0.045, GOLD)
            # Los círculos se muestran únicamente con el mundo desplegado.
            if opening >= 1.0 and not getattr(state, 'world_folded', False):
                near = door_proximity(player, x, z)
                pad = T(x, 0.138, z + 1.4)
                self.add('entry_pad', pad @ S(1.65, 1.0, 1.55), TEAL, cast=False, entry_pad=True, entry_near=near)
                self.add('entry_wisps', pad, CREAM, cast=False, entry_pad=True, entry_rising=True, entry_near=near)

    def box_matrix(self, m, size, color, **kw):
        self.add('cube', m @ S(*size), color, **kw)

    def tree(self, x, z, h, t, opening):
        if PAPER_TREES:
            import escenario.naturaleza.paper_trees as paper_trees
            return paper_trees.canopy(self, x, z, h, t, opening)
        self._group = f'árbol {x},{z}'
        root = T(x, paper_base(x, z, 0.16, 0.05), z) @ R((1 - opening) * 1.4, 'x')
        self.panel(root, 0.32, h * 0.7, EDGE)
        colors = [(0.89, 0.47, 0.24), (0.94, 0.64, 0.28), (0.77, 0.32, 0.23)] if x > 0 else [(0.25, 0.57, 0.39), (0.43, 0.67, 0.35), (0.6, 0.72, 0.35)]
        for i in range(3):
            m = root @ T(0, h * 0.32, 0) @ R((i - 1) * 0.7 + 0.06 * sin(t + x), 'y') @ R((i - 1) * 0.16, 'z')
            self.add('leaf', m @ S(h * 0.43, h * 0.49, 1), colors[i], inspect=True)

    def objects(self, t, opening, player, eye, walk, light_preset, state=None):
        self.opening = opening
        self.items = list(self.static)
        if opening > 0.998:
            self.items.extend(self.open_structures)
        else:
            self.structures(opening, t)
        self.house_doors(player, opening, t, state)
        for x, z, h in TREES:
            self.tree(x, z, h, t, opening)
        if PAPER_FLOWERS:
            import escenario.naturaleza.paper_flowers as paper_flowers
            paper_flowers.heads(self, t, opening, FLOWERS)
        for x, z, height in [] if PAPER_FLOWERS else FLOWERS:
            self._group = f'flor {x},{z}'
            self.panel(T(x, 0.08, z), 0.13, height, (0.27, 0.53, 0.28))
            root = T(x, height, z) @ R(0.08 * sin(t * 0.7), 'z')
            for i in range(7):
                m = root @ R(i * 2 * pi / 7) @ R(-(1 - opening) * 1.3, 'x') @ S(0.55)
                self.add('petal', m, (0.91, 0.39 + 0.035 * i, 0.52), inspect=True)
            self.disk(root @ R(-pi / 2, 'x') @ T(0, 0, 0.15), 0.4, 0.4, GOLD)
            continue
        if PAPER_BUTTERFLIES:
            import escenario.naturaleza.paper_butterflies as paper_butterflies
            paper_butterflies.build(self, t)
        for i in [] if PAPER_BUTTERFLIES else range(3):
            self._group = f'mariposa {i}'
            u = (t * 0.045 + i * 0.33) % 1
            height = 4.6 + i * 1.05
            pos = bezier([(6.2, height, 1.5), (8, height, -0.5), (15, height, 6), (6.2, height, 1.5)], u)
            root = T(*pos) @ R(t * 0.3 + i)
            self.disk(root, 0.07, 0.35, EDGE)
            for side in (-1, 1):
                self.add('wing', root @ R(side * (0.7 + 0.55 * sin(t * 6 + i)), 'y') @ S(side * 0.45, 0.6, 1), [GOLD, CORAL, TEAL][i])
        if PAPER_RIVER and type(self) is PaperWorld:
            paper_river.animated(self, t)
        if PAPER_WATER and type(self) is PaperWorld:
            import escenario.naturaleza.paper_water as paper_water
            paper_water.animated(self, t)
        if type(self) is PaperWorld:
            import escenario.objetos.paper_plaza as paper_plaza
            paper_plaza.animated(self, t, opening)
        if PAPER_SKY:
            import escenario.naturaleza.paper_sky as paper_sky
            paper_sky.build(self, t, opening, eye, state)
        self.character(player, eye, walk, t, state)
        self._group = 'molino'
        from escenario.objetos.windmill import assembly as parts
        import escenario.objetos.paper_pinwheel as paper_pinwheel
        paper_pinwheel.register(self)
        from escenario.landscape import WINDMILL_BASE
        for name, model, color, props in parts(t):
            self.add(name, T(0, WINDMILL_BASE, 0) @ model, color, **props)
        import escenario.edificios.paper_museum as paper_museum
        paper_museum.doors(self, player, opening, getattr(state, 'door_leaf', None))
        return self.items

    def structures(self, opening, t):
        """Elementos que se pueden agrupar cuando termina su despliegue."""
        for scene, h in houses_in_order():
            self.house(h['x'], h['z'], h['width'], h['height'], h['color'], opening, t, scene)
        if PAPER_CASTLE:
            import escenario.edificios.paper_castle as paper_castle
            paper_castle.build(self, opening, t)
        else:
            from escenario.edificios.castle import build_village_castle
            build_village_castle(self, opening, t)
        import escenario.edificios.paper_museum as paper_museum
        paper_museum.build(self, opening, t)
        paper_river.bridge(self, opening, PAPER_RIVER)
        if PAPER_TREES:
            import escenario.naturaleza.paper_trees as paper_trees
            paper_trees.trunks(self, opening, TREES)

    def character(self, p, eye, walk, t, state=None):
        from escenario.personaje.paper_character import draw
        self._group = 'personaje'
        shade = getattr(state, 'character_shade', 0.0)
        if shade >= 0.999:
            return
        first = len(self.items)
        draw(self, p, eye, walk, t, state)
        if shade > 0:
            k = 1 - 0.92 * shade
            for item in self.items[first:]:
                item['color'] = tuple((c * k for c in item['color']))

    def door_items(self, state=None):
        "hoja de la puerta de salida de una sala (`door_leaf`), cerrada salvo en su animación."
        leaf = getattr(self, 'door_leaf', None)
        if leaf is None:
            return []
        key, angle = getattr(state, 'door_leaf', None) or ('', 0.0)
        return leaf.items(self, angle if key == 'room' else 0.0)

    def ground(self, x, z):
        from escenario.edificios.castle_layout import on_bridge, bridge_height
        if type(self) is PaperWorld and on_bridge(x, z):
            return bridge_height(z)
        if getattr(self, 'opening', 1) > 0.8:
            import escenario.edificios.paper_museum as paper_museum
            step = paper_museum.step_ground(x, z)
            if step is not None:
                return step
        if getattr(self, 'opening', 1) > 0.8 and abs(x) < 2.8 and (abs(z - 2.4) < 0.95):
            return paper_river.walk_height(x) if PAPER_RIVER else paper_river.flat_walk_height(x)
        return 0.13 + hill_rise(x, z)

    def walkable(self, x, z):
        if not (-18.5 < x < 34.5 and -7 < z < 9.7):
            return False
        if any((m.blocks(x, z) for m in self.mirrors)):
            return False
        return not movement_blocked(getattr(self, 'obstacles', VILLAGE_OBSTACLES), x, z)

    def close(self):
        for mesh in self.meshes.values():
            mesh.close()

def tour(t):
    shots = [([(40, 26, 39), (16, 18, 27), (-18, 10, 18), (-13, 7, 11)], (8, 1, 0)), ([(-13, 7, 11), (-5, 7, 15), (9, 7, 15), (17, 7, 12)], (-8, 1.6, 1.5)), ([(17, 7, 12), (20, 7, 14), (24, 7, 15), (26, 7, 15)], (14, 2.4, -1)), ([(26, 7, 15), (36, 13, 23), (45, 24, 34), (40, 26, 39)], (25.6, 1.7, 0))]
    shot = int(t // 18) % 4
    u = t % 18 / 18
    s = u * u * (3 - 2 * u)
    points, goal = shots[shot]
    following = shots[(shot + 1) % 4][1]
    return (bezier(points, u), (1 - s) * np.array(goal, np.float32) + s * np.array(following, np.float32))
