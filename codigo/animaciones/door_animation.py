"Cruzar una puerta : el personaje abre, pasa y la puerta se cierra detrás."
from math import radians
import numpy as np
from animaciones.book_animation import smooth
from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE, bridge_height
from geometria.math3d import rotate as R, translate as T
from salas.scene_catalog import HOUSE_BY_SCENE, HOUSES
HOUSE_SCENES = frozenset((h.scene for h in HOUSES))
LEAF_OPEN = radians(85)
ROOM_OPEN = radians(100)
ALIGN, OPEN, CLOSE = (0.2, 0.3, 0.25)
FACING = 0.5
STEP = 0.32
CAMERA_RATE = 5.0
ROOM_CAMERA = ((2.6, 3.3, 1.0), (0.0, 1.7, 7.4), True)
CASTLE_CAMERA = tuple(((np.array(v) * CASTLE_SCALE).tolist() for v in ((3.5, 2.6, 3.2), (0.0, 1.4, 7.2)))) + (True,)
ROOM_HINGE = T(-1.5, 0, 8.21)

class DoorWalk:
    """Recorrido por fases: posición, ángulo de la hoja, sombra del personaje y cámara en cada instante."""

    def __init__(self, kind, key, path, height, walk, start=None, opened=LEAF_OPEN, rest=0.0, camera=None, open_time=OPEN, close_time=CLOSE):
        self.kind, self.key = (kind, key)
        self.path = [np.array(p, np.float32) for p in path]
        self.height = height
        self.start = np.array(start, np.float32) if start is not None else self.path[0].copy()
        self.opened, self.rest = (opened, rest)
        self.camera = camera
        self.phases = ([('align', ALIGN)] if kind == 'leave' else []) + [('open', open_time), ('walk', walk), ('close', close_time)]
        self.duration = sum((d for _, d in self.phases))
        self.t = 0.0

    def update(self, dt):
        self.t = min(self.t + max(dt, 0.0), self.duration)
        return self.t >= self.duration

    def skip(self):
        self.t = self.duration

    @property
    def done(self):
        return self.t >= self.duration

    @property
    def progress(self):
        return self.t / self.duration

    def phase(self, t=None):
        t = self.t if t is None else t
        for name, d in self.phases[:-1]:
            if t < d:
                return (name, t / d)
            t -= d
        name, d = self.phases[-1]
        return (name, min(t / d, 1.0) if d > 0 else 1.0)

    def _xz(self, t=None):
        name, u = self.phase(t)
        a, b = self.path
        if name == 'align':
            return self.start + (a - self.start) * smooth(u)
        if name == 'walk':
            return a + (b - a) * smooth(u)
        return b if name == 'close' else a

    @property
    def position(self):
        x, z = (float(v) for v in self._xz())
        return np.array([x, self.height(x, z), z], np.float32)

    @property
    def heading(self):
        d = self.path[1] - self.path[0]
        return d / max(float(np.linalg.norm(d)), 1e-06)

    def velocity(self):
        """Velocidad en el plano (x, 0, z) y paso de las piernas (0-1). Mientras mira la puerta, sin caminar, conserva
        una velocidad mínima hacia ella para que `paper_character.advance` lo muestre de espaldas o de frente."""
        eps = 0.016666666666666666
        a, b = (self._xz(max(self.t - eps, 0.0)), self._xz())
        v = (b - a) / eps if self.t > 0 else np.zeros(2, np.float32)
        speed = float(np.linalg.norm(v))
        name, _ = self.phase()
        if speed < FACING:
            if name in ('align', 'open') and self.kind == 'leave' or name == 'walk':
                v = self.heading * FACING
        walk = min(speed / 3.8, 1.0) if name in ('align', 'walk') else 0.0
        return (np.array([v[0], 0.0, v[1]], np.float32), walk)

    @property
    def angle(self):
        """Giro de la hoja: 'leave' parte de su reposo y queda cerrada; 'come' parte cerrada y vuelve al reposo."""
        name, u = self.phase()
        if name == 'align':
            return self.rest
        if name == 'open':
            start = self.rest if self.kind == 'leave' else 0.0
            return start + (self.opened - start) * smooth(u)
        if name == 'walk':
            return self.opened
        end = 0.0 if self.kind == 'leave' else self.rest
        return self.opened + (end - self.opened) * smooth(u)

    @property
    def shade(self):
        """0 a la vista, 1 perdido en la oscuridad del hueco (no se dibuja)."""
        name, u = self.phase()
        if self.kind == 'leave':
            return smooth((u - 0.3) / 0.7) if name == 'walk' else 1.0 if name == 'close' else 0.0
        return 1.0 - smooth(u / 0.7) if name == 'walk' else 1.0 if name == 'open' else 0.0

def _house_height(hz):
    """Del suelo (.13) al escalón y al vestíbulo de la casa, cuya puerta está en z = hz."""
    return lambda x, z: 0.13 + (STEP - 0.13) * smooth((0.78 - (z - hz)) / 0.18)

def _village(scene, ground):
    """(de este lado, del otro lado, altura, paso, hoja abierta, cámara, abrir, cerrar) de cada acceso del pueblo."""
    house = HOUSE_BY_SCENE[scene]
    x, z = house.position
    door = (house.door[0], house.door[2])
    if scene in HOUSE_SCENES:
        return (door, (x, z - 0.55), _house_height(z), 0.45, LEAF_OPEN, ((x + 3.0, 2.1, z + 4.4), (x - 0.1, 1.0, z + 0.3), False), OPEN, CLOSE)
    if scene == 'museum':
        from escenario.edificios.paper_museum import CELLA_FRONT, FRONT
        return (door, (x, FRONT + CELLA_FRONT - 0.5), ground, 0.6, LEAF_OPEN, ((x + 1.6, 3.0, FRONT + 5.2), (x, 1.3, FRONT - 1.2), False), 0.25, 0.2)
    return (door, (x, z - 1.2), lambda px, pz: bridge_height(pz), 0.6, 0.0, ((x + 3.4, 4.6, z + 7.8), (x, 1.9, z - 0.2), False), 0.1, 0.25)

def village_leave(scene, start, ground, rest=0.0):
    door, inside, height, walk, opened, camera, open_time, close_time = _village(scene, ground)
    return DoorWalk('leave', scene, (door, inside), height, walk, start=(start[0], start[2]), opened=opened, rest=rest, camera=camera, open_time=open_time, close_time=close_time)

def village_come(scene, ground, rest=0.0):
    door, inside, height, walk, opened, camera, open_time, close_time = _village(scene, ground)
    out = (door[0], door[1] - 0.1)
    return DoorWalk('come', scene, (inside, out), height, walk, opened=opened, rest=rest, camera=camera, open_time=open_time, close_time=close_time)

def room_leave(scene, start, ground):
    if scene == 'castle':
        k = CASTLE_SCALE
        return DoorWalk('leave', 'room', ((0.0, 6.4 * k), (0.0, 7.75 * k)), ground, 0.65, start=(start[0], start[2]), opened=0.0, camera=CASTLE_CAMERA, open_time=0.1, close_time=0.25)
    return DoorWalk('leave', 'room', ((0.0, 6.0), (0.0, 8.7)), ground, 0.55, start=(start[0], start[2]), opened=ROOM_OPEN, camera=ROOM_CAMERA, close_time=0.2)

def room_come(scene, ground):
    if scene == 'castle':
        k = CASTLE_SCALE
        return DoorWalk('come', 'room', ((0.0, 7.4 * k), (0.0, 6.0 * k)), ground, 0.7, opened=0.0, camera=CASTLE_CAMERA, open_time=0.1, close_time=0.15)
    return DoorWalk('come', 'room', ((0.0, 7.7), (0.0, 5.0)), ground, 0.65, opened=ROOM_OPEN, camera=ROOM_CAMERA)

class Leaf:
    """Hoja de puerta: piezas (malla registrada, color, props) en el sistema de la bisagra `hinge`, que gira
    `sign`·ángulo alrededor de su eje y (+1: +x hacia -z)."""

    def __init__(self, parts, hinge, sign=1.0, group='recinto'):
        self.parts, self.hinge, self.sign, self.group = (parts, np.asarray(hinge, np.float32), sign, group)
        self._closed = None

    def items(self, world, angle=0.0, hinge=None):
        """Ítems de la hoja. Cerrada en su bisagra de siempre: los mismos ítems armados una vez."""
        if not angle and hinge is None:
            if self._closed is None:
                self._closed = _items(world, self.parts, self.hinge, self.group)
            return self._closed
        base = self.hinge if hinge is None else hinge
        return _items(world, self.parts, base @ R(self.sign * angle), self.group)

def _items(world, parts, model, group):
    """Ítems como los de `world.add` (con su clasificación de cantos), sin dejarlos en `world.items`."""
    saved, saved_group = (world.items, world._group)
    world.items, world._group = ([], group)
    try:
        for name, color, props in parts:
            world.add(name, model, color, **props)
        return world.items
    finally:
        world.items, world._group = (saved, saved_group)
