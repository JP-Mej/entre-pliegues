"""Interior explorable y viajes de ida y vuelta, sin alterar el pueblo."""
from math import sin, cos, pi
import copy
import numpy as np
from geometria.planar import Mirror
from escenario.world import PaperWorld
from geometria.math3d import translate as T, rotate as R, scale as S
from salas.room_settings import room_preset, CEILING_BOTTOM
from salas.scene_catalog import HOUSES, HOUSE_BY_SCENE, INTERIORS, nearby_house
from geometria.garden_math import garden_reset
from geometria.csg_geometry import solid_reset
from editores.solid_storage import construction
from escenario.collisions import PLAYER_RADIUS
from animaciones.book_animation import BOOK_DURATION
from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE
import animaciones.door_animation as doors
DOOR = np.array(HOUSE_BY_SCENE['mirrors'].door, np.float32)
PAPER_INTERIORS = True
MUSEUM_FIELDS = ('sample_material', 'sample_shape', 'sample_color', 'tint_index', 'rotate_sample', 'rough_override')
ROOM_MIRRORS = [Mirror('Espejo central', (0, 3.1, -7.8), (0, 0, 1), (7.2, 4.3)), Mirror('Espejo izquierdo', (-7.8, 3.1, -1.4), (1, 0, 0), (5.8, 4.3)), Mirror('Espejo derecho', (7.8, 3.1, -1.4), (-1, 0, 0), (5.8, 4.3))]

def interaction(scene, position, free=False, opening=1.0):
    if free:
        return ''
    x, y, z = position
    if scene == 'village':
        house = nearby_house(position, opening)
        if house:
            return 'Entrar: ' + house.title
    elif scene == 'castle':
        if abs(x) < 1.3 * CASTLE_SCALE and z > 6.05 * CASTLE_SCALE and (y < 0.13 * CASTLE_SCALE + 0.42):
            return 'Volver al pueblo'
    elif abs(x) < 1.3 and z > 5.3 and (y < 0.55):
        return 'Volver al pueblo'
    return ''

class MirrorRoom(PaperWorld):
    mirrors = ROOM_MIRRORS
    display_positions = ((-3, -3), (3, -3), (0, 0.5))
    wall_color = (0.075, 0.24, 0.27)
    accent_color = (0.85, 0.58, 0.23)

    def structures(self, opening, t):
        pass

    def static_build(self):
        if PAPER_INTERIORS and type(self) is MirrorRoom:
            import salas.paper_interiors as paper_interiors
            return paper_interiors.mirrors(self)
        self._group = 'recinto'
        ivory = (0.85, 0.79, 0.65)
        teal = self.wall_color
        gold = self.accent_color
        self.box((0, CEILING_BOTTOM + 0.15, 0), (16.5, 0.3, 16.5), ivory, material=1, ceiling=True)
        for z in (-7.65, -3.8, 0, 3.8, 7.65):
            self.box((0, 6.4, z), (16.1, 0.24, 0.18), (0.56, 0.37, 0.21), material=6)
        for x in (-7.65, 7.65):
            self.box((x, 6.4, 0), (0.18, 0.24, 16.1), (0.56, 0.37, 0.21), material=6)
        self.box((0, -0.18, 0), (16.5, 0.5, 16.5), (0.13, 0.22, 0.25), material=2)
        for i in range(-4, 4):
            for j in range(-4, 4):
                color = (0.76, 0.72, 0.62) if (i + j) % 2 else (0.86, 0.83, 0.73)
                self.box((i * 2 + 1, 0.075, j * 2 + 1), (1.97, 0.045, 1.97), color, material=7)
        for x in (-8.05, 8.05):
            self.box((x, 3.3, 0), (0.22, 6.6, 16.2), teal, material=1)
        self.box((0, 3.3, -8.05), (16.3, 6.6, 0.22), teal, material=1)
        for x in (-4.85, 4.85):
            self.box((x, 3.3, 8.05), (6.5, 6.6, 0.22), teal, material=1)
        self.box((0, 5.55, 8.05), (3.2, 2.1, 0.22), teal, material=1)
        self.box((0, 2.1, 8.13), (3.0, 4.1, 0.16), (0.43, 0.23, 0.13), material=6)
        for x in (-1.65, 1.65):
            self.box((x, 2.2, 7.94), (0.18, 4.4, 0.22), gold, material=7)
        self.box((0, 4.4, 7.94), (3.5, 0.22, 0.22), gold, material=7)
        self.box((0.95, 2, 7.87), (0.12, 0.12, 0.15), gold, material=4)
        for side in (-1, 1):
            for z in (-7.7, 3.2, 7.6):
                self.box((side * 7.66, 3.2, z), (0.32, 6.4, 0.32), ivory, material=2)
            self.box((side * 7.88, 0.45, 0), (0.18, 0.3, 16), gold, material=7)
            self.box((side * 7.88, 5.8, 0), (0.18, 0.12, 16), gold, material=7)
        self.box((0, 5.8, -7.88), (16, 0.12, 0.18), gold, material=7)
        for mirror in self.mirrors:
            self._group = 'marco ' + mirror.name
            base = mirror.model
            for x in (-0.525, 0.525):
                self.box_matrix(base @ T(x, 0, -0.025), (0.045, 1.12, 0.22), gold, material=7)
            for y in (-0.55, 0.55):
                self.box_matrix(base @ T(0, y, -0.025), (1.1, 0.045, 0.22), gold, material=7)
            self.box_matrix(base @ T(0, 0, -0.06), (1, 1, 0.08), (0.1, 0.18, 0.21), material=2)
        for x, z in self.display_positions:
            self._group = f'exposición {x},{z}'
            self.box((x, 0.425, z), (1.65, 0.65, 1.65), (0.1, 0.24, 0.27), material=2)
            self.box((x, 0.76, z), (1.78, 0.1, 1.78), gold, material=7)
        for x in (-5.6, 5.6):
            self._group = f'lámpara {x}'
            self.box((x, 2.35, 5), (0.12, 4.5, 0.12), gold, material=7)
        self._group = 'lámpara techo'
        self.box((0, 5.75, -5), (0.055, 1.5, 0.055), gold, material=7)
        self._group = 'recinto'
        for z in (5.5, 6.3, 7.1):
            self.box((0, 0.11, z), (0.75, 0.025, 0.08), gold, material=7)

    def objects(self, t, opening, player, eye, walk, light_preset, state=None):
        self.items = list(self.static)
        self._group = 'exposición -3,-3'
        self.add('vase', T(-3, 2, -3) @ R(t * 0.28) @ S(1.15), (0.23, 0.64, 0.66), material=7, inspect=True)
        self._group = 'exposición 3,-3'
        self.add('star', T(3, 2.15, -3) @ R(t * 0.45) @ S(1.1), (0.96, 0.78, 0.31), material=4, inspect=True)
        self._group = 'exposición 0,0.5'
        self.add('sphere', T(0, 1.95 + sin(t * 0.9) * 0.1, 0.5) @ R(t * 0.35) @ S(0.92), (0.83, 0.31, 0.21), material=7, inspect=True)
        glow = min(state.point_power / 4, 2.0) if state is not None else 2.0
        for p in [(-5.6, 4.6, 5), (5.6, 4.6, 5), (0, 5, -5)]:
            self._group = f'lámpara {p[0]}' if p[0] else 'lámpara techo'
            self.add('sphere', T(*p) @ S(0.28), (0.96, 0.77, 0.39), emit=glow, cast=False)
        if state is not None:
            self._group = 'indicador foco'
            self.add('sphere', T(4 * cos(state.lamp_angle), state.lamp_height, 4 * sin(state.lamp_angle)) @ S(0.15), state.lamp_color, emit=min(state.lamp_power / 10, 3.0), cast=False)
        self.character(player, eye, walk, t, state)
        return self.items

    def walkable(self, x, z):
        if not (-7.45 < x < 7.45 and -7.45 < z < 7.45):
            return False
        if any((m.blocks(x, z, PLAYER_RADIUS) for m in self.mirrors)):
            return False
        if any((abs(x - cx) < 0.1 + PLAYER_RADIUS and abs(z - 5) < 0.1 + PLAYER_RADIUS for cx in [-5.6, 5.6])):
            return False
        return not any((abs(x - cx) < (1.7 if cx == 3 else 1.5) and abs(z - cz) < (1.7 if cx == 3 else 1.5) for cx, cz in self.display_positions))

    def ground(self, x, z):
        return 0.13
ROOM_SCENES = ('mirrors', 'lights', 'garden', 'museum', 'castle')

def build_room(scene):
    """Construye la sala de una escena (sube sus mallas a la GPU: necesita el contexto OpenGL)."""
    if scene == 'mirrors':
        return MirrorRoom()
    if scene == 'castle':
        from escenario.edificios.castle import CastleRoom
        return CastleRoom()
    if scene == 'museum':
        from salas.museum_room import MuseumRoom
        return MuseumRoom()
    from salas.interiors import LightingRoom, GardenRoom
    return LightingRoom() if scene == 'lights' else GardenRoom()

class SceneSession:
    "Cambio en el punto medio de un fundido; conserva estado exterior y cámara."

    def __init__(self, village, solid_store=None, doors=False):
        self.village = village
        self.room = None
        self.active = village
        self.saved = None
        self.timer = 0.0
        self.pending = False
        self.events = []
        self.rooms = {}
        self.destination = None
        self.solid_store = solid_store
        self.solid_state = solid_store.load() if solid_store is not None else None
        self.museum_state = None
        self.serial = 0
        self.book_title = ''
        self.doors = doors
        self.door = None
        self.arrival = None
        self.animated = False
        self.walk = 0.0

    def room_for(self, scene):
        "Obtiene la sala de una escena y reutiliza su instancia si ya está construida."
        if scene not in self.rooms:
            self.rooms[scene] = build_room(scene)
            if scene == 'mirrors':
                self.room = self.rooms[scene]
        return self.rooms[scene]

    @property
    def busy(self):
        return bool(self.timer or self.door is not None or self.arrival is not None)

    def skip(self):
        """E o Esc durante una puerta: la termina enseguida (el libro, si sigue, empieza en el próximo cuadro)."""
        if self.door is not None:
            self.door.skip()
            return True
        return False

    def _apply_door(self, state, motion, camera, dt):
        door = self.door
        p = door.position
        motion.distance += float(np.linalg.norm((p - motion.position)[[0, 2]]))
        motion.position = p
        motion.jump_height = 0.0
        motion.jump_speed = 0.0
        velocity, self.walk = door.velocity()
        motion.velocity[:] = velocity
        state.character_shade = door.shade
        state.door_leaf = (door.key, door.angle)
        if door.camera is not None:
            eye, target = (np.asarray(v, np.float32) for v in door.camera[:2])
            if door.camera[2]:
                camera.mode = 7
                camera.eye = eye.copy()
                camera.target = target.copy()
                return
            a = 1 - np.exp(-doors.CAMERA_RATE * dt)
            camera.eye = camera.eye + (eye - camera.eye) * a
            camera.target = camera.target + (target - camera.target) * a

    def _finish_door(self, state, motion, camera):
        door = self.door
        self.door = None
        self.walk = 0.0
        motion.velocity[:] = 0
        if door.kind == 'leave':
            self.timer = BOOK_DURATION
            self.pending = True
            state.door_leaf = (door.key, 0.0)
            return
        state.character_shade = 0.0
        state.door_leaf = None
        if door.camera is not None and door.camera[2]:
            camera.select_view(1 if state.scene == 'castle' else 0)
            camera.update(10.0, state, motion.position, 0.0)

    def _arrive(self, door, state, motion, camera):
        """Prepara la puerta del otro lado (cerrada, el personaje en la oscuridad) para cuando termine el libro."""
        self.arrival = door
        self.door = door
        self._apply_door(state, motion, camera, 0.0)
        self.door = None

    def save_solids(self, state, busy=False):
        if state.scene != 'lights' or busy:
            return
        values = construction(state)
        if values == self.solid_state:
            return
        self.solid_state = values
        if self.solid_store is None:
            state.solid_save_status = 'Conservado durante esta sesión'
        elif self.solid_store.save(values):
            state.solid_save_status = 'Construcción guardada automáticamente'
        else:
            state.solid_save_status = 'No se pudo guardar en disco; se conserva en esta sesión'

    def request(self, state, motion, camera, animate=None):
        if self.busy or not interaction(state.scene, motion.position, state.free, getattr(self.active, 'opening', 1.0)):
            return False
        self.destination = nearby_house(motion.position).scene if state.scene == 'village' else 'village'
        self.serial += 1
        self.book_title = HOUSE_BY_SCENE[self.destination].title if self.destination != 'village' else 'El pueblo de papel'
        motion.velocity[:] = 0
        camera.velocity[:] = 0
        self.animated = self.doors if animate is None else animate
        if not self.animated:
            self.timer = BOOK_DURATION
            self.pending = True
            return True
        if state.scene == 'village':
            rest = 0.0
            if self.destination == 'museum':
                from escenario.door_hints import door_open_angle
                x, z = HOUSE_BY_SCENE['museum'].position
                rest = door_open_angle(motion.position, x, z)
            self.door = doors.village_leave(self.destination, motion.position, self.village.ground, rest)
        else:
            self.door = doors.room_leave(state.scene, motion.position, self.active.ground)
        self._apply_door(state, motion, camera, 0.0)
        return True

    @property
    def fade(self):
        return max(0.0, 1.0 - abs(self.timer - BOOK_DURATION / 2) / (BOOK_DURATION / 2)) if self.timer else 0.0

    @property
    def progress(self):
        return 1 - self.timer / BOOK_DURATION

    def update(self, dt, state, motion, camera):
        if self.door is not None:
            finished = self.door.update(dt)
            self._apply_door(state, motion, camera, dt)
            if finished:
                self._finish_door(state, motion, camera)
            return
        self._book(dt, state, motion, camera)
        if not self.timer and self.arrival is not None:
            self.door = self.arrival
            self.arrival = None

    def _book(self, dt, state, motion, camera):
        before = self.timer
        self.timer = max(0.0, self.timer - dt)
        if self.pending:
            if before > BOOK_DURATION / 2:
                if self.timer <= BOOK_DURATION / 2:
                    self.pending = False
                    if state.scene == 'village':
                        self.saved = (copy.deepcopy(state.__dict__), copy.deepcopy(motion.__dict__), copy.deepcopy(camera.__dict__))
                        scene = self.destination
                        self.active = self.room_for(scene)
                        state.scene = scene
                        state.side = False
                        state.free = False
                        state.auto = False
                        state.inspector = False
                        state.help = False
                        state.scenarios = False
                        state.sky = (0.055, 0.1, 0.13)
                        room_preset(state, 0)
                        state.lighting = True
                        state.shadows = True
                        state.wire = False
                        state.normals = False
                        state.flat = False
                        state.debug = 0
                        state.shading = 0
                        if scene == 'lights':
                            solid_reset(state)
                            state.ambient = 0.38
                            state.point_power = 7.0
                            state.lamp_power = 28.0
                            state.lamp_angle = 0.65
                            state.lamp_height = 5.6
                            state.room_preset = -1
                            if self.solid_state is not None:
                                for key, value in self.solid_state.items():
                                    setattr(state, key, value)
                            state.solid_save_status = ('Construcción recuperada' if self.solid_state is not None else 'Guardado automático activo') if self.solid_store is not None else 'Conservado durante esta sesión'
                        elif scene == 'garden':
                            state.ambient = 0.48
                            state.point_power = 6.0
                            state.lamp_power = 18.0
                            state.room_preset = -1
                            garden_reset(state)
                        elif scene == 'museum':
                            state.ambient = 0.3
                            state.point_power = 5.0
                            state.lamp_power = 36.0
                            state.lamp_angle = 0.9
                            state.lamp_height = 5.0
                            state.room_preset = -1
                            for key, value in (self.museum_state or {}).items():
                                setattr(state, key, value)
                        state.sun_color = (1.0, 0.87, 0.65)
                        state.sun_angle = 0.8
                        state.sun_height = 1.4
                        state.day_cycle = False
                        if scene == 'castle':
                            state.set_hour(state.hour)
                            state.lamp_power = 12.0
                            state.lamp_height = 5.3 * CASTLE_SCALE
                            state.day_cycle = self.saved[0]['day_cycle']
                        camera.mode = 0
                        camera.distance = 5.3
                        camera.yaw = 0.65
                        camera.pitch = 0.48
                        camera.side_amount = 0.0
                        motion.position = np.array([0.0, 0.13, 4.7], np.float32)
                        camera.target = np.array([0.0, 2.7, -1.5], np.float32)
                        camera.eye = np.array([0.0, 3.7, 7.3], np.float32)
                        if scene == 'castle':
                            motion.position *= CASTLE_SCALE
                            camera.mode = 1
                            camera.distance = 7.5
                            camera.yaw = 0.0
                            camera.pitch = 0.25
                            camera.target = motion.position + np.array([0.0, 1.15, 0.0], np.float32)
                            camera.eye = camera.target + np.array([0.0, sin(0.25), cos(0.25)], np.float32) * 7.5
                        if self.animated:
                            self._arrive(doors.room_come(scene, self.active.ground), state, motion, camera)
                        self.events.append('enter_' + scene)
                    else:
                        self.save_solids(state)
                        if state.scene == 'museum':
                            self.museum_state = {key: getattr(state, key) for key in MUSEUM_FIELDS}
                        castle_clock = (state.hour, state.day_cycle) if state.scene == 'castle' else None
                        left = state.scene
                        size = state.size
                        for target, snapshot in zip((state, motion, camera), self.saved):
                            target.__dict__.clear()
                            target.__dict__.update(copy.deepcopy(snapshot))
                        state.size = size
                        state.interaction = ''
                        state.scenarios = False
                        if castle_clock is not None:
                            state.set_hour(castle_clock[0])
                            state.day_cycle = castle_clock[1]
                        self.active = self.village
                        self.events.append('return_village')
                        if self.animated:
                            door = doors.village_come(left, self.village.ground)
                            if left == 'museum':
                                from escenario.door_hints import door_open_angle
                                (x, z), (ex, ez) = (HOUSE_BY_SCENE['museum'].position, door.path[1])
                                door.rest = door_open_angle((float(ex), 0.13, float(ez)), x, z)
                            self._arrive(door, state, motion, camera)
                    motion.velocity[:] = 0
                    motion.jump_speed = 0
                    motion.jump_height = 0
                    camera.velocity[:] = 0

    def close(self):
        for room in self.rooms.values():
            room.close()
