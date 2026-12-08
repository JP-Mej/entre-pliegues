"Coordina la ventana, los eventos, la actualización y el dibujo del juego."
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
import argparse
import json
from pathlib import Path
from math import sin, cos, atan2, asin, exp, pi
from dataclasses import dataclass
import numpy as np
import pygame
import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL.GL import *
from renderizado.renderer import Renderer
from geometria.math3d import normalize, look_at, perspective, ortho
from escenario.world import PaperWorld, tour
from interfaz.hud import HUD
from renderizado.materials import COLORS
import renderizado.texture_quality as texture_quality
from aplicacion.runtime_paths import output_directory
from interfaz.ui_actions import apply_action
from salas.scenes import SceneSession, interaction, DOOR, ROOM_SCENES
from aplicacion.windowing import work_area, initial_size, enable_dpi_awareness
from salas.room_settings import room_preset, room_parameter, CEILING_BOTTOM
from salas.scene_catalog import HOUSES, HOUSE_BY_SCENE, INTERIORS, TOOL_ROOMS
from geometria.garden_math import advance_garden, garden_parameter
from geometria.csg_geometry import solid_parameter
from editores.solid_editor import SolidEditor
from editores.garden_editor import GardenEditor
from pruebas.garden_editor_qa import GardenEditorQA
from interfaz.view_layout import garden_frame
from pruebas.collision_qa import CollisionQA
from pruebas.solid_editor_qa import EditorQA
from editores.solid_storage import SolidStorage
from pruebas.context_qa import ContextQA
from animaciones.book_animation import BOOK_DURATION
from pruebas.book_qa import BookQA
from pruebas.door_qa import DoorQA
from pruebas.castle_qa import CastleQA
from aplicacion.recursos import recurso

def init(args):
    "Crea la ventana y el contexto OpenGL con doble búfer y prueba de profundidad."
    ui_scale = 1.0 if args.dpi_unaware else enable_dpi_awareness()
    pygame.init()
    for attr, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3), (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE), (pygame.GL_DEPTH_SIZE, 24), (pygame.GL_MULTISAMPLEBUFFERS, 1), (pygame.GL_MULTISAMPLESAMPLES, 4)):
        pygame.display.gl_set_attribute(attr, value)
    # Tamaño de ventana y posición inicial en el escritorio.
    area = work_area(pygame.display.get_desktop_sizes()[0])
    size = initial_size(area[2:], args.width, args.height)
    os.environ['SDL_VIDEO_WINDOW_POS'] = f'{area[0] + (area[2] - size[0]) // 2},{area[1] + 24}'
    try: pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE, vsync=int(args.vsync))
    except pygame.error:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
        pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
    pygame.display.set_icon(pygame.image.load(str(recurso('assets', 'entre_pliegues.png'))))
    pygame.display.set_caption('Entre Pliegues — Mundo de papel | Python + OpenGL')
    reshape(*size)
    info = {k: glGetString(v).decode() for k, v in (('version', GL_VERSION), ('gpu', GL_RENDERER))}
    info['msaa_samples'] = int(glGetIntegerv(GL_SAMPLES))
    print(json.dumps(info))
    return ui_scale, area, size, info

def reshape(width, height):
    "Ajusta el área de dibujo al tamaño de la ventana."
    width = max(1, width)
    height = max(1, height)
    glViewport(0, 0, width, height)
    return width, height


def teclado(keys):
    "Convierte las teclas mantenidas en ejes de movimiento horizontal y vertical."
    return (int(keys[pygame.K_d]) - int(keys[pygame.K_a]),
            int(keys[pygame.K_w]) - int(keys[pygame.K_s]),
            int(keys[pygame.K_e]) - int(keys[pygame.K_q]))


def animar(t, dt, avanzar_tiempo=True):
    "Actualiza el tiempo de las animaciones según los segundos transcurridos."
    return t + dt if avanzar_tiempo else t


def display(renderer, objects, view, projection, eye, size, state, t, mirrors):
    "Dibuja la escena con las matrices de cámara y proyección actuales."
    renderer.render(objects, view, projection, eye, size, state, t, mirrors)



@dataclass
class State:
    scene: str = 'village'
    scenarios: bool = False
    options: bool = False
    ui_zone: str = 'village'
    interaction: str = ''
    locate_scene: str = 'mirrors'
    solid_a: int = 0
    solid_b: int = 1
    solid_operation: int = 2
    solid_x: float = 0.65
    solid_y: float = 0.15
    solid_z: float = 0.55
    solid_scale: float = 1.0
    solid_angle: float = 0.0
    solid_quality: int = 52
    solid_operands: bool = True
    solid_preview: bool = False
    solid_wire: bool = False
    solid_spin: bool = False
    solid_vertices: int = 0
    solid_triangles: int = 0
    solid_volume: float = 0.0
    solid_closed: bool = True
    solid_empty: bool = False
    solid_build_ms: float = 0.0
    solid_ax: float = 0.0
    solid_ay: float = 0.0
    solid_az: float = 0.0
    solid_arx: float = 0.0
    solid_ary: float = 0.0
    solid_arz: float = 0.0
    solid_asx: float = 1.0
    solid_asy: float = 1.0
    solid_asz: float = 1.0
    solid_ry: float = 0.0
    solid_rz: float = 0.0
    solid_sx: float = 1.0
    solid_sy: float = 1.0
    solid_sz: float = 1.0
    solid_edit: bool = False
    solid_selected: str = 'b'
    solid_tool: str = 'move'
    solid_dragging: bool = False
    solid_snap: bool = False
    solid_save_status: str = ''
    garden_t: float = 0.35
    garden_phase: float = 0.2
    garden_speed: float = 0.08
    garden_lift: float = 4.3
    garden_spread: float = 5.0
    petal_open: float = 1.0
    garden_auto: bool = True
    garden_guides: bool = True
    garden_construction: bool = False
    garden_p1: tuple | None = None
    garden_p2: tuple | None = None
    garden_selected: int = 1
    wire: bool = False
    normals: bool = False
    lighting: bool = True
    shadows: bool = True
    soft_shadows: bool = True
    flat: bool = False
    help: bool = False
    free: bool = False
    auto: bool = False
    side: bool = False
    paused: bool = False
    preset: int = 0
    sun_angle: float = 0.8
    sun_height: float = 0.85
    sky: tuple = (0.77, 0.85, 0.84)
    sun_color: tuple = (1.0, 0.91, 0.73)
    ambient: float = 0.24
    sun_power: float = 1.2
    point_power: float = 0.4
    message: str = ''
    shading: int = 0
    debug: int = 0
    textures: bool = True
    bump: bool = True
    reflections: bool = True
    mirrors: bool = True
    rough_override: float = -1.0
    ao: bool = True
    exposure: float = 1.18
    paper_edges: bool = True
    lamp_angle: float = -0.4
    lamp_power: float = 18.0
    lamp_height: float = 5.6
    room_preset: int = 0
    lamp_color: tuple = (1.0, 0.83, 0.6)
    sample_material: int = 4
    sample_shape: int = 0
    sample_color: tuple = (0.92, 0.94, 0.97)
    rotate_sample: bool = True
    inspector: bool = False
    hour: float = 11.0
    day_cycle: bool = False
    tint_index: int = 0
    lamp_color_index: int = 0
    low_textures: bool = False
    miniature: bool = True
    dof: bool = True

    def set_hour(self, hour):
        self.hour = hour % 24
        keys = [(0, 2), (5, 2), (7, 1), (10, 0), (16, 0), (19, 1), (21, 2), (24, 2)]
        palettes = [((0.77, 0.85, 0.84), (1.0, 0.91, 0.73), 0.25, 1.35, 0.45), ((0.32, 0.38, 0.46), (1.0, 0.49, 0.23), 0.12, 0.95, 2.2), ((0.025, 0.045, 0.095), (0.35, 0.46, 0.9), 0.045, 0.16, 5.8)]
        for (a, ia), (b, ib) in zip(keys[:-1], keys[1:]):
            if a <= self.hour <= b:
                u = (self.hour - a) / (b - a)
                u = u * u * (3 - 2 * u)
                va, vb = (palettes[ia], palettes[ib])
                self.sky = tuple((1 - u) * np.array(va[0]) + u * np.array(vb[0]))
                self.sun_color = tuple((1 - u) * np.array(va[1]) + u * np.array(vb[1]))
                self.ambient = (1 - u) * va[2] + u * vb[2]
                self.sun_power = (1 - u) * va[3] + u * vb[3]
                self.point_power = (1 - u) * va[4] + u * vb[4]
                self.preset = ia if u < 0.5 else ib
                break
        self.sun_angle = (self.hour - 6) / 12 * pi - 0.8
        self.sun_height = 0.22 + 1.08 * abs(sin((self.hour - 6) / 12 * pi))

    def light(self, i):
        self.day_cycle = False
        if self.scene in INTERIORS and self.scene != 'castle':
            room_preset(self, i)
            return
        self.set_hour([11.0, 18.5, 0.0][i])

class Motion:
    """Movimiento independiente de FPS, velocidad amortiguada y colisión por ejes."""

    def __init__(self):
        from escenario.village_layout import START
        self.position = np.array(START, np.float32)
        self.velocity = np.zeros(3, np.float32)
        self.jump_speed = 0.0
        self.jump_height = 0.0
        self.distance = 0.0

    def update(self, dt, axes, camera_forward, world, running=False, jump=False):
        forward = np.array(camera_forward, np.float32)
        forward[1] = 0
        forward = normalize(forward)
        right = normalize(np.cross(forward, (0, 1, 0)))
        desired = forward * axes[1] + right * axes[0]
        if np.linalg.norm(desired) > 0:
            desired = normalize(desired) * (6.5 if running else 3.8)
        self.velocity += (desired - self.velocity) * (1 - exp(-12 * dt))
        old = self.position.copy()
        steps = max(1, int(np.ceil(np.linalg.norm(self.velocity[[0, 2]]) * dt / 0.08)))
        for _ in range(steps):
            for axis in (0, 2):
                p = self.position.copy()
                p[axis] += self.velocity[axis] * dt / steps
                allowed = world.walkable(p[0], p[2])
                if allowed and hasattr(world, 'can_step'):
                    allowed = world.can_step(p[0], p[2], self.position[1] - self.jump_height)
                if allowed:
                    self.position[axis] = p[axis]
                    if hasattr(world, 'can_step'):
                        self.position[1] = world.ground(p[0], p[2]) + self.jump_height
                    continue
                self.velocity[axis] = 0
                continue
            continue
        self.distance += np.linalg.norm((self.position - old)[[0, 2]])
        if jump and self.jump_height <= 0.001:
            self.jump_speed = 4.2
        self.jump_speed -= 12 * dt
        self.jump_height = max(0.0, self.jump_height + self.jump_speed * dt)
        if self.jump_height == 0:
            self.jump_speed = 0.0
        self.position[1] = world.ground(self.position[0], self.position[2]) + self.jump_height
        return min(float(np.linalg.norm(self.velocity)) / 3.8, 1.0)

def _village_views():
    from escenario.village_layout import MUSEUM, PLAZA
    mx, mz = (MUSEUM['x'], MUSEUM['front_z'])
    px, pz = PLAZA
    return {3: ((21.0, 8.2, 12.5), (14.0, 4.4, -3.6)), 4: ((mx, 3.6, mz + 9.1), (mx, 2.1, mz - 1.2)), 5: ((mx - 5.2, 3.8, mz + 6.2), (mx + 0.3, 1.9, mz - 1.9)), 6: ((px + 4.5, 4.5, pz + 7.0), (px, 1.0, pz - 1.0)), 7: ((-5, 4, 3), (-7, 1.5, -4))}
VILLAGE_VIEWS = _village_views()

class Camera:

    def __init__(self):
        self.eye = np.array([25.0, 18.0, 29.0], np.float32)
        self.target = np.array([0.0, 1.0, 0.0], np.float32)
        self.yaw = 0.35
        self.pitch = 0.34
        self.distance = 15.0
        self.mode = 0
        self.fly_yaw = -2.25
        self.fly_pitch = -0.3
        self.velocity = np.zeros(3, np.float32)
        self.fly_speed = 6.0
        self.side_amount = 0.0
        self.preset_yaw = 0.0
        self.preset_pitch = 0.0
        self.preset_zoom = 1.0
        self.editor_yaw = 0.35
        self.editor_pitch = 0.34
        self.editor_distance = 8.5
        self.editor_target = np.array([0.0, 2.35, 0.2])

    def select_view(self, mode):
        self.mode = mode
        self.preset_yaw = 0.0
        self.preset_pitch = 0.0
        self.preset_zoom = 1.0

    def enter_free(self):
        d = normalize(self.target - self.eye)
        self.fly_yaw = atan2(d[2], d[0])
        self.fly_pitch = asin(d[1])
        self.velocity[:] = 0

    def forward(self):
        return np.array([cos(self.fly_pitch) * cos(self.fly_yaw), sin(self.fly_pitch), cos(self.fly_pitch) * sin(self.fly_yaw)], np.float32)

    def update(self, dt, state, player, t, axes=(0, 0, 0), fast=False):
        a = 1 - exp(-7 * dt)
        self.side_amount += (float(state.side) - self.side_amount) * a
        indoors = state.scene in INTERIORS and state.scene != 'castle'
        if state.scene == 'castle' and (not state.free):
            if self.mode == 1:
                from escenario.edificios.castle_layout import camera_eye, SCALE as CASTLE_SCALE
                goal = player + np.array([0, 1.15, 0])
                desired = goal + np.array([sin(self.yaw) * cos(self.pitch), sin(self.pitch), cos(self.yaw) * cos(self.pitch)]) * self.distance
                desired = camera_eye(desired / CASTLE_SCALE, goal / CASTLE_SCALE) * CASTLE_SCALE
            else:
                from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE
                goal = np.array([0.0, 1.9, -0.7]) * CASTLE_SCALE
                desired = goal + rotate_camera_offset(np.array([21.0, 18.0, 28.0]) * CASTLE_SCALE, self.preset_yaw, self.preset_pitch, self.preset_zoom)
            self.eye += (desired - self.eye) * a
            self.target += (goal - self.target) * a
        elif state.scene == 'lights' and state.solid_edit:
            target = self.editor_target
            yaw = self.editor_yaw
            pitch = self.editor_pitch
            desired = target + np.array([sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)]) * self.editor_distance
            self.eye += (desired - self.eye) * a
            self.target += (target - self.target) * a
        elif indoors and state.auto:
            dest = np.array([5 * sin(t * 0.17), 4, 5 * cos(t * 0.17)])
            self.eye += (dest - self.eye) * a
            self.target += (np.array([0, 1.8, -2]) - self.target) * a
        elif indoors and (not state.free) and (self.mode in (0, 3, 4, 5, 6, 7)):
            dest, goal = {0: ([0, 3.7, 7.3], [0, 2.7, -1.5]), 3: ([-5, 3.4, 4], [0, 2, -7.8]), 4: ([4, 3, 4], [0, 1.8, 0.5]), 5: ([3, 2.8, 3], [0, 1.8, 0.5]), 6: ([0, 3.3, 3.7], [0, 2.8, -7.8]), 7: ([0, 3, 3], [0, 2, 7.9])}[self.mode]
            if self.mode == 6 and state.scene != 'mirrors':
                dest, goal = ([5, 4.4, 5], [0, 1.6, -2]) if state.scene == 'lights' else ([0, 4.4, 6], [0, 3, -2])
            if state.scene == 'garden' and self.mode == 3:
                dest, goal = ([-5, 4.3, 5], [0, 3, -2])
            if state.scene == 'garden' and self.mode == 4:
                dest, goal = ([4, 3.7, 3], [3, 2.3, -3])
            if state.scene == 'garden' and self.mode in (0, 6):
                dest, goal = ([0, 3.65, 7.25], [0, 2.8, -2.4])
            if state.scene == 'museum' and self.mode == 0:
                dest, goal = ([-2.4, 6.0, 7.2], [0.5, 1.7, -2.8])
            if state.scene == 'museum' and self.mode == 5:
                dest, goal = ([2.6, 2.9, 4.0], [0, 1.9, 0])
            offset = np.array(dest) - goal
            offset = rotate_camera_offset(offset, self.preset_yaw, self.preset_pitch, self.preset_zoom)
            self.eye += (np.array(goal) + offset - self.eye) * a
            self.target += (np.array(goal) - self.target) * a
        elif state.auto:
            dest, target = tour(t)
            self.eye += (dest - self.eye) * a
            self.target += (target - self.target) * a
        elif state.free:
            f = self.forward()
            right = normalize(np.cross(f, (0, 1, 0)))
            wanted = f * axes[1] + right * axes[0] + np.array([0, axes[2], 0])
            if np.linalg.norm(wanted) > 0:
                wanted = normalize(wanted) * self.fly_speed * (2.2 if fast else 1.0)
            self.velocity += (wanted - self.velocity) * (1 - exp(-9 * dt))
            self.eye += self.velocity * dt
            lower, upper = [-32, 0.35, -20], [43, 30, 40]
            if state.scene == 'castle':
                from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE
                # Incluye las alas y el pasillo trasero del castillo escalado.
                from escenario.edificios.castle_wing_layout import CORRIDOR_BACK
                lower = np.minimum(lower, [-16 * CASTLE_SCALE, 0.35, (CORRIDOR_BACK - 1.2) * CASTLE_SCALE])
                upper = np.maximum(upper, [16 * CASTLE_SCALE, 30, 9 * CASTLE_SCALE])
            self.eye = np.clip(self.eye, lower, upper)
            self.target = self.eye + f
        elif self.mode == 0:
            desired = np.array([8 + sin(self.yaw) * self.distance * 2.7, 22.0, cos(self.yaw) * self.distance * 2.7], np.float32)
            self.eye += (desired - self.eye) * a
            self.target += (np.array([8, 1, 0]) - self.target) * a
        elif self.mode in (3, 4, 5, 6, 7):
            origin, goal = (np.array(v, np.float32) for v in VILLAGE_VIEWS[self.mode])
            if self.mode == 7:
                house = HOUSE_BY_SCENE[state.locate_scene]
                x, z = house.position
                origin = np.array([x + 2, 4, z + 7], np.float32)
                goal = np.array([x, 1.5, z], np.float32)
            offset = origin - goal
            radius = float(np.linalg.norm(offset)) * self.preset_zoom
            yaw = atan2(offset[0], offset[2]) + self.preset_yaw
            pitch = np.clip(asin(offset[1] / np.linalg.norm(offset)) + self.preset_pitch, 0.08, 1.3)
            desired = goal + np.array([sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)]) * radius
            self.eye += (desired - self.eye) * a
            self.target += (goal - self.target) * a
        else:
            yaw = self.yaw * (1 - self.side_amount)
            pitch = self.pitch * (1 - self.side_amount) + 0.12 * self.side_amount
            target = player + np.array([0, 1, 0])
            desired = target + np.array([sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)]) * self.distance
            self.eye += (desired - self.eye) * a
            self.target += (target - self.target) * a
        if indoors:
            self.eye = np.clip(self.eye, [-7.35, 0.5, -7.35], [7.35, CEILING_BOTTOM - 0.45, 7.35])
        aspect = state.size[0] / max(state.size[1], 1)
        persp = perspective(48, aspect, 0.1, 150)
        half = self.distance * 0.445
        parallel = ortho(-half * aspect, half * aspect, -half, half, 0.1, 150)
        projection = persp * (1 - self.side_amount) + parallel * self.side_amount
        if state.scene == 'garden' and (not state.free) and (not state.auto) and (self.mode in (0, 3, 6)) and (not state.side):
            projection = garden_frame(state, self.eye, self.target)
        return (look_at(self.eye, self.target), projection)

def rotate_camera_offset(offset, yaw, pitch, zoom):
    radius = float(np.linalg.norm(offset)) * zoom
    angle = atan2(offset[0], offset[2]) + yaw
    elevation = np.clip(asin(offset[1] / np.linalg.norm(offset)) + pitch, 0.08, 1.3)
    return np.array([sin(angle) * cos(elevation), sin(elevation), cos(angle) * cos(elevation)]) * radius

def screenshot(path, size):
    from PIL import Image
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    data = glReadPixels(0, 0, *size, GL_RGB, GL_UNSIGNED_BYTE)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes('RGB', size, data).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(path)
    print('Captura:', path.resolve())

class LoadingScreen:
    "texto de progreso mientras se construyen el pueblo y las salas, antes del primer cuadro."
    PAPER = (252, 247, 230)
    INK = (49, 57, 59)
    MUTED = (101, 108, 106)
    TEAL = (37, 125, 125)
    TRACK = (226, 219, 198)

    def __init__(self, renderer, size, ui_scale=1.0, total=1):
        self.renderer = renderer
        self.size = tuple(size)
        self.k = max(1.0, ui_scale)
        self.total = total
        self.step = 0
        font = Path('C:/Windows/Fonts/segoeui.ttf')
        font = str(font) if font.exists() else None
        self.font_path = font
        self.title_font = pygame.font.Font(font, round(28 * self.k))
        self.font = pygame.font.Font(font, round(16 * self.k))
        self.cover = self._cover()

    def _cover(self):
        """Portada (assets/portada_carga.jpg) escalada para cubrir la ventana, recortada al centro; None si falta."""
        import sys
        path = recurso('assets', 'portada_carga.jpg')
        try: image = pygame.image.load(str(path)).convert()
        except (pygame.error, FileNotFoundError):
            return
        w, h = self.size
        iw, ih = image.get_size()
        scale = max(w / iw, h / ih)
        image = pygame.transform.smoothscale(image, (max(w, round(iw * scale)), max(h, round(ih * scale))))
        return image.subsurface(pygame.Rect((image.get_width() - w) // 2, (image.get_height() - h) // 2, w, h)).copy()

    def show(self, text):
        """Dibuja la pantalla con el paso actual y la presenta; luego avanza un paso."""
        pygame.event.pump()
        w, h = self.size
        k = self.k
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        s.fill((*self.PAPER, 255))
        if self.cover is not None:
            s.blit(self.cover, (0, 0))
            line = self.font.render(text, True, (255, 255, 255))
            s.blit(line, line.get_rect(center=(w // 2, h - round(82 * k))))
            bar = pygame.Rect(0, 0, round(280 * k), max(3, round(6 * k)))
            bar.center = (w // 2, h - round(56 * k))
            veil = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(veil, (255, 255, 255, 90), bar, border_radius=bar.height // 2)
            s.blit(veil, (0, 0))
            done = bar.copy()
            done.width = max(bar.height, round(bar.width * self.step / max(self.total, 1)))
            pygame.draw.rect(s, (*self.PAPER, 255), done, border_radius=bar.height // 2)
        else:
            title = self.title_font.render('ENTRE PLIEGUES', True, self.INK)
            line = self.font.render(text, True, self.MUTED)
            s.blit(title, title.get_rect(center=(w // 2, h // 2 - round(36 * k))))
            s.blit(line, line.get_rect(center=(w // 2, h // 2 + round(6 * k))))
            bar = pygame.Rect(0, 0, round(280 * k), max(3, round(6 * k)))
            bar.center = (w // 2, h // 2 + round(36 * k))
            pygame.draw.rect(s, (*self.TRACK, 255), bar, border_radius=bar.height // 2)
            done = bar.copy()
            done.width = max(bar.height, round(bar.width * self.step / max(self.total, 1)))
            pygame.draw.rect(s, (*self.TEAL, 255), done, border_radius=bar.height // 2)
        glViewport(0, 0, w, h)
        glClearColor(*(c / 255 for c in self.PAPER), 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.renderer.overlay(s, True)
        pygame.display.flip()
        self.step += 1

    def wait_start(self):
        """Tras la carga: la portada con un botón «Comenzar». Sigue con clic en el botón, Enter, Espacio o E."""
        w, h = self.size
        k = self.k
        clock = pygame.time.Clock()
        button = pygame.Rect(0, 0, round(230 * k), round(54 * k))
        button.center = (w // 2, h - round(110 * k))
        label_font = pygame.font.Font(self.font_path, round(22 * k))
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_e):
                    pygame.event.clear()
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and button.collidepoint(event.pos):
                    pygame.event.clear()
                    return
            hover = button.collidepoint(pygame.mouse.get_pos())
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            s.blit(self.cover, (0, 0))
            pygame.draw.rect(s, (*(self.TEAL if hover else self.PAPER), 255), button, border_radius=button.height // 2)
            label = label_font.render('Comenzar', True, self.PAPER if hover else self.INK)
            s.blit(label, label.get_rect(center=button.center))
            hint = self.font.render('Enter o clic para empezar', True, (255, 255, 255))
            s.blit(hint, hint.get_rect(center=(w // 2, button.bottom + round(24 * k))))
            glViewport(0, 0, w, h)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            self.renderer.overlay(s, True)
            pygame.display.flip()
            clock.tick(60)

def preload(renderer, session, loading):
    "Prepara las salas y la geometría del libro para evitar pausas durante las transiciones."
    precompute = renderer.book.precompute if hasattr(renderer.book, 'precompute') else None
    if precompute is not None:
        loading.show('Preparando el pueblo…')
        precompute('village', session.village)
    for scene in ROOM_SCENES:
        loading.show(f'Preparando: {HOUSE_BY_SCENE[scene].title}…')
        room = session.room_for(scene)
        if precompute is not None:
            precompute(scene, room, session.village)

def run(args):
    # 1. Inicialización; el resto prepara el mundo, las salas y la interfaz.
    ui_scale, area, size, info = init(args)
    automated = args.frames or args.screenshot or any((getattr(args, k, False) for k in vars(args) if k.startswith('exercise')))
    storage = None if args.no_save or automated else SolidStorage()
    texture_quality.configure(args.low_textures)
    renderer = Renderer()
    prebuild = not args.screenshot
    loading = LoadingScreen(renderer, size, ui_scale, 1 + (len(ROOM_SCENES) + hasattr(renderer.book, 'precompute') if prebuild else 0))
    loading.show('Construyendo el pueblo…')
    world = PaperWorld()
    session = SceneSession(world, storage, doors=True)
    if prebuild:
        preload(renderer, session, loading)
    if prebuild and (not automated) and (loading.cover is not None):
        loading.wait_start()
    hud = HUD()
    hud.ui_scale = ui_scale
    state = State()
    state.light(args.light)
    state.size = size
    editor = SolidEditor()
    hud.solid_editor = editor
    garden_editor = GardenEditor()
    hud.garden_editor = garden_editor
    state.wire = args.wire
    state.normals = args.normals
    state.auto = args.tour
    state.side = args.side
    state.help = args.show_help
    state.lighting = not args.unlit
    state.shadows = not args.no_shadows
    state.soft_shadows = not args.hard_shadows
    camera = Camera()
    motion = Motion()
    camera.mode = args.view
    state.inspector = args.controls
    state.sample_material = args.material
    state.sample_color = COLORS[args.material]
    state.shading = args.shading
    state.debug = args.debug
    state.textures = not args.no_textures
    state.bump = not args.no_bump
    state.reflections = not args.no_reflections
    state.mirrors = not args.no_mirrors
    state.low_textures = args.low_textures
    state.miniature = not args.no_miniature
    state.dof = not args.no_dof
    state.paper_edges = not args.no_paper_edges
    state.ao = not args.no_ao
    if args.hour is not None:
        state.set_hour(args.hour)
    state.day_cycle = args.day_cycle
    if args.side:
        camera.mode = 1
        camera.side_amount = 1
    if args.screenshot:
        if args.view == 0:
            camera.eye = np.array([40, 26, 39], np.float32)
            camera.target = np.array([8, 1, 0], np.float32)
        elif args.view in VILLAGE_VIEWS:
            camera.eye, camera.target = (np.array(v, np.float32) for v in VILLAGE_VIEWS[args.view])
        else:
            camera.target = motion.position + np.array([0, 1, 0], np.float32)
            camera.eye = camera.target + np.array([sin(camera.yaw) * cos(camera.pitch), sin(camera.pitch), cos(camera.yaw) * cos(camera.pitch)], np.float32) * camera.distance
    hud.tab = args.ui_tab
    if args.windmill_view:
        from escenario.objetos.windmill import X as WX, Z as WZ
        from escenario.landscape import WINDMILL_BASE
        camera.target = np.array([WX, WINDMILL_BASE + 2.0, WZ], np.float32)
        camera.eye = camera.target + np.array({'front': [1.7, 1.1, 5.2], 'side': [4.9, 1.1, 1.3], 'back': [-2.3, 1.0, -5.0]}[args.windmill_view], np.float32)
    if args.look:
        camera.eye = np.array(args.look[:3], np.float32)
        camera.target = np.array(args.look[3:], np.float32)
    if args.lantern_view:
        from escenario.collisions import LAMPS
        x, y, z = LAMPS[args.lantern_index]
        camera.eye = np.array([x + 2.4, y + 2.6, z + 3.0] if args.lantern_view == 'top' else [x + 2.8, y + 0.6, z + 3.2], np.float32)
        camera.target = np.array([x, y - 0.2, z], np.float32)
    if args.character_view:
        motion.position = np.array([4.6, 0.13, 4.4], np.float32)
        angle = {'front': 0.0, 'back': pi, 'edge': pi / 2}[args.character_view]
        camera.eye = motion.position + np.array([4 * sin(angle), 1.7, 4 * cos(angle)], np.float32)
        camera.target = motion.position + np.array([0, 1.2, 0], np.float32)
    if args.map_detail:
        camera.eye = np.array([14.0, 17.0, 12.0] if args.map_detail == 'path' else [4.0, 15.0, 13.0], np.float32)
        camera.target = np.array([14.0, 0.0, 2.0] if args.map_detail == 'path' else [0.0, 0.0, 7.0], np.float32)
    if args.door_view == 'village':
        camera.eye = np.array([-8.0, 6.6, 12.6], np.float32)
        camera.target = np.array([-8.0, 1.2, 0.8], np.float32)
    elif args.door_view:
        house = HOUSE_BY_SCENE[args.door_view]
        x, z = house.position
        motion.position = np.asarray(house.door, np.float32)
        camera.eye = np.array([x + 2.6, 3.5, z + 6.5], np.float32)
        camera.target = np.array([x, 1.1, z + 0.5], np.float32)
        if house.scene == 'castle':
            camera.eye = np.array([x + 4.8, 6.8, z + 9.0], np.float32)
            camera.target = np.array([x, 2.8, z - 0.4], np.float32)
        if house.scene == 'museum':
            camera.eye = np.array([x + 3.4, 3.6, z + 9.0], np.float32)
            camera.target = np.array([x, 2.1, z + 0.1], np.float32)
    if args.exercise_character:
        motion.position = np.array([-9.0, 0.13, 6.5], np.float32)
        camera.mode = 1
        camera.yaw = 0.0
        camera.pitch = 0.18
        camera.distance = 5.0
        camera.eye = motion.position + np.array([0.0, 2.0, 5.0])
        camera.target = motion.position + np.array([0, 1.2, 0])
    clock = pygame.time.Clock()
    running = True
    t = args.time
    elapsed = 0.0
    frame = 0
    errors = []
    times = []
    ui_failures = []
    ui_steps = []
    ui_capture = None
    opening = 1.0
    walk = 0.0
    message_timer = 0.0
    capture = False
    dragging = False
    if args.scene in INTERIORS:
        motion.position = np.array(HOUSE_BY_SCENE[args.scene].door, np.float32)
        session.request(state, motion, camera, animate=False)
        session.update(BOOK_DURATION, state, motion, camera)
        camera.select_view(args.view)
        if args.room_preset is not None:
            room_preset(state, args.room_preset)
        for field in ('ambient', 'point_power', 'lamp_power', 'lamp_height', 'lamp_angle', 'exposure'):
            if getattr(args, field) is not None:
                room_parameter(state, field, getattr(args, field))
        state.inspector = args.controls or args.exercise_ui
        if args.scene == 'lights':
            for field in ('solid_a', 'solid_b', 'solid_operation', 'solid_x', 'solid_y', 'solid_z', 'solid_scale', 'solid_angle', 'solid_quality'):
                if getattr(args, field) is not None:
                    solid_parameter(state, field, getattr(args, field))
            state.solid_wire = args.solid_wire
            state.solid_preview = args.solid_preview
        state.shadows = not args.no_shadows
        state.lighting = not args.unlit
        state.shading = args.shading
        state.debug = args.debug
        state.wire = args.wire
        state.normals = args.normals
        if args.scene == 'garden':
            for field in ('garden_t', 'garden_lift', 'garden_spread', 'petal_open'):
                if getattr(args, field) is not None:
                    garden_parameter(state, field, getattr(args, field))
            if args.construction:
                state.garden_construction = True
        if args.view in (3, 4, 5, 6, 7) or args.scene == 'museum':
            camera.update(10.0, state, motion.position, t)
        if args.look:
            camera.eye = np.array(args.look[:3], np.float32)
            camera.target = np.array(args.look[3:], np.float32)
    if args.scene == 'castle' and args.castle_view:
        poses = {'patio': ([3.9, 3.2, 6.9], [0, 1.6, 0.2], [0, 0.13, 4.7]), 'hall': ([0.0, 3.0, 0.7], [0, 1.9, -3.4], [0, 0.13, -1.9]), 'gallery': ([5.7, 4.4, -3.2], [-1, 2.3, 1.8], [6, 2.73, -3.1]), 'overview': ([22.0, 18.0, 29.0], [0, 2.0, -2.5], [0, 0.13, 4.7]), 'armory': ([-11.1, 1.9, 1.5], [-13.6, 1.4, -1.0], [-11.5, 0.13, 1.2]), 'library': ([-11.1, 2.0, -5.0], [-13.8, 1.4, -7.7], [-11.5, 0.13, -5.2]), 'origami': ([11.1, 2.0, 1.5], [13.7, 1.3, -0.7], [11.5, 0.13, 1.2]), 'maps': ([11.1, 1.9, -5.0], [13.0, 1.25, -7.5], [11.5, 0.13, -5.2]), 'corridor': ([9.125, 1.9, 4.7], [9.125, 1.5, -8.2], [9.125, 0.13, 3.8]), 'statue': ([1.6, 3.0, 7.1], [-2.1, 2.15, 1.5], [0.5, 0.13, 4.5])}
        eye, target, position = poses[args.castle_view]
        from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE
        camera.eye = np.array(eye, np.float32) * CASTLE_SCALE
        camera.target = np.array(target, np.float32) * CASTLE_SCALE
        motion.position = np.array(position, np.float32) * CASTLE_SCALE
    if args.exercise_room_lights:
        state.inspector = True
        hud.tab = 'Luces'
    if args.exercise_garden:
        state.inspector = True
        hud.tab = 'Material'
    if args.exercise_solids:
        state.inspector = True
        hud.tab = 'Material'
    scene_qa = []
    tour_clock = 0
    TOUR_START, TOUR_ROOM = (100, 222)
    editor_qa = EditorQA() if args.exercise_solid_editor else None
    collision_qa = CollisionQA() if args.exercise_map_collisions else None
    context_qa = ContextQA() if args.exercise_context_ui else None
    book_qa = BookQA() if args.exercise_book else None
    door_qa = DoorQA() if args.exercise_doors else None
    castle_qa = CastleQA() if args.exercise_castle else None
    garden_qa = GardenEditorQA() if args.exercise_garden_editor else None
    from pruebas.character_qa import CharacterQA
    character_qa = CharacterQA() if args.exercise_character else None
    try:
        while running:
            raw = clock.tick(60 if automated else args.max_fps) / 1000
            dt = min(raw, 0.05)
            elapsed += raw
            if frame > 12:
                times.append(raw)
            jump = False
            hud.update_context(state, motion.position)
            state.interaction = interaction(state.scene, motion.position, state.free, opening) if not session.busy else ''
            if args.exercise_solids and frame >= 8 and ((frame - 8) % 9 == 0):
                steps = [('solid_operation_0', 'click'), ('solid_operation_1', 'click'), ('solid_operation_2', 'click'), ('solid_operation_3', 'click'), ('solid_a_2', 'click'), ('solid_b_0', 'click'), ('tab_Luces', 'click'), ('solid_x', 0.65), ('solid_y', 0.65), ('solid_z', 0.2), ('solid_angle', 0.5), ('solid_quality_24', 'click'), ('solid_quality_52', 'click'), ('tab_Análisis', 'click'), ('solid_mesh', 'click'), ('solid_normals', 'click'), ('solid_flat', 'click'), ('solid_mesh', 'click'), ('solid_normals', 'click'), ('solid_flat', 'click'), ('tab_Material', 'click'), ('solid_scroll', 'wheel'), ('solid_preview', 'click'), ('solid_operands', 'click'), ('solid_reset', 'click')]
                index = (frame - 8) // 9
                if index < len(steps):
                    id, kind = steps[index]
                    if kind == 'wheel':
                        p = tuple((int(v * hud.scale) for v in hud.content_rect.center))
                        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-12, pos=p))
                    else:
                        control = next((c for c in hud.controls if c['id'] == id), None)
                        if control is None:
                            ui_failures.append(id)
                        else:
                            rect = control['rect']
                            p = control['hit'].center if kind == 'click' else (rect.x + 7 + (rect.width - 14) * kind, rect.centery)
                            p = tuple((int(v * hud.scale) for v in p))
                            for kind_event in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                                pygame.event.post(pygame.event.Event(kind_event, pos=p, button=1))
                    ui_steps.append(id)
                if frame in (125, 170, 224):
                    ui_capture = output_directory() / 'capturas' / f'solidos_controles_{frame}.png'
            if args.exercise_garden and frame >= 8 and ((frame - 8) % 9 == 0):
                steps = [('garden_auto', 'click'), ('garden_t', 0.75), ('garden_construction', 'click'), ('garden_lift', 0.75), ('garden_spread', 0.2), ('garden_scroll', 'wheel'), ('garden_speed', 0.35), ('garden_select_2', 'click'), ('garden_depth', 0.25), ('petal_open', 0.2), ('garden_reset', 'click')]
                index = (frame - 8) // 9
                if index < len(steps):
                    id, kind = steps[index]
                    if kind == 'wheel':
                        p = tuple((int(v * hud.scale) for v in hud.content_rect.center))
                        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-12, pos=p))
                    else:
                        control = next((c for c in hud.controls if c['id'] == id), None)
                        if control is None:
                            ui_failures.append(id)
                        else:
                            rect = control['rect']
                            p = control['hit'].center if kind == 'click' else (rect.x + 7 + (rect.width - 14) * kind, rect.centery)
                            p = tuple((int(v * hud.scale) for v in p))
                            for event_kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                                pygame.event.post(pygame.event.Event(event_kind, pos=p, button=1))
                    ui_steps.append(id)
                if frame in (80, 98, 120):
                    ui_capture = output_directory() / 'capturas' / f'jardin_explicado_{frame}.png'
                if frame in (53, 89):
                    ui_capture = output_directory() / 'capturas' / f'jardin_controles_{frame}.png'
            if args.exercise_garden and frame in (120, 134):
                ui_capture = output_directory() / 'capturas' / f'jardin_justificacion_{frame}.png'
            if args.exercise_room_lights and frame >= 8 and ((frame - 8) % 9 == 0):
                steps = [('room_preset_2', 'click'), ('room_preset_0', 'click'), ('room_ambient', 0.85), ('room_points', 0.85), ('room_exposure', 0.6), ('room_power', 0.8), ('room_height', 0.3), ('room_scroll', 'wheel'), ('room_angle', 0.7), ('lamp_color_1', 'click'), ('shadows', 'click'), ('shadows', 'click'), ('mirrors', 'click'), ('mirrors', 'click'), ('room_reset', 'click')]
                if state.scene != 'mirrors':
                    steps = [('lit', kind) if id == 'mirrors' else (id, kind) for id, kind in steps]
                index = (frame - 8) // 9
                if index < len(steps):
                    id, kind = steps[index]
                    if kind == 'wheel':
                        p = tuple((int(v * hud.scale) for v in hud.content_rect.center))
                        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-5, pos=p))
                    else:
                        control = next((c for c in hud.controls if c['id'] == id), None)
                        if control is None:
                            ui_failures.append(id)
                        else:
                            rect = control['rect']
                            p = control['hit'].center if kind == 'click' else (rect.x + 7 + (rect.width - 14) * kind, rect.centery)
                            p = tuple((int(v * hud.scale) for v in p))
                            for event_kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                                pygame.event.post(pygame.event.Event(event_kind, pos=p, button=1))
                    ui_steps.append(id)
            if args.exercise_scenes or args.exercise_all_houses:
                if not session.busy:
                    local_frame = tour_clock - TOUR_START
                    tour_clock += 1
                    room = max(local_frame, 0) // TOUR_ROOM if args.exercise_all_houses else 0
                    house = TOOL_ROOMS[min(room, len(TOOL_ROOMS) - 1)] if args.exercise_all_houses else HOUSES[0]
                    local_frame = local_frame - room * TOUR_ROOM if local_frame >= 0 and room < len(TOOL_ROOMS) else -1
                    if local_frame == 0:
                        motion.position = np.array(house.door, np.float32)
                        opening = 1.0
                        world.opening = 1.0
                        state.interaction = interaction(state.scene, motion.position)
                        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e))
                    if local_frame == 174:
                        motion.position = np.array([0, 0.13, 6.4], np.float32)
                    clicks = {28: 'context_controls', 58: 'tab_Luces', 78: 'tab_Análisis', 98: 'model_2', 108: 'model_0', 118: 'tab_Material', 138: 'close_panel', 178: 'interact'}
                    if house.scene == 'lights':
                        clicks.update({98: 'solid_mesh', 108: 'solid_mesh'})
                    if local_frame in clicks:
                        id = clicks[local_frame]
                        control = next((c for c in hud.controls if c['id'] == id), None)
                        if control is None:
                            ui_failures.append(id)
                        else:
                            p = tuple((int(v * hud.scale) for v in control['hit'].center))
                            for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                                pygame.event.post(pygame.event.Event(kind, pos=p, button=1))
                        ui_steps.append(id)
                    if local_frame in (8, 218):
                        scene_qa.append({'frame': frame, 'scene': state.scene, 'mirror_passes': renderer.mirror_passes})
                    if local_frame in (38, 118):
                        if local_frame == 38:
                            state.mirrors = False
                        else:
                            state.mirrors = True
                    labels = {8: 75, 78: 110, 148: 145}
                    if local_frame in labels:
                        ui_capture = output_directory() / 'capturas' / f'{house.scene}_qa_{labels[local_frame]}.png'
            if args.exercise_ui and frame >= 8 and ((frame - 8) % 9 == 0):
                steps = [('context_focus', 'click'), ('material_5', 'click'), ('shape_1', 'click'), ('scroll_rough', 'wheel'), ('rough', 0.8), ('tab_Luces', 'click'), ('room_preset_2', 'click'), ('room_preset_0', 'click'), ('room_ambient', 0.3), ('scroll', 'wheel'), ('room_power', 0.75), ('tab_Análisis', 'click'), ('model_2', 'click'), ('debug_5', 'click'), ('tab_Material', 'click'), ('scroll', 'wheel'), ('bump', 'click'), ('bump', 'click'), ('reflect', 'click'), ('reflect', 'click'), ('menu', 'click'), ('menu_help', 'click'), ('help_close', 'click'), ('context_focus', 'click'), ('menu', 'click'), ('menu_walk', 'click'), ('context_focus', 'click')]
                index = (frame - 8) // 9
                if index < len(steps):
                    id, kind = steps[index]
                    if kind == 'wheel':
                        p = hud.content_rect.center
                        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-3 if id == 'scroll_rough' else -12, pos=tuple((int(v * hud.scale) for v in p))))
                    else:
                        control = next((c for c in hud.controls if c['id'] == id), None)
                        if control is None:
                            ui_failures.append(id)
                        else:
                            rect = control['rect']
                            p = control['hit'].center
                            if kind != 'click':
                                p = (rect.x + 7 + (rect.width - 14) * kind, rect.centery)
                            p = tuple((int(v * hud.scale) for v in p))
                            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=p, button=1))
                            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=p, button=1))
                    ui_steps.append(id)
                    if id.startswith('tab_'):
                        ui_capture = output_directory() / 'capturas' / ('interfaz_' + id[4:] + '.png')
                    if id == 'room_power':
                        ui_capture = output_directory() / 'capturas' / 'interfaz_Foco.png'
            if args.exercise:
                script = {12: pygame.K_TAB, 25: pygame.K_7, 40: pygame.K_8, 55: pygame.K_i, 70: pygame.K_i, 85: pygame.K_k, 100: pygame.K_k, 115: pygame.K_n, 130: pygame.K_f, 145: pygame.K_g, 175: pygame.K_F2, 200: pygame.K_F2, 215: pygame.K_t, 230: pygame.K_p}
                extended = [pygame.K_4] + [pygame.K_m] * 7 + [pygame.K_b] * 5 + [pygame.K_F4] * 7 + [pygame.K_x, pygame.K_x, pygame.K_c, pygame.K_c, pygame.K_r, pygame.K_r, pygame.K_9, pygame.K_v, pygame.K_v, pygame.K_o, pygame.K_o, pygame.K_o, pygame.K_o, pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET, pygame.K_BACKSPACE, pygame.K_z, pygame.K_y, pygame.K_PERIOD]
                script.update({260 + i * 10: key for i, key in enumerate(extended)})
                if frame in script:
                    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=script[frame]))
            if editor_qa:
                ui_capture = editor_qa.update(frame, state, hud, ui_steps, ui_failures) or ui_capture
            if context_qa:
                ui_capture = context_qa.update(frame, state, hud, motion, camera, world, ui_steps, ui_failures, session) or ui_capture
            if collision_qa:
                ui_capture = collision_qa.update(frame, world, motion, camera, state, ui_failures) or ui_capture
            if book_qa:
                ui_capture = book_qa.update(frame, state, session, motion, camera, world, ui_steps, ui_failures) or ui_capture
            if door_qa:
                ui_capture = door_qa.update(frame, state, hud, motion, camera, world, session, ui_steps, ui_failures) or ui_capture
            if castle_qa:
                ui_capture = castle_qa.update(frame, state, hud, motion, camera, session, ui_steps, ui_failures) or ui_capture
            if garden_qa:
                ui_capture = garden_qa.update(frame, state, hud, ui_steps, ui_failures) or ui_capture
            if character_qa:
                ui_capture = character_qa.update(frame, state, ui_failures) or ui_capture
            # 2. Eventos: teclado, ratón y cambios de tamaño de la ventana.
            for e in pygame.event.get():
                if session.busy and e.type not in (pygame.QUIT, pygame.WINDOWRESIZED, pygame.WINDOWFOCUSLOST):
                    if e.type == pygame.KEYDOWN and e.key in (pygame.K_e, pygame.K_ESCAPE):
                        session.skip()
                    continue
                editing = state.scene == 'lights' and state.solid_edit
                if garden_editor.drag and garden_editor.handle_event(e, state, hud.scale):
                    continue
                if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    if state.options:
                        state.options = False
                        hud.pressed = None
                        hud.active_slider = None
                        continue
                    if state.help:
                        state.help = False
                        continue
                    if state.inspector and (not editing):
                        state.inspector = False
                        continue
                if editing and dragging and (e.type == pygame.KEYDOWN) and (e.key == pygame.K_ESCAPE):
                    dragging = False
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
                    continue
                if editor.drag and editor.handle_event(e, state, hud.scale):
                    continue
                if e.type == pygame.WINDOWFOCUSLOST:
                    dragging = False
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
                if not args.no_hud and (not dragging) and hud.handle_event(e):
                    continue
                if not (state.help or state.scenarios) and garden_editor.handle_event(e, state, hud.scale):
                    continue
                if not (state.help or state.scenarios) and editor.handle_event(e, state, hud.scale):
                    continue
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.WINDOWRESIZED:
                    size = reshape(*pygame.display.get_window_size())
                    state.size = size
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button in [1, 3]:
                    dragging = True
                    state.auto = False
                    if not editing:
                        pygame.event.set_grab(True)
                        pygame.mouse.set_visible(False)
                        pygame.mouse.get_rel()
                elif e.type == pygame.MOUSEBUTTONUP and e.button in [1, 3]:
                    dragging = False
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
                elif e.type == pygame.MOUSEWHEEL:
                    if editing:
                        camera.editor_distance = float(np.clip(camera.editor_distance * exp(-e.y * 0.1), 4.0, 12.0))
                    elif state.free:
                        camera.fly_speed = np.clip(camera.fly_speed + e.y, 1, 20)
                    elif camera.mode in [3, 4, 5, 6, 7]:
                        camera.preset_zoom = np.clip(camera.preset_zoom * exp(-e.y * 0.12), 0.4, 2.5)
                    else:
                        camera.distance = np.clip(camera.distance - e.y * 1.2, 5, 25)
                elif e.type == pygame.MOUSEMOTION and dragging:
                    if editing:
                        camera.editor_yaw -= e.rel[0] * 0.005
                        camera.editor_pitch = float(np.clip(camera.editor_pitch + e.rel[1] * 0.004, 0.08, 1.1))
                    elif state.free:
                        camera.fly_yaw += e.rel[0] * 0.004
                        camera.fly_pitch = np.clip(camera.fly_pitch - e.rel[1] * 0.004, -1.45, 1.45)
                    elif camera.mode in [3, 4, 5, 6, 7]:
                        camera.preset_yaw -= e.rel[0] * 0.005
                        camera.preset_pitch = np.clip(camera.preset_pitch + e.rel[1] * 0.004, -0.5, 1.1)
                    else:
                        camera.yaw -= e.rel[0] * 0.005
                        camera.pitch = np.clip(camera.pitch + e.rel[1] * 0.004, 0.08, 1.15)
                elif e.type == pygame.KEYDOWN:
                    k = e.key
                    if k == pygame.K_e and state.interaction:
                        session.request(state, motion, camera)
                        continue
                    if k == pygame.K_ESCAPE:
                        if dragging:
                            dragging = False
                            pygame.event.set_grab(False)
                            pygame.mouse.set_visible(True)
                        else:
                            running = False
                    elif k in [pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5]:
                        camera.select_view(k - pygame.K_0)
                        state.free = False
                        state.auto = False
                        state.side = k == pygame.K_2
                    elif k == pygame.K_TAB:
                        state.side = not state.side
                        camera.mode = 1
                        state.free = False
                        state.auto = False
                    elif k == pygame.K_F2:
                        state.free = not state.free
                        state.auto = False
                        state.side = False
                        if state.free:
                            camera.enter_free()
                        else:
                            camera.mode = 1
                    elif k == pygame.K_F6:
                        camera.select_view(6)
                        state.free = False
                        state.auto = False
                        state.side = False
                    elif k in [pygame.K_6, pygame.K_7, pygame.K_8]:
                        state.light(k - pygame.K_6)
                    elif k == pygame.K_y and state.scene in ('village', 'castle'):
                        state.day_cycle = not state.day_cycle
                    elif k in [pygame.K_COMMA, pygame.K_PERIOD] and state.scene == 'village':
                        state.day_cycle = False
                        state.set_hour(state.hour + (-1 if k == pygame.K_COMMA else 1))
                    elif k == pygame.K_m:
                        state.sample_material = state.sample_material % 7 + 1
                        state.sample_color = COLORS[state.sample_material]
                    elif k == pygame.K_b:
                        state.shading = (state.shading + 1) % 5
                    elif k == pygame.K_F4:
                        state.debug = (state.debug + 1) % 7
                    elif k == pygame.K_x:
                        state.textures = not state.textures
                    elif k == pygame.K_c:
                        state.bump = not state.bump
                    elif k == pygame.K_r:
                        state.reflections = not state.reflections
                    elif k == pygame.K_v:
                        state.lamp_power = 0.0 if state.lamp_power else 18.0
                    elif k == pygame.K_z:
                        state.tint_index = (state.tint_index + 1) % 5
                        state.sample_color = [COLORS[state.sample_material], (0.18, 0.65, 0.73), (0.82, 0.3, 0.15), (0.75, 0.55, 0.88), (1.0, 1.0, 1.0)][state.tint_index]
                    elif k == pygame.K_F3:
                        state.inspector = not state.inspector
                    elif k == pygame.K_o:
                        state.sample_shape = (state.sample_shape + 1) % 4
                    elif k == pygame.K_l:
                        state.rotate_sample = not state.rotate_sample
                    elif k == pygame.K_BACKSPACE:
                        state.rough_override = -1.0
                    elif k == pygame.K_LEFTBRACKET:
                        state.rough_override = max(0.07, (state.rough_override if state.rough_override >= 0 else 0.4) - 0.08)
                    elif k == pygame.K_RIGHTBRACKET:
                        state.rough_override = min(0.98, (state.rough_override if state.rough_override >= 0 else 0.4) + 0.08)
                    elif k == pygame.K_9:
                        state.lamp_color_index = (state.lamp_color_index + 1) % 4
                        state.lamp_color = [(1.0, 0.83, 0.6), (0.3, 0.6, 1.0), (1.0, 0.18, 0.1), (0.2, 1.0, 0.45)][state.lamp_color_index]
                    elif k == pygame.K_SPACE:
                        jump = True
                    elif k == pygame.K_i:
                        state.lighting = not state.lighting
                    elif k == pygame.K_k:
                        state.shadows = not state.shadows
                    elif k == pygame.K_f:
                        state.wire = not state.wire
                    elif k == pygame.K_n:
                        state.normals = not state.normals
                    elif k == pygame.K_g:
                        state.flat = not state.flat
                    elif k == pygame.K_t:
                        state.auto = not state.auto
                        state.free = False
                    elif k == pygame.K_p:
                        state.paused = not state.paused
                    elif k == pygame.K_h:
                        state.help = not state.help
                    elif k == pygame.K_F12:
                        capture = True
            for action, value in hud.take_actions():
                if editor.command(action, value, state, camera):
                    continue
                if action in {'view', 'free', 'tour', 'side'} and state.scene == 'lights':
                    state.solid_edit = False
                command = apply_action(action, value, state, camera)
                if command == 'capture':
                    capture = True
                elif command == 'interact':
                    session.request(state, motion, camera)
                elif command == 'locate':
                    camera.select_view(7)
                    state.free = False
                    state.auto = False
                    state.side = False
                    state.scenarios = False
                elif command == 'room_lights':
                    hud.tab = 'Luces'
                    hud.scroll['Luces'] = 0.0
                elif command == 'garden_controls':
                    hud.tab = 'Material'
                    hud.scroll['Material'] = 0.0
                elif command == 'solid_controls':
                    hud.tab = 'Material'
                    hud.scroll['Material'] = 0.0
                elif command == 'open_controls':
                    hud.tab = 'Material'
                    hud.scroll['Material'] = 0.0
            # 3. Entrada continua, movimiento y animación.
            keys = pygame.key.get_pressed()
            editor.observe(state, bool(editor.drag or hud.active_slider))
            session.save_solids(state, bool(editor.drag or hud.active_slider))
            axes = teclado(keys)
            editing = state.scene == 'lights' and state.solid_edit
            if editing or garden_editor.drag:
                axes = (0, 0, 0)
                jump = False
                motion.velocity[:] = 0
            if state.options or state.help:
                axes = (0, 0, 0)
                jump = False
                motion.velocity[:] = 0
            if session.timer:
                axes = (0, 0, 0)
                jump = False
                motion.velocity[:] = 0
            if session.door:
                axes = (0, 0, 0)
                jump = False
            if args.exercise and frame < 100:
                axes = (0.8, 0.4, 0)
            if character_qa:
                from pruebas.character_qa import axes as character_axes
                axes = character_axes(frame)
                if frame == 177:
                    jump = True
            if castle_qa and (not session.busy):
                axes = castle_qa.axes(camera)
            if any(axes[:2]) and (not state.free):
                if state.auto or camera.mode in (0, 3, 4, 5, 6, 7):
                    state.auto = False
                    camera.mode = 1
            if session.door:
                walk = session.walk
            elif not state.free:
                walk = motion.update(dt, axes, camera.target - camera.eye, session.active, bool(keys[pygame.K_LSHIFT] or castle_qa), jump)
            else:
                walk = 0.0
            from escenario.personaje.paper_character import advance as advance_character
            advance_character(state, dt, motion.velocity, motion.position, camera.eye, motion.distance)
            if args.character_view:
                state.character_turn = {'front': 0.0, 'back': pi, 'edge': pi / 2}[args.character_view]
            if state.day_cycle and (not state.paused) and (not session.timer):
                state.set_hour(state.hour + dt * 24 / 180)
            if keys[pygame.K_LEFT] or keys[pygame.K_RIGHT] or keys[pygame.K_UP] or keys[pygame.K_DOWN]:
                state.day_cycle = False
            state.lamp_power = float(np.clip(state.lamp_power + (int(keys[pygame.K_EQUALS]) - int(keys[pygame.K_MINUS])) * dt * 12, 0, 60 if state.scene in INTERIORS else 40))
            state.lamp_angle += (int(keys[pygame.K_e]) - int(keys[pygame.K_q])) * dt * 0.8 if not editing and (not state.free) and (not state.interaction) else 0.0
            if state.scene == 'village':
                state.sun_angle += (int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT])) * dt * 0.8
                state.sun_height = float(np.clip(state.sun_height + (int(keys[pygame.K_UP]) - int(keys[pygame.K_DOWN])) * dt * 0.5, 0.16, 1.8))
            if not state.paused and (not session.timer):
                if state.scene == 'garden' and (not args.screenshot):
                    advance_garden(state, dt)
                t = animar(t, dt, not args.screenshot)
            view, projection = camera.update(0.0 if args.screenshot or state.solid_dragging or garden_editor.drag or session.timer or (session.door and session.door.camera is not None) else dt, state, motion.position, t, axes, keys[pygame.K_LSHIFT])
            if args.screenshot and args.side:
                camera.eye = motion.position + np.array([0, 3, 15], np.float32)
                camera.target = motion.position + np.array([0, 1, 0], np.float32)
                view = look_at(camera.eye, camera.target)
            session.update(dt, state, motion, camera)
            state.interaction = interaction(state.scene, motion.position, state.free, opening) if not session.busy else ''
            view, projection = camera.update(0, state, motion.position, t)
            if garden_editor.drag:
                view, projection = (garden_editor.view, garden_editor.projection)
            # 4. Construir los modelos y dibujar el cuadro con display().
            objs = session.active.objects(t, opening, motion.position, camera.eye, walk, state.preset, state)
            objs.extend(session.active.door_items(state))
            state.focus_target = camera.target
            if session.timer:
                folded, book_view, book_projection, book_eye, book_state = renderer.book.prepare(session, state, objs, camera, size, projection)
                display(renderer, folded, book_view, book_projection, book_eye, size, book_state, t, [])
            else:
                display(renderer, objs, view, projection, camera.eye, size, state, t, session.active.mirrors)
            if not args.no_hud and (not session.busy):
                overlay = hud.draw(size, state, clock.get_fps(), motion.position, view, projection, camera.mode)
                renderer.overlay(overlay, hud.dirty)
            if ui_capture:
                screenshot(ui_capture, size)
                ui_capture = None
            err = glGetError()
            if err:
                errors.append(err)
                print('GL ERROR:', err)
            frame += 1
            if castle_qa and castle_qa.done_frame is not None and (frame > castle_qa.done_frame + 15):
                running = False
            if capture:
                screenshot(output_directory() / 'capturas' / f'papel_{pygame.time.get_ticks()}.png', size)
                capture = False
            if args.screenshot and frame == 4:
                screenshot(args.screenshot, size)
                running = False
            # Doble búfer: equivalente a glutSwapBuffers() de los talleres.
            pygame.display.flip()
            if args.frames and frame >= args.frames:
                running = False
        if door_qa and (not door_qa.finished):
            ui_failures.append('puertas_incompletas')
        report = dict(**info, frames=frame, seconds=round(elapsed, 2), fps=round(1 / np.mean(times), 1) if times else None, gl_errors=errors, draws=len(objs), triangles=sum((o['mesh'].count // 3 for o in objs)), player=motion.position.tolist(), preset=state.preset, hour=round(state.hour, 3), material=state.sample_material, shading=state.shading, debug=state.debug, textures=state.textures, normal_maps=state.bump, environment=state.reflections, day_cycle=state.day_cycle, ui_steps=ui_steps, ui_failures=ui_failures, mirror_passes=renderer.mirror_passes, mirror_resolution=renderer.mirror_size)
        report.update(scene=state.scene, scene_events=session.events, scene_checks=scene_qa, window_size=list(size), work_area=list(area))
        report['book_geometry_builds'] = renderer.book.captures
        if state.scene in INTERIORS:
            report.update(ceiling=state.scene != 'castle', ambient=state.ambient, point_power=state.point_power, lamp_power=state.lamp_power, lamp_height=state.lamp_height, exposure=state.exposure, room_preset=state.room_preset)
        if collision_qa:
            report['map_validation'] = collision_qa.results
        if state.scene == 'garden':
            report.update(garden_t=state.garden_t, garden_lift=state.garden_lift, garden_spread=state.garden_spread, petal_open=state.petal_open, garden_construction=state.garden_construction)
        if state.scene == 'lights':
            report.update(solid_operation=state.solid_operation, solid_a=state.solid_a, solid_b=state.solid_b, solid_triangles=state.solid_triangles, solid_vertices=state.solid_vertices, solid_volume=state.solid_volume, solid_closed=state.solid_closed, solid_empty=state.solid_empty, solid_build_ms=round(state.solid_build_ms, 2))
        report.update(editor_gestures=editor.gesture_count, editor_undo=len(editor.undo_stack))
        report.update(character_front=getattr(state, 'character_front', True), character_phase=getattr(state, 'character_phase', 0.0))
        if character_qa:
            report['character_checks'] = character_qa.checks
        if castle_qa:
            report['castle_checks'] = castle_qa.checks
            report['castle_stage'] = castle_qa.stage
        if state.scene == 'garden':
            from geometria.garden_math import state_curve_points
            report.update(garden_points=state_curve_points(state).tolist(), garden_gestures=garden_editor.gesture_count)
        print(json.dumps(report, indent=2))
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=2), encoding='utf-8')
        if castle_qa and castle_qa.stage != 'done':
            raise RuntimeError(f'Recorrido del castillo incompleto: {castle_qa.stage}, punto {castle_qa.index}, posición {motion.position}')
        if errors:
            raise RuntimeError('OpenGL registró errores; consulta el informe.')
        if ui_failures:
            raise RuntimeError(f'Controles de interfaz no encontrados: {ui_failures}')
        if args.exercise_scenes:
            if session.events != ['enter_mirrors', 'return_village'] or state.scene != 'village':
                raise RuntimeError('El viaje de entrada y salida no se completó.')
        if args.exercise_all_houses:
            if session.events != [event for h in TOOL_ROOMS for event in ('enter_' + h.scene, 'return_village')] or state.scene != 'village':
                raise RuntimeError('No se completaron los viajes a las tres casas y al museo.')
    finally:
        if editor.drag:
            editor.cancel(state)
        session.save_solids(state)
        session.close()
        world.close()
        renderer.close()
        pygame.quit()
def main():
    """Punto de entrada: leer las opciones y ejecutar el bucle del juego."""
    p = argparse.ArgumentParser(description='Entre Pliegues — Python y OpenGL')
    p.add_argument('--width', type=int)
    p.add_argument('--height', type=int)
    p.add_argument('--castle-view', choices=['patio', 'hall', 'gallery', 'overview', 'armory', 'library', 'origami', 'maps', 'corridor', 'statue'])
    p.add_argument('--scene', choices=['village', *sorted(INTERIORS)], default='village')
    p.add_argument('--room-preset', type=int, choices=range(3))
    for field in ('garden-t', 'garden-lift', 'garden-spread', 'petal-open'):
        p.add_argument('--' + field, type=float)
    p.add_argument('--construction', action='store_true')
    for field in ('solid-a', 'solid-b'):
        p.add_argument('--' + field, type=int, choices=range(3))
    p.add_argument('--solid-operation', type=int, choices=range(4))
    p.add_argument('--solid-quality', type=int, choices=[24, 36, 52])
    for field in ('solid-x', 'solid-y', 'solid-z', 'solid-scale', 'solid-angle'):
        p.add_argument('--' + field, type=float)
    p.add_argument('--solid-wire', action='store_true')
    p.add_argument('--solid-preview', action='store_true')
    for field in ('ambient', 'point-power', 'lamp-power', 'lamp-height', 'lamp-angle', 'exposure'):
        p.add_argument('--' + field, type=float)
    p.add_argument('--light', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--view', type=int, choices=range(7), default=0)
    p.add_argument('--time', type=float, default=8)
    p.add_argument('--frames', type=int, default=0)
    p.add_argument('--material', type=int, choices=range(1, 8), default=4)
    p.add_argument('--shading', type=int, choices=range(5), default=0)
    p.add_argument('--debug', type=int, choices=range(7), default=0)
    p.add_argument('--hour', type=float)
    p.add_argument('--ui-tab', choices=['Material', 'Luces', 'Análisis'], default='Material')
    p.add_argument('--screenshot')
    p.add_argument('--report')
    for flag in ('side', 'tour', 'wire', 'normals', 'unlit', 'no-shadows', 'no-hud', 'show-help', 'controls', 'exercise', 'exercise-ui', 'exercise-scenes', 'exercise-room-lights', 'exercise-garden', 'exercise-solids', 'exercise-all-houses', 'vsync', 'no-textures', 'no-bump', 'no-reflections', 'no-mirrors', 'day-cycle'):
        p.add_argument('--' + flag, action='store_true')
    p.add_argument('--no-paper-edges', action='store_true', help='Apaga los cantos claros de papel.')
    p.add_argument('--no-ao', action='store_true', help='Apaga las sombras de contacto (oclusión ambiental).')
    p.add_argument('--hard-shadows', action='store_true', help='Sombras duras del paso 1 (sin PCSS).')
    p.add_argument('--exercise-solid-editor', action='store_true')
    p.add_argument('--exercise-context-ui', action='store_true')
    p.add_argument('--exercise-map-collisions', action='store_true')
    p.add_argument('--exercise-book', action='store_true')
    p.add_argument('--exercise-garden-editor', action='store_true')
    p.add_argument('--exercise-character', action='store_true')
    p.add_argument('--exercise-doors', action='store_true')
    p.add_argument('--exercise-castle', action='store_true')
    p.add_argument('--door-view', choices=sorted([*INTERIORS, 'village']))
    p.add_argument('--windmill-view', choices=['front', 'side', 'back'], help='Vista de diagnóstico del molino para capturas.')
    p.add_argument('--look', type=float, nargs=6, metavar=('EX', 'EY', 'EZ', 'TX', 'TY', 'TZ'), help='Cámara de diagnóstico para capturas: ojo y objetivo.')
    p.add_argument('--lantern-view', choices=['top', 'side'], help='Vista de diagnóstico del farol para capturas.')
    p.add_argument('--lantern-index', type=int, choices=range(3), default=1)
    p.add_argument('--character-view', choices=['front', 'back', 'edge'])
    p.add_argument('--map-detail', choices=['path', 'water'])
    p.add_argument('--low-textures', action='store_true', help='Texturas del paso 1: 256 px, sin anisotropía ni antialias especular.')
    p.add_argument('--no-miniature', action='store_true', help='Apaga el ambiente de maqueta: telón, profundidad de campo y gradación.')
    p.add_argument('--no-dof', action='store_true', help='Apaga sólo la profundidad de campo.')
    p.add_argument('--dpi-unaware', action='store_true', help='Ventana a escala 100 %% estirada por Windows (comportamiento anterior, más borroso).')
    p.add_argument('--max-fps', type=int, default=120, help='Límite de cuadros por segundo al jugar (0 = sin límite).')
    p.add_argument('--no-save', action='store_true', help='No leer ni escribir el guardado del taller; conserva los cambios solo durante esta sesión.')
    args = p.parse_args()
    if args.castle_view:
        args.scene = 'castle'
    if args.exercise_ui and args.scene == 'village':
        args.scene = 'museum'
    try: run(args)
    except Exception:
        import traceback
        import sys
        details = traceback.format_exc()
        if getattr(sys, 'frozen', False):
            log = output_directory() / 'error_entre_pliegues.log'
            log.write_text(details, encoding='utf-8')
            if not args.screenshot and (not args.frames):
                import ctypes
                ctypes.windll.user32.MessageBoxW(None, f'No se pudo iniciar Entre Pliegues.\n\nDetalle del error:\n{log}\n\nComprueba que el controlador de tu GPU soporte OpenGL 3.3.', 'Entre Pliegues', 16)
        else:
            traceback.print_exc()
            if not args.screenshot and (not args.frames):
                input('Enter para cerrar...')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
