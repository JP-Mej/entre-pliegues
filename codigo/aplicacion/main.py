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
from salas.scenes import SceneSession, interaction, ROOM_SCENES
from aplicacion.windowing import work_area, initial_size, enable_dpi_awareness
from salas.room_settings import room_preset, room_parameter, CEILING_BOTTOM
from salas.scene_catalog import HOUSE_BY_SCENE, INTERIORS
from geometria.garden_math import advance_garden, garden_parameter
from geometria.csg_geometry import solid_parameter
from editores.solid_editor import SolidEditor
from editores.garden_editor import GardenEditor
from interfaz.view_layout import garden_frame
from editores.solid_storage import SolidStorage
from animaciones.book_animation import BOOK_DURATION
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
    ui_scale, area, size, info = init(args)
    automated = bool(args.frames or args.screenshot)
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
    clock = pygame.time.Clock()
    running = True
    t = args.time
    elapsed = 0.0
    frame = 0
    errors = []
    times = []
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
        state.inspector = args.controls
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
                    elif k == pygame.K_SPACE:
                        jump = True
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
            if any(axes[:2]) and (not state.free):
                if state.auto or camera.mode in (0, 3, 4, 5, 6, 7):
                    state.auto = False
                    camera.mode = 1
            if session.door:
                walk = session.walk
            elif not state.free:
                walk = motion.update(dt, axes, camera.target - camera.eye, session.active, bool(keys[pygame.K_LSHIFT]), jump)
            else:
                walk = 0.0
            from escenario.personaje.paper_character import advance as advance_character
            advance_character(state, dt, motion.velocity, motion.position, camera.eye, motion.distance)
            if state.day_cycle and (not state.paused) and (not session.timer):
                state.set_hour(state.hour + dt * 24 / 180)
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
            err = glGetError()
            if err:
                errors.append(err)
                print('GL ERROR:', err)
            frame += 1
            if capture:
                screenshot(output_directory() / 'capturas' / f'papel_{pygame.time.get_ticks()}.png', size)
                capture = False
            if args.screenshot and frame == 4:
                screenshot(args.screenshot, size)
                running = False
            pygame.display.flip()
            if args.frames and frame >= args.frames:
                running = False
        report = dict(**info, frames=frame, seconds=round(elapsed, 2), fps=round(1 / np.mean(times), 1) if times else None, gl_errors=errors, draws=len(objs), triangles=sum((o['mesh'].count // 3 for o in objs)), player=motion.position.tolist(), preset=state.preset, hour=round(state.hour, 3), material=state.sample_material, shading=state.shading, debug=state.debug, textures=state.textures, normal_maps=state.bump, environment=state.reflections, day_cycle=state.day_cycle, mirror_passes=renderer.mirror_passes, mirror_resolution=renderer.mirror_size)
        report.update(scene=state.scene, scene_events=session.events, window_size=list(size), work_area=list(area))
        report['book_geometry_builds'] = renderer.book.captures
        if state.scene in INTERIORS:
            report.update(ceiling=state.scene != 'castle', ambient=state.ambient, point_power=state.point_power, lamp_power=state.lamp_power, lamp_height=state.lamp_height, exposure=state.exposure, room_preset=state.room_preset)
        if state.scene == 'garden':
            report.update(garden_t=state.garden_t, garden_lift=state.garden_lift, garden_spread=state.garden_spread, petal_open=state.petal_open, garden_construction=state.garden_construction)
        if state.scene == 'lights':
            report.update(solid_operation=state.solid_operation, solid_a=state.solid_a, solid_b=state.solid_b, solid_triangles=state.solid_triangles, solid_vertices=state.solid_vertices, solid_volume=state.solid_volume, solid_closed=state.solid_closed, solid_empty=state.solid_empty, solid_build_ms=round(state.solid_build_ms, 2))
        report.update(editor_gestures=editor.gesture_count, editor_undo=len(editor.undo_stack))
        report.update(character_front=getattr(state, 'character_front', True), character_phase=getattr(state, 'character_phase', 0.0))
        if state.scene == 'garden':
            from geometria.garden_math import state_curve_points
            report.update(garden_points=state_curve_points(state).tolist(), garden_gestures=garden_editor.gesture_count)
        print(json.dumps(report, indent=2))
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=2), encoding='utf-8')
        if errors:
            raise RuntimeError('OpenGL registró errores; consulta el informe.')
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
    for flag in ('side', 'tour', 'wire', 'normals', 'unlit', 'no-shadows', 'no-hud', 'show-help', 'controls', 'vsync', 'no-textures', 'no-bump', 'no-reflections', 'no-mirrors', 'day-cycle'):
        p.add_argument('--' + flag, action='store_true')
    p.add_argument('--no-paper-edges', action='store_true', help='Apaga los cantos claros de papel.')
    p.add_argument('--no-ao', action='store_true', help='Apaga las sombras de contacto (oclusión ambiental).')
    p.add_argument('--hard-shadows', action='store_true', help='Sombras duras del paso 1 (sin PCSS).')
    p.add_argument('--low-textures', action='store_true', help='Texturas del paso 1: 256 px, sin anisotropía ni antialias especular.')
    p.add_argument('--no-miniature', action='store_true', help='Apaga el ambiente de maqueta: telón, profundidad de campo y gradación.')
    p.add_argument('--no-dof', action='store_true', help='Apaga sólo la profundidad de campo.')
    p.add_argument('--dpi-unaware', action='store_true', help='Ventana a escala 100 %% estirada por Windows (comportamiento anterior, más borroso).')
    p.add_argument('--max-fps', type=int, default=120, help='Límite de cuadros por segundo al jugar (0 = sin límite).')
    p.add_argument('--no-save', action='store_true', help='No leer ni escribir el guardado del taller; conserva los cambios solo durante esta sesión.')
    args = p.parse_args()
    try:
        run(args)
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
