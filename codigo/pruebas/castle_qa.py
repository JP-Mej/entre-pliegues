'Recorrido OpenGL con los controles reales: puente, escalera y regreso.'
import numpy as np
import pygame
from escenario.edificios.castle_layout import PATH, SCALE, UPPER
from salas.scene_catalog import CASTLE
from aplicacion.runtime_paths import output_directory

class CastleQA:

    def __init__(self):
        self.stage = 'waiting'
        self.points = []
        self.index = 0
        self.direction = None
        self.wait = 0
        self.checks = []
        self.done_frame = None

    def axes(self, camera):
        if self.direction is None:
            return (0, 0, 0)
        forward = camera.target - camera.eye
        forward = forward.copy()
        forward[1] = 0
        forward /= max(np.linalg.norm(forward), 1e-08)
        right = np.cross(forward, (0, 1, 0))
        d = np.array([self.direction[0], 0, self.direction[1]])
        d /= max(np.linalg.norm(d), 1e-08)
        return (float(np.dot(d, right)), float(np.dot(d, forward)), 0)

    def route(self, motion):
        self.direction = None
        if self.index >= len(self.points):
            return True
        delta = np.asarray(self.points[self.index]) - motion.position[[0, 2]]
        if np.linalg.norm(delta) < 0.15:
            self.index += 1
            if self.index == len(self.points):
                return True
            delta = np.asarray(self.points[self.index]) - motion.position[[0, 2]]
        self.direction = delta
        return False

    def update(self, frame, state, hud, motion, camera, session, steps, failures):
        if frame < 100:
            return
        capture = None
        if self.stage == 'waiting':
            motion.position = np.array([*PATH[0][:1], 0.13, PATH[0][1]], np.float32)
            motion.velocity[:] = 0
            camera.mode = 1
            camera.distance = 7.5
            camera.yaw = 0.0
            camera.pitch = 0.3
            camera.target = motion.position + np.array([0, 1.15, 0])
            camera.eye = camera.target + np.array([0, 3, 7.0])
            self.points = [*PATH[1:], CASTLE.door[::2]]
            self.index = 0
            self.stage = 'approach'
        if session.busy:
            self.direction = None
            return
        if self.stage == 'approach':
            if self.route(motion):
                self.checks.append('sendero_y_puente')
                self.stage = 'enter'
                self.wait = 0
                motion.velocity[:] = 0
                capture = 'castillo_acceso'
        elif self.stage == 'enter':
            self.direction = None
            self.wait += 1
            if state.scene == 'castle':
                self.stage = 'tour'
                self.index = 0
                trip = [(-9.125, 4.7, None), (-9.125, 0, None), (-12, 0, 'armeria'), (-9.125, 0, None), (-9.125, -7, None), (-11.35, -7, None), (-11.35, -5.2, None), (-12.3, -5.2, 'biblioteca'), (-11.35, -5.2, None), (-11.35, -7, None), (-9.125, -7, None), (-9.125, -10.9, None), (9.125, -10.9, 'pasillo_trasero'), (9.125, -7, None), (11.2, -7, None), (11.2, -5.2, None), (12.8, -5.2, 'mapas'), (11.2, -5.2, None), (11.2, -7, None), (9.125, -7, None), (9.125, 0, None), (12, 0, 'origami'), (9.125, 0, None), (9.125, 4.7, None), (6, 4.7, None), (6, 3.9, None), (6, -1.9, 'escalera_y_galeria'), (6, -5.5, None), (0, -5.5, 'iluminacion_noche'), (6, -5.5, None), (6, 4.7, None), (0, 4.7, None), (0, -1.8, 'salon_conectado'), (0, 4.7, None), (0, 6.3, None)]
                self.points = [(x * SCALE, z * SCALE) for x, z, _ in trip]
                self.tags = {i: tag for i, (_, _, tag) in enumerate(trip) if tag}
                self.checks.append('entrada_con_libro')
            elif self.wait == 4:
                control = next((c for c in hud.controls if c['id'] == 'interact'), None)
                if control:
                    pos = tuple((round(v * hud.scale) for v in control['hit'].center))
                    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                        pygame.event.post(pygame.event.Event(kind, pos=pos, button=1))
                    steps.append('castle_enter_click')
                else:
                    failures.append('castle_enter_button')
        elif self.stage == 'tour':
            before = self.index
            finished = self.route(motion)
            if before != self.index:
                tag = self.tags.get(before)
                if tag:
                    self.checks.append(tag)
                    capture = 'castillo_' + tag + '_recorrido'
                    if tag == 'escalera_y_galeria' and abs(motion.position[1] - UPPER * SCALE) > 0.05:
                        failures.append('castle_stairs_height')
                    if tag == 'iluminacion_noche':
                        state.set_hour(0)
            if finished:
                self.stage = 'leave'
                self.wait = 0
                motion.velocity[:] = 0
        elif self.stage == 'leave':
            self.direction = None
            self.wait += 1
            if state.scene == 'village':
                self.checks.append('regreso_al_pueblo')
                self.stage = 'done'
                self.done_frame = frame
                capture = 'castillo_regreso'
            elif self.wait == 4:
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e))
                steps.append('castle_exit_key')
        if capture:
            return output_directory() / 'capturas' / (capture + '.png')
