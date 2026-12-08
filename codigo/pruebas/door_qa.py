"Entrada mediante el acceso local de cada casa y del museo en la ventana OpenGL real."
import numpy as np
import pygame
from salas.scene_catalog import TOOL_ROOMS as DOORS
from aplicacion.runtime_paths import output_directory
LIMIT = 900
SHOTS = (0.06, 0.3, 0.5, 0.66, 0.82, 0.97)

class DoorQA:

    def __init__(self):
        self.index = 0
        self.local = 0
        self.inside = None
        self.skipped = None
        self.skips = 0
        self.shots = 0

    @property
    def finished(self):
        return self.index >= len(DOORS)

    def _click(self, hud, steps, failures):
        name = 'interact'
        control = next((c for c in hud.controls if c['id'] == name), None)
        if control:
            point = tuple((round(v * hud.scale) for v in control['hit'].center))
            for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                pygame.event.post(pygame.event.Event(kind, pos=point, button=1))
            steps.append(name)
            return
        failures.append(name)

    def _next(self):
        self.index += 1
        self.local = 0
        self.inside = None

    def _door(self, state, session, steps):
        """Durante una puerta: capturas de la entrada del primer destino o, en los demás, saltarla con E o Esc."""
        door = session.door
        if self.index == 0:
            if door.kind == 'leave':
                if state.scene == 'village':
                    if self.shots < len(SHOTS) and door.progress >= SHOTS[self.shots]:
                        self.shots += 1
                        return output_directory() / 'capturas' / f'puerta_entrar_{self.shots - 1}.png'
        elif door is not self.skipped:
            self.skipped = door
            self.skips += 1
            key, name = (pygame.K_e, 'saltar_E') if self.skips % 2 else (pygame.K_ESCAPE, 'saltar_Esc')
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
            steps.append(name)

    def update(self, frame, state, hud, motion, camera, world, session, steps, failures):
        if frame < 100 or self.finished:
            return
        house = DOORS[self.index]
        local = self.local
        self.local += 1
        if local == 0:
            motion.position = np.asarray(house.door, np.float32)
            motion.velocity[:] = 0
            camera.mode = 1
            camera.yaw = 0.25
            camera.pitch = 0.25
            camera.distance = 5.5
            camera.eye = motion.position + np.array([1.3, 2.4, 5.3])
            camera.target = motion.position + np.array([0, 1, 0])
        if local == 20:
            return output_directory() / 'capturas' / f'puerta_{house.scene}.png'
        if local == 25:
            self._click(hud, steps, failures)
            return
        if local >= LIMIT:
            failures.append('tiempo_' + house.scene)
            self._next()
            return
        if session.door is not None:
            return self._door(state, session, steps)
        if local < 25 or session.busy:
            return
        if self.inside is None:
            if state.scene != house.scene:
                failures.append('entrada_' + house.scene)
                self._next()
                return
            self.inside = local
            motion.position = np.array([0, 0.13, 6.4], np.float32)
            return
        if local == self.inside + 4:
            self._click(hud, steps, failures)
            return
        if local > self.inside + 4:
            if state.scene != 'village':
                failures.append('salida_' + house.scene)
            self._next()
