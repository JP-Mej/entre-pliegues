"Recorrido reproducible de apertura local y cierre al abandonar una zona."
import numpy as np
import pygame
from aplicacion.runtime_paths import output_directory
from salas.scene_catalog import HOUSE_BY_SCENE

class ContextQA:

    def update(self, frame, state, hud, motion, camera, world, steps, failures, session=None):
        if session is not None and session.door is not None:
            session.skip()
        if frame % 6:
            return
        frame //= 6
        if frame in (45, 150):
            house = HOUSE_BY_SCENE['museum' if frame == 45 else 'mirrors']
            motion.position = np.array(house.door, np.float32)
            world.opening = 1.0
        if frame in (105, 225):
            motion.position = np.array([0, 0.13, 6.4], np.float32)
        clicks = {20: 'menu', 30: 'quick_1', 40: 'menu_close', 90: 'context_controls', 95: 'material_5', 108: 'interact', 195: 'context_controls', 205: 'tab_Luces', 215: 'close_panel', 230: 'interact'}
        if frame in clicks:
            name = clicks[frame]
            control = next((c for c in hud.controls if c['id'] == name), None)
            if control:
                point = tuple((round(v * hud.scale) for v in control['hit'].center))
                for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                    pygame.event.post(pygame.event.Event(kind, pos=point, button=1))
                steps.append(name)
            else:
                failures.append(name)
        if frame in (50, 155):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e))
        ids = {c['id'] for c in hud.controls}
        if frame in (10, 140, 270) and (state.inspector or 'material_4' in ids or 'context_controls' in ids):
            failures.append('remote_controls_' + str(frame))
        if frame == 85 and (state.scene != 'museum' or 'context_controls' not in ids or state.inspector):
            failures.append('museum_not_contextual')
        if frame == 100 and 'material_4' not in ids:
            failures.append('museum_panel_missing')
        if frame == 140 and state.scene != 'village':
            failures.append('museum_return_failed')
        if frame == 190:
            if state.scene != 'mirrors' or state.inspector:
                failures.append('room_entry_not_clean')
        if frame == 270 and state.scene != 'village':
            failures.append('return_failed')
        if frame in (10, 25, 87, 100, 140, 200, 250):
            return output_directory() / 'capturas' / f'contexto_ui_{frame}.png'
