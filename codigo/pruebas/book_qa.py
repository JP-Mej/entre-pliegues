"Recorrido real de ida/vuelta con capturas de las dos mitades de cada transición."
import numpy as np
from salas.scene_catalog import HOUSE_BY_SCENE
from salas.scenes import interaction
from aplicacion.runtime_paths import output_directory

class BookQA:

    def __init__(self):
        self.stage = 0
        self.idle = 0
        self.captured = set()

    def update(self, frame, state, session, motion, camera, world, steps, failures):
        if session.door is not None:
            session.skip()
        if frame == 25:
            motion.position = np.array(HOUSE_BY_SCENE['garden'].door, np.float32)
            world.opening = 1.0
            if not session.request(state, motion, camera):
                failures.append('book_enter_request')
            else:
                self.stage = 1
                steps.append('book_enter')
        if self.stage == 1 and (not session.busy) and (state.scene == 'garden'):
            self.idle += 1
            if self.idle == 20:
                motion.position = np.array([0, 0.13, 6.4], np.float32)
                if not session.request(state, motion, camera):
                    failures.append('book_exit_request')
                else:
                    self.stage = 2
                    steps.append('book_exit')
        if self.stage == 2 and (not session.busy) and (state.scene == 'village'):
            self.stage = 3
            steps.append('book_complete')
        if session.timer:
            for i, target in enumerate([0.085, 0.235, 0.375, 0.5, 0.625, 0.765, 0.915]):
                key = (self.stage, i)
                if session.progress >= target and key not in self.captured:
                    self.captured.add(key)
                    return output_directory() / 'capturas' / f'libro_viaje_{self.stage}_{i}.png'
        if frame == 390 and self.stage != 3:
            failures.append('book_transition_not_finished')
