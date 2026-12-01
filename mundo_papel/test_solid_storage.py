"""Regresiones del guardado, recuperación y cambios entre salas."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
from main import State, Motion, Camera
from scenes import SceneSession
from scene_catalog import HOUSE_BY_SCENE
from solid_storage import SolidStorage, construction
from book_animation import BOOK_DURATION


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'guardados' / 'taller_solidos.json'
        self.store = SolidStorage(self.path)

    def test_new_file_is_optional(self):
        self.assertIsNone(self.store.load())
        self.assertFalse(self.path.exists())

    def test_full_construction_survives_a_new_process_store(self):
        state = State()
        state.solid_a = 2; state.solid_ax = .7; state.solid_ary = 35.
        state.solid_sy = 1.4; state.solid_quality = 52
        self.assertTrue(self.store.save(construction(state)))
        self.assertEqual(SolidStorage(self.path).load(), construction(state))

    def test_partial_save_uses_defaults_and_clamps_ranges(self):
        self.path.parent.mkdir()
        self.path.write_text(json.dumps({'version': 1, 'construction': {'solid_x': 999}}))
        values = self.store.load()
        self.assertEqual(values['solid_x'], 1.8)
        self.assertEqual(values['solid_quality'], 52)

    def test_unknown_fields_are_not_applied_to_state(self):
        self.path.parent.mkdir()
        self.path.write_text(json.dumps({'version': 1, 'construction': {'scene': 'garden'}}))
        self.assertNotIn('scene', self.store.load())

    def test_corrupt_file_is_preserved_before_recovery(self):
        self.path.parent.mkdir(); self.path.write_text('{roto', encoding='utf-8')
        self.assertIsNone(self.store.load())
        self.assertTrue(self.store.save(construction(State())))
        self.assertEqual(self.path.with_suffix('.invalido.json').read_text(), '{roto')
        self.assertIsNotNone(SolidStorage(self.path).load())

    def test_invalid_numbers_do_not_replace_valid_file(self):
        self.store.save(construction(State())); original = self.path.read_bytes()
        for invalid in [float('nan'), float('inf'), 'texto', True]:
            self.assertFalse(self.store.save({'solid_x': invalid}))
            self.assertEqual(self.path.read_bytes(), original)

    def test_interrupted_atomic_replace_keeps_previous_construction(self):
        self.store.save(construction(State())); original = self.path.read_bytes()
        with patch('solid_storage.os.replace', side_effect=OSError('fallo de disco')):
            self.assertFalse(self.store.save({'solid_x': 1.2}))
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(list(self.path.parent.glob('*.tmp')))

    def test_unwritable_destination_reports_error_without_crashing(self):
        self.path.parent.mkdir(); self.path.mkdir()
        self.assertFalse(self.store.save(construction(State())))
        self.assertTrue(self.store.error)

    def test_drag_is_not_saved_until_committed(self):
        session = SceneSession(Mock(), self.store); state = State(); state.scene = 'lights'
        session.save_solids(state); state.solid_ax = .8
        session.save_solids(state, busy=True)
        self.assertEqual(SolidStorage(self.path).load()['solid_ax'], 0.)
        session.save_solids(state)
        self.assertEqual(SolidStorage(self.path).load()['solid_ax'], .8)

    def test_visits_restore_construction_and_keep_village_state(self):
        state = State(); state.size = (1200,750); state.hour = 18.5; motion = Motion(); camera = Camera()
        village = Mock(opening=1.)
        session = SceneSession(village, self.store)
        def enter():
            motion.position = np.array(HOUSE_BY_SCENE['lights'].door)
            self.assertTrue(session.request(state, motion, camera))
            session.update(BOOK_DURATION*.6, state, motion, camera); session.update(BOOK_DURATION*.6, state, motion, camera)
        with patch('interiors.LightingRoom', return_value=Mock()):
            enter(); state.solid_ax = .9; state.solid_ry = 45.
            motion.position = np.array([0., .13, 6.4])
            session.request(state, motion, camera)
            session.update(BOOK_DURATION*.6, state, motion, camera); session.update(BOOK_DURATION*.6, state, motion, camera)
            self.assertEqual(state.scene, 'village'); self.assertEqual(state.hour, 18.5)
            enter()
            self.assertEqual(state.solid_ax, .9); self.assertEqual(state.solid_ry, 45.)


if __name__ == '__main__':
    unittest.main()
