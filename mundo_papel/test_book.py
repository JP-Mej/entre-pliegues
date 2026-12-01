import unittest
from math import pi
from unittest.mock import patch
import numpy as np
from main import State,Motion,Camera
from scenes import SceneSession,DOOR
from world import PaperWorld
from book_animation import BOOK_DURATION,closure
from book_transition import fold_matrix,split_geometry
from math3d import translate
from geometry import cube
from book_geometry import page_height,page_block,rounded_slab,SPINE

class BookTests(unittest.TestCase):
    def test_covers_close_then_open_with_a_closed_interval_for_scene_change(self):
        self.assertEqual(closure(0),0);self.assertEqual(closure(1),0)
        self.assertEqual(closure(.44),1);self.assertEqual(closure(.56),1)
        values=[closure(t) for t in np.linspace(0,.44,30)]
        self.assertTrue(all(a<=b for a,b in zip(values,values[1:])))
    def test_page_pivots_are_fixed_and_models_remain_invertible(self):
        for progress in np.linspace(0,1,41):
            for side in (-1,1):
                model=fold_matrix(side,progress,True)
                self.assertTrue(np.isfinite(model).all());self.assertAlmostEqual(np.linalg.det(model),1.,places=5)
    def test_page_channel_is_centered_on_cover_and_below_the_playable_surface(self):
        self.assertLess(page_height(SPINE),page_height(SPINE+2))
        for left,right in [(-19.5,7.93),(8.07,35.5)]:
            v,i=page_block(left,right)
            self.assertTrue(np.isfinite(v).all());self.assertLessEqual(v[:,1].max(),0)
            self.assertGreaterEqual(v[:,1].min(),-.601)
    def test_cover_has_rounded_outline_and_real_thickness(self):
        v,i=rounded_slab(56.5,23.1,.18)
        self.assertAlmostEqual(float(v[:,1].max()-v[:,1].min()),.18,places=5)
        self.assertFalse(np.any((abs(v[:,0])>28.24)&(abs(v[:,2])>11.54)))
    def test_scene_switch_occurs_while_both_covers_are_closed(self):
        world=PaperWorld.__new__(PaperWorld);world.opening=1
        state=State();motion=Motion();motion.position=DOOR.copy();camera=Camera()
        session=SceneSession(world)
        with patch('scenes.MirrorRoom',return_value=object()):
            self.assertTrue(session.request(state,motion,camera))
            session.update(BOOK_DURATION*.49,state,motion,camera);self.assertEqual(state.scene,'village')
            session.update(BOOK_DURATION*.02,state,motion,camera);self.assertEqual(state.scene,'mirrors')
            self.assertEqual(closure(session.progress),1.)
            self.assertFalse(session.request(state,motion,camera))
            session.update(BOOK_DURATION,state,motion,camera);self.assertEqual(session.timer,0)
            self.assertEqual(session.events,['enter_mirrors'])

    def test_triangle_split_respects_spine_and_preserves_input_and_uv(self):
        vertices,indices=cube();before=vertices.copy()
        for side in (-1,1):
            v,i=split_geometry(vertices,indices,translate(SPINE,0,0),side)
            self.assertTrue(((v[:,0]-SPINE)*side>=-1e-6).all())
            self.assertTrue(np.isfinite(v).all());self.assertTrue(((v[:,6:]>=0)&(v[:,6:]<=1)).all())
            np.testing.assert_allclose(np.linalg.norm(v[:,3:6],axis=1),1,atol=1e-5)
        np.testing.assert_array_equal(before,vertices)
    def test_actual_scene_geometry_returns_to_original_pose_at_each_end(self):
        for side in (-1,1):
            np.testing.assert_allclose(fold_matrix(side,0),np.eye(4),atol=1e-6)
            np.testing.assert_allclose(fold_matrix(side,1),np.eye(4),atol=1e-6)
        # La encuadernación conserva grosor mientras las estructuras se aplanan.
        self.assertAlmostEqual(np.linalg.det(fold_matrix(1,.5,True)),1.,places=5)
        self.assertLess(np.linalg.det(fold_matrix(1,.5,False)),.03)

if __name__=='__main__':unittest.main()
