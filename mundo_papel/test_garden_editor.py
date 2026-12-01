"""Gestos reales y extremos invariantes del editor de la curva."""
import unittest
from unittest.mock import patch
import numpy as np
import pygame
from main import State,Camera
from garden_math import state_curve_points,set_control,casteljau_levels
from garden_editor import GardenEditor
from solid_editor import project
from ui_actions import apply_action
from math3d import bezier


class GardenEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):pygame.init();pygame.display.set_mode((1000,700))
    @classmethod
    def tearDownClass(cls):pygame.quit()
    def setUp(self):
        self.state=State();self.state.scene='garden';self.state.size=(1000,700)
        self.camera=Camera();self.camera.eye=np.array([0.,3.7,7.3]);self.camera.target=np.array([0.,2.7,-1.5])
        view,projection=self.camera.update(0,self.state,np.array([0,.13,4.7]),0)
        self.editor=GardenEditor();self.editor.layout(self.state,view,projection,self.state.size)
    def event(self,kind,pos=None,**kwargs):
        if pos is not None:kwargs['pos']=tuple(pos)
        return self.editor.handle_event(pygame.event.Event(kind,**kwargs),self.state)
    def test_drag_moves_only_selected_control_and_follows_cursor(self):
        before=state_curve_points(self.state).copy()
        for index,offset in ((1,np.array([40.,30.])),(2,np.array([-50.,20.]))):
            start=self.editor.points[index];end=start+offset
            self.assertTrue(self.event(pygame.MOUSEBUTTONDOWN,start,button=1))
            self.assertTrue(self.event(pygame.MOUSEMOTION,end,rel=offset,buttons=(1,0,0)))
            point=state_curve_points(self.state)[index]
            np.testing.assert_allclose(project(point,self.editor.vp,self.editor.size),end,atol=.01)
            self.event(pygame.MOUSEBUTTONUP,end,button=1)
        after=state_curve_points(self.state)
        np.testing.assert_array_equal(after[[0,3]],before[[0,3]])
        self.assertFalse(np.array_equal(after[1:3],before[1:3]))
        self.assertEqual(self.editor.gesture_count,2)
        for t in np.linspace(0,1,11):
            np.testing.assert_allclose(casteljau_levels(after,t)[-1][0],bezier(after,t),atol=1e-5)
    def test_fixed_endpoints_cannot_be_dragged_or_set(self):
        before=state_curve_points(self.state)
        for index in (0,3):
            self.assertTrue(self.event(pygame.MOUSEBUTTONDOWN,self.editor.points[index],button=1))
            self.assertIsNone(self.editor.drag)
            with self.assertRaises(ValueError):set_control(self.state,index,(0,1,0))
        np.testing.assert_array_equal(state_curve_points(self.state),before)
    def test_escape_focus_loss_and_resize_restore_start(self):
        for event,kwargs in ((pygame.KEYDOWN,dict(key=pygame.K_ESCAPE)),(pygame.WINDOWFOCUSLOST,{}),(pygame.WINDOWRESIZED,dict(x=800,y=600))):
            start=self.editor.points[1]
            self.event(pygame.MOUSEBUTTONDOWN,start,button=1)
            self.event(pygame.MOUSEMOTION,start+[15,15],rel=(15,15),buttons=(1,0,0))
            self.assertIsNotNone(self.state.garden_p1)
            self.event(event,**kwargs)
            self.assertIsNone(self.state.garden_p1);self.assertIsNone(self.editor.drag)
    def test_depth_edits_only_selected_point_and_reset_preserves_other(self):
        original=state_curve_points(self.state)
        apply_action('garden_select',2,self.state,self.camera)
        apply_action('garden_depth',-3.,self.state,self.camera)
        changed=state_curve_points(self.state)
        np.testing.assert_array_equal(changed[[0,1,3]],original[[0,1,3]])
        self.assertEqual(changed[2,2],-3.)
        apply_action('garden_restore_point',None,self.state,self.camera)
        np.testing.assert_array_equal(state_curve_points(self.state),original)
    def test_clamps_and_rejects_nonfinite_positions(self):
        set_control(self.state,1,[100,-10,-100])
        np.testing.assert_allclose(self.state.garden_p1,[6.5,.55,-6.7])
        with self.assertRaises(ValueError):set_control(self.state,1,[0,float('nan'),0])
    def test_shift_is_incremental_precision(self):
        start=self.editor.points[1]
        self.event(pygame.MOUSEBUTTONDOWN,start,button=1)
        with patch('pygame.key.get_mods',return_value=pygame.KMOD_SHIFT):
            self.event(pygame.MOUSEMOTION,start+[50,0],rel=(50,0),buttons=(1,0,0))
        point=state_curve_points(self.state)[1]
        np.testing.assert_allclose(project(point,self.editor.vp,self.editor.size),start+[10,0],atol=.01)


if __name__=='__main__':unittest.main()
