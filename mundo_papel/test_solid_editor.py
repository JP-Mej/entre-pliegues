"""Verifica gestos reales, selección, historial y geometría transformada."""
import unittest
from math import pi
import numpy as np
import pygame
from main import State,Camera
from solid_editor import SolidEditor,snapshot,project,screen_ray,ray_primitive
from csg_geometry import build_solid,operand_matrix,workshop_root
from math3d import look_at,perspective,translate,scale,rotate

class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):pygame.font.init()
    def test_manipulators_render_all_tools(self):
        for tool in ['move','rotate','scale']:
            self.s.solid_tool=tool
            image=pygame.Surface(self.size,pygame.SRCALPHA)
            self.e.draw(image,self.s,self.view,self.proj)
            self.assertGreater(pygame.surfarray.array_alpha(image).sum(),1000)
    def setUp(self):
        self.s=State();self.s.scene='lights';self.s.solid_edit=True
        self.e=SolidEditor();self.e.observe(self.s);self.size=(1200,760)
        self.view=look_at([3,5,8],[0,2.35,.2]);self.proj=perspective(48,1200/760)
        self.layout()
    def layout(self):self.e.layout(self.s,self.view,self.proj,self.size)
    def event(self,kind,**kw):return self.e.handle_event(pygame.event.Event(kind,**kw),self.s)
    def gesture(self,axis=0,amount=.3,cancel=False):
        self.layout();h=next(h for h in self.e.handles if h['axis']==axis)
        if 'points' in h:p=h['points'][18];q=h['points'][24]
        else:p=h['start']+.8*(h['end']-h['start']);q=p+amount*(h['end']-h['start'])
        self.event(pygame.MOUSEBUTTONDOWN,button=1,pos=p)
        self.assertIsNotNone(self.e.drag)
        self.event(pygame.MOUSEMOTION,pos=q,rel=(0,0));self.e.observe(self.s,True)
        if cancel:self.event(pygame.KEYDOWN,key=pygame.K_ESCAPE,mod=0)
        else:self.event(pygame.MOUSEBUTTONUP,button=1,pos=q)
        self.e.observe(self.s)
    def test_move_each_operand_without_changing_other(self):
        for selected,field,other in [('a','solid_ax','solid_x'),('b','solid_x','solid_ax')]:
            self.s.solid_selected=selected;before=getattr(self.s,field);unchanged=getattr(self.s,other)
            self.gesture();self.assertGreater(getattr(self.s,field),before)
            self.assertEqual(getattr(self.s,other),unchanged)
    def test_nonuniform_scale_preserves_unselected_axes(self):
        self.s.solid_tool='scale';self.gesture(0)
        self.assertGreater(self.s.solid_sx,1);self.assertEqual(self.s.solid_sy,1);self.assertEqual(self.s.solid_sz,1)
    def test_uniform_scale_changes_all_axes(self):
        self.s.solid_tool='scale';self.gesture(3)
        self.assertGreater(self.s.solid_sx,1);self.assertEqual(self.s.solid_sx,self.s.solid_sy);self.assertEqual(self.s.solid_sy,self.s.solid_sz)
    def test_rotation_changes_euler_axis(self):
        self.s.solid_tool='rotate';self.gesture(2)
        self.assertGreater(abs(self.s.solid_rz),5);self.assertEqual(self.s.solid_angle,0)
    def test_escape_restores_drag_and_creates_no_history(self):
        before=snapshot(self.s);self.gesture(cancel=True)
        self.assertEqual(snapshot(self.s),before);self.assertFalse(self.s.solid_dragging);self.assertEqual(self.e.undo_stack,[])
    def test_focus_loss_cancels_drag(self):
        self.layout();h=self.e.handles[0];p=h['end'];before=snapshot(self.s)
        self.event(pygame.MOUSEBUTTONDOWN,button=1,pos=p)
        self.event(pygame.MOUSEMOTION,pos=p+20,rel=(20,20))
        self.event(pygame.WINDOWFOCUSLOST)
        self.assertEqual(snapshot(self.s),before);self.assertIsNone(self.e.drag)
    def test_whole_drag_is_one_undo_redo_transaction(self):
        before=snapshot(self.s);self.gesture();after=snapshot(self.s)
        self.assertEqual(len(self.e.undo_stack),1)
        self.e.command('solid_undo',None,self.s,None);self.assertEqual(snapshot(self.s),before)
        self.e.command('solid_redo',None,self.s,None);self.assertEqual(snapshot(self.s),after)
    def test_edit_after_undo_clears_redo(self):
        self.gesture();self.e.command('solid_undo',None,self.s,None);self.gesture(amount=.15)
        self.assertEqual(self.e.redo_stack,[])
    def test_snap_and_positive_scale_limits(self):
        self.s.solid_snap=True;self.gesture(amount=.23)
        self.assertAlmostEqual(self.s.solid_x*10,round(self.s.solid_x*10))
        self.s.solid_tool='scale';self.gesture(0,amount=-10)
        self.assertGreaterEqual(self.s.solid_sx,.4)
    def test_click_selects_piece_by_ray(self):
        self.s.solid_x=1.8;self.layout()
        matrix=workshop_root(self.s)@operand_matrix(self.s,'b')
        p=project(matrix[:3,3],self.proj@self.view,self.size)
        self.s.solid_selected='a';self.e.handles=[]
        self.event(pygame.MOUSEBUTTONDOWN,button=1,pos=p)
        self.assertEqual(self.s.solid_selected,'b');self.assertIsNotNone(self.e.drag)
        self.event(pygame.MOUSEBUTTONUP,button=1,pos=p)
        self.assertEqual(self.e.gesture_count,0)
    def test_empty_click_does_not_start_a_drag(self):
        self.assertTrue(self.event(pygame.MOUSEBUTTONDOWN,button=1,pos=(1190,5)))
        self.assertIsNone(self.e.drag)
    def test_shortcuts_do_not_leak_to_walk_or_lighting(self):
        self.assertTrue(self.event(pygame.KEYDOWN,key=pygame.K_e,mod=0))
        self.assertTrue(self.event(pygame.KEYDOWN,key=pygame.K_w,mod=0))
        self.assertFalse(self.event(pygame.KEYDOWN,key=pygame.K_F12,mod=0))
    def test_editor_does_not_intercept_other_houses(self):
        self.s.scene='mirrors';self.assertFalse(self.event(pygame.MOUSEBUTTONDOWN,button=1,pos=(500,300)))
    def test_small_window_and_side_view_projections_remain_finite(self):
        for size,eye in [((800,560),[0,3,7]),((1920,1080),[7,3,0])]:
            self.e.layout(self.s,look_at(eye,[0,2.35,.2]),perspective(48,size[0]/size[1]),size)
            self.assertGreaterEqual(len(self.e.handles),2)
            for h in self.e.handles:self.assertTrue(np.isfinite(h['end']).all())
    def test_history_is_preserved_when_leaving_and_returning(self):
        self.gesture();self.s.scene='village';self.e.observe(self.s)
        self.assertEqual(len(self.e.undo_stack),1)
        self.s.scene='lights';self.e.observe(self.s)
        self.e.command('solid_undo',None,self.s,None)
        self.assertEqual(self.s.solid_x,.65)
    def test_restore_resets_all_transforms_of_selected_piece_only(self):
        self.s.solid_x=-1.;self.s.solid_sx=1.4;self.s.solid_ry=45.;self.s.solid_ax=.8
        self.e.command('solid_restore',None,self.s,None)
        self.assertEqual((self.s.solid_x,self.s.solid_sx,self.s.solid_ry),(.65,1.,0.))
        self.assertEqual(self.s.solid_ax,.8)

class TransformedGeometryTests(unittest.TestCase):
    def test_ray_hits_transformed_primitives_and_caps(self):
        for kind in range(3):
            m=translate(1,2,0)@rotate(.4,'z')@scale(.7,1.5,1.1)
            distance=ray_primitive(np.array([1,2,10]),np.array([0,0,-1]),m,kind)
            self.assertIsNotNone(distance);self.assertGreater(distance,8)
            self.assertIsNone(ray_primitive(np.array([8,2,10]),np.array([0,0,-1]),m,kind))
        self.assertAlmostEqual(ray_primitive(np.array([0,5,0]),np.array([0,-1,0]),np.eye(4),2),3.8)
    def test_general_transform_preserves_scaled_analytic_volume(self):
        m=translate(.3,-.2,.6)@rotate(.5,'z')@rotate(.4,'y')@scale(.65,1.3,.9)
        for kind,volume in [(0,2.24**3),(1,4*pi*1.14**3/3),(2,pi*.9**2*2.4)]:
            mesh=build_solid(kind,kind,0,resolution=36,transform_a=m,transform_b=m)
            self.assertTrue(mesh.closed)
            self.assertAlmostEqual(mesh.volume,volume*.65*1.3*.9,delta=.15)
    def test_both_rotated_nonuniform_operands_all_boolean_operations(self):
        a=translate(-.3,.15,0)@rotate(.3,'z')@scale(.8,1.2,.9)
        b=translate(.5,0,.1)@rotate(.6,'y')@rotate(.5,'x')@scale(.8,1.1,.7)
        for op in range(4):
            mesh=build_solid(0,2,op,resolution=24,transform_a=a,transform_b=b)
            self.assertTrue(mesh.closed);self.assertGreater(mesh.volume,0)
    def test_degenerate_transform_is_rejected(self):
        with self.assertRaises(ValueError):build_solid(transform_a=scale(0))

if __name__=='__main__':unittest.main()
