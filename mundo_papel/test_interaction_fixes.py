"""Regresiones de las incidencias observadas: atravesamientos, mouse y encuadre."""
import unittest
from collections import deque
from math import pi
import numpy as np
import pygame
from main import State,Motion,Camera
from world import PaperWorld
from collisions import VILLAGE_OBSTACLES,Obstacle
from scene_catalog import HOUSES
from solid_editor import SolidEditor,project,snapshot,plane_hit
from csg_geometry import operand_matrix,workshop_root
from math3d import look_at,perspective
from view_layout import garden_bounds

class CollisionFixTests(unittest.TestCase):
    def setUp(self):
        self.world=PaperWorld.__new__(PaperWorld);self.world.opening=1

    def test_all_catalogued_objects_are_solid(self):
        for obstacle in VILLAGE_OBSTACLES:
            self.assertFalse(self.world.walkable(obstacle.x,obstacle.z),obstacle.name)

    def test_folding_does_not_disable_static_object_collisions(self):
        self.world.opening=.1
        for p in ((4.3,-.4),(26,3.3),(12,6)):
            self.assertFalse(self.world.walkable(*p))

    def test_windmill_blades_and_post_keep_body_at_safe_distance(self):
        for x in (3.,4.3,5.5):
            m=Motion();m.position=np.array([x,.13,2.],np.float32)
            for _ in range(90):m.update(1/30,(0,1),(0,0,-1),self.world,True)
            self.assertGreaterEqual(float(m.position[2]),.65)

    def test_thin_obstacles_cannot_be_tunnelled_at_low_fps(self):
        class Floor:
            def ground(self,x,z):return .13
            def walkable(self,x,z):return not Obstacle('poste',0,0,.06,.06).blocks(x,z)
        m=Motion();m.position=np.array([-1.,.13,0.],np.float32)
        m.update(.5,(1,0),(0,0,-1),Floor(),True)
        self.assertLess(float(m.position[0]),-.61)

    def test_walking_on_hill_follows_the_rendered_surface(self):
        self.assertAlmostEqual(self.world.ground(12.5,-4),.83)
        self.assertAlmostEqual(self.world.ground(8,-4),.13)
        m=Motion();m.position=np.array([12.5,.13,-4.],np.float32)
        m.update(.016,(0,0),(0,0,-1),self.world)
        self.assertAlmostEqual(float(m.position[1]),.83,places=5)

    def test_all_doors_workshop_and_bridge_remain_connected(self):
        # Malla de navegación independiente del movimiento por fotogramas.
        step=.25;xs=np.arange(-18.5,34.51,step);zs=np.arange(-7,9.71,step)
        free=np.ones((len(xs),len(zs)),bool);x,z=np.meshgrid(xs,zs,indexing='ij')
        free&=(x>-18.5)&(x<34.5)&(z>-7)&(z<9.7)
        for o in VILLAGE_OBSTACLES:
            free&=np.maximum(abs(x-o.x)-o.hx,0)**2+np.maximum(abs(z-o.z)-o.hz,0)**2>=.56**2
        def cell(p):return (int(round((p[0]-xs[0])/step)),int(round((p[1]-zs[0])/step)))
        start=cell((-5,6.5));seen={start};queue=deque([start])
        while queue:
            a,b=queue.popleft()
            for i,j in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                if 0<=i<len(xs) and 0<=j<len(zs) and free[i,j] and (i,j) not in seen:
                    seen.add((i,j));queue.append((i,j))
        for point in [(h.door[0],h.door[2]) for h in HOUSES]+[(26,5.5),(0,2.4),(12,7.9)]:
            self.assertIn(cell(point),seen,str(point))

class MouseFixTests(unittest.TestCase):
    def setUp(self):
        self.state=State();self.state.scene='lights';self.state.solid_edit=True
        self.editor=SolidEditor();self.editor.observe(self.state)
        self.size=(1200,760);self.view=look_at([3,5,8],[0,2.35,.2]);self.projection=perspective(48,1200/760)
        self.editor.layout(self.state,self.view,self.projection,self.size)
    def event(self,kind,pos,**kwargs):
        return self.editor.handle_event(pygame.event.Event(kind,pos=pos,**kwargs),self.state)
    def test_direct_drag_moves_xz_and_retains_height(self):
        self.editor.handles=[];self.state.solid_x=1.3
        self.editor.observe(self.state)
        self.editor.undo_stack=[]
        self.editor.layout(self.state,self.view,self.projection,self.size);self.editor.handles=[]
        pivot=(workshop_root(self.state)@operand_matrix(self.state,'b'))[:3,3]
        p=project(pivot,self.editor.vp,self.size);q=p+np.array([25.,12.])
        y=self.state.solid_y;before=snapshot(self.state)
        self.event(pygame.MOUSEBUTTONDOWN,p,button=1)
        self.assertIsNotNone(self.editor.drag)
        self.event(pygame.MOUSEMOTION,q,rel=(25,12))
        self.event(pygame.MOUSEBUTTONUP,q,button=1);self.editor.observe(self.state)
        self.assertEqual(self.state.solid_y,y)
        self.assertNotEqual(snapshot(self.state),before)
        self.assertEqual(len(self.editor.undo_stack),1)
        self.editor.command('solid_undo',None,self.state,None)
        self.assertEqual(snapshot(self.state),before)
    def test_shift_precision_does_not_jump_when_pressed_mid_drag(self):
        h=next(h for h in self.editor.handles if h['axis']==0);p=h['start']+.8*(h['end']-h['start'])
        self.event(pygame.MOUSEBUTTONDOWN,p,button=1)
        q=p+np.array([20.,0.]);self.event(pygame.MOUSEMOTION,q,rel=(20,0),mod=0)
        before=self.state.solid_x
        self.event(pygame.MOUSEMOTION,q,rel=(0,0),mod=pygame.KMOD_SHIFT)
        self.assertAlmostEqual(self.state.solid_x,before,places=6)
        self.event(pygame.MOUSEMOTION,q+[10,0],rel=(10,0),mod=pygame.KMOD_SHIFT)
        self.assertGreater(self.state.solid_x,before)
        self.assertLess(self.state.solid_x-before,.08)
    def test_rotation_is_continuous_below_old_sample_step(self):
        self.state.solid_tool='rotate';self.editor.layout(self.state,self.view,self.projection,self.size)
        h=next(h for h in self.editor.handles if h['axis']==2);self.editor.handles=[h]
        def point(angle):return project(h['pivot']+h['radius']*(np.cos(angle)*h['u']+np.sin(angle)*h['v']),self.editor.vp,self.size)
        p=point(.8);self.event(pygame.MOUSEBUTTONDOWN,p,button=1)
        self.event(pygame.MOUSEMOTION,point(.95),rel=(0,0));before=self.state.solid_rz
        self.event(pygame.MOUSEMOTION,point(.95+.3*pi/180),rel=(0,0))
        self.assertAlmostEqual(self.state.solid_rz-before,.3,places=3)
    def test_click_without_motion_creates_no_undo(self):
        h=self.editor.handles[0];p=h['end'];self.event(pygame.MOUSEBUTTONDOWN,p,button=1)
        self.event(pygame.MOUSEBUTTONUP,p,button=1);self.editor.observe(self.state)
        self.assertEqual(self.editor.undo_stack,[]);self.assertEqual(self.editor.gesture_count,0)
    def test_recenter_targets_selected_transformed_operand(self):
        camera=Camera();self.state.solid_x=1.6
        self.editor.command('solid_focus',None,self.state,camera)
        expected=(workshop_root(self.state)@operand_matrix(self.state,'b'))[:3,3]
        np.testing.assert_allclose(camera.editor_target,expected)

class GardenFrameTests(unittest.TestCase):
    def test_curve_controls_and_surfaces_fit_beside_panel_at_all_ranges(self):
        for size in ((800,560),(1200,750),(1888,968)):
            for panel in (False,True):
                for lift,spread in ((1.8,2),(4.3,5),(5.4,6.5)):
                    state=State();state.scene='garden';state.inspector=panel;state.size=size
                    state.garden_lift=lift;state.garden_spread=spread
                    c=Camera();c.mode=6;view,projection=c.update(10,state,np.zeros(3),0)
                    scale=min(1.,size[0]/1100,size[1]/760)
                    for p in garden_bounds(state):
                        pixel=project(p,projection@view,size)
                        self.assertIsNotNone(pixel)
                        self.assertGreater(pixel[0],20*scale)
                        self.assertLess(pixel[0],size[0]-(410 if panel else 20)*scale)
                        self.assertGreater(pixel[1],90*scale)
                        self.assertLess(pixel[1],size[1]-105*scale)

if __name__=='__main__':unittest.main()
