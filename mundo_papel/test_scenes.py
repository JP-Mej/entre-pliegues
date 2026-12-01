"""Regresiones de viajes, colisiones, cámaras interiores y tamaños de pantalla."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import pygame
from main import State,Motion,Camera
from world import PaperWorld
from scenes import SceneSession,MirrorRoom,ROOM_MIRRORS,DOOR,interaction
from windowing import initial_size
from math3d import look_at,perspective
from planar import MIRRORS,reflection_matrix
from hud import HUD
from ui_actions import apply_action
from room_settings import room_preset,room_parameter,CEILING_BOTTOM
from book_animation import BOOK_DURATION

class SceneTests(unittest.TestCase):
    def setUp(self):
        self.world=PaperWorld.__new__(PaperWorld);self.world.opening=1
        self.world.colliders=[(-12,-3,1.9,2.6),(-7,-4,1.6,2.5),(-16,1,1.6,2.4)]
        self.room=MirrorRoom.__new__(MirrorRoom)
        self.state=State();self.state.size=(1200,750)
        self.motion=Motion();self.camera=Camera()
        self.session=SceneSession(self.world)

    def enter(self):
        self.motion.position=DOOR.copy()
        with patch('scenes.MirrorRoom',return_value=self.room):
            self.assertTrue(self.session.request(self.state,self.motion,self.camera))
            self.session.update(BOOK_DURATION*.51,self.state,self.motion,self.camera)
            self.session.update(BOOK_DURATION*.5,self.state,self.motion,self.camera)

    def test_door_only_works_near_front_and_on_ground(self):
        self.assertTrue(interaction('village',DOOR))
        for p in [(-7,.13,-5),(-5,.13,-2.9),(-7,1,-2.9),(-7,.13,0)]:
            self.assertFalse(interaction('village',p))
        self.assertFalse(interaction('village',DOOR,free=True))
        self.assertFalse(interaction('village',DOOR,opening=.5))

    def test_house_door_can_be_reached_without_crossing_wall(self):
        # Rodear la escultura de la plaza en vez de atravesar su volumen.
        for x in np.linspace(-5,-7,80):self.assertTrue(self.world.walkable(float(x),6.5))
        for z in np.linspace(6.5,-2.9,200):self.assertTrue(self.world.walkable(-7,float(z)))

    def test_entry_switches_once_and_spawn_is_walkable(self):
        self.enter();self.assertEqual(self.state.scene,'mirrors')
        self.assertIs(self.session.active,self.room)
        self.assertTrue(self.room.walkable(*self.motion.position[[0,2]]))
        self.assertEqual(self.session.events,['enter_mirrors'])
        self.assertEqual(self.session.timer,0)

    def test_round_trip_preserves_state_and_window_resize(self):
        self.state.hour=18.5;self.state.inspector=True;self.camera.yaw=1.2
        self.motion.position=DOOR.copy()
        original=copy.deepcopy(self.camera.__dict__)
        self.enter();self.state.size=(900,650);self.state.hour=5
        self.motion.position=np.array([0,.13,6.5],np.float32)
        self.assertTrue(self.session.request(self.state,self.motion,self.camera))
        self.session.update(BOOK_DURATION*.6,self.state,self.motion,self.camera);self.session.update(BOOK_DURATION*.4,self.state,self.motion,self.camera)
        self.assertEqual(self.state.scene,'village');self.assertEqual(self.state.hour,18.5)
        self.assertEqual(self.state.size,(900,650));self.assertTrue(self.state.inspector)
        np.testing.assert_allclose(self.motion.position,DOOR)
        np.testing.assert_allclose(self.camera.eye,original['eye']);self.assertEqual(self.camera.yaw,1.2)
        self.assertEqual(self.session.events,['enter_mirrors','return_village'])

    def test_transition_cannot_be_retriggered(self):
        self.motion.position=DOOR.copy();self.assertTrue(self.session.request(self.state,self.motion,self.camera))
        self.assertFalse(self.session.request(self.state,self.motion,self.camera))
        self.assertEqual(self.state.scene,'village');self.assertGreater(self.session.fade,0-.001)
        self.session.update(BOOK_DURATION*.25,self.state,self.motion,self.camera);self.assertAlmostEqual(self.session.fade,.5)

    def test_no_entry_from_remote_position(self):
        self.assertFalse(self.session.request(self.state,self.motion,self.camera))

    def test_exit_requires_door(self):
        self.assertFalse(interaction('mirrors',(0,.13,0)))
        self.assertTrue(interaction('mirrors',(0,.13,6.5)))
        self.assertFalse(interaction('mirrors',(3,.13,6.5)))

    def test_village_mirror_is_solid_on_both_sides_even_when_disabled(self):
        m=MIRRORS[0];x,_,z=m.center
        for delta in [0,.1,-.1,.35,-.35]:self.assertFalse(self.world.walkable(x,z+delta))
        self.assertTrue(self.world.walkable(x,z+.9))
        self.assertTrue(self.world.walkable(x+3.6,z))
        self.world.opening=.1;self.assertFalse(self.world.walkable(x,z))

    def test_sprinting_cannot_tunnel_through_village_mirror(self):
        self.motion.position=np.array([-1.8,.13,-4.7],np.float32)
        for _ in range(60):self.motion.update(.05,(0,1,0),(0,0,-1),self.world,True)
        self.assertGreater(self.motion.position[2],-5.14)

    def test_room_walls_and_pedestals_are_solid(self):
        for p in [(-7.6,0),(7.6,0),(0,-7.6),(0,7.6),(-3,-3),(3,-3),(0,.5)]:
            self.assertFalse(self.room.walkable(*p))
        for p in [(0,5),(-5,0),(5,0),(0,-5)]:self.assertTrue(self.room.walkable(*p))

    def test_water_remains_walkable(self):self.assertFalse(MIRRORS[1].blocks(5.8,-3.5))

    def test_rotated_mirrors_match_planes_and_reflection(self):
        corners=np.array([[-.5,-.5,0,1],[.5,.5,0,1]]).T
        for m in ROOM_MIRRORS:
            points=m.model@corners
            np.testing.assert_allclose(m.plane@points,0,atol=1e-5)
            np.testing.assert_allclose(reflection_matrix(m.plane)@points,points,atol=1e-5)
            self.assertGreater(np.linalg.det(m.model[:3,:3]),0)
            self.assertTrue(m.blocks(m.center[0],m.center[2]))

    def test_three_room_mirrors_are_visible_from_center(self):
        eye=(0,3,4)
        for m in ROOM_MIRRORS:
            self.assertTrue(m.visible(perspective(48,1.6)@look_at(eye,m.center),eye))

    def test_room_cameras_stay_inside_walls(self):
        self.state.scene='mirrors';self.state.size=(1200,750)
        for mode in [0,1,3,4,5,6,7]:
            self.camera.select_view(mode)
            for _ in range(90):
                view,proj=self.camera.update(1/60,self.state,np.array([0,.13,5]),1)
                self.assertTrue(np.isfinite(view).all());self.assertTrue(np.isfinite(proj).all())
                self.assertLessEqual(abs(self.camera.eye[0]),7.35+.001)
                self.assertLessEqual(abs(self.camera.eye[2]),7.35+.001)

    def test_screen_sizes_fit_work_area(self):
        for area in [(1920,1040),(1366,728),(1280,672),(800,560),(3840,2120),(1024,1280)]:
            for requested in [(None,None),(1440,900),(1920,None),(None,900)]:
                w,h=initial_size(area,*requested)
                self.assertGreater(w,0);self.assertGreater(h,0)
                self.assertLessEqual(w,area[0]-32);self.assertLessEqual(h,area[1]-64)

    def test_invalid_window_sizes_are_rejected(self):
        for size in [(0,900),(-1,100),(100,-2)]:
            with self.assertRaises(ValueError):initial_size((1920,1080),*size)

    def test_closed_ceiling_covers_all_room_and_casts_shadows(self):
        boxes=[]
        with patch.object(self.room,'box',side_effect=lambda p,size,color,**props:boxes.append((p,size,props))),patch.object(self.room,'box_matrix'),patch.object(self.room,'add'):
            self.room.static_build()
        ceiling=next(b for b in boxes if b[2].get('ceiling'))
        self.assertGreaterEqual(ceiling[1][0],16.3);self.assertGreaterEqual(ceiling[1][2],16.3)
        self.assertAlmostEqual(ceiling[0][1]-ceiling[1][1]/2,CEILING_BOTTOM)
        self.assertTrue(ceiling[2].get('cast',True))

    def test_free_camera_cannot_escape_through_ceiling(self):
        self.state.scene='mirrors';self.state.free=True;self.camera.enter_free()
        for _ in range(300):self.camera.update(.05,self.state,np.zeros(3),0,(0,0,1),True)
        self.assertAlmostEqual(float(self.camera.eye[1]),CEILING_BOTTOM-.45,places=4)

    def test_room_presets_are_distinct_and_keep_outdoor_hour(self):
        self.state.scene='mirrors';self.state.hour=18.5;levels=[]
        for i in range(3):
            self.state.light(i);levels.append((self.state.ambient,self.state.point_power,self.state.lamp_power))
            self.assertEqual(self.state.hour,18.5);self.assertFalse(self.state.day_cycle)
            self.assertEqual(self.state.sun_power,0)
        self.assertGreater(levels[0][0],levels[1][0]);self.assertGreater(levels[1][0],levels[2][0])
        self.assertGreater(levels[0][1],levels[2][1])

    def test_room_parameters_are_bounded_and_reject_nan(self):
        for field,expected in [('ambient',.85),('point_power',16.),('lamp_height',6.),('lamp_power',60.)]:
            room_parameter(self.state,field,1000);self.assertEqual(getattr(self.state,field),expected)
        self.assertEqual(self.state.room_preset,-1)
        for v in [float('nan'),float('inf')]:
            with self.assertRaises(ValueError):room_parameter(self.state,'ambient',v)

class SceneUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):pygame.init();pygame.display.set_mode((1200,750))
    @classmethod
    def tearDownClass(cls):pygame.quit()
    def setUp(self):self.hud=HUD();self.state=State();self.state.inspector=True;self.camera=Camera()
    def draw(self,size=(1200,750)):
        return self.hud.draw(size,self.state,60,[-7,.13,-2.9],camera_mode=1)
    def click(self,id):
        c=next(c for c in self.hud.controls if c['id']==id);p=tuple(int(v*self.hud.scale) for v in c['hit'].center)
        for kind in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:
            self.assertTrue(self.hud.handle_event(pygame.event.Event(kind,pos=p,button=1)))
        return [apply_action(a,v,self.state,self.camera) for a,v in self.hud.take_actions()]
    def test_minimal_menu_opens_and_closes(self):
        self.draw();self.click('menu');self.assertTrue(self.state.options)
        self.draw();self.assertNotIn('material_4',{c['id'] for c in self.hud.controls})
        self.click('menu_close');self.assertFalse(self.state.options)
    def test_interaction_button_emits_action(self):
        self.state.interaction='Entrar a la sala de espejos';self.draw()
        self.assertEqual(self.click('interact'),['interact'])
    def test_room_controls_have_actual_mirror_actions(self):
        self.state.scene='mirrors';self.draw()
        self.click('room_mirrors');self.assertFalse(self.state.mirrors)
        self.assertFalse(any(c['id'].startswith('material_') for c in self.hud.controls))
    def test_small_window_modal_and_door_button_are_clickable(self):
        for size in [(800,560),(1024,650),(1920,1000)]:
            self.state.options=True;self.draw(size);self.click('menu_close')
            self.state.interaction='Entrar a la sala de espejos';self.draw(size)
            self.assertEqual(self.click('interact'),['interact'])

    def test_room_light_presets_and_reset(self):
        self.state.scene='mirrors';self.hud.tab='Luces';self.draw()
        self.click('room_preset_2');self.assertEqual(self.state.room_preset,2)
        self.click('room_preset_0');self.assertEqual(self.state.ambient,.48)
        apply_action('room_ambient',.78,self.state,self.camera);self.assertEqual(self.state.ambient,.78)
        apply_action('room_reset',None,self.state,self.camera);self.assertEqual(self.state.ambient,.48)

    def test_room_light_sliders_change_independent_parameters(self):
        self.state.scene='mirrors';room_preset(self.state,0);self.hud.tab='Luces';self.draw()
        before=(self.state.point_power,self.state.lamp_power,self.state.exposure)
        c=next(c for c in self.hud.controls if c['id']=='room_ambient')
        p=tuple(int(v*self.hud.scale) for v in c['rect'].midright)
        for kind in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:self.hud.handle_event(pygame.event.Event(kind,pos=p,button=1))
        for a,v in self.hud.take_actions():apply_action(a,v,self.state,self.camera)
        self.assertAlmostEqual(self.state.ambient,.85)
        self.assertEqual((self.state.point_power,self.state.lamp_power,self.state.exposure),before)

    def test_room_lights_shortcut_opens_controls(self):
        self.state.scene='mirrors';self.state.inspector=False;self.draw()
        self.assertEqual(self.click('context_controls'),['open_controls']);self.assertTrue(self.state.inspector)

if __name__=='__main__':unittest.main()
