"""Pruebas de las tres casas, geometría del jardín y controles por escenario."""
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
import numpy as np
import pygame
from main import State,Motion,Camera
from scenes import SceneSession,MirrorRoom,interaction
from interiors import LightingRoom,GardenRoom
from scene_catalog import HOUSES,nearby_house,INTERIORS
from garden_math import curve_points,casteljau_levels,garden_parameter,advance_garden,garden_reset
from math3d import bezier
from world import PaperWorld
from geometry import cube
from hud import HUD
from ui_actions import apply_action
from book_animation import BOOK_DURATION

class HouseTests(unittest.TestCase):
    def setUp(self):
        self.world=PaperWorld.__new__(PaperWorld);self.world.opening=1
        self.world.colliders=[(-12,-3,1.9,2.6),(-7,-4,1.6,2.5),(-16,1,1.6,2.4)]
        self.state=State();self.state.size=(1200,750);self.motion=Motion();self.camera=Camera()

    def test_each_door_identifies_its_house(self):
        for h in HOUSES:
            self.assertEqual(nearby_house(h.door),h)
            self.assertIn(h.title,interaction('village',h.door))
            self.assertIsNone(nearby_house((h.position[0],.13,h.position[1]-.5)))
            self.assertIsNone(nearby_house(h.door,.2))

    def test_all_doors_have_walkable_approaches(self):
        for h in HOUSES:
            x,_,z=h.door
            # El último tramo queda libre; el camino completo rodea las cajas.
            for step in np.linspace(z+.65,z,20):self.assertTrue(self.world.walkable(x,float(step)))

    def test_all_rooms_round_trip_and_are_cached(self):
        session=SceneSession(self.world)
        rooms={h.scene:Mock(walkable=lambda x,z:True) for h in HOUSES}
        with patch('scenes.MirrorRoom',return_value=rooms['mirrors']) as mirror_factory,patch('interiors.LightingRoom',return_value=rooms['lights']) as light_factory,patch('interiors.GardenRoom',return_value=rooms['garden']) as garden_factory:
            for _ in range(2):
                for h in HOUSES:
                    self.state.hour=18.5;self.state.sample_material=6;self.motion.position=np.array(h.door,np.float32)
                    eye=self.camera.eye.copy()
                    self.assertTrue(session.request(self.state,self.motion,self.camera))
                    session.update(BOOK_DURATION*.6,self.state,self.motion,self.camera);session.update(BOOK_DURATION*.6,self.state,self.motion,self.camera)
                    self.assertEqual(self.state.scene,h.scene);self.assertIs(session.active,rooms[h.scene])
                    self.motion.position=np.array([0,.13,6.4],np.float32)
                    self.assertTrue(session.request(self.state,self.motion,self.camera))
                    session.update(BOOK_DURATION*.6,self.state,self.motion,self.camera);session.update(BOOK_DURATION*.6,self.state,self.motion,self.camera)
                    self.assertEqual(self.state.scene,'village');self.assertEqual(self.state.hour,18.5)
                    self.assertEqual(self.state.sample_material,6);np.testing.assert_allclose(self.motion.position,h.door)
                    np.testing.assert_allclose(self.camera.eye,eye)
            for factory in [mirror_factory,light_factory,garden_factory]:self.assertEqual(factory.call_count,1)
        session.close()
        for room in rooms.values():room.close.assert_called_once()

    def test_house_localization_camera_targets_selected_house(self):
        for h in HOUSES:
            self.state.locate_scene=h.scene;self.camera.select_view(7)
            self.camera.update(10,self.state,np.zeros(3),0)
            np.testing.assert_allclose(self.camera.target[[0,2]],h.position,atol=1e-4)

    def test_all_interior_cameras_remain_under_roof(self):
        for scene in INTERIORS:
            self.state.scene=scene
            for mode in [0,1,3,4,5,6,7]:
                self.camera.select_view(mode)
                view,projection=self.camera.update(10,self.state,np.array([0,.13,4.7]),0)
                self.assertTrue(np.isfinite(view).all());self.assertTrue(np.isfinite(projection).all())
                self.assertLessEqual(self.camera.eye[1],6.1+.001)

    def test_new_rooms_have_no_reflection_passes_or_mirror_collisions(self):
        self.assertEqual(LightingRoom.mirrors,[]);self.assertEqual(GardenRoom.mirrors,[])
        for cls in [LightingRoom,GardenRoom]:
            room=cls.__new__(cls)
            self.assertTrue(room.walkable(0,4.7));self.assertFalse(room.walkable(0,8))
            self.assertEqual(room.walkable(0,.5),cls is GardenRoom)
            self.assertFalse(room.walkable(-3,-6.1 if cls is GardenRoom else -3))

class GardenMathTests(unittest.TestCase):
    def test_casteljau_matches_bezier_and_endpoints(self):
        p=curve_points()
        for t in np.linspace(0,1,31):
            levels=casteljau_levels(p,t);self.assertEqual([len(v) for v in levels],[4,3,2,1])
            np.testing.assert_allclose(levels[-1][0],bezier(p,t),atol=1e-5)
        np.testing.assert_allclose(casteljau_levels(p,0)[-1][0],p[0])
        np.testing.assert_allclose(casteljau_levels(p,1)[-1][0],p[-1])

    def test_curve_stays_inside_room_for_control_extremes(self):
        for lift in [1.8,5.4]:
            for spread in [2,6.5]:
                p=curve_points(lift,spread)
                for t in np.linspace(0,1,51):
                    point=bezier(p,t)
                    self.assertLessEqual(abs(point[0]),6.5+.001);self.assertLess(point[1],6.1)
                    self.assertLess(abs(point[2]),7.4)

    def test_garden_center_is_free_and_only_flower_pedestals_remain(self):
        room=GardenRoom.__new__(GardenRoom)
        self.assertEqual(len(room.display_positions),2)
        for z in np.linspace(-3,5,40):self.assertTrue(room.walkable(0,float(z)))
        for x,z in room.display_positions:self.assertFalse(room.walkable(x,z))

    def test_manual_t_stops_motion_and_resume_is_continuous(self):
        s=State();garden_parameter(s,'garden_t',.78);self.assertFalse(s.garden_auto)
        advance_garden(s,1);self.assertAlmostEqual(s.garden_t,.78)
        apply_action('toggle','garden_auto',s,Camera());advance_garden(s,0)
        self.assertAlmostEqual(s.garden_t,.78,places=5)

    def test_pause_stops_curve_parameter(self):
        s=State();s.paused=True;before=s.garden_t;advance_garden(s,1)
        self.assertEqual(s.garden_t,before)
        s.paused=False;advance_garden(s,1);self.assertNotEqual(s.garden_t,before)

    def test_parameters_are_bounded_and_reset(self):
        s=State();garden_parameter(s,'garden_lift',100);self.assertEqual(s.garden_lift,5.4)
        garden_parameter(s,'petal_open',-10);self.assertEqual(s.petal_open,0)
        with self.assertRaises(ValueError):garden_parameter(s,'garden_t',float('nan'))
        garden_reset(s);self.assertEqual(s.petal_open,1);self.assertTrue(s.garden_auto)

    def test_meshes_reused_and_old_buffers_closed_on_changes(self):
        room=GardenRoom.__new__(GardenRoom);v,i=cube()
        room.meshes={'cube':SimpleNamespace(vertices=v,indices=i)};room._garden_signature=None
        s=State()
        with patch('interiors.Mesh',side_effect=lambda data:Mock()) as factory:
            room._update_geometry(s);self.assertEqual(factory.call_count,1)
            old_path=room.meshes['garden_path']
            s.garden_t=.9;room._update_geometry(s);self.assertEqual(factory.call_count,1)
            s.garden_lift=3;room._update_geometry(s);self.assertEqual(factory.call_count,2)
            old_path.close.assert_called_once()

class InteriorUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):pygame.init();pygame.display.set_mode((1200,750))
    @classmethod
    def tearDownClass(cls):pygame.quit()
    def setUp(self):self.state=State();self.state.inspector=True;self.hud=HUD();self.camera=Camera()
    def draw(self):self.hud.draw((1200,750),self.state,60,[0,.13,4.7],camera_mode=0)
    def click(self,id):
        c=next(c for c in self.hud.controls if c['id']==id)
        p=tuple(int(v*self.hud.scale) for v in c['hit'].center)
        for kind in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:self.hud.handle_event(pygame.event.Event(kind,pos=p,button=1))
        return [apply_action(a,v,self.state,self.camera) for a,v in self.hud.take_actions()]

    def test_each_house_has_local_controls(self):
        for scene in ['mirrors','lights','garden']:
            self.state.scene=scene;self.state.inspector=False;self.draw()
            self.assertEqual(self.click('context_controls'),['open_controls'])
            self.assertEqual(self.state.ui_zone,scene)
    def test_garden_controls_and_construction_toggle(self):
        self.state.scene='garden';self.draw();self.click('garden_construction')
        self.assertTrue(self.state.garden_construction)
        self.assertFalse(any(c['id'].startswith('material_') for c in self.hud.controls))

    def test_garden_scroll_reveals_flower_control(self):
        self.state.scene='garden';self.draw()
        self.hud.scroll['Material']=10000
        self.draw()
        self.draw()
        ids={c['id'] for c in self.hud.controls}
        self.assertIn('petal_open',ids)
        self.click('garden_reset');self.assertEqual(self.state.petal_open,1)

    def test_garden_has_one_page_and_keeps_curve_controls_visible(self):
        self.state.scene='garden';self.draw()
        self.assertIn('garden_construction',{c['id'] for c in self.hud.controls})
        self.assertFalse(any(c['action']=='garden_page' for c in self.hud.controls))

    def test_yellow_room_selects_primitives_and_boolean_operation(self):
        self.state.scene='lights';self.draw();self.click('solid_a_2')
        self.assertEqual(self.state.solid_a,2)
        self.click('solid_operation_1');self.assertEqual(self.state.solid_operation,1)

    def test_yellow_room_primary_button_controls_operands(self):
        self.state.scene='lights';self.draw()
        self.assertNotIn('scene_0',{c['id'] for c in self.hud.controls})
        self.assertIn('solid_a_0',{c['id'] for c in self.hud.controls})

    def test_light_and_garden_do_not_offer_mirror_toggle(self):
        for scene in ['lights','garden']:
            self.state.scene=scene;self.hud.zone=None;self.state.inspector=True;self.hud.tab='Luces';self.draw()
            self.assertFalse(any(c['id']=='mirrors' for c in self.hud.controls))

if __name__=='__main__':unittest.main()
