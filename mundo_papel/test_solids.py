"""CSG: lógica volumétrica, topología, volúmenes y controles del taller."""
import unittest
from unittest.mock import Mock,patch
from math import pi
import numpy as np
import pygame
from csg_geometry import build_solid,primitive_field,combine,solid_parameter,solid_reset
from solids_room import SolidWorkshop
from main import State,Camera
from hud import HUD
from ui_actions import apply_action

class CSGTests(unittest.TestCase):
    def test_boolean_truth_table(self):
        points=np.array([[-1,0,0],[1.5,0,0],[.4,0,0],[3,3,3]])
        a=primitive_field(points,0);b=primitive_field(points-[.8,0,0],1)
        expected=[[1,1,1,0],[0,0,1,0],[1,0,0,0],[0,1,0,0]]
        for op in range(4):np.testing.assert_array_equal(combine(a,b,op)<0,expected[op])

    def test_primitive_volumes_match_analytic_solids(self):
        for kind,expected in [(0,2.24**3),(1,4*pi*1.14**3/3),(2,pi*.9**2*2.4)]:
            mesh=build_solid(kind,kind,0,offset=(0,0,0),resolution=36)
            self.assertLess(abs(mesh.volume-expected)/expected,.035)
            self.assertTrue(mesh.closed);self.assertGreater(mesh.triangles,0)

    def test_identity_and_empty_difference(self):
        for kind in range(3):
            empty=build_solid(kind,kind,2,offset=(0,0,0),resolution=24)
            self.assertEqual(empty.triangles,0);self.assertEqual(empty.volume,0)

    def test_separated_intersection_is_empty_and_union_is_closed(self):
        empty=build_solid(operation=1,offset=(3.5,0,0),resolution=24)
        self.assertEqual(empty.triangles,0)
        union=build_solid(operation=0,offset=(3.5,0,0),resolution=36)
        self.assertTrue(union.closed)
        self.assertAlmostEqual(union.volume,2.24**3+4*pi*1.14**3/3,delta=1.)

    def test_volume_partition_identities(self):
        meshes=[build_solid(operation=op,resolution=36) for op in range(4)]
        union,intersection,a_minus_b,b_minus_a=[m.volume for m in meshes]
        self.assertAlmostEqual(a_minus_b+intersection,2.24**3,delta=.2)
        self.assertAlmostEqual(b_minus_a+intersection,4*pi*1.14**3/3,delta=.15)
        self.assertAlmostEqual(union,intersection+a_minus_b+b_minus_a,delta=.15)

    def test_all_primitive_pairs_have_finite_closed_frontiers(self):
        for a in range(3):
            for b in range(3):
                for operation in range(4):
                    with self.subTest(a=a,b=b,operation=operation):
                        mesh=build_solid(a,b,operation,resolution=24)
                        self.assertTrue(np.isfinite(mesh.vertices).all())
                        self.assertTrue(mesh.closed)
                        if mesh.triangles:
                            self.assertLess(mesh.indices.max(),len(mesh.vertices))
                            np.testing.assert_allclose(np.linalg.norm(mesh.vertices[:,3:6],axis=1),1,atol=.001)

    def test_cut_surfaces_have_second_operand_indices(self):
        mesh=build_solid(operation=2,resolution=24)
        self.assertGreater(len(mesh.indices_a),0);self.assertGreater(len(mesh.indices_b),0)

    def test_rotated_cylinder_and_parameter_extremes(self):
        for angle in [0,45,90,180]:
            mesh=build_solid(0,2,2,angle=angle,offset=(.4,.2,.3),resolution=24)
            self.assertTrue(mesh.closed);self.assertGreater(mesh.volume,0)
        tiny=build_solid(1,2,1,size=.45,offset=(1.8,1.2,1.8),resolution=24)
        self.assertEqual(tiny.triangles,0)

    def test_finer_sampling_improves_sphere_volume(self):
        expected=4*pi*1.14**3/3
        coarse=build_solid(1,1,0,offset=(0,0,0),resolution=24)
        fine=build_solid(1,1,0,offset=(0,0,0),resolution=52)
        self.assertLess(abs(fine.volume-expected),abs(coarse.volume-expected))

    def test_parameter_limits_invalid_values_and_reset(self):
        s=State();solid_parameter(s,'solid_x',100);self.assertEqual(s.solid_x,1.8)
        with self.assertRaises(ValueError):solid_parameter(s,'solid_scale',float('nan'))
        with self.assertRaises(ValueError):solid_parameter(s,'solid_quality',999)
        solid_reset(s);self.assertEqual(s.solid_operation,2);self.assertEqual(s.solid_x,.65)

    def test_mesh_cache_ignores_presentation_changes_and_releases_old_buffers(self):
        room=SolidWorkshop.__new__(SolidWorkshop);room.meshes={};room._solids_signature=None;room._primitive_cache=set()
        s=State();s.solid_quality=24
        with patch('solids_room.Mesh',side_effect=lambda data:Mock()) as factory:
            room._update_geometry(s);count=factory.call_count;old=room.meshes['solid_result_a']
            s.solid_wire=True;s.solid_spin=True;room._update_geometry(s)
            self.assertEqual(factory.call_count,count)
            s.solid_triangles=0;room._update_geometry(s)
            self.assertGreater(s.solid_triangles,0)
            s.solid_x=.1;room._update_geometry(s);self.assertGreater(factory.call_count,count)
            old.close.assert_called_once()

    def test_workbench_blocks_player_but_exit_is_reachable(self):
        room=SolidWorkshop.__new__(SolidWorkshop)
        self.assertFalse(room.walkable(0,.2));self.assertFalse(room.walkable(-4,-4.3))
        for p in [(0,4.7),(0,6.4),(5,3),(6,-3)]:self.assertTrue(room.walkable(*p))

class SolidUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):pygame.init();pygame.display.set_mode((1200,750))
    @classmethod
    def tearDownClass(cls):pygame.quit()
    def setUp(self):self.state=State();self.state.scene='lights';self.state.inspector=True;self.hud=HUD();self.camera=Camera();self.draw()
    def draw(self,size=(1200,750)):self.hud.draw(size,self.state,60,[0,.13,4.7],camera_mode=0)
    def click(self,id):
        c=next(c for c in self.hud.controls if c['id']==id);p=tuple(int(v*self.hud.scale) for v in c['hit'].center)
        for kind in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:self.hud.handle_event(pygame.event.Event(kind,pos=p,button=1))
        return [apply_action(a,v,self.state,self.camera) for a,v in self.hud.take_actions()]
    def test_four_operations_are_selectable(self):
        for op in range(4):self.click('solid_operation_'+str(op));self.assertEqual(self.state.solid_operation,op)
    def test_both_primitives_are_selectable(self):
        self.click('solid_a_2');self.click('solid_b_0')
        self.assertEqual((self.state.solid_a,self.state.solid_b),(2,0))
    def test_geometry_sliders_and_quality_are_available(self):
        self.click('tab_Luces');self.draw()
        self.assertIn('solid_angle',{c['id'] for c in self.hud.controls})
        self.click('solid_quality_24');self.assertEqual(self.state.solid_quality,24)
    def test_analysis_controls_mesh_and_not_room_lights(self):
        self.click('tab_Análisis');self.draw();self.click('solid_mesh')
        self.assertTrue(self.state.solid_wire)
        self.assertFalse(any(c['id']=='power' for c in self.hud.controls))
    def test_small_window_keeps_operation_and_geometry_controls(self):
        self.draw((800,560));self.click('solid_operation_3');self.assertEqual(self.state.solid_operation,3)
        self.click('tab_Luces');self.draw((800,560));self.assertIn('solid_x',{c['id'] for c in self.hud.controls})

if __name__=='__main__':unittest.main()
