import unittest
from unittest.mock import patch
from types import SimpleNamespace
from math import pi
import numpy as np
from csg_geometry import build_solid
from math3d import rotate,translate,scale
from map_layout import path_stones,path_z,river_center,river_banks
from paper_character import meshes,advance
from world import PaperWorld
from scene_audit import CpuMesh
from main import Motion


class ExactBoundaryTests(unittest.TestCase):
    def test_box_faces_keep_exact_planes_instead_of_stair_steps(self):
        mesh=build_solid(0,0,0,offset=(0,0,0),resolution=24)
        p=mesh.vertices[:,:3]
        np.testing.assert_allclose(np.max(abs(p),axis=1),1.12,atol=1e-6)
        self.assertEqual(mesh.triangles,12)
    def test_rotated_cylinder_preserves_flat_caps_and_circular_vertices(self):
        matrix=translate(.3,.2,-.4)@rotate(1.1,'z')@rotate(.7,'x')@scale(1.2,.7,.6)
        mesh=build_solid(2,2,0,transform_a=matrix,transform_b=matrix,resolution=52)
        local=(mesh.vertices[:,:3]-matrix[:3,3])@np.linalg.inv(matrix[:3,:3]).T
        radial=np.linalg.norm(local[:,[0,2]],axis=1)
        # Los vértices del borde pertenecen al círculo original, no a una cuadrícula.
        self.assertLess(np.min(np.abs(radial-.9)),1e-6)
        self.assertTrue(np.all(np.minimum(abs(radial-.9),abs(abs(local[:,1])-1.2))<2e-6))
        self.assertTrue(mesh.closed)
    def test_coplanar_contact_and_disconnected_pieces(self):
        for offset in ((2.24,0,0),(4,0,0)):
            union=build_solid(0,0,0,offset=offset,resolution=24)
            self.assertTrue(union.closed)
            self.assertAlmostEqual(union.volume,2*2.24**3,places=5)
    def test_union_intersection_and_cuts_keep_materials_when_rotated(self):
        for operation in range(4):
            mesh=build_solid(0,2,operation,angle=62,resolution=52)
            self.assertTrue(mesh.closed)
            self.assertGreater(len(mesh.indices_a),0);self.assertGreater(len(mesh.indices_b),0)


class MapAccessTests(unittest.TestCase):
    def test_path_has_no_stone_in_workshop_platform(self):
        self.assertTrue(all(x+.65<17 for x,z in path_stones()))
    def test_whole_path_is_walkable_with_generated_bushes(self):
        import world
        with patch.object(world,'Mesh',CpuMesh):
            scene=PaperWorld()
            for x in np.linspace(3.,17.3,200):
                self.assertTrue(scene.walkable(x,float(path_z(x))),str(x))
            # Llegar al taller usando el mismo integrador que el jugador.
            motion=Motion();motion.position=np.array([3.,.13,float(path_z(3))],np.float32)
            for _ in range(500):
                x=float(motion.position[0]);direction=np.array([1.,0.,float(path_z(x+.1)-motion.position[2])*10])
                motion.update(1/60,(0,1),direction,scene)
                if motion.position[0]>17.2:break
            self.assertGreater(float(motion.position[0]),17.2)
    def test_water_end_is_rounded_and_border_is_continuous(self):
        from paper_geometry import river
        v,i=river();p=v[:,:3]
        for z in (-9.5,9.5):
            tip=p[np.isclose(p[:,2],z)]
            np.testing.assert_allclose(tip[:,0],river_center(z),atol=1e-6)
        bank=np.asarray(river_banks())[:,:2]
        self.assertLess(np.linalg.norm(np.roll(bank,-1,axis=0)-bank,axis=1).max(),.74)
        self.assertGreater(bank[:,1].max(),9.6)


class PaperCharacterTests(unittest.TestCase):
    def test_every_main_piece_has_a_front_and_a_back_with_thin_edges(self):
        data=meshes()
        for part in ('coat','head','hat','brim','arm','leg','shoe','hand'):
            v,i=data['char_'+part];self.assertTrue(np.isfinite(v).all())
            self.assertAlmostEqual(float(np.ptp(v[:,2])),.038,places=6)
            for side,sign in (('front',1),('back',-1)):
                vv,ii=data['char_'+part+'_'+side]
                self.assertGreater(len(ii),0)
                self.assertTrue(np.all(vv[ii,5]*sign>.9))
    def test_step_depends_on_distance_and_back_is_visible_when_walking_away(self):
        s=SimpleNamespace();p=np.zeros(3);eye=np.array([0,2,4.])
        advance(s,.016,[0,0,-3],p,eye,1.35)
        self.assertFalse(s.character_front);self.assertAlmostEqual(s.character_phase,2*pi)
        for _ in range(30):advance(s,.016,[0,0,0],p,eye,1.35)
        self.assertAlmostEqual(s.character_phase,2*pi)
        self.assertGreater(abs(s.character_turn),3.)
        advance(s,.016,[0,0,3],p,eye,1.4);self.assertTrue(s.character_front)
    def test_side_change_starts_a_paper_turn(self):
        s=SimpleNamespace();p=np.zeros(3);eye=np.array([0,2,4.])
        advance(s,.016,[3,0,0],p,eye,0)
        advance(s,.016,[-3,0,0],p,eye,0)
        self.assertEqual(s.character_side,-1);self.assertAlmostEqual(s.character_flip,.24)


if __name__=='__main__':unittest.main()
