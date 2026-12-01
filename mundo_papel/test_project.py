"""Pruebas numéricas de geometría, cámaras y movimiento sin crear una ventana."""
import unittest
from math import pi
import numpy as np
import paper_geometry as pg
from materials import generate,environment
from planar import MIRRORS,reflection_matrix
from main import Motion,Camera,State
from math3d import look_at,perspective,bezier

class Floor:
    def ground(self,x,z):return .13
    def walkable(self,x,z):return -10<x<10 and -10<z<10

class Tests(unittest.TestCase):
    def test_cutout_is_closed_with_consistent_normals(self):
        for points in [[(-1,0),(1,0),(0,2)],[(0,2),(1,0),(-1,0)]]:
            v,i=pg.cutout(points)
            tri=v[i.reshape(-1,3)]
            n=np.cross(tri[:,1,:3]-tri[:,0,:3],tri[:,2,:3]-tri[:,0,:3])
            self.assertTrue((np.sum(n*tri[:,:,3:6].mean(axis=1),axis=1)>0).all())
            self.assertTrue(np.allclose(np.linalg.norm(v[:,3:6],axis=1),1))
            self.assertAlmostEqual(float(v[:,2].max()-v[:,2].min()),.055,places=5)

    def test_parametric_surfaces_are_valid(self):
        for fn in [pg.river,pg.petal,pg.hill,pg.leaf,pg.ellipse,pg.star]:
            v,i=fn();self.assertTrue(np.isfinite(v).all());self.assertEqual(v.shape[1],8)
            self.assertLess(i.max(),len(v));self.assertEqual(len(i)%3,0)

    def test_movement_does_not_require_mouse(self):
        m=Motion();before=m.position.copy()
        for _ in range(60):m.update(1/60,(1,0,0),(0,0,-1),Floor())
        self.assertGreater(m.position[0]-before[0],3)

    def test_diagonal_speed_is_normalized(self):
        speeds=[]
        for axes in [(1,0,0),(1,1,0)]:
            m=Motion()
            for _ in range(30):m.update(1/60,axes,(0,0,-1),Floor())
            speeds.append(np.linalg.norm(m.velocity))
        self.assertAlmostEqual(*speeds,places=4)

    def test_movement_is_consistent_across_frame_rates(self):
        results=[]
        for fps in [30,60,120]:
            m=Motion()
            for _ in range(fps):m.update(1/fps,(1,0,0),(0,0,-1),Floor())
            results.append(m.position[0])
        self.assertLess(max(results)-min(results),.07)

    def test_collision_and_velocity_decay(self):
        m=Motion();m.position=np.array([9.8,.13,0],np.float32)
        for _ in range(60):m.update(1/60,(1,0,0),(0,0,-1),Floor())
        self.assertLess(m.position[0],10)
        for _ in range(120):m.update(1/60,(0,0,0),(0,0,-1),Floor())
        self.assertLess(np.linalg.norm(m.velocity),.001)

    def test_jump_lands_on_ground(self):
        m=Motion();heights=[]
        for i in range(100):
            m.update(1/60,(0,0,0),(0,0,-1),Floor(),jump=i==0);heights.append(m.position[1])
        self.assertGreater(max(heights),.7);self.assertAlmostEqual(float(heights[-1]),.13,places=4)

    def test_free_camera_and_side_transition_are_finite(self):
        c=Camera();s=State();s.size=(1280,800);s.free=True;c.enter_free();old=c.eye.copy()
        for _ in range(30):view,proj=c.update(1/60,s,np.zeros(3),0,(1,1,0))
        self.assertGreater(np.linalg.norm(c.eye-old),1)
        s.free=False;s.side=True;c.mode=1
        for _ in range(120):
            view,proj=c.update(1/60,s,np.zeros(3),0)
            self.assertTrue(np.isfinite(view).all());self.assertTrue(np.isfinite(proj).all())
            self.assertGreater(abs(np.linalg.det(proj)),1e-8)
        self.assertGreater(c.side_amount,.99)

    def test_lighting_presets_are_distinct(self):
        s=State();powers=[]
        for i in range(3):s.light(i);powers.append((s.sun_power,s.point_power))
        self.assertGreater(powers[0][0],powers[2][0]);self.assertGreater(powers[2][1],powers[0][1])

    def test_detail_camera_supports_orbit_and_zoom(self):
        c=Camera();s=State();s.size=(1440,900);c.select_view(5)
        for _ in range(160):c.update(1/60,s,np.zeros(3),0)
        initial=c.eye.copy();goal=c.target.copy();distance=np.linalg.norm(initial-goal)
        c.preset_yaw=.8;c.preset_zoom=.6
        for _ in range(160):c.update(1/60,s,np.zeros(3),0)
        self.assertGreater(np.linalg.norm(initial-c.eye),1)
        self.assertAlmostEqual(np.linalg.norm(c.eye-c.target)/distance,.6,places=3)

    def test_material_texture_arrays(self):
        color,normal,rough=generate(64)
        self.assertEqual(color.shape,(8,64,64,3))
        self.assertEqual(normal.dtype,np.uint8)
        decoded=normal.astype(float)/255*2-1
        np.testing.assert_allclose(np.linalg.norm(decoded,axis=3),1,atol=.015)
        self.assertLess(rough[4].mean(),rough[1].mean())
        self.assertGreater(np.std(color[6]),np.std(color[3]))
        np.testing.assert_array_equal(generate(64)[0],color)

    def test_cubemap_has_six_finite_hdr_faces(self):
        faces=environment(32);self.assertEqual(len(faces),6)
        for face in faces:
            self.assertEqual(face.shape,(32,32,3));self.assertTrue(np.isfinite(face).all());self.assertGreaterEqual(face.min(),0)
        self.assertGreater(max(face.max() for face in faces),1.)

    def test_day_cycle_wrap_and_continuity(self):
        s=State();s.set_hour(24);self.assertEqual(s.hour,0)
        s.set_hour(23.9999);before=np.array([*s.sky,s.ambient,s.sun_power,s.point_power])
        s.set_hour(.0001);after=np.array([*s.sky,s.ambient,s.sun_power,s.point_power])
        np.testing.assert_allclose(before,after,atol=.001)
        s.set_hour(12);day=s.sun_power
        s.set_hour(0);self.assertGreater(day,s.sun_power*5)
        for h in np.linspace(0,24,100):
            s.set_hour(h);self.assertTrue(np.isfinite(s.sky).all());self.assertGreater(s.sun_height,0)

    def test_bezier_endpoints_and_projection(self):
        points=[(0,0,0),(2,3,4),(5,6,7),(8,9,10)]
        np.testing.assert_allclose(bezier(points,0),points[0]);np.testing.assert_allclose(bezier(points,1),points[-1])
        q=perspective(48,1)@look_at((0,0,5),(0,0,0))@np.array([0,0,0,1]);self.assertGreater(q[3],0)

    def test_reflection_is_involutive_and_reverses_handedness(self):
        for mirror in MIRRORS:
            r=reflection_matrix(mirror.plane)
            np.testing.assert_allclose(r@r,np.eye(4),atol=1e-5)
            self.assertAlmostEqual(float(np.linalg.det(r[:3,:3])),-1,places=5)

    def test_mirror_plane_is_fixed_and_distance_is_reversed(self):
        for mirror in MIRRORS:
            r=reflection_matrix(mirror.plane);center=np.array([*mirror.center,1])
            np.testing.assert_allclose(r@center,center,atol=1e-5)
            p=center+np.array([*mirror.normal,0])*3
            self.assertAlmostEqual(float(mirror.plane@(r@p)),-float(mirror.plane@p),places=5)

    def test_mirror_projection_matches_on_the_surface(self):
        view=look_at((-1,4,6),(-1.8,2.3,-5.55));proj=perspective(48,1.6)
        corners=np.array([[-.5,-.5,0,1],[.5,.5,0,1]],np.float32).T
        for mirror in MIRRORS:
            np.testing.assert_allclose(proj@view@mirror.model@corners,proj@view@reflection_matrix(mirror.plane)@mirror.model@corners,atol=2e-5)

    def test_mirror_front_and_frustum_rejection(self):
        mirror=MIRRORS[0];eye=(-1,4,6)
        self.assertTrue(mirror.visible(perspective(48,1.6)@look_at(eye,mirror.center),eye))
        behind=(-1,3,-10)
        self.assertFalse(mirror.visible(perspective(48,1.6)@look_at(behind,mirror.center),behind))
        eye=(26,7,15)
        self.assertFalse(mirror.visible(perspective(48,1.6)@look_at(eye,(26,1.7,0)),eye))

if __name__=='__main__':unittest.main()
