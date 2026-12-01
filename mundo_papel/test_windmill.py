"""Separación geométrica real, incluyendo el grosor de las aspas en todo el giro."""
import unittest
from math import pi
import numpy as np
from paper_geometry import cutout
from geometry import cube,sphere
from windmill import parts,blade_model,BOUNDS,POST_Z,X,ROTOR_Y,ROTOR_Z

def transformed(vertices,matrix):
    return (matrix@np.column_stack((vertices[:,:3],np.ones(len(vertices)))).T).T[:,:3]

class WindmillTests(unittest.TestCase):
    def setUp(self):self.blade=cutout([(-1,0),(1,0),(0,1.6)])[0]

    def test_full_turn_blades_stay_in_front_of_post_with_clearance(self):
        post_front=POST_Z+.125
        for angle in np.linspace(0,2*pi,145):
            for i in range(4):
                points=transformed(self.blade,blade_model(angle/.9,i))
                self.assertGreater(points[:,2].min()-post_front,.25)

    def test_complete_assembly_stays_within_player_collision_footprint(self):
        meshes={'cube':cube()[0],'sphere':sphere(20,12)[0],'triangle':self.blade}
        x,z,hx,hz=BOUNDS
        for time in np.linspace(0,2*pi/.9,73):
            for name,matrix,color,props in parts(time):
                p=transformed(meshes[name],matrix)
                self.assertTrue((abs(p[:,0]-x)<=hx+1e-5).all())
                self.assertTrue((abs(p[:,2]-z)<=hz+1e-5).all())

    def test_axle_reaches_post_and_central_cap(self):
        assembly=list(parts(0));box=cube()[0]
        post=transformed(box,assembly[0][1]);axle=transformed(box,assembly[1][1])
        self.assertLess(axle[:,2].min(),post[:,2].max())
        self.assertGreater(axle[:,2].max(),ROTOR_Z-.095)
        self.assertLessEqual(axle[:,1].min(),post[:,1].max())
        np.testing.assert_allclose(assembly[-1][1][:3,3],(X,ROTOR_Y,ROTOR_Z+.035))

    def test_blade_roots_reach_the_hub_instead_of_leaving_a_square_hole(self):
        # Centro de la base de cada triángulo, con su grosor real.
        for i in range(4):
            p=(blade_model(1.7,i)@np.array([0,0,0,1]))[:3]
            self.assertLess(np.linalg.norm(p[:2]-[X,ROTOR_Y]),.27)
            self.assertLess(abs(p[2]-(ROTOR_Z+.035)),.13)

if __name__=='__main__':unittest.main()
