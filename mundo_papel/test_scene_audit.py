import unittest
import numpy as np
from scene_audit import run,intersections

class MeshAuditTests(unittest.TestCase):
    def test_triangle_test_detects_real_crossing_and_rejects_empty_aabb_overlap(self):
        a=np.array([[[0,0,0],[2,0,0],[0,2,0]]],float)
        cross=np.array([[[.5,.5,-1],[.5,.5,1],[1,.5,0]]],float)
        outside=np.array([[[1.7,1.7,-1],[1.7,1.7,1],[2,2,0]]],float)
        self.assertGreater(intersections(a,cross),0)
        self.assertEqual(intersections(a,outside),0)

    def test_village_and_non_csg_rooms_have_no_crossings_in_sampled_poses(self):
        results=run(times=(0,8,17),interiors=True)
        self.assertTrue(all(not hits for hits in results.values()),str(results))

if __name__=='__main__':unittest.main()
