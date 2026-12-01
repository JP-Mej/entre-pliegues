"""Costura de materiales, datos GPU y primitivas de referencia."""
import unittest
import numpy as np
from csg_seam import split_seam
from csg_geometry import build_solid,primitive_mesh


class BoundaryQualityTests(unittest.TestCase):
    def test_material_cut_splits_faces_without_changing_area(self):
        vertices=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)
        faces=np.array([[0,1,2],[0,2,3]])
        points,triangles,owners,seam=split_seam(vertices,faces,vertices[:,0])
        x=points[triangles,0]
        self.assertTrue(np.all(x[~owners]>=-1e-12));self.assertTrue(np.all(x[owners]<=1e-12))
        area=np.linalg.norm(np.cross(points[triangles[:,1]]-points[triangles[:,0]],points[triangles[:,2]]-points[triangles[:,0]]),axis=1).sum()/2
        self.assertAlmostEqual(area,4.)
        shared=set(triangles[owners].ravel())&set(triangles[~owners].ravel())
        self.assertEqual(shared,set(seam));self.assertEqual(len(seam),3)
    def test_index_arrays_are_flat_for_gl_draw_elements(self):
        mesh=build_solid(0,2,0,resolution=24)
        self.assertEqual(mesh.indices_a.ndim,1);self.assertEqual(mesh.indices_b.ndim,1)
        self.assertEqual(mesh.triangles,len(mesh.indices)//3)
        self.assertTrue(mesh.closed)
        np.testing.assert_allclose(np.linalg.norm(mesh.vertices[:,3:6],axis=1),1,atol=1e-5)
    def test_reference_cylinder_has_exact_caps_and_separate_normals(self):
        vertices,indices=primitive_mesh(2)
        p,n=vertices[:,:3],vertices[:,3:6]
        cap=np.abs(n[:,1])>.5
        np.testing.assert_allclose(np.abs(p[cap,1]),1.2,atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(p[~cap][:,[0,2]],axis=1),.9,atol=1e-6)
        self.assertEqual(indices.ndim,1)
        # Todas las caras apuntan al exterior, incluidas ambas tapas.
        triangles=p[indices.reshape(-1,3)]
        cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        self.assertTrue(np.all(np.einsum('ij,ij->i',cross,n[indices.reshape(-1,3)[:,0]])>0))
    def test_drag_preview_and_final_result_are_closed(self):
        for refine in (False,True):
            for operation in range(4):
                mesh=build_solid(0,2,operation,resolution=24,refine=refine)
                self.assertTrue(mesh.closed)
                self.assertTrue(np.isfinite(mesh.vertices).all())


if __name__=='__main__':unittest.main()
