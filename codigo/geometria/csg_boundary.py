"""CSG de fronteras triangulares con Manifold; sin reconstrucción volumétrica.

Se conserva la procedencia de las caras para colorear A y B tras cada corte.
https://github.com/elalish/manifold/wiki/Manifold-Library
"""
from functools import lru_cache
import numpy as np
from manifold3d import Manifold,Error


@lru_cache(maxsize=24)
def primitive(kind,resolution):
    segments=max(48,4*int(np.ceil(resolution*3/4)))
    if kind==0:return Manifold.cube((2.24,2.24,2.24),center=True)
    if kind==1:return Manifold.sphere(1.14,circular_segments=segments)
    if kind==2:
        # Manifold extruye en Z; el taller usa el eje Y.
        return Manifold.cylinder(2.4,.9,circular_segments=segments,center=True).rotate((90.,0.,0.))
    raise ValueError(kind)


def build_boundary(kind_a,kind_b,operation,matrix_a,matrix_b,resolution):
    a=primitive(kind_a,resolution).transform(np.asarray(matrix_a,float)[:3]).as_original()
    b=primitive(kind_b,resolution).transform(np.asarray(matrix_b,float)[:3]).as_original()
    result=a+b if operation==0 else a^b if operation==1 else a-b if operation==2 else b-a
    if result.status()!=Error.NoError:raise RuntimeError('La operación de sólidos no produjo una malla válida: '+str(result.status()))
    mesh=result.to_mesh();points=np.asarray(mesh.vert_properties,dtype=float)[:,:3]
    faces=np.asarray(mesh.tri_verts,dtype=np.int64).reshape(-1,3)
    owner_b=np.zeros(len(faces),bool)
    for i,original in enumerate(mesh.run_original_id):
        if original==b.original_id():owner_b[mesh.run_index[i]//3:mesh.run_index[i+1]//3]=True
    if not len(faces):return points,faces,owner_b,0.,True
    edges=np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
    closed=bool(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
    return points,faces,owner_b,float(result.volume()),closed
