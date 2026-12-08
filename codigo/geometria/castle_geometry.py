"""Prismas, tejados facetados y arcos huecos construidos con triángulos."""
from math import sin,cos,pi
import numpy as np
from geometria.paper_geometry import cutout,bake
from geometria.math3d import rotate


def cone(n=8):
    vertices=[];indices=[]
    for i in range(n):
        a=np.array([cos(i*2*pi/n),0.,sin(i*2*pi/n)])
        b=np.array([cos((i+1)*2*pi/n),0.,sin((i+1)*2*pi/n)])
        top=np.array([0.,1.,0.]);normal=np.cross(top-a,b-a);normal/=np.linalg.norm(normal)
        start=len(vertices)
        vertices.extend([(*a,*normal,0.,0.),(*top,*normal,.5,1.),(*b,*normal,1.,0.)])
        indices.extend((start,start+1,start+2))
        start=len(vertices)
        vertices.extend([(*a,0.,-1.,0.,0.,0.),(*b,0.,-1.,0.,1.,0.),(0.,0.,0.,0.,-1.,0.,.5,.5)])
        indices.extend((start,start+1,start+2))
    return np.asarray(vertices,np.float32),np.asarray(indices,np.uint32)


def meshes():
    points=[(cos(i*pi/4),sin(i*pi/4)) for i in range(8)]
    vertices,indices=cutout(points,1.)
    for k in range(6*len(points),len(vertices),4):
        vertices[k:k+4,6:8]=[(0,0),(1,0),(1,1),(0,1)]
    tower=bake([((vertices,indices),rotate(-pi/2,'x'))])
    wedges=[]
    for a,b in zip(np.linspace(0,pi,17)[:-1],np.linspace(0,pi,17)[1:]):
        wedges.append((cutout([(cos(a),sin(a)),(cos(b),sin(b)),(.82*cos(b),.82*sin(b)),(.82*cos(a),.82*sin(a))],.20),np.eye(4)))
    return {'castle_tower':tower,'castle_roof':cone(),'castle_arch':bake(wedges),
            'castle_pane':cutout([(0,0),(cos(-pi/8),sin(-pi/8)),(cos(pi/8),sin(pi/8))]),
            'castle_banner':cutout([(-.5,1.3),(.5,1.3),(.5,.1),(0.,-.22),(-.5,.1)])}
