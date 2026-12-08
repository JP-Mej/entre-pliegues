"""Geometría procedural. Cada vértice contiene posición, normal y UV."""
import numpy as np
from math import sin, cos, pi

def cube():
    # Define las seis caras del cubo con normales independientes.
    # Se repiten las esquinas por cara para tener normales y UV independientes.
    # Cada vértice guarda: x, y, z, nx, ny, nz, u, v.
    vertices = []
    indices = []
    faces = [
        ((1, 0, 0), [(.5, -.5, .5), (.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5)]),
        ((-1, 0, 0), [(-.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, .5), (-.5, .5, -.5)]),
        ((0, 1, 0), [(-.5, .5, .5), (.5, .5, .5), (.5, .5, -.5), (-.5, .5, -.5)]),
        ((0, -1, 0), [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, -.5, .5), (-.5, -.5, .5)]),
        ((0, 0, 1), [(-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]),
        ((0, 0, -1), [(.5, -.5, -.5), (-.5, -.5, -.5), (-.5, .5, -.5), (.5, .5, -.5)])
    ]
    for n, ps in faces:
        # n es la normal de esta cara; ps contiene sus cuatro posiciones.
        k = len(vertices)
        for p, uv in zip(ps, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            vertices.append((*p, *n, *uv))
        # El cuadrilátero se dibuja como dos triángulos: (0,1,2) y (0,2,3).
        indices.extend([k, k + 1, k + 2, k, k + 2, k + 3])
    # Mesh, en renderer.py, envía estos mismos datos a OpenGL y los dibuja.
    return np.array(vertices, np.float32), np.array(indices, np.uint32)

def surface(fn,nu,nv,wrap_u=False):
    vertices=[]; indices=[]
    for j in range(nv+1):
        v=j/nv
        for i in range(nu+1):
            u=i/nu; p=np.array(fn(u,v))
            e=.0001
            ua=u-e if wrap_u else max(0,u-e); ub=u+e if wrap_u else min(1,u+e)
            du=np.array(fn(ub,v))-np.array(fn(ua,v))
            dv=np.array(fn(u,min(1,v+e)))-np.array(fn(u,max(0,v-e)))
            n=np.cross(dv,du); n=n/max(np.linalg.norm(n),1e-8)
            vertices.append((*p,*n,u,v))
    for j in range(nv):
        for i in range(nu):
            a=j*(nu+1)+i; b=a+nu+1
            indices.extend([a,b,a+1,a+1,b,b+1])
    return np.array(vertices,np.float32),np.array(indices,np.uint32)

def lathe(kind='vase',nu=64,nv=40):
    def fn(u,v):
        if kind=='vase': r=.38+.27*sin(pi*v)**2+.13*cos(3*pi*v)
        elif kind=='spindle': r=.15+.5*sin(pi*v)**.7
        elif kind=='cup': r=.32+.38*v+.05*sin(3*pi*v)
        else: r=.5
        return (r*cos(2*pi*u),(v-.5)*2,r*sin(2*pi*u))
    return surface(fn,nu,nv,True)

def sphere(nu=32,nv=20):
    vertices,indices=surface(lambda u,v:(sin(pi*v)*cos(2*pi*u),-cos(pi*v),sin(pi*v)*sin(2*pi*u)),nu,nv,True)
    # En los polos du se anula: para una esfera unitaria n = posición.
    vertices[:,3:6]=vertices[:,:3]
    return vertices,indices

def torus(major=1,minor=.06,nu=64,nv=12):
    return surface(lambda u,v:((major+minor*cos(2*pi*v))*cos(2*pi*u),minor*sin(2*pi*v),(major+minor*cos(2*pi*v))*sin(2*pi*u)),nu,nv,True)

def wave(n=55):
    return surface(lambda u,v:((u-.5)*4,.32*sin(u*3*pi)*cos(v*3*pi),(v-.5)*4),n,n)

def flat_shaded(vertices,indices):
    result=vertices[indices].copy()
    for i in range(0,len(result),3):
        a,b,c=result[i:i+3,:3]; n=np.cross(b-a,c-a); n/=max(np.linalg.norm(n),1e-8)
        result[i:i+3,3:6]=n
    return result,np.arange(len(result),dtype=np.uint32)
