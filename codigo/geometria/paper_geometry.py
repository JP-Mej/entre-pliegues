"""Recortes con grosor, caras independientes y normales para iluminación real."""
from math import sin,cos,pi
import numpy as np
from geometria.geometry import surface

def cutout(points,thickness=.055):
    points=np.asarray(points,np.float32)
    # Orientación CCW para que la cara delantera apunte a +Z.
    area=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(points,np.roll(points,-1,axis=0)))
    if area<0:points=points[::-1]
    vs=[];ix=[];center=points.mean(axis=0)
    lo=points.min(axis=0);span=np.maximum(points.max(axis=0)-lo,.001)
    def vertex(p,z,n):
        return (*p,z,*n,*((p-lo)/span))
    for sign in [1,-1]:
        n=(0,0,sign);z=sign*thickness/2
        for a,b in zip(points,np.roll(points,-1,axis=0)):
            k=len(vs)
            tri=[center,a,b] if sign==1 else [center,b,a]
            vs.extend(vertex(p,z,n) for p in tri);ix.extend([k,k+1,k+2])
    for a,b in zip(points,np.roll(points,-1,axis=0)):
        d=b-a;n=np.array([d[1],-d[0],0]);n/=max(np.linalg.norm(n),1e-8)
        k=len(vs)
        vs.extend([vertex(a,-thickness/2,n),vertex(b,-thickness/2,n),vertex(b,thickness/2,n),vertex(a,thickness/2,n)])
        ix.extend([k,k+1,k+2,k,k+2,k+3])
    return np.array(vs,np.float32),np.array(ix,np.uint32)

def ellipse(n=36):return cutout([(cos(i*2*pi/n),sin(i*2*pi/n)) for i in range(n)])

def leaf():return cutout([(0,0),(.65,.45),(.85,1.1),(.45,1.85),(0,2.2),(-.45,1.85),(-.85,1.1),(-.65,.45)])

def star():return cutout([((1 if i%2==0 else .47)*cos(pi/2+i*pi/5),(1 if i%2==0 else .47)*sin(pi/2+i*pi/5)) for i in range(10)])

def river():
    from escenario.map_layout import river_center,river_width
    vertices,indices=surface(lambda u,v:((2*u-1)*float(river_width((v-.5)*19))+float(river_center((v-.5)*19)),.022,(v-.5)*19),4,110)
    vertices[:,3:6]=(0,1,0)
    faces=indices.reshape(-1,3);p=vertices[:,:3]
    area=np.linalg.norm(np.cross(p[faces[:,1]]-p[faces[:,0]],p[faces[:,2]]-p[faces[:,0]]),axis=1)
    return vertices,faces[area>1e-10].ravel()

def petal():
    vertices,indices=surface(lambda u,v:((u-.5)*sin(pi*v)*1.2,.65*sin(pi*v)+v*.3,v*2.1),12,20)
    # Normal por límite en los extremos, donde el ancho se reduce a cero.
    v=vertices[:,7]
    normals=np.column_stack((np.zeros(len(v)),np.full(len(v),2.1),-(.65*pi*np.cos(pi*v)+.3)))
    vertices[:,3:6]=normals/np.linalg.norm(normals,axis=1,keepdims=True)
    return vertices,indices

def hill():
    return surface(lambda u,v:((u-.5)*8,.7*sin(pi*u)*sin(pi*v),(v-.5)*5),24,20)

def bake(objects):
    vertices=[];indices=[];offset=0
    for mesh,m in objects:
        v,i=mesh;v=v.copy();n=len(v)
        v[:,:3]=(m@np.column_stack((v[:,:3],np.ones(n))).T).T[:,:3]
        normals=(np.linalg.inv(m[:3,:3]).T@v[:,3:6].T).T
        v[:,3:6]=normals/np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
        vertices.append(v);indices.append(i+offset);offset+=n
    return np.concatenate(vertices).astype(np.float32),np.concatenate(indices).astype(np.uint32)
