"""Reflexión planar: matriz homogénea y descarte conservador por frustum."""
from dataclasses import dataclass
from math import pi
import numpy as np
from math3d import translate,rotate,scale

@dataclass
class Mirror:
    name:str
    center:tuple
    normal:tuple
    size:tuple
    water:bool=False

    @property
    def plane(self):
        n=np.array(self.normal,dtype=np.float32);n/=np.linalg.norm(n)
        return np.array([*n,-np.dot(n,self.center)],np.float32)

    @property
    def model(self):
        n=self.plane[:3]
        up=np.array((0,0,-1) if abs(n[1])>.99 else (0,1,0),np.float32)
        right=np.cross(up,n);right/=np.linalg.norm(right)
        basis=np.eye(4,dtype=np.float32)
        basis[:3,:3]=np.column_stack((right,np.cross(n,right),n))
        return translate(*self.center)@basis@scale(*self.size,1.)

    def blocks(self,x,z,radius=.30):
        """Volumen sólido del espejo vertical, por ambos lados del plano."""
        if abs(self.plane[1])>.9:return False
        local=np.linalg.inv(self.model)@np.array([x,self.center[1],z,1])
        return abs(local[0])<=.5+radius/self.size[0] and abs(local[2])<=radius+.12

    def visible(self,view_projection,eye):
        if np.dot(self.plane,np.array([*eye,1]))<=.015:return False
        corners=np.array([[-.5,-.5,0,1],[.5,-.5,0,1],[.5,.5,0,1],[-.5,.5,0,1]],np.float32)
        clip=(view_projection@self.model@corners.T).T
        if np.all(clip[:,3]<=0):return False
        for axis in range(3):
            if np.all(clip[:,axis]<-clip[:,3]) or np.all(clip[:,axis]>clip[:,3]):return False
        return True

MIRRORS=[Mirror('Espejo de la plaza',(-1.8,2.45,-5.55),(0,0,1),(5.2,4.1)),
         Mirror('Estanque reflectante',(5.8,.23,-3.5),(0,1,0),(3.8,2.7),True)]

def reflection_matrix(plane):
    plane=np.array(plane,dtype=np.float32);plane/=np.linalg.norm(plane[:3])
    n=plane[:3];d=plane[3];m=np.eye(4,dtype=np.float32)
    m[:3,:3]-=2*np.outer(n,n);m[:3,3]=-2*d*n
    return m
