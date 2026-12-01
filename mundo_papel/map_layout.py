"""Geometría y zonas libres compartidas por el mapa y las colisiones."""
from math import sin
import numpy as np

FLOWERS=((10.,-.5,1.7),(14.,-.3,1.2),(7.,0.,1.))
WORKSHOP_EDGE=17.
RIVER_RADIUS=1.3
RIVER_END=8.2


def path_z(x):return 2.4+.3*np.sin(np.asarray(x)*.35)


def path_stones():
    return [(float(x),float(path_z(x))) for x in np.arange(-18,19,1.1)
            if abs(x)>=2 and x+.65<WORKSHOP_EDGE-.08]


def reserved_access(x,z):
    return 3<x<18.3 and abs(z-float(path_z(x)))<1.25


def river_center(z):return .6*np.sin(np.clip(z,-RIVER_END,RIVER_END)*6/19)


def river_width(z):
    cap=np.maximum(np.abs(z)-RIVER_END,0.)
    return np.sqrt(np.maximum(RIVER_RADIUS**2-cap**2,0.))


def river_banks():
    right=[(float(river_center(z))+1.53,float(z)) for z in np.linspace(-RIVER_END,RIVER_END,90)]
    front=[(float(river_center(RIVER_END))+1.53*np.cos(a),RIVER_END+1.53*np.sin(a)) for a in np.linspace(0,np.pi,40)]
    left=[(float(river_center(z))-1.53,float(z)) for z in np.linspace(RIVER_END,-RIVER_END,90)]
    back=[(float(river_center(-RIVER_END))+1.53*np.cos(a),-RIVER_END+1.53*np.sin(a)) for a in np.linspace(np.pi,2*np.pi,40)]
    loop=np.asarray(right+front+left+back);loop=np.vstack((loop,loop[0]))
    delta=np.diff(loop,axis=0);length=np.linalg.norm(delta,axis=1);distance=np.r_[0,np.cumsum(length)]
    poses=[]
    for d in np.linspace(0,distance[-1],round(distance[-1]/.69),endpoint=False):
        i=min(np.searchsorted(distance,d,side='right')-1,len(delta)-1)
        t=(d-distance[i])/max(length[i],1e-10);p=loop[i]+delta[i]*t
        poses.append((float(p[0]),float(p[1]),float(np.arctan2(delta[i,0],delta[i,1]))))
    return poses


def river_blocks(x,z,radius=.56):
    x=np.asarray(x);z=np.asarray(z)
    cap=np.maximum(np.abs(z)-RIVER_END,0.)
    water=(x-river_center(z))**2+cap**2<(RIVER_RADIUS+radius)**2
    bridge=(np.abs(z-2.4)<.72)&(np.abs(x)<3.1)
    return water&~bridge
