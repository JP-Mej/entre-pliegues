"""Encuadre del jardín dentro del área libre que deja la interfaz."""
from math import atan,degrees
import numpy as np
from math3d import perspective,look_at
from garden_math import state_curve_points

def garden_bounds(state):
    points=list(state_curve_points(state))
    points.extend((x,y,z) for x in (-4.5,4.5) for y in (.13,3.6) for z in (-7.6,-4.5))
    return np.asarray(points)

def garden_frame(state,eye,target,fit=True):
    width,height=state.size
    scale=min(1.,width/1100,height/760)
    left=24*scale;right=width-(420 if state.inspector else 24)*scale
    top=100*scale;bottom=height-110*scale
    aspect=(right-left)/max(bottom-top,1)
    fov=48.;center=np.zeros(2)
    if fit:
        points=garden_bounds(state)
        camera=(look_at(eye,target)@np.column_stack((points,np.ones(len(points)))).T).T
        depth=np.maximum(-camera[:,2],.1)
        ratios=camera[:,:2]/depth[:,None]
        center=(ratios.max(axis=0)+ratios.min(axis=0))*.5
        extent=(ratios.max(axis=0)-ratios.min(axis=0))*.5
        tangent=max(extent[0]/aspect,extent[1])
        fov=max(fov,min(105.,degrees(2*atan(tangent*1.13))))
    projection=perspective(fov,aspect,.1,150)
    projection[0]-=projection[3]*center[0]*projection[0,0]
    projection[1]-=projection[3]*center[1]*projection[1,1]
    # Llevar el frustum al rectángulo libre sin cambiar el framebuffer ni el HUD.
    projection[0]=projection[0]*(right-left)/width+projection[3]*((left+right)/width-1)
    projection[1]=projection[1]*(bottom-top)/height+projection[3]*(1-(top+bottom)/height)
    return projection
