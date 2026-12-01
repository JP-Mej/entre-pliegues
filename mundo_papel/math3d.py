"""Matrices columna: GLSL recibe M @ posición (envío con transpose=True)."""
import numpy as np
from math import sin, cos, tan, radians

def normalize(v):
    a = np.asarray(v, dtype=np.float32)
    return a / max(float(np.linalg.norm(a)), 1e-8)

def translate(x=0, y=0, z=0):
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = (x, y, z)
    return m

def scale(x, y=None, z=None):
    return np.diag([x, x if y is None else y, x if z is None else z, 1]).astype(np.float32)

def rotate(a, axis='y'):
    c, s = cos(a), sin(a)
    m = np.eye(4, dtype=np.float32)
    if axis == 'x': m[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == 'y': m[np.ix_([0, 2], [0, 2])] = [[c, s], [-s, c]]
    else: m[:2, :2] = [[c, -s], [s, c]]
    return m

def perspective(fov, aspect, near=.1, far=180):
    f = 1 / tan(radians(fov) / 2)
    return np.array([[f/aspect,0,0,0],[0,f,0,0],[0,0,(far+near)/(near-far),2*far*near/(near-far)],[0,0,-1,0]], dtype=np.float32)

def ortho(l,r,b,t,n,f):
    return np.array([[2/(r-l),0,0,-(r+l)/(r-l)],[0,2/(t-b),0,-(t+b)/(t-b)],[0,0,-2/(f-n),-(f+n)/(f-n)],[0,0,0,1]],dtype=np.float32)

def look_at(eye, target, up=(0,1,0)):
    eye = np.asarray(eye, dtype=np.float32)
    f = normalize(np.asarray(target)-eye)
    s = normalize(np.cross(f,up)); u = np.cross(s,f)
    m = np.eye(4,dtype=np.float32)
    m[:3,:3] = [s,u,-f]; m[:3,3] = -m[:3,:3] @ eye
    return m

def segment(a,b,radius):
    a,b=np.asarray(a),np.asarray(b)
    d=b-a; y=normalize(d)
    helper=(1,0,0) if abs(y[0])<.9 else (0,0,1)
    x=normalize(np.cross(helper,y)); z=np.cross(x,y)
    m=translate(*((a+b)/2)); m[:3,:3]=np.column_stack((x*radius,y*np.linalg.norm(d),z*radius))
    return m

def bezier(points,t):
    p=np.asarray(points,dtype=np.float32).copy()
    for k in range(len(p)-1,0,-1): p[:k]=(1-t)*p[:k]+t*p[1:k+1]
    return p[0]
