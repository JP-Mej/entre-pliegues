"""Altura compartida por la loma visible y el apoyo de sus objetos."""
from math import sin,pi
HILL_X=12.5
HILL_Z=-4.
def hill_rise(x,z):
    if abs(x-HILL_X)>=4 or abs(z-HILL_Z)>=2.5:return 0.
    return .7*sin(pi*((x-HILL_X)/8+.5))*sin(pi*((z-HILL_Z)/5+.5))

def paper_base(x,z,hx=.2,hz=.08):
    # El borde más alto del apoyo impide enterrar una base plana en la pendiente.
    return max(.1,max(.08+hill_rise(x+dx,z+dz) for dx in (-hx,hx) for dz in (-hz,hz))+.01)
