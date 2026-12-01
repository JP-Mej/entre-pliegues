"""Construcciones matemáticas del jardín, independientes de la GPU."""
from math import isfinite,pi,cos
import numpy as np

GARDEN_RANGES={'garden_t':(0.,1.),'garden_speed':(.02,.3),'garden_lift':(1.8,5.4),
               'garden_spread':(2.,6.5),'petal_open':(0.,1.)}
GARDEN_DEFAULTS={'garden_t':.35,'garden_phase':.2,'garden_speed':.08,'garden_lift':4.3,
                 'garden_spread':5.,'petal_open':1.,
                 'garden_auto':True,'garden_guides':True,'garden_construction':False,
                 'garden_p1':None,'garden_p2':None,'garden_selected':1}
CONTROL_LOW=np.array([-6.5,.55,-6.7])
CONTROL_HIGH=np.array([6.5,5.4,3.])

def garden_reset(state):
    for field,value in GARDEN_DEFAULTS.items():setattr(state,field,value)

def garden_parameter(state,field,value):
    low,high=GARDEN_RANGES[field];value=float(value)
    if not isfinite(value):raise ValueError('El parámetro debe ser finito.')
    setattr(state,field,max(low,min(high,value)))
    if field=='garden_t':state.garden_auto=False
    if field in ('garden_lift','garden_spread'):
        state.garden_p1=None;state.garden_p2=None

def curve_points(lift=4.3,spread=5.):
    return np.array([[-5,1.5,-2.8],[-spread,lift,-5.3],[spread,lift,1.], [5,1.5,-2.8]],np.float32)


def state_curve_points(state):
    points=curve_points(state.garden_lift,state.garden_spread)
    for i in (1,2):
        value=getattr(state,'garden_p'+str(i),None)
        if value is not None:points[i]=value
    return points


def set_control(state,index,position):
    if index not in (1,2):raise ValueError('Solo P1 y P2 son editables.')
    position=np.asarray(position,float)
    if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('Punto de control inválido.')
    setattr(state,'garden_p'+str(index),tuple(np.clip(position,CONTROL_LOW,CONTROL_HIGH)))

def casteljau_levels(points,t):
    levels=[np.asarray(points,dtype=np.float32).copy()]
    while len(levels[-1])>1:levels.append((1-t)*levels[-1][:-1]+t*levels[-1][1:])
    return levels

def advance_garden(state,dt):
    if state.garden_auto and not state.paused:
        state.garden_phase=(state.garden_phase+dt*state.garden_speed)%1.
        state.garden_t=.5-.5*cos(state.garden_phase*2*pi)
