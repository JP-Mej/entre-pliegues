"""Iluminación interior ajustable, independiente del ciclo solar del pueblo."""
from math import isfinite,pi

ROOM_PRESETS=[
    ('Clara',.48,8.,28.,1.20,(1.,.83,.60),0),
    ('Suave',.25,4.,16.,1.10,(1.,.83,.60),0),
    ('Nocturna',.10,1.8,12.,1.10,(.30,.60,1.),1),
]
ROOM_RANGES={'ambient':(0.,.85),'point_power':(0.,16.),'lamp_power':(0.,60.),
             'lamp_height':(2.8,6.),'exposure':(.35,2.5),'lamp_angle':(-pi,pi)}
CEILING_BOTTOM=6.55

def room_preset(state,index=0):
    if not 0<=int(index)<len(ROOM_PRESETS):raise ValueError(index)
    name,state.ambient,state.point_power,state.lamp_power,state.exposure,state.lamp_color,state.lamp_color_index=ROOM_PRESETS[int(index)]
    state.room_preset=int(index);state.day_cycle=False
    state.sun_power=0.;state.lamp_height=5.6;state.lamp_angle=-.4

def room_parameter(state,field,value):
    low,high=ROOM_RANGES[field];value=float(value)
    if not isfinite(value):raise ValueError('El parámetro debe ser finito.')
    setattr(state,field,max(low,min(high,value)))
    state.room_preset=-1
