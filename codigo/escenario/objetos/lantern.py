"""Farol ensamblado: poste, marco en cuatro esquinas y tejado a dos aguas."""
from math import atan2,hypot
from geometria.math3d import translate as T,rotate as R,scale as S

WOOD=(.40,.26,.18)
ROOF=(.89,.30,.22)

def parts(x,y,z,base):
    top=y-.405
    yield 'cube',T(x,(top+base)/2,z)@S(.12,top-base,.12),WOOD,dict(material=6)
    yield 'cube',T(x,y-.405,z)@S(.78,.08,.63),WOOD,dict(material=6)
    yield 'cube',T(x,y,z)@S(.62,.70,.47),(.97,.66,.23),dict(material=3,emit=1.5)
    for side_x in (-1,1):
        for side_z in (-1,1):
            yield 'cube',T(x+side_x*.35,y,z+side_z*.275)@S(.05,.78,.05),WOOD,dict(material=6)
    yield 'cube',T(x,y+.385,z)@S(.78,.06,.63),WOOD,dict(material=6)
    # Faldones con grosor real, simétricos y apoyados en el marco.
    halfwidth=.49;rise=.23;angle=atan2(rise,halfwidth)
    for side in (-1,1):
        model=T(x+side*halfwidth/2,y+.40+rise/2,z)@R(-side*angle,'z')@S(hypot(halfwidth,rise),.05,.84)
        yield 'cube',model,ROOF,dict(material=7)
    for side in (-1,1):
        yield 'triangle',T(x,y+.40,z+side*.385)@S(.49,rise/1.6,1),ROOF,dict(material=7)
    yield 'cube',T(x,y+.64,z)@S(.065,.045,.85),(.72,.22,.16),dict(material=7)
