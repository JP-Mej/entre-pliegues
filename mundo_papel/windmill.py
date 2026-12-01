"""Ensamble del molino: poste, eje, rotor adelantado y botón central sólido.

Las aspas se pliegan hacia atrás. Su envolvente Z queda delante del poste
durante todo el giro alrededor de Z, incluso al considerar el grosor del papel.
"""
from math import pi
from math3d import translate as T,rotate as R,scale as S

X=4.3
POST_Z=-.5
ROTOR_Y=2.5
ROTOR_Z=.45
BOUNDS=(X,0.,1.66,.66)

def blade_model(time,index):
    return (T(X,ROTOR_Y,ROTOR_Z)@R(time*.9+index*pi/2,'z')@
            T(.04,0,0)@R(.38,'y')@R(-pi/2,'z')@S(.35,.85,1))

def parts(time):
    yield 'cube',T(X,1.3,POST_Z)@S(.25,2.6,.25),(.59,.38,.19),dict(material=6)
    # El eje une el poste con el rotor; no hay piezas suspendidas en el hueco.
    yield 'cube',T(X,ROTOR_Y,-.04)@S(.13,.13,.98),(.69,.56,.32),dict(material=4)
    for i in range(4):
        yield 'triangle',blade_model(time,i),(.93,.95,.98),dict(material=4,inspect=True)
    # Volumen en vez de disco plano: tapa las raíces y coincide con el eje.
    yield 'sphere',T(X,ROTOR_Y,ROTOR_Z+.035)@S(.27,.27,.13),(1.,.70,.22),dict(material=4)
