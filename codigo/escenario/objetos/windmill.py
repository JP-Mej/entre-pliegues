'Ensamble del molino: poste, eje, rotor adelantado y botón central sólido.\n\nLas aspas se pliegan hacia atrás. Su envolvente Z queda delante del poste\ndurante todo el giro alrededor de Z, incluso al considerar el grosor del papel.\n'
from math import pi
from geometria.math3d import translate as T, rotate as R, scale as S
from escenario.village_layout import WINDMILL
X, Z = WINDMILL
POST_Z = Z - 0.5
ROTOR_Y = 2.5
ROTOR_Z = Z + 0.45
BOUNDS = (X, Z, 1.66, 0.66)

def blade_model(time, index):
    return T(X, ROTOR_Y, ROTOR_Z) @ R(time * 0.9 + index * pi / 2, 'z') @ T(0.04, 0, 0) @ R(0.38, 'y') @ R(-pi / 2, 'z') @ S(0.35, 0.85, 1)

def parts(time):
    yield ('cube', T(X, 1.3, POST_Z) @ S(0.25, 2.6, 0.25), (0.59, 0.38, 0.19), dict(material=6))
    yield ('cube', T(X, ROTOR_Y, Z - 0.04) @ S(0.13, 0.13, 0.98), (0.69, 0.56, 0.32), dict(material=4))
    for i in range(4):
        yield ('triangle', blade_model(time, i), (0.93, 0.95, 0.98), dict(material=4, inspect=True))
    yield ('sphere', T(X, ROTOR_Y, ROTOR_Z + 0.035) @ S(0.27, 0.27, 0.13), (1.0, 0.7, 0.22), dict(material=4))
PAPER_PINWHEEL = True

def assembly(time):
    "Selecciona las piezas del rehilete de papel o del molino según PAPER_PINWHEEL."
    if PAPER_PINWHEEL:
        import escenario.objetos.paper_pinwheel as paper_pinwheel
        return paper_pinwheel.parts(time)
    return parts(time)
