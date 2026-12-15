"""Posición, límites y ensamblaje del rehilete de papel."""
from escenario.village_layout import WINDMILL
X, Z = WINDMILL
POST_Z = Z - 0.5
ROTOR_Y = 2.5
ROTOR_Z = Z + 0.45
BOUNDS = (X, Z, 1.66, 0.66)



def assembly(time):
    """Genera las piezas del rehilete de papel para el instante indicado."""
    from escenario.objetos.paper_pinwheel import parts
    return parts(time)
