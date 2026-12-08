'Altura compartida por la loma visible y el apoyo de sus objetos.'
from math import sin, cos, pi
from escenario.village_layout import WINDMILL
HILL_X = 14.0
HILL_Z = -2.05
KNOLL_X, KNOLL_Z = (WINDMILL[0], WINDMILL[1] - 0.2)
KNOLL_RX, KNOLL_RZ = (2.1, 1.45)
KNOLL_TOP = 0.3
WINDMILL_BASE = 0.08 + KNOLL_TOP + 0.002

def castle_hill_rise(x, z):
    if abs(x - HILL_X) >= 4 or abs(z - HILL_Z) >= 2.5:
        return 0.0
    return 0.7 * sin(pi * ((x - HILL_X) / 8 + 0.5)) * sin(pi * ((z - HILL_Z) / 5 + 0.5))

def knoll_rise(x, z):
    dx, dz = ((x - KNOLL_X) / KNOLL_RX, (z - KNOLL_Z) / KNOLL_RZ)
    if abs(dx) >= 1 or abs(dz) >= 1:
        return 0.0
    return KNOLL_TOP * min(1.0, 1.6 * cos(pi * dx / 2) * cos(pi * dz / 2))

def hill_rise(x, z):
    return castle_hill_rise(x, z) + knoll_rise(x, z)

def on_hill(x, z, margin=0.0):
    """¿(x, z) cae sobre la loma del castillo o la colinita del molino (o a menos de `margin` de su falda)?"""
    return abs(x - HILL_X) < 4 + margin and abs(z - HILL_Z) < 2.5 + margin or (abs(x - KNOLL_X) < KNOLL_RX + margin and abs(z - KNOLL_Z) < KNOLL_RZ + margin)

def paper_base(x, z, hx=0.2, hz=0.08):
    return max(0.1, max((0.08 + hill_rise(x + dx, z + dz) for dx in (-hx, hx) for dz in (-hz, hz))) + 0.01)
