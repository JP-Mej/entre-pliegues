"""Controles y profundidad del plegado original. No descompone objetos."""
from math import exp
import numpy as np
OPEN_EPSILON = .001

def controls_locked(scene, opening, target=1.):
    return scene == 'village' and (opening < 1. or target < 1.)

def advance_opening(opening, target, dt):
    value = opening + (target - opening) * (1. - exp(-2.4 * dt))
    return float(target) if abs(value-target) < OPEN_EPSILON else value

def folded_projection(projection, view, items, opening):
    """Concentra el rango de profundidad en el libro para distinguir las capas.

    Sólo cambia Z: conserva tamaño, perspectiva, encuadre y modo ortográfico.
    Los límites incluyen todas las cajas transformadas, sin recortar objetos.
    """
    if opening >= 1.0 or not items:
        return projection
    near, far = float('inf'), 0.0
    for item in items:
        mesh = item['mesh']
        if not mesh.count:
            continue
        row = view[2] @ item['model']
        middle = -(float(row[:3] @ mesh.center) + float(row[3]))
        radius = float(np.abs(row[:3]) @ mesh.half_extent)
        near = min(near, middle - radius)
        far = max(far, middle + radius)
    if far <= 0.0 or not np.isfinite(near):
        return projection
    near = max(0.05, near * 0.8)
    far = max(near + 1.0, far + 2.0)
    result = projection.copy()
    a, b = float(projection[3, 2]), float(projection[3, 3])
    result[2, 2] = (a * (near + far) - 2.0 * b) / (far - near)
    result[2, 3] = (float(result[2, 2]) + a) * near - b
    return result
