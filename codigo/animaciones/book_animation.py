"Tiempo y matrices del cierre/apertura, independientes del contexto OpenGL."
import numpy as np
BOOK_DURATION = 2.4
CAMERA_END = 0.17
FLAT_END = 0.3
CLOSED_START = 0.45
FLAT = 0.02

def smooth(value):
    value = float(np.clip(value, 0, 1))
    return value * value * (3 - 2 * value)

def _half(progress):
    return min(progress, 1 - progress)

def closure(progress):
    """0 libro abierto, 1 cerrado."""
    return smooth((_half(progress) - FLAT_END) / (CLOSED_START - FLAT_END))

def compression(progress):
    """Altura del escenario: 1 en pie, FLAT aplastado."""
    return 1 - (1 - FLAT) * smooth((_half(progress) - CAMERA_END) / (FLAT_END - CAMERA_END))

def camera_away(progress):
    """0 cámara en la escena, 1 en la vista general del libro."""
    return smooth(_half(progress) / CAMERA_END)
