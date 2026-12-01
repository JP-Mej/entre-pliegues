"""Tiempo y matrices del cierre/apertura, independientes del contexto OpenGL."""
import numpy as np

BOOK_DURATION=1.8
def smooth(value):
    value=float(np.clip(value,0,1));return value*value*(3-2*value)

def closure(progress):
    if progress<.20:return 0.
    if progress<.44:return smooth((progress-.20)/.24)
    if progress<=.56:return 1.
    return 1-smooth((progress-.56)/.24)

