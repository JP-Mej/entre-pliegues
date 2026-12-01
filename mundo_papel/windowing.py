"""Tamaño inicial acotado al área útil del monitor, incluida la barra de tareas."""
import os

def work_area(fallback):
    if os.name=='nt':
        try:
            import ctypes
            from ctypes import wintypes
            rect=wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(48,0,ctypes.byref(rect),0):
                return rect.left,rect.top,rect.right-rect.left,rect.bottom-rect.top
        except (AttributeError,OSError):pass
    return 0,0,*fallback

def initial_size(area,width=None,height=None):
    aw=max(1,int(area[0])-32);ah=max(1,int(area[1])-64)
    if width is not None and width<=0 or height is not None and height<=0:
        raise ValueError('El ancho y alto deben ser positivos.')
    if width is not None or height is not None:
        w=width or round(height*1.6);h=height or round(width/1.6)
        factor=min(1,aw/w,ah/h)
        return max(1,int(w*factor)),max(1,int(h*factor))
    return aw,ah
