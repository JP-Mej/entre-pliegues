"Subida del HUD a OpenGL por zonas, rotando varias texturas."
import numpy as np
import pygame
from OpenGL.GL import *
TEXTURES = 4

def union(a, b):
    if a is None:
        return b
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

class HudUpload:

    def __init__(self, renderer):
        self.renderer = renderer
        missing = TEXTURES - len(renderer.hud_textures)
        if missing > 0:
            extra = [int(t) for t in np.ravel(glGenTextures(missing))]
            for tex in extra:
                glBindTexture(GL_TEXTURE_2D, tex)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            renderer.hud_textures += extra
            renderer.hud_sizes += [None] * missing
        self.count = len(renderer.hud_textures)
        self.stale = [None] * self.count
        self.current = None

    def bind(self, surface, dirty=True):
        """Deja enlazada una textura con el contenido actual de surface. dirty: False si no cambió desde la llamada
        anterior, True si cambió entera o la zona (x0, y0, x1, y1) que cambió."""
        r = self.renderer
        size = surface.get_size()
        whole = (0, 0, *size)
        if dirty is False and self.current is not None and (r.hud_sizes[self.current] == size):
            glBindTexture(GL_TEXTURE_2D, r.hud_textures[self.current])
            return
        change = dirty if isinstance(dirty, tuple) else whole
        self.stale = [union(zone, change) for zone in self.stale]
        turn = 0 if self.current is None else (self.current + 1) % self.count
        glBindTexture(GL_TEXTURE_2D, r.hud_textures[turn])
        if r.hud_sizes[turn] != size:
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size[0], size[1], 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
            r.hud_sizes[turn] = size
            self.stale[turn] = whole
        x0, y0, x1, y1 = self.stale[turn]
        masks = surface.get_masks()
        fmt = {(16711680, 65280, 255, 4278190080): GL_BGRA, (255, 65280, 16711680, 4278190080): GL_RGBA}.get(tuple(masks)) if surface.get_bytesize() == 4 else None
        if fmt is None:
            data, fmt, row = (pygame.image.tobytes(surface, 'RGBA', False), GL_RGBA, size[0])
        else:
            data, row = (np.frombuffer(surface.get_buffer(), np.uint8), surface.get_pitch() // 4)
        if x1 > x0 and y1 > y0:
            glPixelStorei(GL_UNPACK_ROW_LENGTH, row)
            glPixelStorei(GL_UNPACK_SKIP_PIXELS, x0)
            glPixelStorei(GL_UNPACK_SKIP_ROWS, y0)
            glTexSubImage2D(GL_TEXTURE_2D, 0, x0, y0, x1 - x0, y1 - y0, fmt, GL_UNSIGNED_BYTE, data)
            glPixelStorei(GL_UNPACK_ROW_LENGTH, 0)
            glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0)
            glPixelStorei(GL_UNPACK_SKIP_ROWS, 0)
        del data
        self.stale[turn] = None
        self.current = turn
        r.hud_turn = turn
