"Crea búferes de color HDR y profundidad para la escena con MSAA y los reflejos."
from OpenGL.GL import *

HDR = GL_RGBA16F


def _texture(internal, size, fmt, kind, filtering=GL_LINEAR):
    # Reserva una textura en la GPU y configura filtrado y bordes.
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, internal, size[0], size[1], 0, fmt, kind, None)
    for prop in (GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER):
        glTexParameteri(GL_TEXTURE_2D, prop, filtering)
    for prop in (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T):
        glTexParameteri(GL_TEXTURE_2D, prop, GL_CLAMP_TO_EDGE)
    return tex


def _check(name):
    if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError(f'Framebuffer incompleto: {name}')


class ColorTarget:
    """Color HDR + profundidad, sin MSAA (reflejos de espejos y agua)."""

    def __init__(self, size):
        self.size = tuple(size)
        self.texture = _texture(HDR, size, GL_RGBA, GL_FLOAT)
        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        self.depth = glGenRenderbuffers(1)
        glBindRenderbuffer(GL_RENDERBUFFER, self.depth)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, *size)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.texture, 0)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.depth)
        glDrawBuffer(GL_COLOR_ATTACHMENT0)
        glReadBuffer(GL_COLOR_ATTACHMENT0)
        _check('reflejo')
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def close(self):
        glDeleteTextures([self.texture])
        glDeleteFramebuffers(1, [self.fbo])
        glDeleteRenderbuffers(1, [self.depth])


class SceneTarget:
    """Escena con MSAA (color HDR y profundidad) y su resolución a texturas de una muestra."""

    def __init__(self, size, samples=4):
        self.size = tuple(size)
        self.samples = max(1, min(samples, int(glGetIntegerv(GL_MAX_SAMPLES))))
        w, h = size
        # Renderizado multimuestreo: conserva MSAA y precisión HDR actuales.
        self.ms_fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.ms_fbo)
        self.ms_color, self.ms_depth = glGenRenderbuffers(2)
        glBindRenderbuffer(GL_RENDERBUFFER, self.ms_color)
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, self.samples, HDR, w, h)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, self.ms_color)
        glBindRenderbuffer(GL_RENDERBUFFER, self.ms_depth)
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, self.samples, GL_DEPTH_COMPONENT24, w, h)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.ms_depth)
        _check('escena MSAA')
        # Texturas resueltas: las leen las pasadas posteriores del renderizador.
        self.color = _texture(HDR, size, GL_RGBA, GL_FLOAT)
        self.depth = _texture(GL_DEPTH_COMPONENT24, size, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST)
        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.color, 0)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.depth, 0)
        _check('escena resuelta')
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def bind(self):
        glBindFramebuffer(GL_FRAMEBUFFER, self.ms_fbo)
        glViewport(0, 0, *self.size)

    def resolve(self):
        """Promedia las muestras del color y copia la profundidad (una muestra) a las texturas."""
        w, h = self.size
        glBindFramebuffer(GL_READ_FRAMEBUFFER, self.ms_fbo)
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, self.fbo)
        glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST)
        glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_DEPTH_BUFFER_BIT, GL_NEAREST)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def close(self):
        glDeleteFramebuffers(2, [self.ms_fbo, self.fbo])
        glDeleteRenderbuffers(2, [self.ms_color, self.ms_depth])
        glDeleteTextures([self.color, self.depth])
