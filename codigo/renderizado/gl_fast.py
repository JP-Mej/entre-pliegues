"Accede a funciones OpenGL mediante ctypes para reducir el coste de las llamadas desde Python."
import ctypes
import sys
from OpenGL import GL
from OpenGL import platform
_FUNC = ctypes.WINFUNCTYPE if sys.platform == 'win32' else ctypes.CFUNCTYPE
_int, _uint, _ptr, _bool, _float = (ctypes.c_int, ctypes.c_uint, ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_float)
_FLOATS = ctypes.POINTER(ctypes.c_float)

def _address(name):
    address = platform.PLATFORM.getExtensionProcedure(name.encode())
    if address:
        return address if isinstance(address, int) else ctypes.cast(address, ctypes.c_void_p).value
    if sys.platform == 'win32':
        return ctypes.cast(getattr(ctypes.windll.opengl32, name), ctypes.c_void_p).value
    return None

def _prototype(name, *args):
    address = _address(name)
    if not address:
        raise OSError(name)
    return _FUNC(None, *args)(address)

class FastGL:
    """Se crea con el contexto OpenGL ya activo."""

    def __init__(self):
        try:
            self.uniform_matrix4 = _prototype('glUniformMatrix4fv', _int, _int, _bool, _ptr)
            self.uniform3 = _prototype('glUniform3fv', _int, _int, _ptr)
            self.uniform4 = _prototype('glUniform4fv', _int, _int, _ptr)
            self.bind_vertex_array = _prototype('glBindVertexArray', _uint)
            self.draw_elements = _prototype('glDrawElements', _uint, _int, _uint, _ptr)
            self.uniform1i = _prototype('glUniform1i', _int, _int)
            self.uniform1f = _prototype('glUniform1f', _int, _float)
            self.uniform3f = _prototype('glUniform3f', _int, _float, _float, _float)
            self.uniform4f = _prototype('glUniform4f', _int, _float, _float, _float, _float)
            self.direct = True
        except (OSError, AttributeError, TypeError):
            self.direct = False
            self.uniform1i, self.uniform1f = (GL.glUniform1i, GL.glUniform1f)
            self.uniform3f, self.uniform4f = (GL.glUniform3f, GL.glUniform4f)
            self.uniform_matrix4 = lambda loc, n, t, p: GL.glUniformMatrix4fv(loc, n, t, ctypes.cast(p, _FLOATS))
            self.uniform3 = lambda loc, n, p: GL.glUniform3fv(loc, n, ctypes.cast(p, _FLOATS))
            self.uniform4 = lambda loc, n, p: GL.glUniform4fv(loc, n, ctypes.cast(p, _FLOATS))
            self.bind_vertex_array = GL.glBindVertexArray
            self.draw_elements = GL.glDrawElements
        try:
            self.draw_instanced_base = _prototype('glDrawElementsInstancedBaseInstance', _uint, _int, _uint, _ptr, _int, _uint)
        except (OSError, AttributeError, TypeError):
            self.draw_instanced_base = None
