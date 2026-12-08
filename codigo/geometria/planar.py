'Reflexión planar: matriz homogénea y descarte conservador por frustum.'
from dataclasses import dataclass
from math import pi
import numpy as np
from geometria.math3d import translate, rotate, scale

@dataclass
class Mirror:
    name: str
    center: tuple
    normal: tuple
    size: tuple

    def _geometry(self):
        """Plano, matriz y su inversa, calculados una vez (se consultan decenas de veces por cuadro).
        Se recalculan si cambian centro, normal o tamaño; los arreglos son de sólo lectura."""
        key = (tuple(self.center), tuple(self.normal), tuple(self.size))
        cache = self.__dict__.get('_geometry_cache')
        if cache is None or cache[0] != key:
            n = np.array(self.normal, dtype=np.float32)
            n /= np.linalg.norm(n)
            plane = np.array([*n, -np.dot(n, self.center)], np.float32)
            up = np.array((0, 0, -1) if abs(n[1]) > 0.99 else (0, 1, 0), np.float32)
            right = np.cross(up, n)
            right /= np.linalg.norm(right)
            basis = np.eye(4, dtype=np.float32)
            basis[:3, :3] = np.column_stack((right, np.cross(n, right), n))
            model = translate(*self.center) @ basis @ scale(*self.size, 1.0)
            inverse = np.linalg.inv(model)
            for a in (plane, model, inverse):
                a.flags.writeable = False
            cache = self.__dict__['_geometry_cache'] = (key, plane, model, inverse)
        return cache

    @property
    def plane(self):
        return self._geometry()[1]

    @property
    def model(self):
        return self._geometry()[2]

    def blocks(self, x, z, radius=0.3):
        """Volumen sólido del espejo vertical, por ambos lados del plano."""
        if abs(self.plane[1]) > 0.9:
            return False
        local = self._geometry()[3] @ np.array([x, self.center[1], z, 1])
        return abs(local[0]) <= 0.5 + radius / self.size[0] and abs(local[2]) <= radius + 0.12

    def visible(self, view_projection, eye):
        if np.dot(self.plane, np.array([*eye, 1])) <= 0.015:
            return False
        corners = np.array([[-0.5, -0.5, 0, 1], [0.5, -0.5, 0, 1], [0.5, 0.5, 0, 1], [-0.5, 0.5, 0, 1]], np.float32)
        clip = (view_projection @ self.model @ corners.T).T
        if np.all(clip[:, 3] <= 0):
            return False
        for axis in range(3):
            if np.all(clip[:, axis] < -clip[:, 3]) or np.all(clip[:, axis] > clip[:, 3]):
                return False
        return True

def reflection_matrix(plane):
    plane = np.array(plane, dtype=np.float32)
    plane /= np.linalg.norm(plane[:3])
    n = plane[:3]
    d = plane[3]
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] -= 2 * np.outer(n, n)
    m[:3, 3] = -2 * d * n
    return m
