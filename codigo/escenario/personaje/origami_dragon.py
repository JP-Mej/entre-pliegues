"Dragón de origami: láminas plegadas con grosor, aristas vivas y pliegues triangulados."
from functools import lru_cache
from math import pi, sin, cos
import numpy as np
from geometria.math3d import translate as T, rotate as R, scale as S, bezier
PAPER_MAIN = (0.88, 0.39, 0.21)
PAPER_LIGHT = (0.94, 0.48, 0.28)
PAPER_SHADE = (0.77, 0.31, 0.16)
PAPER_ACCENT = (0.95, 0.56, 0.33)
PAPER_INK = (0.22, 0.08, 0.06)

def _emit_triangles(triangles):
    vertices = []
    indices = []
    for p0, p1, p2 in triangles:
        a = np.asarray(p0, float)
        b = np.asarray(p1, float)
        c = np.asarray(p2, float)
        normal = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-10:
            continue
        n = normal / norm
        axes = [ax for ax in range(3) if ax != int(np.argmax(np.abs(n)))]
        k = len(vertices)
        for p in (a, b, c):
            uv = p[axes] * 1.15
            vertices.append((*p, *n, *uv))
        indices.extend((k, k + 1, k + 2))
        continue
    return (np.asarray(vertices, np.float32), np.asarray(indices, np.uint32))

def combine_meshes(parts):
    vs = []
    ix = []
    offset = 0
    for v, i in parts:
        if len(v) == 0:
            continue
        vs.append(v)
        ix.append(i + offset)
        offset += len(v)
    if not vs:
        return (np.zeros((0, 8), np.float32), np.zeros((0,), np.uint32))
    return (np.concatenate(vs).astype(np.float32), np.concatenate(ix).astype(np.uint32))

def mirror_x(mesh):
    v, ix = mesh
    mv = v.copy()
    mv[:, 0] *= -1
    mv[:, 3] *= -1
    mix = ix.reshape(-1, 3)[:, [0, 2, 1]].ravel().copy()
    return (mv, mix)

def folded_sheet(points, faces, thickness=0.015):
    """Extruye una superficie triangulada en una lámina cerrada de papel con grosor."""
    pts = np.asarray(points, float)
    vnormals = np.zeros_like(pts)
    directed = set()
    for i, j, k in faces:
        n = np.cross(pts[j] - pts[i], pts[k] - pts[i])
        norm = float(np.linalg.norm(n))
        if norm > 1e-10:
            n /= norm
        vnormals[i] += n
        vnormals[j] += n
        vnormals[k] += n
        directed.update(((i, j), (j, k), (k, i)))
    lengths = np.maximum(np.linalg.norm(vnormals, axis=1, keepdims=True), 1e-08)
    vnormals /= lengths
    front = pts + vnormals * (thickness * 0.5)
    back = pts - vnormals * (thickness * 0.5)
    tris = []
    for i, j, k in faces:
        tris.append((front[i], front[j], front[k]))
        tris.append((back[i], back[k], back[j]))
    for a, b in directed:
        if (b, a) not in directed:
            tris.append((front[a], back[a], back[b]))
            tris.append((front[a], back[b], front[b]))
    return _emit_triangles(tris)

def folded_tube(centers, profiles, cap_start=True, cap_end=True, diagonal_flip=False):
    """Construye un volumen poligonal de secciones anulares sin caras invertidas."""
    centers = [np.asarray(c, float) for c in centers]
    rings = []
    for i, c in enumerate(centers):
        tangent = centers[min(i + 1, len(centers) - 1)] - centers[max(i - 1, 0)]
        t_len = float(np.linalg.norm(tangent))
        tangent = tangent / max(t_len, 1e-08)
        right = np.array([1.0, 0.0, 0.0])
        right -= tangent * float(np.dot(right, tangent))
        if np.linalg.norm(right) < 1e-06:
            right = np.array([0.0, 0.0, 1.0])
            right -= tangent * float(np.dot(right, tangent))
        right /= np.linalg.norm(right)
        up = np.cross(tangent, right)
        rings.append([c + right * x + up * y for x, y in profiles[i]])
        continue
    n_pts = len(profiles[0])
    tris = []
    for i in range(len(rings) - 1):
        r0, r1 = (rings[i], rings[i + 1])
        for j in range(n_pts):
            k = (j + 1) % n_pts
            a, b, c, d = (r0[j], r0[k], r1[k], r1[j])
            if (i + j + (1 if diagonal_flip else 0)) % 2 == 0:
                tris.append((a, b, c))
                tris.append((a, c, d))
            else:
                tris.append((a, b, d))
                tris.append((b, c, d))
    if cap_start:
        c0 = centers[0]
        for j in range(n_pts):
            k = (j + 1) % n_pts
            tris.append((c0, rings[0][k], rings[0][j]))
    if cap_end:
        c1 = centers[-1]
        for j in range(n_pts):
            k = (j + 1) % n_pts
            tris.append((c1, rings[-1][j], rings[-1][k]))
    return _emit_triangles(tris)

def folded_wedge(sections, cap_start=True, cap_end=True):
    """Construye una malla cerrada a partir de anillos 3D explícitos en sentido CCW."""
    n_pts = len(sections[0])
    tris = []
    for i in range(len(sections) - 1):
        r0, r1 = (sections[i], sections[i + 1])
        for j in range(n_pts):
            k = (j + 1) % n_pts
            a, b, c, d = (r0[j], r0[k], r1[k], r1[j])
            if (i + j) % 2 == 0:
                tris.append((a, b, c))
                tris.append((a, c, d))
            else:
                tris.append((a, b, d))
                tris.append((b, c, d))
    if cap_start:
        c0 = np.mean(sections[0], axis=0)
        for j in range(n_pts):
            k = (j + 1) % n_pts
            tris.append((c0, sections[0][k], sections[0][j]))
    if cap_end:
        c1 = np.mean(sections[-1], axis=0)
        for j in range(n_pts):
            k = (j + 1) % n_pts
            tris.append((c1, sections[-1][j], sections[-1][k]))
    return _emit_triangles(tris)

def kite_profile(w_mid, h_top, w_low, h_low, h_bot, h_up=None):
    if h_up is None:
        h_up = h_top * 0.42
    return [(0.0, h_top), (-w_mid, h_up), (-w_low, -h_low), (0.0, -h_bot), (w_low, -h_low), (w_mid, h_up)]

def wing():
    """Ala de origami en abanico con pico alto de muñeca, punta arqueada y pliegues monte/valle."""
    pts = [(-0.04, 0.0, 0.0), (0.2, 0.38, 0.04), (0.52, 0.72, -0.02), (1.02, 0.69, -0.09), (1.52, 0.75, -0.22), (0.94, 0.46, -0.23), (1.26, 0.34, -0.29), (0.86, 0.32, 0.02), (1.18, 0.14, -0.05), (0.68, 0.2, -0.17), (0.86, -0.02, -0.22), (0.54, 0.1, 0.05), (0.73, -0.18, 0.01), (0.32, 0.0, -0.12), (0.42, -0.22, -0.15), (0.22, -0.34, 0.02), (-0.04, -0.22, 0.03)]
    faces = [(0, 1, 2), (2, 3, 4), (2, 4, 5), (4, 6, 5), (2, 5, 7), (5, 6, 8), (5, 8, 7), (2, 7, 9), (7, 8, 10), (7, 10, 9), (2, 9, 11), (9, 10, 12), (9, 12, 11), (0, 2, 11), (0, 11, 13), (11, 12, 14), (11, 14, 13), (0, 13, 15), (13, 14, 15), (0, 15, 16)]
    sheet = folded_sheet(pts, faces, thickness=0.015)
    arm_centers = [(-0.04, 0.0, 0.0), (0.2, 0.38, 0.04), (0.52, 0.72, -0.02), (1.02, 0.69, -0.09), (1.52, 0.75, -0.22)]
    arm_profiles = [[(0, 0.036), (-0.022, 0), (0, -0.024), (0.022, 0)], [(0, 0.034), (-0.021, 0), (0, -0.022), (0.021, 0)], [(0, 0.032), (-0.02, 0), (0, -0.02), (0.02, 0)], [(0, 0.022), (-0.014, 0), (0, -0.014), (0.014, 0)], [(0, 0.006), (-0.004, 0), (0, -0.004), (0.004, 0)]]
    arm = folded_tube(arm_centers, arm_profiles)
    return combine_meshes([sheet, arm])

def make_body():
    """Cuerpo agazapado y compacto con cuello firme ligeramente inclinado al frente."""
    centers = [(0.0, 0.25, -0.34), (0.0, 0.31, -0.18), (0.0, 0.37, -0.01), (0.0, 0.49, 0.15), (0.0, 0.66, 0.22), (0.0, 0.84, 0.26), (0.0, 1.02, 0.3), (0.0, 1.12, 0.34)]
    profiles = [kite_profile(0.13, 0.12, 0.11, 0.05, 0.08, 0.05), kite_profile(0.24, 0.18, 0.22, 0.09, 0.13, 0.07), kite_profile(0.25, 0.19, 0.23, 0.1, 0.16, 0.08), kite_profile(0.22, 0.19, 0.2, 0.1, 0.18, 0.07), kite_profile(0.135, 0.125, 0.125, 0.06, 0.13, 0.045), kite_profile(0.102, 0.098, 0.092, 0.045, 0.105, 0.038), kite_profile(0.084, 0.082, 0.076, 0.035, 0.085, 0.03), kite_profile(0.074, 0.072, 0.064, 0.028, 0.068, 0.025)]
    return folded_tube(centers, profiles)

def make_chest_pleats():
    """Pliegues en V ceñidos a la quilla del pecho y garganta, sin sobresalir como picos."""
    parts = []
    levels = [((0.0, 0.38, 0.285), 0.165, 0.072, 0.012, -0.52), ((0.0, 0.5, 0.325), 0.145, 0.074, 0.014, -0.36), ((0.0, 0.63, 0.34), 0.128, 0.07, 0.014, -0.22), ((0.0, 0.75, 0.352), 0.11, 0.068, 0.013, -0.16), ((0.0, 0.87, 0.368), 0.095, 0.064, 0.012, -0.14), ((0.0, 0.99, 0.392), 0.08, 0.056, 0.011, -0.1)]
    for (cx, cy, cz), w, h, d, tilt in levels:
        sec0 = [np.array([0.0, 0.035, -0.01]), np.array([-w, 0.055, -0.13]), np.array([0.0, 0.015, -0.04]), np.array([w, 0.055, -0.13])]
        sec1 = [np.array([0.0, -h, d]), np.array([-w * 0.6, -h * 0.42, -0.055]), np.array([0.0, -h * 0.65, -0.025]), np.array([w * 0.6, -h * 0.42, -0.055])]
        m = T(cx, cy, cz) @ R(tilt, 'x')
        r0 = [(m @ np.append(p, 1))[:3] for p in sec0]
        r1 = [(m @ np.append(p, 1))[:3] for p in sec1]
        parts.append(folded_wedge([r0, r1]))
        continue
    return combine_meshes(parts)

def make_dorsal_spines():
    """Cresta de espinas triangulares en sierra por toda la nuca y espalda."""
    parts = []
    spine_pts = [((0.0, 1.07, 0.25), 0.072, 0.11, -0.52), ((0.0, 0.96, 0.2), 0.07, 0.105, -0.48), ((0.0, 0.84, 0.16), 0.066, 0.1, -0.44), ((0.0, 0.72, 0.13), 0.064, 0.095, -0.42), ((0.0, 0.6, 0.07), 0.07, 0.1, -0.46), ((0.0, 0.49, -0.05), 0.075, 0.105, -0.58), ((0.0, 0.41, -0.18), 0.068, 0.09, -0.68)]
    for (x, y, z), base_len, height, pitch in spine_pts:
        pts = [np.array([0.0, 0.0, base_len * 0.55]), np.array([-0.022, 0.0, -base_len * 0.45]), np.array([0.022, 0.0, -base_len * 0.45]), np.array([0.0, height, -base_len * 0.75])]
        m = T(x, y, z) @ R(pitch, 'x')
        wpts = [(m @ np.append(p, 1))[:3] for p in pts]
        tris = [(wpts[0], wpts[1], wpts[3]), (wpts[2], wpts[0], wpts[3]), (wpts[1], wpts[2], wpts[3]), (wpts[0], wpts[2], wpts[1])]
        parts.append(_emit_triangles(tris))
        continue
    return combine_meshes(parts)

def make_head():
    """Cabeza en cuña compacta: cejas marcadas, puente escalonado y morro facetado."""
    sections = [[(0.0, 0.102, -0.04), (-0.088, 0.052, -0.03), (-0.096, -0.03, -0.02), (0.0, -0.04, -0.02), (0.096, -0.03, -0.02), (0.088, 0.052, -0.03)], [(0.0, 0.115, 0.07), (-0.095, 0.072, 0.07), (-0.098, -0.016, 0.08), (0.0, -0.024, 0.08), (0.098, -0.016, 0.08), (0.095, 0.072, 0.07)], [(0.0, 0.084, 0.17), (-0.068, 0.06, 0.17), (-0.074, -0.005, 0.18), (0.0, -0.008, 0.18), (0.074, -0.005, 0.18), (0.068, 0.06, 0.17)], [(0.0, 0.072, 0.27), (-0.05, 0.052, 0.27), (-0.054, -0.002, 0.275), (0.0, -0.004, 0.275), (0.054, -0.002, 0.275), (0.05, 0.052, 0.27)], [(0.0, 0.05, 0.335), (-0.028, 0.034, 0.335), (-0.026, 0.002, 0.342), (0.0, -0.002, 0.345), (0.026, 0.002, 0.342), (0.028, 0.034, 0.335)]]
    return folded_wedge([[np.array(p) for p in sec] for sec in sections])

def make_jaw():
    """Mandíbula inferior fina en V plegada."""
    sections = [[(0.0, -0.016, 0.0), (-0.074, -0.02, 0.0), (0.0, -0.066, 0.01), (0.074, -0.02, 0.0)], [(0.0, -0.018, 0.14), (-0.056, -0.02, 0.14), (0.0, -0.056, 0.145), (0.056, -0.02, 0.14)], [(0.0, -0.018, 0.26), (-0.04, -0.018, 0.26), (0.0, -0.044, 0.26), (0.04, -0.018, 0.26)], [(0.0, -0.014, 0.325), (-0.02, -0.014, 0.32), (0.0, -0.03, 0.325), (0.02, -0.014, 0.32)]]
    return folded_wedge([[np.array(p) for p in sec] for sec in sections])

def make_mouth_crease():
    """Sombra interior remetida del pliegue de la boca."""
    sections = [[(0.0, -0.006, 0.04), (-0.042, -0.01, 0.04), (0.0, -0.018, 0.04), (0.042, -0.01, 0.04)], [(0.0, -0.007, 0.285), (-0.02, -0.009, 0.285), (0.0, -0.015, 0.285), (0.02, -0.009, 0.285)]]
    return folded_wedge([[np.array(p) for p in sec] for sec in sections])

def make_horn():
    """Cuerno de origami firme e inclinado hacia atrás (~45 grados)."""
    centers = [(0.0, 0.0, 0.0), (0.02, 0.065, -0.095), (0.042, 0.125, -0.195), (0.062, 0.17, -0.275)]
    profiles = [[(0.0, 0.038), (-0.028, 0.0), (0.0, -0.026), (0.028, 0.0)], [(0.0, 0.026), (-0.02, 0.0), (0.0, -0.018), (0.02, 0.0)], [(0.0, 0.014), (-0.01, 0.0), (0.0, -0.01), (0.01, 0.0)], [(0.0, 0.002), (-0.002, 0.0), (0.0, -0.002), (0.002, 0.0)]]
    return folded_tube(centers, profiles)

def make_cheek_fan():
    """Abanico de púas laterales integrado tras la mejilla y mandíbula."""
    pts = [(-0.01, 0.04, 0.03), (-0.01, -0.025, 0.04), (0.015, 0.01, -0.02), (0.065, 0.11, -0.16), (0.08, 0.035, -0.15), (0.045, -0.045, -0.12), (0.035, 0.06, -0.08), (0.035, -0.005, -0.07)]
    faces = [(0, 2, 6), (0, 6, 3), (6, 2, 4), (2, 7, 4), (2, 1, 7), (1, 5, 7)]
    return folded_sheet(pts, faces, thickness=0.014)

def make_foreleg():
    """Pata delantera agazapada: hombro triangular ancho, codo bajo y antebrazo firme."""
    joints = [(0.16, 0.51, 0.14), (0.26, 0.34, 0.06), (0.3, 0.21, 0.02), (0.3, 0.16, 0.22), (0.3, 0.135, 0.32)]
    profiles = [[(0.0, 0.135), (-0.055, 0.0), (0.0, -0.115), (0.055, 0.0)], [(0.0, 0.115), (-0.048, 0.0), (0.0, -0.1), (0.048, 0.0)], [(0.0, 0.085), (-0.04, 0.0), (0.0, -0.075), (0.04, 0.0)], [(0.0, 0.065), (-0.032, 0.0), (0.0, -0.055), (0.032, 0.0)], [(0.0, 0.044), (-0.026, 0.0), (0.0, -0.038), (0.026, 0.0)]]
    core = folded_tube(joints, profiles)
    shoulder_pts = [(0.17, 0.59, 0.18), (0.22, 0.45, 0.26), (0.19, 0.48, -0.03), (0.32, 0.22, 0.01), (0.28, 0.37, 0.17)]
    shoulder_faces = [(0, 1, 4), (0, 4, 2), (2, 4, 3), (1, 3, 4)]
    shoulder = folded_sheet(shoulder_pts, shoulder_faces, thickness=0.016)
    forearm_pts = [(0.32, 0.22, 0.01), (0.33, 0.29, 0.13), (0.28, 0.15, 0.14), (0.3, 0.145, 0.34)]
    forearm_faces = [(0, 1, 3), (0, 3, 2)]
    forearm = folded_sheet(forearm_pts, forearm_faces, thickness=0.016)
    return combine_meshes([core, shoulder, forearm])

def make_hindleg():
    """Pata trasera agazapada con muslo triangular prominente pegado a la cadera."""
    joints = [(0.19, 0.34, -0.2), (0.32, 0.28, -0.1), (0.38, 0.24, -0.02), (0.37, 0.16, -0.22), (0.39, 0.14, -0.09)]
    profiles = [[(0.0, 0.15), (-0.062, 0.0), (0.0, -0.12), (0.062, 0.0)], [(0.0, 0.13), (-0.055, 0.0), (0.0, -0.105), (0.055, 0.0)], [(0.0, 0.09), (-0.044, 0.0), (0.0, -0.078), (0.044, 0.0)], [(0.0, 0.065), (-0.034, 0.0), (0.0, -0.055), (0.034, 0.0)], [(0.0, 0.044), (-0.028, 0.0), (0.0, -0.036), (0.028, 0.0)]]
    core = folded_tube(joints, profiles)
    thigh_pts = [(0.2, 0.43, -0.24), (0.24, 0.37, -0.04), (0.21, 0.22, -0.31), (0.4, 0.24, -0.01), (0.36, 0.3, -0.17)]
    thigh_faces = [(0, 1, 4), (0, 4, 2), (1, 3, 4), (4, 3, 2)]
    thigh = folded_sheet(thigh_pts, thigh_faces, thickness=0.017)
    return combine_meshes([core, thigh])

def make_foot():
    """Pie compacto de origami con tres garras plegadas apoyadas al ras sobre el libro."""
    parts = []
    pad = folded_wedge([[np.array([0.0, 0.042, -0.04]), np.array([-0.042, 0.018, -0.04]), np.array([-0.046, 0.0, -0.04]), np.array([0.046, 0.0, -0.04]), np.array([0.042, 0.018, -0.04])], [np.array([0.0, 0.034, 0.04]), np.array([-0.054, 0.014, 0.04]), np.array([-0.058, 0.0, 0.04]), np.array([0.058, 0.0, 0.04]), np.array([0.054, 0.014, 0.04])]])
    parts.append(pad)
    for dx, ang, length in ((-0.04, -0.2, 0.072), (0.0, 0.0, 0.085), (0.04, 0.2, 0.072)):
        claw = folded_wedge([[np.array([0.0, 0.026, 0.0]), np.array([-0.017, 0.0, 0.0]), np.array([0.017, 0.0, 0.0])], [np.array([0.0, 0.005, length]), np.array([-0.003, 0.0, length]), np.array([0.003, 0.0, length])]])
        v, ix = claw
        m = T(dx, 0.0, 0.032) @ R(ang, 'y')
        v = v.copy()
        v[:, :3] = v[:, :3] @ m[:3, :3].T + m[:3, 3]
        v[:, 3:6] = v[:, 3:6] @ m[:3, :3].T
        parts.append((v, ix))
        continue
    return combine_meshes(parts)

def make_tail():
    """Cola segmentada en 9 pliegues acordeón escalonados con punta elevada sobre el libro."""
    path = [(0.0, 0.25, -0.32), (0.2, 0.23, -0.56), (0.52, 0.24, -0.71), (0.84, 0.29, -0.6)]
    n_seg = 9
    parts = []
    us = np.linspace(0.0, 1.0, n_seg + 1)
    pts = [bezier(path, float(u)) for u in us]
    for i in range(n_seg):
        p0 = pts[i]
        p1 = pts[i + 1]
        d = p1 - p0
        p1_ext = p0 + d * 1.26
        t = d / max(float(np.linalg.norm(d)), 1e-08)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, t)
        right /= max(float(np.linalg.norm(right)), 1e-08)
        up = np.cross(t, right)
        k0 = 1.0 - i / n_seg
        k1 = max(1.0 - (i + 1) / n_seg, 0.05)
        w0, h0_top, h0_bot = (0.118 * k0, 0.155 * k0, 0.052 * k0)
        w1, h1_top, h1_bot = (0.08 * k1, 0.11 * k1, 0.034 * k1)
        sec0 = [p0 + up * h0_top, p0 - right * w0, p0 - up * h0_bot, p0 + right * w0]
        sec1 = [p1_ext + up * h1_top, p1_ext - right * w1, p1_ext - up * h1_bot, p1_ext + right * w1]
        parts.append(folded_wedge([sec0, sec1]))
        continue
    return combine_meshes(parts)

def meshes():
    right_wing = wing()
    right_fore = make_foreleg()
    right_hind = make_hindleg()
    right_cheek = make_cheek_fan()
    right_horn = make_horn()
    data = {'origami_body': make_body(), 'origami_chest_pleats': make_chest_pleats(), 'origami_dorsal': make_dorsal_spines(), 'origami_head': make_head(), 'origami_jaw': make_jaw(), 'origami_mouth': make_mouth_crease(), 'origami_horn': right_horn, 'origami_horn_left': mirror_x(right_horn), 'origami_cheek': right_cheek, 'origami_cheek_left': mirror_x(right_cheek), 'origami_foreleg': right_fore, 'origami_foreleg_left': mirror_x(right_fore), 'origami_hindleg': right_hind, 'origami_hindleg_left': mirror_x(right_hind), 'origami_foot': make_foot(), 'origami_tail': make_tail(), 'origami_wing': right_wing, 'origami_wing_left': mirror_x(right_wing)}
    return data

def _page_y(x):
    """Altura exacta de la cara superior de las páginas abiertas en coordenadas root."""
    return 0.0903 + 0.10033 * abs(x)

def build(w, root):
    w.add('origami_body', root, PAPER_MAIN, material=1)
    w.add('origami_chest_pleats', root, PAPER_LIGHT, material=1)
    w.add('origami_dorsal', root, PAPER_ACCENT, material=1)
    w.add('origami_tail', root, PAPER_SHADE, material=1)
    head = root @ T(0.0, 1.13, 0.33) @ R(-0.14, 'y') @ R(0.06, 'x')
    w.add('origami_head', head, PAPER_LIGHT, material=1)
    w.add('origami_jaw', head, PAPER_MAIN, material=1)
    w.add('origami_mouth', head, PAPER_INK, material=1)
    for side in (-1, 1):
        w.add('origami_horn' if side > 0 else 'origami_horn_left', head @ T(side * 0.048, 0.095, 0.025) @ R(-side * 0.1, 'z'), PAPER_ACCENT, material=1)
        w.add('origami_horn' if side > 0 else 'origami_horn_left', head @ T(side * 0.068, 0.068, 0.005) @ R(-side * 0.58, 'z') @ R(-0.2, 'x') @ S(0.64, 0.64, 0.64), PAPER_SHADE, material=1)
        w.add('origami_cheek' if side > 0 else 'origami_cheek_left', head @ T(side * 0.082, 0.006, 0.02), PAPER_SHADE, material=1)
        w.add('origami_foreleg' if side > 0 else 'origami_foreleg_left', root, PAPER_MAIN, material=1)
        w.add('origami_hindleg' if side > 0 else 'origami_hindleg_left', root, PAPER_SHADE, material=1)
        for fx, fz, yaw in ((0.3, 0.33, 0.06), (0.39, -0.07, 0.12)):
            fy = _page_y(fx)
            foot = root @ T(side * fx, fy, fz) @ R(side * 0.1, 'z') @ R(side * yaw, 'y')
            w.add('origami_foot', foot, PAPER_SHADE, material=1)
        wing_root = root @ T(side * 0.09, 0.58, -0.02) @ R(side * 0.36, 'y') @ R(-side * 0.08, 'z') @ S(1.04, 1.04, 1.04)
        w.add('origami_wing' if side > 0 else 'origami_wing_left', wing_root, PAPER_LIGHT, material=1)
        continue
PAPER_DRAGON = True
DRAGON_SCALE = 2.7
SHOULDER = (0.12, 0.8, -0.08)
PAGE_TILT = 0.05
PAPERS = {'red': ((0.8, 0.24, 0.14), {}), 'dark': ((0.55, 0.14, 0.1), {}), 'orange': ((0.95, 0.52, 0.27), {}), 'peach': ((1.0, 0.66, 0.4), {}), 'inner': ((0.99, 0.89, 0.72), {}), 'ivory': ((0.97, 0.93, 0.8), {}), 'maw': ((0.3, 0.05, 0.06), {}), 'eye': ((1.0, 0.8, 0.22), {'emit': 0.55}), 'smoke': ((0.94, 0.93, 0.9), {})}
WING_KEYS = ('peach', 'red', 'dark')

def _orient(tri, outward):
    a, b, c = tri
    if float(np.dot(np.cross(b - a, c - a), outward)) < 0:
        return (a, c, b)
    return (a, b, c)

def _loft(sections, cap0=True, cap1=True, tip=None):
    """Volumen cerrado entre secciones (polígonos 3D con la misma cantidad de puntos); orienta solo las caras."""
    secs = [np.asarray(s, float) for s in sections]
    cents = [s.mean(0) for s in secs]
    n = len(secs[0])
    tris = []
    for i in range(len(secs) - 1):
        r0, r1 = (secs[i], secs[i + 1])
        mid = (cents[i] + cents[i + 1]) / 2
        for j in range(n):
            k = (j + 1) % n
            a, b, c, d = (r0[j], r0[k], r1[k], r1[j])
            quad = ((a, b, c), (a, c, d)) if (i + j) % 2 == 0 else ((a, b, d), (b, c, d))
            for t in quad:
                tris.append(_orient(t, np.mean(t, 0) - mid))
    for j in range(n):
        k = (j + 1) % n
        if cap0:
            tris.append(_orient((cents[0], secs[0][j], secs[0][k]), cents[0] - cents[1]))
        if tip is not None:
            t = (secs[-1][j], secs[-1][k], np.asarray(tip, float))
            tris.append(_orient(t, np.mean(t, 0) - cents[-1]))
            continue
        if cap1:
            tris.append(_orient((cents[-1], secs[-1][j], secs[-1][k]), cents[-1] - cents[-2]))
        continue
    return tris

def _frames(centers, ref='x'):
    """Marco (centro, tangente, derecha, arriba) de cada punto; 'arriba' es el lomo."""
    c = np.asarray(centers, float)
    out = []
    for i in range(len(c)):
        t = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
        t /= max(float(np.linalg.norm(t)), 1e-09)
        if ref == 'x':
            right = np.array([1.0, 0.0, 0.0]) - t * t[0]
        else:
            right = np.cross([0.0, 1.0, 0.0], t)
        if np.linalg.norm(right) < 1e-06:
            right = np.array([0.0, 0.0, 1.0]) - t * t[2]
        right /= np.linalg.norm(right)
        out.append((c[i], t, right, np.cross(t, right)))
        continue
    return out

def _tube(centers, profiles, ref='x', cap0=True, cap1=True, tip=None):
    rings = [[c + r * x + u * y for x, y in prof] for (c, t, r, u), prof in zip(_frames(centers, ref), profiles)]
    return _loft(rings, cap0, cap1, tip)

def _diamond(r, flat=0.75):
    return [(0.0, r), (-r * flat, 0.0), (0.0, -r), (r * flat, 0.0)]

def _sheet(points, faces, thickness, hint):
    """Lámina plegada con grosor: (cara de adelante, cara de atrás, cantos). `hint` marca la cara de adelante."""
    pts = np.asarray(points, float)
    hint = np.asarray(hint, float)
    oriented = []
    for i, j, k in faces:
        if float(np.dot(np.cross(pts[j] - pts[i], pts[k] - pts[i]), hint)) < 0:
            j, k = (k, j)
        oriented.append((i, j, k))
    vn = np.zeros_like(pts)
    directed = set()
    for i, j, k in oriented:
        n = np.cross(pts[j] - pts[i], pts[k] - pts[i])
        n /= max(float(np.linalg.norm(n)), 1e-10)
        vn[[i, j, k]] += n
        directed.update(((i, j), (j, k), (k, i)))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-08)
    front = pts + vn * thickness * 0.5
    back = pts - vn * thickness * 0.5
    f = [(front[i], front[j], front[k]) for i, j, k in oriented]
    b = [(back[i], back[k], back[j]) for i, j, k in oriented]
    e = []
    for a, c in directed:
        if (c, a) not in directed:
            e += [(front[a], back[a], back[c]), (front[a], back[c], front[c])]
    return (f, b, e)

def _convex(points_tris):
    """Orienta hacia afuera los triángulos de una pieza convexa (ojos, pupilas, narinas)."""
    tris = [tuple((np.asarray(p, float) for p in t)) for t in points_tris]
    center = np.mean([p for t in tris for p in t], 0)
    return [_orient(t, np.mean(t, 0) - center) for t in tris]

def _spike(base, direction, width, length, bend=(0.0, 0.0, 0.0), sides=3):
    """Púa plegada (garra, diente, espina): base poligonal, codo y punta, curvada hacia `bend`."""
    base = np.asarray(base, float)
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    a = np.cross(d, [0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.cross(d, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    bend = np.asarray(bend, float)

    def ring(c, r):
        return [c + (a * cos(2 * pi * k / sides) + b * sin(2 * pi * k / sides)) * r for k in range(sides)]
    mid = base + d * length * 0.5 + bend * 0.35
    return _loft([ring(base, width), ring(mid, width * 0.55)], tip=base + d * length + bend)

class _Parts:
    """Triángulos agrupados por papel; `bake` los emite una sola vez por grupo."""

    def __init__(self):
        self.groups = {}

    def put(self, key, tris, m=None):
        arr = np.asarray([np.asarray(t, float) for t in tris], float).reshape(-1, 3, 3)
        if m is not None:
            m = np.asarray(m, float)
            arr = arr @ m[:3, :3].T + m[:3, 3]
            if np.linalg.det(m[:3, :3]) < 0:
                arr = arr[:, [0, 2, 1]]
        self.groups.setdefault(key, []).append(arr)

    def sheet(self, front, back, points, faces, thickness, hint, m=None, edge=None):
        f, b, e = _sheet(points, faces, thickness, hint)
        self.put(front, f, m)
        self.put(back, b, m)
        self.put(edge or back, e, m)

    def bake(self, uv=0.85):
        return {k: _emit_array(np.concatenate(v), uv) for k, v in self.groups.items()}

def _emit_array(tris, uv):
    """Triángulos (n, 3, 3) -> vértices con normal plana y UV proyectada sobre el plano dominante."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1)
    keep = length > 1e-12
    tris, n = (tris[keep], n[keep] / length[keep, None])
    dom = np.argmax(np.abs(n), axis=1)
    uvs = np.zeros((len(tris), 3, 2))
    for axis, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        sel = dom == axis
        uvs[sel] = tris[sel][:, :, [i, j]] * uv
    v = np.concatenate([tris, np.repeat(n[:, None, :], 3, 1), uvs], axis=2).reshape(-1, 8)
    return (v.astype(np.float32), np.arange(len(v), dtype=np.uint32))
SPINE = [(0.0, 0.28, -0.36), (0.0, 0.34, -0.25), (0.0, 0.44, -0.15), (0.0, 0.56, -0.07), (0.0, 0.68, -0.02), (0.0, 0.79, 0.01), (0.0, 0.89, 0.05), (0.0, 0.97, 0.11), (0.0, 1.05, 0.13), (0.0, 1.12, 0.09), (0.0, 1.18, 0.06), (0.0, 1.23, 0.09)]
TORSO = [(0.11, 0.09, 0.09, 0.05, 0.08), (0.21, 0.16, 0.2, 0.09, 0.13), (0.24, 0.18, 0.23, 0.1, 0.17), (0.235, 0.18, 0.22, 0.1, 0.2), (0.22, 0.17, 0.2, 0.1, 0.2), (0.19, 0.15, 0.175, 0.085, 0.17), (0.14, 0.115, 0.13, 0.065, 0.13), (0.108, 0.095, 0.1, 0.05, 0.105), (0.096, 0.086, 0.088, 0.045, 0.095), (0.09, 0.08, 0.082, 0.042, 0.088), (0.085, 0.077, 0.077, 0.039, 0.082), (0.082, 0.074, 0.072, 0.036, 0.076)]
HEAD_AT = (0.0, 1.245, 0.11)

def _local(c, x_axis, y_axis, z_axis):
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (x_axis, y_axis, z_axis, c)
    return m

def _fin(p, m, h, L, front='dark', back='dark'):
    """Placa del lomo: triángulo plegado por su arista, inclinado hacia la cola (z local = adelante)."""
    pts = [(0, 0, 0.5 * L), (0.018, 0, -0.05 * L), (0, 0, -0.55 * L), (0, h, -0.8 * L)]
    p.sheet(front, back, pts, [(0, 1, 3), (1, 2, 3)], 0.008, (1, 0, 0), m, edge='inner')

def _torso(p, k):
    p.put('red', _tube(SPINE, [kite_profile(*row) for row in TORSO]), k)
    frames = _frames(SPINE)
    for i in range(2, 11):
        c, t, r, u = frames[i]
        w_mid, h_top, w_low, h_low, h_bot = TORSO[i]
        seg = float(np.linalg.norm(np.subtract(SPINE[i + 1], SPINE[i])))
        L, w, dz = (seg * 1.35, w_low * 0.92, (h_bot - h_low) * 0.8)
        m = k @ _local(c - u * (h_bot - 0.004), r, t, -u)
        pts = [(0, 0.55 * L, 0), (-w, 0.35 * L, -dz), (-w * 0.7, -0.15 * L, -dz * 0.7), (0, -0.5 * L, 0.012), (w * 0.7, -0.15 * L, -dz * 0.7), (w, 0.35 * L, -dz)]
        p.sheet('orange', 'inner', pts, [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)], 0.006, (0, 0, 1), m)
        continue
    heights = [0, 0.06, 0.1, 0.12, 0.13, 0.12, 0.11, 0.09, 0.08, 0.07, 0.065, 0.06]
    for i in range(1, 12):
        c, t, r, u = frames[i]
        _fin(p, k @ _local(c + u * (TORSO[i][1] - 0.01), r, u, t), heights[i], 0.1 if i < 6 else 0.075)

def _hind_leg(p, m):
    joints = [(0.15, 0.42, -0.24), (0.25, 0.34, -0.1), (0.31, 0.24, 0.03), (0.31, 0.15, -0.07), (0.31, 0.09, -0.15), (0.31, 0.05, -0.09), (0.31, 0.035, -0.03)]
    p.put('red', _tube(joints, [_diamond(r) for r in (0.13, 0.12, 0.085, 0.065, 0.055, 0.045, 0.038)]), m)
    thigh = [(0.17, 0.53, -0.3), (0.21, 0.46, -0.02), (0.35, 0.24, 0.07), (0.24, 0.17, -0.35), (0.36, 0.34, -0.13)]
    p.sheet('orange', 'inner', thigh, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], 0.012, (1, 0, 0), m)
    shin = [(0.3, 0.25, 0.05), (0.36, 0.15, -0.03), (0.33, 0.07, -0.17), (0.27, 0.16, -0.08)]
    p.sheet('dark', 'inner', shin, [(0, 1, 3), (1, 2, 3)], 0.01, (1, 0, 0), m)

def _foot(p, m):
    pad = [[(-0.05, 0, -0.05), (-0.055, 0.02, 0.045), (0.055, 0.02, 0.045), (0.05, 0, -0.05), (0, 0.045, -0.03)], [(-0.065, 0, 0.06), (-0.06, 0.018, 0.075), (0.06, 0.018, 0.075), (0.065, 0, 0.06), (0, 0.035, 0.07)]]
    p.put('dark', _loft(pad), m)
    for dx, yaw in ((-0.045, -0.28), (0.0, 0.0), (0.045, 0.28)):
        p.put('ivory', _spike((dx, 0.018, 0.07), (sin(yaw), -0.12, cos(yaw)), 0.018, 0.09, bend=(0, -0.03, 0)), m)
    p.put('ivory', _spike((0, 0.02, -0.05), (0, -0.1, -1), 0.015, 0.06, bend=(0, -0.02, 0)), m)

def _foreleg(p, m):
    joints = [(0, 0, 0), (0.06, -0.08, 0.03), (0.1, -0.15, 0.08), (0.1, -0.12, 0.18), (0.09, -0.07, 0.27)]
    p.put('red', _tube(joints, [_diamond(r) for r in (0.075, 0.07, 0.055, 0.045, 0.038)]), m)
    p.put('dark', _loft([[(0.06, -0.1, 0.25), (0.12, -0.1, 0.25), (0.12, -0.04, 0.26), (0.06, -0.04, 0.26)], [(0.055, -0.11, 0.31), (0.125, -0.11, 0.31), (0.125, -0.05, 0.32), (0.055, -0.05, 0.32)]]), m)
    for dx, yaw in ((-0.03, -0.35), (-0.01, -0.12), (0.01, 0.12), (0.03, 0.35)):
        p.put('ivory', _spike((0.09 + dx, -0.08, 0.31), (sin(yaw), -0.25, cos(yaw)), 0.014, 0.085, bend=(0, -0.04, 0)), m)
    flap = [(-0.02, 0.1, -0.1), (0.06, 0.06, 0.07), (0.13, -0.12, 0.07), (0.06, -0.13, -0.1), (0.12, -0.02, -0.01)]
    p.sheet('orange', 'inner', flap, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], 0.012, (1, 0, 0), m)
JAW_OPEN = 0.48

def _hexa(z, top, ux, uy, lx, ly, bot):
    return [(0, top, z), (-ux, uy, z), (-lx, ly, z), (0, bot, z), (lx, ly, z), (ux, uy, z)]

def _head(p, h):
    skull = [_hexa(-0.05, 0.105, 0.085, 0.065, 0.09, -0.01, -0.02), _hexa(0.06, 0.128, 0.1, 0.085, 0.098, -0.006, -0.014), _hexa(0.15, 0.102, 0.078, 0.072, 0.08, 0.0, -0.01), _hexa(0.26, 0.084, 0.06, 0.058, 0.064, 0.0, -0.008), _hexa(0.36, 0.076, 0.05, 0.05, 0.054, 0.002, -0.006), _hexa(0.43, 0.05, 0.03, 0.036, 0.03, 0.004, -0.002)]
    p.put('red', _loft(skull), h)
    jm = h @ T(0.0, -0.012, 0.0) @ R(JAW_OPEN, 'x')
    jaw = [[(0, -0.008, z), (-x, -0.01, z), (-x * 0.6, -d * 0.7, z), (0, -d, z), (x * 0.6, -d * 0.7, z), (x, -0.01, z)] for z, x, d in ((-0.02, 0.082, 0.07), (0.14, 0.066, 0.06), (0.28, 0.048, 0.045), (0.38, 0.028, 0.028))]
    p.put('red', _loft(jaw), jm)
    palate = [(-0.075, -0.013, 0.0), (0.075, -0.013, 0.0), (0.03, -0.009, 0.41), (-0.03, -0.009, 0.41), (0, -0.016, 0.2)]
    p.sheet('maw', 'maw', palate, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], 0.004, (0, -1, 0), h)
    tongue = [(-0.05, -0.012, 0.02), (0.05, -0.012, 0.02), (0.025, -0.006, 0.3), (0, -0.002, 0.34), (-0.025, -0.006, 0.3)]
    p.sheet('maw', 'maw', tongue, [(0, 1, 2), (0, 2, 3), (0, 3, 4)], 0.004, (0, 1, 0), jm)
    for s in (-1, 1):
        mirror = np.diag([s, 1.0, 1.0, 1.0])
        jaw_local = T(0.0, -0.012, 0.0) @ R(JAW_OPEN, 'x')
        web = [(0.086, -0.012, -0.04), (0.074, -0.012, 0.14), (jaw_local @ np.array([0.066, -0.012, 0.13, 1]))[:3], (jaw_local @ np.array([0.08, -0.012, -0.02, 1]))[:3]]
        p.sheet('maw', 'maw', web, [(0, 1, 2), (0, 2, 3)], 0.004, (1, 0, 0), h @ mirror)
        _head_side(p, h @ mirror, jm @ mirror)

def _head_side(p, h, jm):
    """Detalles de un lado de la cabeza (el izquierdo es el espejo): dientes, ojo, ceja, cuernos y abanico."""
    for z, x, n in ((0.08, 0.088, 0.035), (0.15, 0.074, 0.032), (0.21, 0.066, 0.03), (0.27, 0.058, 0.05), (0.33, 0.05, 0.03), (0.39, 0.036, 0.026)):
        p.put('ivory', _spike((x, -0.008, z), (0, -1, 0.1), 0.012, n), h)
    for z, x, n in ((0.1, 0.062, 0.028), (0.17, 0.055, 0.03), (0.23, 0.049, 0.045), (0.3, 0.04, 0.026), (0.35, 0.03, 0.022)):
        p.put('ivory', _spike((x, -0.012, z), (0, 1, 0.1), 0.011, n), jm)
    c = np.array([0.092, 0.066, 0.105])
    out = np.array([1.0, 0.3, 0.35]) / np.linalg.norm([1.0, 0.3, 0.35])
    a = np.array([-0.2, 0.08, 1.0]) / np.linalg.norm([-0.2, 0.08, 1.0])
    b = np.cross(out, a)
    eye = [c + a * 0.036, c + b * 0.016, c - a * 0.03, c - b * 0.016]
    p.put('eye', _convex([(eye[i], eye[(i + 1) % 4], c + out * 0.012) for i in range(4)] + [(eye[0], eye[2], eye[1]), (eye[0], eye[3], eye[2])]), h)
    pc = c + out * 0.0115
    slit = [pc + b * 0.014, pc + a * 0.005, pc - b * 0.014, pc - a * 0.005]
    p.put('maw', _convex([(slit[i], slit[(i + 1) % 4], pc + out * 0.004) for i in range(4)] + [(slit[0], slit[2], slit[1]), (slit[0], slit[3], slit[2])]), h)
    brow = [(0.06, 0.132, 0.0), (0.098, 0.098, 0.03), (0.088, 0.094, 0.17), (0.105, 0.085, 0.09)]
    p.sheet('dark', 'inner', brow, [(0, 1, 3), (0, 3, 2)], 0.008, (1, 1, 0), h)
    horn = [(0.05, 0.11, 0.0), (0.085, 0.2, -0.1), (0.115, 0.255, -0.22), (0.13, 0.265, -0.34), (0.12, 0.235, -0.44)]
    p.put('ivory', _tube(horn, [_diamond(r) for r in (0.042, 0.034, 0.024, 0.014, 0.006)], cap1=False, tip=(0.11, 0.215, -0.48)), h)
    horn2 = [(0.085, 0.055, -0.02), (0.15, 0.095, -0.1), (0.2, 0.115, -0.19)]
    p.put('ivory', _tube(horn2, [_diamond(r) for r in (0.028, 0.02, 0.01)], cap1=False, tip=(0.225, 0.11, -0.25)), h)
    fan = [(0.085, 0.045, 0.03), (0.085, -0.03, 0.04), (0.1, 0.01, -0.02), (0.16, 0.14, -0.17), (0.19, 0.04, -0.18), (0.15, -0.07, -0.13), (0.13, 0.08, -0.09), (0.13, -0.01, -0.08)]
    p.sheet('orange', 'inner', fan, [(0, 2, 6), (0, 6, 3), (6, 2, 4), (2, 7, 4), (2, 1, 7), (1, 5, 7)], 0.01, (1, 0, 0), h)
    n0, n1, n2, n3 = ((0.012, 0.05, 0.43), (0.03, 0.045, 0.41), (0.02, 0.056, 0.405), (0.021, 0.05, 0.418))
    p.put('maw', _convex([(n0, n1, n2), (n0, n2, n3), (n0, n3, n1), (n1, n3, n2)]), h)

def _smoke(p, h):
    """Hilo de humo de papel: una cinta que sube en espiral desde la narina derecha."""
    pts, faces = ([], [])
    n = 22
    for i in range(n):
        u = i / (n - 1)
        a = u * 2.6 * pi
        c = np.array([0.03 + 0.1 * u + 0.018 * sin(a) * u, 0.05 + 0.16 * u * u, 0.44 + 0.2 * u + 0.018 * cos(a) * u])
        w = 0.009 * (1 - 0.6 * u) + 0.002
        side = np.array([cos(a), 0, -sin(a)])
        pts += [c - side * w, c + side * w]
        if i:
            k = 2 * i
            faces += [(k - 2, k - 1, k + 1), (k - 2, k + 1, k)]
    f, b, e = _sheet(pts, faces, 0.004, (0, 0, 1))
    p.put('smoke', f + b + e, h)
WING_S0, WING_E, WING_W = ((0.0, 0.0, 0.0), (0.12, 0.14, -0.08), (0.28, 0.5, -0.06))
WING_TIPS = [(0.52, 0.8, -0.1), (0.73, 0.52, -0.15), (0.7, 0.18, -0.17), (0.48, -0.08, -0.15)]
WING_ROOT = (0.0, -0.36, -0.02)

def _wing(p):
    """Ala derecha alzada: huesos de dedos y membranas en acordeón (fuelle desde la muñeca) con borde festoneado."""
    W = np.asarray(WING_W, float)
    pts = [np.asarray(q, float) for q in (WING_S0, WING_E, WING_W, *WING_TIPS, WING_ROOT)]
    s0, e, wi, root = (0, 1, 2, 7)
    tips = [3, 4, 5, 6, root]
    faces = [(s0, e, wi), (wi, root, e), (e, root, s0)]
    plane = np.cross(pts[5] - W, pts[3] - W)
    plane /= np.linalg.norm(plane)
    if plane[2] < 0:
        plane = -plane
    for a, b in zip(tips, tips[1:]):
        A, B = (pts[a], pts[b])
        chain = [a]
        for k in range(1, 6):
            s = k / 6
            q = A + (B - A) * s
            q = q + (W - q) * (0.2 * sin(pi * s))
            q = q + plane * (0.024 if k % 2 else -0.024) * float(np.linalg.norm(q - W))
            pts.append(q)
            chain.append(len(pts) - 1)
        chain.append(b)
        faces += [(wi, i, j) for i, j in zip(chain, chain[1:])]
        continue
    p.sheet('peach', 'red', pts, faces, 0.01, plane, edge='peach')
    p.put('dark', _tube([WING_S0, WING_E, WING_W], [_diamond(r) for r in (0.036, 0.03, 0.024)]))
    for tip in WING_TIPS:
        tip = np.asarray(tip, float)
        mid = W + (tip - W) * 0.5 + plane * 0.012
        p.put('dark', _tube([W, mid, tip], [_diamond(0.018), _diamond(0.012), _diamond(0.003)]))
    p.put('dark', _spike(W + (0, 0.01, 0.01), (0.2, 0.6, 0.7), 0.016, 0.07, bend=(0, 0, 0.02)))

def _catmull(points, samples):
    P = np.asarray(points, float)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = (P[i - 1], P[i], P[i + 1], P[i + 2])
        for s in np.linspace(0, 1, samples, endpoint=False):
            out.append(0.5 * (2 * p1 + (p2 - p0) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s + (3 * p1 - p0 - 3 * p2 + p3) * s ** 3))
    out.append(P[-2])
    return np.asarray(out)

def tail_path(k=DRAGON_SCALE, radius=1.43, floor=-0.22):
    """Cola: baja de la cadera por detrás del libro y se enrosca sobre el borde del pedestal hacia el frente."""
    ctrl = [np.asarray(SPINE[1]) * k, np.asarray(SPINE[0]) * k + (0, -0.05, -0.12), (0.05, 0.3, -1.3)]
    for a in np.linspace(pi - 0.18, 0.62, 9):
        ctrl.append((radius * sin(a), floor + 0.11, radius * cos(a)))
    ctrl.append((radius * 1.02 * sin(0.42), floor + 0.16, radius * 1.02 * cos(0.42)))
    ctrl.append((radius * 1.06 * sin(0.26), floor + 0.3, radius * 1.06 * cos(0.26)))
    dense = _catmull(ctrl, 12)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    at = np.arange(0, s[-1], 0.11)
    return np.column_stack([np.interp(at, s, dense[:, i]) for i in range(3)])

def _tail(p, k):
    path = tail_path(k)
    n = len(path)
    size = lambda i: 0.25 * (1 - i / (n - 1)) ** 0.85 + 0.035
    profiles = [kite_profile(*np.array([*(0.95, 1.0, 0.8, 0.45, 0.62)]) * size(i) * (1.0 if i % 2 == 0 else 0.86)) for i in range(n)]
    p.put('red', _tube(path, profiles, ref='y', cap1=False, tip=path[-1] + (path[-1] - path[-2]) * 0.6))
    frames = _frames(path, 'y')
    for i in range(2, n - 3, 2):
        c, t, r, u = frames[i]
        _fin(p, _local(c + u * size(i) * 0.9, r, u, t), size(i) * 0.55, 0.16)
    c, t, r, u = frames[-1]
    tip = [(0, 0, -0.05), (-0.17, 0, 0.09), (0, 0.03, 0.09), (0, 0.02, 0.33), (0.17, 0, 0.09)]
    p.sheet('orange', 'inner', tip, [(0, 1, 2), (1, 3, 2), (3, 4, 2), (4, 0, 2)], 0.012, (0, 1, 0), _local(c + t * 0.05, r, u, t))

def _foot_y(x):
    """Altura de la cara de arriba de las páginas sobre la raíz del dragón (las páginas suben hacia afuera)."""
    return abs(x) * np.tan(PAGE_TILT)

@lru_cache(maxsize=None)
def baked():
    """Mallas horneadas por papel una sola vez por proceso: cuerpo estático y ala derecha (unidades del castillo)."""
    k = DRAGON_SCALE
    K = S(k, k, k)
    body = _Parts()
    _torso(body, K)
    for s in (-1, 1):
        mirror = np.diag([s, 1.0, 1.0, 1.0])
        _hind_leg(body, K @ mirror)
        fx, fz = (0.31 * k, -0.01 * k)
        _foot(body, T(s * fx, _foot_y(fx), fz) @ mirror @ R(0.1, 'y') @ K)
        raise_ = -0.3 if s > 0 else -0.62
        _foreleg(body, K @ mirror @ T(0.15, 0.84, 0.05) @ R(raise_, 'x') @ R(-0.15, 'z'))
    head = K @ T(*HEAD_AT) @ R(0.22, 'y') @ R(0.1, 'x')
    _head(body, head)
    _smoke(body, head)
    _tail(body, k)
    wing = _Parts()
    _wing(wing)
    return (body.bake(), {key: _scaled(v, k) for key, v in wing.bake(0.85 * k).items()})

def _scaled(mesh, k):
    v, ix = mesh
    v = v.copy()
    v[:, :3] *= k
    return (v, ix)

def paper_meshes():
    """Mallas con nombre que registra todo mundo: el ala nueva (lámina cerrada, la revisan las pruebas)."""
    wing = _Parts()
    _wing(wing)
    return {'origami_wing': combine_meshes(list(wing.bake().values()))}

def wing_angle(t):
    """Respiración leve y un aleteo lento cada 7 s; sólo hacia arriba, así la pose de reposo es la más abierta."""
    breath = 0.025 * (1 - cos(t * 1.25)) * 0.5
    phase = t % 7.0 / 7.0
    flap = sin(pi * phase / 0.22) ** 2 if phase < 0.22 else 0.0
    return breath + 0.14 * flap

def build_paper(w, root):
    """Dragón grande: cuerpo estático (se agrupa por papel con el resto del castillo) y alas que se animan."""
    from escenario.naturaleza.paper_rocks import _mesh
    body, wing = baked()
    for key, data in body.items():
        color, props = PAPERS[key]
        w.add(_mesh(w, f'paper_dragon_{key}', data), root, color, material=1, **props)
    wings = []
    for key in WING_KEYS:
        if key in wing:
            right = _mesh(w, f'paper_dragon_wing_{key}', wing[key])
            left = _mesh(w, f'paper_dragon_wing_{key}_left', mirror_x(wing[key]))
            wings.append((right, left, key))
    w._paper_dragon = (root, wings)

def animate(w, t):
    """Alas en cada cuadro: unas pocas matrices (3 papeles x 2 alas)."""
    state = getattr(w, '_paper_dragon', None)
    if state is None:
        return
    root, wings = state
    k = DRAGON_SCALE
    a = wing_angle(t)
    sx, sy, sz = SHOULDER
    group, w._group = (w._group, 'dragón sobre el libro')
    for side in (1, -1):
        m = root @ T(side * sx * k, sy * k, sz * k) @ R(side * a, 'z')
        for right, left, key in wings:
            color, props = PAPERS[key]
            w.add(right if side > 0 else left, m, color, material=1, **props)
    w._group = group
