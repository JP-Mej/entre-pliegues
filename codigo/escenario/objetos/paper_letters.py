"Letras de cartulina recortadas , compartidas por el museo y los letreros de las casas."
from functools import lru_cache
from math import cos, pi, sin
import numpy as np
import geometria.paper_geometry as pg
import geometria.paper_kit as kit
from geometria.math3d import scale as S, translate as T
ACUTE = "'"
ACCENTED = {'Ó': 'O', 'Í': 'I', 'Á': 'A', 'É': 'E', 'Ú': 'U'}
ACUTE_Y = 1.08
ACUTE_TOP = ACUTE_Y + 0.24
SPACE = 0.45
STROKE = 0.17

def _thick_path(points, width):
    """Contorno de una tira de ancho `width` que sigue la polilínea `points` (letra S)."""
    pts = np.asarray(points, np.float64)
    d = np.gradient(pts, axis=0)
    n = np.column_stack((-d[:, 1], d[:, 0]))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    left, right = (pts + n * width / 2, pts - n * width / 2)
    return [tuple(q) for q in left] + [tuple(q) for q in right[::-1]]

def _arc(cx, cy, rx, ry, a0, a1, steps=16):
    return [(cx + rx * cos(a), cy + ry * sin(a)) for a in np.linspace(a0, a1, steps)]

def _strokes(outlines, width, thick):
    """Une varios trazos (contornos) de una letra en una malla, con la misma caja de textura."""
    box = ((0.0, 0.0), (width, 1.0))
    return pg.bake([(kit.silhouette(o, thick, box), np.eye(4, dtype=np.float32)) for o in outlines])

def _bowl(top, bottom, right, x0=STROKE / 2):
    """Panza de D, P y R: tira que sale de la barra por arriba, da la vuelta a la derecha y vuelve por abajo."""
    cy, ry = ((top + bottom) / 2, (top - bottom) / 2)
    cx = right - STROKE / 2 - ry if right - STROKE / 2 - ry > x0 + 0.05 else x0 + 0.05
    rx = right - STROKE / 2 - cx
    return _thick_path([(x0, top), ((x0 + cx) / 2, top)] + _arc(cx, cy, rx, ry, pi / 2, -pi / 2, 18) + [((x0 + cx) / 2, bottom), (x0, bottom)], STROKE)

def _bar(x0, x1, y0=0.0, y1=1.0):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

@lru_cache(maxsize=None)
def letter(char):
    """Malla de una letra de cartulina de alto 1 (x desde 0) y su ancho."""
    thick = 0.05
    if char == 'M':
        outline = [(0, 0), (0.17, 0), (0.17, 0.62), (0.41, 0.24), (0.65, 0.62), (0.65, 0), (0.82, 0), (0.82, 1), (0.65, 1), (0.41, 0.6), (0.17, 1), (0, 1)]
        return (kit.silhouette(outline, thick), 0.82)
    if char == 'U':
        outer = [(0.36 + 0.36 * cos(a), 0.38 + 0.36 * sin(a)) for a in np.linspace(pi, 2 * pi, 13)]
        inner = [(0.36 + 0.19 * cos(a), 0.38 + 0.19 * sin(a)) for a in np.linspace(2 * pi, pi, 13)]
        return (kit.silhouette([(0, 1)] + outer + [(0.72, 1), (0.53, 1)] + inner + [(0.17, 1)], thick), 0.72)
    if char == 'S':
        top = [(0.33 + 0.2 * cos(a), 0.74 + 0.2 * sin(a)) for a in np.linspace(0.25, 1.5 * pi, 16)]
        bottom = [(0.33 + 0.2 * cos(a), 0.3 + 0.2 * sin(a)) for a in np.linspace(pi / 2, -1.25 * pi + 0.25, 16)][1:]
        return (kit.silhouette(_thick_path(top + bottom, 0.17), thick), 0.64)
    if char == 'E':
        outline = [(0, 0), (0.62, 0), (0.62, 0.16), (0.17, 0.16), (0.17, 0.43), (0.52, 0.43), (0.52, 0.58), (0.17, 0.58), (0.17, 0.84), (0.62, 0.84), (0.62, 1), (0, 1)]
        return (kit.silhouette(outline, thick), 0.62)
    if char == 'O':
        steps = 28
        angles = np.linspace(0, 2 * pi, steps, endpoint=False)
        outer = [(0.4 + 0.4 * cos(a), 0.5 + 0.5 * sin(a)) for a in angles]
        inner = [(0.4 + 0.23 * cos(a), 0.5 + 0.33 * sin(a)) for a in angles]
        tris = []
        for k in range(steps):
            a, b, c, d = (outer[k], outer[(k + 1) % steps], inner[(k + 1) % steps], inner[k])
            tris += [(a, b, c), (a, c, d)]
        return (kit.extrude(tris, [outer, inner[::-1]], thick), 0.8)
    half = STROKE / 2
    if char == 'L':
        outline = [(0, 0), (0.58, 0), (0.58, 0.16), (0.17, 0.16), (0.17, 1), (0, 1)]
        return (kit.silhouette(outline, thick), 0.58)
    if char == 'I':
        return (kit.silhouette(_bar(0, STROKE), thick), STROKE)
    if char == 'N':
        outline = [(0, 0), (0.17, 0), (0.17, 0.64), (0.55, 0), (0.72, 0), (0.72, 1), (0.55, 1), (0.55, 0.36), (0.17, 1), (0, 1)]
        return (kit.silhouette(outline, thick), 0.72)
    if char == 'D':
        return (_strokes([_bar(0, STROKE), _bowl(1 - half, half, 0.72)], 0.72, thick), 0.72)
    if char == 'P':
        return (_strokes([_bar(0, STROKE), _bowl(1 - half, 0.42 + half, 0.62)], 0.62, thick), 0.62)
    if char == 'R':
        leg = [(0.25, 0.5), (0.44, 0.5), (0.68, 0), (0.49, 0)]
        return (_strokes([_bar(0, STROKE), _bowl(1 - half, 0.44 + half, 0.62), leg], 0.68, thick), 0.68)
    if char == 'J':
        hook = _thick_path([(0.555, 1.0), (0.555, 0.6)] + _arc(0.32, 0.32, 0.235, 0.235, 0, -pi, 16) + [(0.085, 0.42)], STROKE)
        return (_strokes([hook, _bar(0.2, 0.64, 0.84, 1.0)], 0.64, thick), 0.64)
    if char == 'C':
        return (_strokes([_thick_path(_arc(0.39, 0.5, 0.305, 0.415, 0.8, 2 * pi - 0.8, 26), STROKE)], 0.66, thick), 0.66)
    if char == 'G':
        arc = _thick_path(_arc(0.39, 0.5, 0.305, 0.415, 0.8, 2 * pi - 0.55, 26), STROKE)
        return (_strokes([arc, _bar(0.4, 0.72, 0.38, 0.38 + STROKE), _bar(0.72 - STROKE, 0.72, 0.1, 0.38 + STROKE)], 0.72, thick), 0.72)
    if char == 'T':
        return (_strokes([_bar(0, 0.66, 1 - STROKE, 1.0), _bar(0.33 - half, 0.33 + half, 0, 1 - STROKE + 0.01)], 0.66, thick), 0.66)
    if char == 'F':
        outline = [(0, 0), (0.17, 0), (0.17, 0.43), (0.5, 0.43), (0.5, 0.58), (0.17, 0.58), (0.17, 0.84), (0.6, 0.84), (0.6, 1), (0, 1)]
        return (kit.silhouette(outline, thick), 0.6)
    if char == 'B':
        return (_strokes([_bar(0, STROKE), _bowl(1 - half, 0.52, 0.6), _bowl(0.52, half, 0.68)], 0.68, thick), 0.68)
    if char == 'A':
        legs = ([(0, 0), (0.18, 0), (0.44, 1), (0.3, 1)], [(0.56, 0), (0.74, 0), (0.44, 1), (0.3, 1)])
        return (_strokes([*legs, _bar(0.15, 0.59, 0.24, 0.39)], 0.74, thick), 0.74)
    if char == ACUTE:
        return (kit.silhouette([(0, 0), (0.13, 0), (0.32, 0.24), (0.17, 0.24)], thick), 0.32)
    raise ValueError(char)

def layout(text, gap=0.5):
    """Piezas (letra, x, y) de la palabra en altos de letra, centrada en x, y su ancho total."""
    bases = [ACCENTED.get(c, c) for c in text]
    widths = [SPACE if c == ' ' else letter(c)[1] for c in bases]
    total = sum(widths) + gap * (len(text) - 1)
    x = -total / 2
    pieces = []
    for c, base, w in zip(text, bases, widths):
        if base != ' ':
            pieces.append((base, x, 0))
        if c in ACCENTED:
            pieces.append((ACUTE, x + w / 2 - letter(ACUTE)[1] / 2 + 0.04, ACUTE_Y))
        x += w + gap
    return (pieces, total)

def letters(add, text, m, height, color, gap=0.5, mesh=None, **props):
    "Palabra en letras de cartulina, centrada en x; `m` en la base de la palabra, sobre su soporte."
    for piece, x, y in layout(text, gap)[0]:
        data = letter(piece)[0] if mesh is None else mesh(piece)
        add(data, m @ T(x * height, y * height, 0) @ S(height, height, 1), color, **props)
