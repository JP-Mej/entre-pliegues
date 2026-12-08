"""Fondos de papel y tipografía para el título, los controles y el menú."""
from functools import lru_cache
from math import sin, pi
from pathlib import Path
import numpy as np
import pygame
from interfaz.ui_canvas import Canvas

INK = (49, 57, 52)
TEAL = (37, 108, 103)
PAPER = (249, 242, 222)
RULE = (171, 126, 95)

@lru_cache(maxsize=96)
def _background(kind, width, height, scale):
    """Rasteriza cada fondo una vez y reutiliza la imagen a su escala de pantalla."""
    image = pygame.Surface((width * 2, height * 2), pygame.SRCALPHA)
    s = Canvas((width, height), 2., image)
    w, h = width, height
    if kind == 'book':
        s.rect((24, 41, 38, 35), (1, 5, w - 2, h - 5), border_radius=5)
        s.polygon(TEAL, [(1, 9), (w / 2, 12), (w - 1, 9), (w - 1, h - 5), (w / 2, h - 1), (1, h - 5)])
        s.line((23, 75, 70), (3, h - 6), (w / 2, h - 2))
        s.line((23, 75, 70), (w / 2, h - 2), (w - 3, h - 6))
        for side in (0, 1):
            x0 = 5 if side == 0 else w / 2
            x1 = w / 2 if side == 0 else w - 5
            top = [(x0 + (x1 - x0) * t / 20, 7 - 4 * sin(pi * t / 20)) for t in range(21)]
            bottom = [(x0 + (x1 - x0) * t / 20, h - 10 - 3 * sin(pi * t / 20)) for t in range(21)]
            s.polygon((218, 204, 175), [(x, y + 3) for x, y in top + bottom[::-1]])
            s.polygon(PAPER, top + bottom[::-1])
            s.lines((204, 190, 161), False, [(x, y + 2) for x, y in bottom])
        s.line((214, 201, 175), (w / 2, 7), (w / 2, h - 10))
        s.line((255, 250, 235), (w / 2 + 1, 9), (w / 2 + 1, h - 12))
    elif kind == 'notebook':
        s.rect((28, 41, 35, 35), (1, 3, w - 1, h - 3), border_radius=5)
        s.polygon(PAPER, [(6, 0), (w - 5, 0), (w, 5), (w - 2, h - 4), (w - 7, h - 2), (5, h - 2), (0, h - 7), (1, 5)])
        s.line((206, 160, 139), (30, 1), (30, h - 3))
        s.line((231, 221, 199), (32, h - 9), (w - 8, h - 9))
        for y in (12, 25):
            s.circle((183, 171, 145), (9, y), 2)
            s.line((112, 103, 78), (1, y), (10, y), 2)
    else:
        s.rect((24, 35, 31, 40), (2, 4, w - 2, h - 4), border_radius=6)
        s.rect((225, 212, 184), (0, 2, w - 2, h - 4), border_radius=5)
        s.rect(PAPER, (0, 0, w - 4, h - 6), border_radius=5)
        s.rect(RULE, (8, 8, w - 20, h - 22), 1, border_radius=3)
        s.rect((203, 174, 141), (11, 11, w - 26, h - 28), 1, border_radius=2)
        s.polygon((223, 207, 177), [(w - 29, 1), (w - 4, 26), (w - 4, 1)])
        s.polygon((255, 249, 230), [(w - 29, 1), (w - 29, 22), (w - 4, 26)])
        s.line((193, 174, 142), (w - 29, 22), (w - 4, 26))
    pixels = pygame.surfarray.pixels3d(image)
    noise = np.random.default_rng(23).integers(-2, 3, pixels.shape[:2], dtype=np.int16)
    pixels[:] = np.clip(pixels.astype(np.int16) + noise[..., None], 0, 255)
    del pixels
    return pygame.transform.smoothscale(image, (round(w * scale), round(h * scale)))

@lru_cache(maxsize=64)
def _font(size, italic):
    path = Path('C:/Windows/Fonts/georgiai.ttf' if italic else 'C:/Windows/Fonts/georgia.ttf')
    return pygame.font.Font(str(path) if path.exists() else None, size)

@lru_cache(maxsize=256)
def _text_image(text, size, color, italic):
    return _font(size, italic).render(text, True, color)

def serif(hud, canvas, text, center, size=18, color=INK, italic=False):
    image = _text_image(text, round(size * canvas.k), color, italic)
    canvas.blit(image, center, (-image.get_width() // 2, -image.get_height() // 2))

def _lines(text, width, font):
    lines, line = [], ''
    for word in text.split():
        candidate = (line + ' ' + word).strip()
        if line and font.size(candidate)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return [*lines, line]

def title(hud, canvas, title, subtitle, x, y):
    width, height = 328, 78
    canvas.blit(_background('book', width, height, canvas.k), (x, y))
    hud.blocks.append(pygame.Rect(x, y, width, height))
    for text, cx, n, italic in ((title, x + 84, 16, False), (subtitle, x + 245, 12, True)):
        if text == 'ENTRE PLIEGUES':
            lines = ['ENTRE', 'PLIEGUES']
        elif text == 'Un mundo para explorar':
            lines = ['Un mundo', 'para explorar']
        else:
            lines = _lines(text, 140 * canvas.k, _font(round(n * canvas.k), italic))
        top = y + 35 - (len(lines) - 1) * (n + 3) / 2
        for i, line in enumerate(lines):
            serif(hud, canvas, line, (cx, top + i * (n + 3)), n, italic=italic)

def controls(hud, canvas, x, y):
    width, height = 486, 38
    canvas.blit(_background('notebook', width, height, canvas.k), (x, y))
    hud.blocks.append(pygame.Rect(x, y, width, height))
    for i, key in enumerate('WASD'):
        rect = pygame.Rect(x + 40 + i * 20, y + 7, 17, 22)
        canvas.rect((255, 251, 237), rect, border_radius=3)
        canvas.rect(TEAL, rect, 1, border_radius=3)
        hud.text(canvas, key, rect.center, 12, TEAL, anchor='center')
    hud.text(canvas, 'caminar · Arrastra: mirar · Rueda: acercar', (x + 126, y + 11), 12, INK)

def panel(hud, canvas, rect):
    rect = pygame.Rect(rect)
    canvas.blit(_background('editorial', rect.width, rect.height, canvas.k), rect.topleft)
    hud.blocks.append(rect)

def button(hud, canvas, id, rect, label, action, value=None, selected=False, help='', clip=None):
    hover = hud.register(id, rect, action, value, help=help, clip=clip)
    rect = pygame.Rect(rect)
    canvas.rect((190, 178, 150), rect.move(0, 2), border_radius=4)
    color = TEAL if selected else (232, 238, 218) if hover else (250, 244, 226)
    canvas.rect(color, rect, border_radius=4)
    canvas.rect((33, 100, 94) if selected or hover else (193, 173, 143), rect, 1, border_radius=4)
    n = 14 if hud.fonts[14].size(label)[0] < rect.width - 12 else 12
    hud.text(canvas, label, (rect.centerx, rect.centery - 1), n, (255, 251, 235) if selected else INK, anchor='center')
    if hover:
        hud.hover_help = help


def heading(hud, canvas, text, pos, size, color=INK, anchor='topleft'):
    image = _text_image(text, round(size * canvas.k), color, True)
    offset = (-image.get_width() // 2, -image.get_height() // 2) if anchor == 'center' else (-image.get_width(), 0) if anchor == 'topright' else (0, 0)
    canvas.blit(image, pos, offset)


def house_marker(canvas, x, y, scene):
    color = {'garden': (173, 101, 78), 'mirrors': (58, 118, 135), 'lights': (176, 136, 57)}[scene]
    canvas.polygon(color, [(x + 18, y), (x + 25, y), (x + 25, y + 12), (x + 21.5, y + 9), (x + 18, y + 12)])
    canvas.line((205, 181, 147), (x + 38, y + 44), (x + 319, y + 44))


def slider(hud, canvas, id, x, y, width, label, value, low, high, action, clip, explanation='', formatted=None):
    """Dibuja el deslizador de papel manteniendo su zona y rango de interacción."""
    hud.text(canvas, label, (x, y), 14)
    hud.text(canvas, formatted if formatted is not None else f'{value:.2f}', (x + width, y + 2), 12, TEAL, anchor='topright')
    rect = pygame.Rect(x, y + 22, width, 24)
    hover = hud.register(id, rect, action, kind='slider', bounds=(low, high), help=explanation, clip=clip)
    t = float(np.clip((value - low) / (high - low), 0, 1))
    left, right, cy = x + 7, x + width - 7, y + 34
    knob = left + (right - left) * t
    canvas.line((205, 190, 161), (left, cy), (right, cy), 3)
    canvas.line(TEAL, (left, cy), (knob, cy), 3)
    for px in (left, right):
        canvas.line((173, 151, 115), (px, cy - 3), (px, cy + 3))
    canvas.circle((199, 184, 155), (knob, cy + 1), 7)
    canvas.circle((255, 250, 232), (knob, cy), 7)
    canvas.circle(TEAL, (knob, cy), 7, 1)
    canvas.circle(TEAL, (knob, cy), 2)
    if hover:
        hud.hover_help = explanation
    return y + 56
