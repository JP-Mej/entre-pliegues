"Lienzo del HUD: se dibuja en píxeles lógicos y se rasteriza a los píxeles reales del monitor."
from math import floor, ceil
import pygame

class Canvas:

    def __init__(self, size, scale=1.0, target=None):
        self.size = (size[0], size[1])
        self.k = scale
        self.ops = []
        self.clip = None
        self.target = target

    def px(self, v):
        """Coordenada lógica a píxel real (redondeo hacia arriba en .5, igual para toda la interfaz)."""
        return floor(v * self.k + 0.5)

    def length(self, v):
        """Grosor o radio: nunca desaparece una línea de un píxel lógico."""
        return max(1, floor(v * self.k + 0.5)) if v > 0 else v

    def point(self, p):
        return (floor(p[0] * self.k + 0.5), floor(p[1] * self.k + 0.5))

    def rect_px(self, rect):
        """Se escalan los bordes, no el tamaño, para que paneles contiguos sigan encajando."""
        x, y, w, h = rect
        x0, y0 = (self.px(x), self.px(y))
        return pygame.Rect(x0, y0, self.px(x + w) - x0, self.px(y + h) - y0)

    def pixel(self, p):
        """Punto proyectado desde la escena. A escala 1 se redondea como antes; con k>1 se conserva la fracción
        y el redondeo se hace en píxeles reales, más precisos."""
        if self.k == 1:
            return tuple((round(float(v)) for v in p))
        return tuple((float(v) for v in p))

    def get_size(self):
        return self.size

    def get_clip(self):
        return self.clip

    def set_clip(self, rect):
        self.clip = None if rect is None else tuple(pygame.Rect(rect))
        self._add(('clip', self.clip))

    def rect(self, color, rect, width=0, border_radius=0):
        self._add(('rect', tuple(color), tuple(rect), width, border_radius))

    def line(self, color, start, end, width=1):
        self._add(('line', tuple(color), tuple(start), tuple(end), width))

    def lines(self, color, closed, points, width=1):
        self._add(('lines', tuple(color), closed, tuple((tuple(p) for p in points)), width))

    def circle(self, color, center, radius, width=0):
        self._add(('circle', tuple(color), tuple(center), radius, width))

    def polygon(self, color, points, width=0):
        self._add(('polygon', tuple(color), tuple((tuple(p) for p in points)), width))

    def blit(self, image, pos, offset=(0, 0)):
        """image ya está a escala real; pos es lógica y offset se suma en píxeles reales (para centrar o alinear
        a la derecha con el ancho real del texto)."""
        self._add(('blit', image, tuple(pos), tuple(offset)))

    def shade(self, color):
        """Cubre todo el lienzo con un velo translúcido (menús modales)."""
        self._add(('shade', tuple(color)))

    def layer(self, size):
        """Lienzo auxiliar que se compone encima como una sola imagen (por ejemplo, la ayuda flotante)."""
        return Canvas(size, self.k)

    def blit_layer(self, layer, pos):
        self._add(('layer', layer.size, tuple(layer.ops), tuple(pos)))

    def physical_size(self, size=None):
        w, h = size or self.size
        return (w, h) if self.k == 1 else (self.px(w), self.px(h))

    def render(self, surface, region=None):
        """Rasteriza las órdenes. Con region (x0, y0, x1, y1 en píxeles reales) sólo se repinta esa zona: el resto
        de la superficie conserva el cuadro anterior, que es idéntico fuera de ella."""
        area = None if region is None else pygame.Rect(region[0], region[1], region[2] - region[0], region[3] - region[1])
        surface.set_clip(area)
        surface.fill((0, 0, 0, 0), area)
        for op in self.ops:
            self._run(surface, op, area)
        surface.set_clip(None)

    def changed_region(self, old, limit):
        "Zona en píxeles reales (dentro de limit = tamaño de la superficie) que difiere entre las órdenes old y las actuales, o None si hay que repintar todo."
        new = self.ops
        if len(old) == len(new):
            changed = [op for a, b in zip(old, new) if a != b for op in (a, b)]
        else:
            n = min(len(old), len(new))
            first = 0
            while first < n and old[first] == new[first]:
                first += 1
            last = 0
            while last < n - first and old[-1 - last] == new[-1 - last]:
                last += 1
            changed = [*old[first:len(old) - last], *new[first:len(new) - last]]
        box = None
        for op in changed:
            bounds = self._bounds(op)
            if bounds is None:
                return
            box = bounds if box is None else (min(box[0], bounds[0]), min(box[1], bounds[1]), max(box[2], bounds[2]), max(box[3], bounds[3]))
        if box is None:
            return
        w, h = limit
        x0, y0 = (max(0, floor(box[0] * self.k) - 2), max(0, floor(box[1] * self.k) - 2))
        x1, y1 = (min(w, ceil(box[2] * self.k) + 2), min(h, ceil(box[3] * self.k) + 2))
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else (0, 0, 0, 0)

    def _bounds(self, op):
        """Rectángulo lógico que puede tocar una orden, con margen para grosores y redondeos. None: todo el lienzo."""
        kind = op[0]
        if kind == 'rect':
            x, y, w, h = op[2]
            pad = 1
            return (x - pad, y - pad, x + w + pad, y + h + pad)
        if kind == 'blit':
            _, image, (x, y), (ox, oy) = op
            w, h = image.get_size()
            k = self.k
            return (x + ox / k - 1, y + oy / k - 1, x + (ox + w) / k + 1, y + (oy + h) / k + 1)
        if kind in ('line', 'lines', 'polygon'):
            points = (op[2], op[3]) if kind == 'line' else op[3] if kind == 'lines' else op[2]
            pad = op[-1] + 2
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        if kind == 'circle':
            (x, y), r = (op[2], op[3] + 2)
            return (x - r, y - r, x + r, y + r)
        if kind == 'layer':
            _, (w, h), _, (x, y) = op
            return (x - 1, y - 1, x + w + 1, y + h + 1)

    def _add(self, op):
        self.ops.append(op)
        if self.target is not None:
            self._run(self.target, op)

    def _run(self, s, op, area=None):
        kind = op[0]
        same = self.k == 1
        if kind == 'rect':
            _, color, rect, width, radius = op
            if same:
                pygame.draw.rect(s, color, rect, width, border_radius=radius)
                return
            pygame.draw.rect(s, color, self.rect_px(rect), self.length(width), border_radius=self.length(radius))
            return
        if kind == 'blit':
            _, image, pos, (ox, oy) = op
            if same:
                s.blit(image, pos if ox == oy == 0 else (pos[0] + ox, pos[1] + oy))
                return
            x, y = self.point(pos)
            s.blit(image, (x + ox, y + oy))
            return
        if kind == 'line':
            _, color, a, b, width = op
            if same:
                pygame.draw.line(s, color, a, b, width)
                return
            pygame.draw.line(s, color, self.point(a), self.point(b), self.length(width))
            return
        if kind == 'lines':
            _, color, closed, points, width = op
            if same:
                pygame.draw.lines(s, color, closed, points, width)
                return
            pygame.draw.lines(s, color, closed, [self.point(p) for p in points], self.length(width))
            return
        if kind == 'circle':
            _, color, center, radius, width = op
            if same:
                pygame.draw.circle(s, color, center, radius, width)
                return
            pygame.draw.circle(s, color, self.point(center), self.length(radius), self.length(width))
            return
        if kind == 'polygon':
            _, color, points, width = op
            if same:
                pygame.draw.polygon(s, color, points, width)
                return
            pygame.draw.polygon(s, color, [self.point(p) for p in points], self.length(width))
            return
        if kind == 'clip':
            rect = op[1]
            if rect is not None:
                rect = pygame.Rect(rect if same else self.rect_px(rect))
            if area is not None:
                rect = area if rect is None else rect.clip(area)
            s.set_clip(rect)
            return
        if kind == 'shade':
            s.blit(_veil(s.get_size(), op[1]), (0, 0))
            return
        if kind == 'layer':
            _, size, ops, pos = op
            image = pygame.Surface(self.physical_size(size), pygame.SRCALPHA)
            for inner in ops:
                self._run(image, inner)
            s.blit(image, pos if same else self.point(pos))
_veils = {}

def _veil(size, color):
    """Velo de pantalla completa reutilizado: crearlo en cada cuadro cuesta más que dibujarlo."""
    key = (size, color)
    if key not in _veils:
        if len(_veils) > 8:
            _veils.clear()
        image = pygame.Surface(size, pygame.SRCALPHA)
        image.fill(color)
        _veils[key] = image
    return _veils[key]

def as_canvas(surface):
    """Los editores reciben el lienzo del HUD; las pruebas les pasan una superficie normal a escala 1."""
    return surface if isinstance(surface, Canvas) else Canvas(surface.get_size(), 1.0, target=surface)
