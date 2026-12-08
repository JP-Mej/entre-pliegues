"Muestra una tarjeta de interacción junto al acceso al acercarse el personaje."
from functools import wraps
from math import ceil
from pathlib import Path
from time import monotonic

import numpy as np
import pygame

from salas.scene_catalog import HOUSE_BY_SCENE
from aplicacion.recursos import recurso


def project(point, view, projection, size):
    if view is None or projection is None:
        return None
    clip = np.asarray(projection) @ np.asarray(view) @ np.array((*point, 1.0))
    if clip[3] <= 0:
        return None
    ndc = clip[:3] / clip[3]
    if not np.isfinite(ndc).all() or not -1 < ndc[2] < 1:
        return None
    if abs(ndc[0]) > 1 or abs(ndc[1]) > 1:
        return None
    return ((ndc[0] + 1) * size[0] / 2, (1 - ndc[1]) * size[1] / 2)


def destination(state, player):
    """Obtiene el destino y el punto del mundo asociado a la interacción disponible."""
    label = getattr(state, 'interaction', '')
    if not label:
        return None
    if state.scene == 'village':
        houses = list(HOUSE_BY_SCENE.values())
        house = next((house for house in houses if label == 'Entrar: ' + house.title), None)
        if house is None:
            return None
        x, y, z = house.door
        return house.title, 'Entrar', (x, y + 2.25, z - .25)
    if label == 'Volver al pueblo':
        scale = 2.2 if state.scene == 'castle' else 1.0
        return 'Pueblo de papel', 'Volver', (0., .13 * scale + 2.25, 6.3 * scale)
    return None


def _card(hud, canvas, title, verb, hovered, opacity, display_width=252):
    # La ilustración elegida se reutiliza; los nombres siguen siendo texto
    # dinámico. Caché por opacidad para conservar las actualizaciones del HUD.
    bucket = max(0, min(16, round(opacity * 16)))
    cache = getattr(hud, '_door_cards', None)
    if cache is None:
        cache = hud._door_cards = {}
    display_height = round(display_width * 148 / 252)
    key = (title, verb, canvas.k, hovered, bucket, display_width)
    if key in cache:
        return cache[key]
    width, height = 252, 148
    base_key = (title, verb, canvas.k, hovered, 'base')
    if base_key not in cache:
        if not hasattr(hud, '_origami_paper'):
            hud._origami_paper = pygame.image.load(str(recurso('assets', 'ui', 'interaction_origami.png')))
        # Componer a doble resolución mantiene nítidas las letras y el papel.
        k = max(2., canvas.k)
        image = pygame.transform.smoothscale(hud._origami_paper, (round(width * k), round(height * k)))
        if hovered:
            image.fill((5, 5, 2, 0), special_flags=pygame.BLEND_RGBA_ADD)
        serif_path = Path('C:/Windows/Fonts/georgiai.ttf')
        serif = str(serif_path) if serif_path.exists() else hud.font_file
        fonts = getattr(hud, '_origami_fonts', None)
        if fonts is None:
            fonts = hud._origami_fonts = {}
        if k not in fonts:
            fonts[k] = (pygame.font.Font(serif, round(18 * k)), pygame.font.Font(serif, round(16 * k)))
        title_font, action_font = fonts[k]
        lines, line = [], ''
        for word in title.split():
            candidate = (line + ' ' + word).strip()
            if line and title_font.size(candidate)[0] > 170 * k:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
        center_x = 132 * k
        top = (56 - 10 * (len(lines) - 1)) * k
        for index, line in enumerate(lines):
            text = title_font.render(line, True, (48, 55, 43))
            image.blit(text, (round(center_x - text.get_width() / 2), round(top + index * 22 * k - text.get_height() / 2)))
        pygame.draw.line(image, (166, 107, 77), (round(92 * k), round(87 * k)), (round(176 * k), round(87 * k)), max(1, round(k)))
        action = action_font.render(verb, True, (47, 67, 56))
        total_width = 25 * k + 10 * k + action.get_width()
        left = round(center_x - total_width / 2)
        key_rect = pygame.Rect(left, round(100 * k), round(25 * k), round(25 * k))
        pygame.draw.rect(image, (103, 86, 61, 100), key_rect.move(round(k), round(2 * k)), border_radius=round(4 * k))
        pygame.draw.rect(image, (42, 97, 88) if hovered else (48, 89, 78), key_rect, border_radius=round(4 * k))
        pygame.draw.rect(image, (112, 139, 111), key_rect, max(1, round(k)), border_radius=round(4 * k))
        key_text = hud.render_text('E', 16, (255, 249, 224), k)
        image.blit(key_text, key_text.get_rect(center=key_rect.center))
        image.blit(action, (left + round(35 * k), round(112.5 * k - action.get_height() / 2)))
        physical_size = (ceil(width * canvas.k), ceil(height * canvas.k))
        cache[base_key] = pygame.transform.smoothscale(image, physical_size)
    physical_size = (ceil(display_width * canvas.k), ceil(display_height * canvas.k))
    image = pygame.transform.smoothscale(cache[base_key], physical_size)
    image.set_alpha(round(255 * bucket / 16))
    result = image, display_width, display_height
    if len(cache) > 180:
        cache.clear()
    cache[key] = result
    return result


def projected_width(canvas, target, view, projection, world_width=2.35):
    """Proyecta el ancho del cartel en unidades del mundo sobre la pantalla."""
    if view is None or projection is None or project(target, view, projection, canvas.get_size()) is None:
        return None
    clip = np.asarray(projection) @ np.asarray(view) @ np.array((*target, 1.))
    width = world_width * abs(float(projection[0, 0])) * canvas.get_size()[0] / (2 * clip[3])
    if width < 84:
        return None
    return min(220, max(84, 2 * round(width / 2)))


def _position(canvas, target, view, projection, width, height, opacity):
    size = canvas.get_size()
    anchor = project(target, view, projection, size)
    if anchor is None:
        return None
    gap = max(10, 24 * width / 252)
    x, y = anchor[0] + gap, anchor[1] - height * .5
    if x + width > size[0] - 22:
        x = anchor[0] - width - gap
    x = min(max(20, x), size[0] - width - 20)
    y = min(max(94, y), size[1] - height - 108)
    return pygame.Rect(round(x), round(y + (1 - opacity) * 7), width, height)


def install():
    from interfaz.hud import HUD
    if getattr(HUD, '_door_prompt_installed', False):
        return
    original_draw, original_panel = HUD.draw, HUD.panel
    original_button, original_present = HUD.button, HUD.present

    @wraps(original_draw)
    def draw(self, size, state, fps, player, view=None, projection=None, camera_mode=0):
        now = monotonic()
        dt = min(.05, max(0., now - getattr(self, '_door_last_time', now)))
        self._door_last_time = now
        current = destination(state, player)
        if getattr(self, '_door_scene', None) != state.scene or (current and current != getattr(self, '_door_target', None)):
            self._door_opacity = 0.
            self._door_last_visual = None
        self._door_scene = state.scene
        if current:
            self._door_target = current
        shown = current is not None and not (getattr(state, 'help', False) or getattr(state, 'options', False) or getattr(state, 'scenarios', False))
        value = getattr(self, '_door_opacity', 0.)
        duration = .16 if shown else .10
        self._door_opacity = min(1., value + dt / duration) if shown else max(0., value - dt / duration)
        self._door_context = {'scene': state.scene, 'target': current, 'shown': shown, 'view': view, 'projection': projection, 'state': state}
        self._door_drawn = False
        try:
            return original_draw(self, size, state, fps, player, view, projection, camera_mode)
        finally:
            self._door_context = None

    @wraps(original_panel)
    def panel(self, canvas, rect):
        context = getattr(self, '_door_context', None)
        if context and getattr(context['state'], 'interaction', ''):
            old = pygame.Rect(rect)
            w, h = canvas.get_size()
            if old.width == 480 and old.height == 64 and abs(old.y - (h - 91)) <= 1 and abs(old.centerx - w / 2) <= 1:
                return
        return original_panel(self, canvas, rect)

    @wraps(original_button)
    def button(self, canvas, id, rect, label, action, value=None, selected=False, help='', clip=None):
        context = getattr(self, '_door_context', None)
        if id != 'interact' or context is None:
            return original_button(self, canvas, id, rect, label, action, value, selected, help, clip)
        if not context['shown']:
            return
        title, verb, target = context['target']
        world_width = 2.35 * (2.2 if context['scene'] == 'castle' else 1.)
        width = projected_width(canvas, target, context['view'], context['projection'], world_width)
        if width is None:
            self._door_last_visual = None
            return
        distance_opacity = min(1., (width - 84) / 36)
        opacity = self._door_opacity * distance_opacity
        if opacity <= 0:
            self._door_last_visual = None
            return
        _, width, height = _card(self, canvas, title, verb, False, opacity, width)
        rect = _position(canvas, target, context['view'], context['projection'], width, height, opacity)
        # El identificador y la acción vinculan la tarjeta con el teclado y el clic.
        hovered = self.register(id, rect, action, value, help='', clip=clip)
        self.blocks.append(rect)
        image, _, _ = _card(self, canvas, title, verb, hovered, opacity, width)
        canvas.blit(image, rect.topleft)
        self._door_last_visual = (title, verb, rect.copy(), distance_opacity)
        self._door_drawn = True

    @wraps(original_present)
    def present(self, canvas, size):
        context = getattr(self, '_door_context', None)
        last = getattr(self, '_door_last_visual', None)
        # Al salir del radio sólo queda una breve disolución, sin zona clicable.
        if context and not self._door_drawn and last and self._door_opacity > 0 and not (getattr(context['state'], 'help', False) or getattr(context['state'], 'options', False) or getattr(context['state'], 'scenarios', False)):
            title, verb, rect, distance_opacity = last
            image, _, _ = _card(self, canvas, title, verb, False, self._door_opacity * distance_opacity, rect.width)
            canvas.blit(image, rect.topleft)
        return original_present(self, canvas, size)

    HUD.draw, HUD.panel, HUD.button, HUD.present = draw, panel, button, present
    HUD._door_prompt_installed = True
