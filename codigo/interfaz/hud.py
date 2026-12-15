'Interfaz inmediata: botones, selectores, deslizadores, ayuda y captura del ratón.'
from pathlib import Path
from math import pi, floor
import pygame
import numpy as np
from renderizado.materials import NAMES, ROUGHNESS, generate, COLORS
from interfaz.ui_actions import TINTS, LIGHT_COLORS
from salas.room_settings import ROOM_PRESETS
from salas.scene_catalog import HOUSE_BY_SCENE, INTERIORS
from geometria.garden_math import state_curve_points
from geometria.csg_geometry import PRIMITIVES, OPERATIONS
from interfaz.ui_context import interaction_zone, has_tools
from interfaz.ui_canvas import Canvas
from interfaz import paper_style
INK = (49, 57, 59)
MUTED = (101, 108, 106)
TEAL = (37, 125, 125)
PAPER = (252, 247, 230)
MODELS = ['GGX', 'Blinn–Phong', 'Phong', 'Lambert', 'Toon']
MODEL_HELP = ['Combina rugosidad, metal y ángulo de visión para representar microfacetas.', 'Calcula el brillo con el vector medio entre la luz y el observador.', 'Calcula el brillo comparando la reflexión de la luz con la cámara.', 'Muestra la luz difusa. Un metal se oscurece al perder su reflejo especular.', 'Agrupa la iluminación en bandas de color para un acabado ilustrado.']
MATERIAL_HELP = ['Superficie lisa sin un acabado específico.', 'Las fibras dan un relieve fino. La luz se dispersa y el brillo es amplio.', 'Los surcos modifican las normales; observa el relieve con luz lateral.', 'Acabado suave y brillante. Es una aproximación visual al papel encerado.', 'Metal con arrugas: refleja el entorno y concentra brillos en cada pliegue.', 'La trama del tejido altera el color y las normales. Su acabado es mate.', 'Las vetas colorean la superficie y producen un relieve ligero.', 'Capa de color con rugosidad baja: conserva un brillo suave y definido.']
DEBUGS = ['Resultado final', 'Color sin luz', 'Normales', 'Coordenadas UV', 'Rugosidad', 'Sólo especular', 'Sólo difusa']
DEBUG_HELP = ['Combina texturas, luces, sombras y reflejos.', 'Separa el color base de la iluminación para observar la textura y el tinte.', 'Cada color indica una dirección. El normal map cambia la orientación usada por la luz.', 'Rojo y verde indican las coordenadas con las que se aplica la textura.', 'Oscuro: superficie más pulida. Claro: más rugosa y con brillos más amplios.', 'Aísla los brillos y reflejos. Mueve el foco o cambia el material para compararlos.', 'Aísla el color dispersado por la luz y elimina el brillo especular.']

class HUD:

    def __init__(self):
        font = Path('C:/Windows/Fonts/segoeui.ttf')
        self.font_file = str(font) if font.exists() else None
        self.fonts = {n: pygame.font.Font(self.font_file, n) for n in (12, 14, 16, 18, 22, 28)}
        self.cache = {}
        self.thumbs = []
        self.thumb_sources = []
        self.scaled_thumbs = {}
        arrays = generate()
        for layer in range(8):
            sources = [pygame.image.frombytes(a[layer].tobytes(), (256, 256), 'RGB') for a in arrays]
            self.thumb_sources.append(sources)
            self.thumbs.append([pygame.transform.smoothscale(image, (86, 64)) for image in sources])
        self.tab = 'Material'
        self.scroll = {tab: 0.0 for tab in ('Material', 'Luces', 'Análisis')}
        self.controls = []
        self.blocks = []
        self.pending = []
        self.pressed = None
        self.active_slider = None
        self.scale = 1.0
        self.mouse = (0, 0)
        self.hover_help = ''
        self.cursor = None
        self.content_rect = None
        self.max_scroll = 0.0
        self.last_lab = False
        self.help_rect = None
        self.solid_editor = None
        self.zone = None
        self.modal_rect = None
        self.modal_kind = None
        self._surface = None
        self._presented = None
        self._ops = None
        self.dirty = True

    def render_text(self, text, n, color, k=1.0):
        """Imagen del texto ya rasterizada a escala real: tamaño n lógico × k."""
        size = n if k == 1 else floor(n * k + 0.5)
        key = (text, size, color)
        if key not in self.cache:
            if len(self.cache) > 1000:
                self.cache.clear()
            if size not in self.fonts:
                self.fonts[size] = pygame.font.Font(self.font_file, size)
            self.cache[key] = self.fonts[size].render(text, True, color)
        return self.cache[key]

    def text(self, s, text, pos, n=14, color=INK, anchor='topleft'):
        """Texto en píxeles lógicos. 'center' y 'topright' alinean con el ancho real de la imagen rasterizada,
        que a escala k no mide exactamente k veces el texto de diseño."""
        if getattr(self, '_paper_inspector', False) and n >= 18:
            return paper_style.heading(self, s, text, pos, min(n, 20), color, anchor)
        image = self.render_text(text, n, color, s.k)
        if anchor == 'center':
            offset = (-(image.get_width() // 2), -(image.get_height() // 2))
        elif anchor == 'topright':
            offset = (-image.get_width(), 0)
        else:
            offset = (0, 0)
        s.blit(image, pos, offset)

    def thumb(self, material, index, k):
        if k == 1:
            return self.thumbs[material][index]
        key = (material, index, k)
        if key not in self.scaled_thumbs:
            if len(self.scaled_thumbs) > 48:
                self.scaled_thumbs.clear()
            size = (floor(86 * k + 0.5), floor(64 * k + 0.5))
            self.scaled_thumbs[key] = pygame.transform.smoothscale(self.thumb_sources[material][index], size)
        return self.scaled_thumbs[key]

    def wrap(self, s, text, x, y, width, n=14, color=MUTED):
        words = text.split()
        line = ''
        height = self.fonts[n].get_linesize() + 2
        for word in words:
            trial = (line + ' ' + word).strip()
            if line and self.fonts[n].size(trial)[0] > width:
                self.text(s, line, (x, y), n, color)
                line = word
                y += height
            else:
                line = trial
        if line:
            self.text(s, line, (x, y), n, color)
            y += height
        return y

    def panel(self, s, rect):
        if getattr(self, '_paper_inspector', False):
            return paper_style.panel(self, s, rect)
        s.rect((*PAPER, 249), rect, border_radius=10)
        s.rect((199, 188, 160), rect, 1, border_radius=10)
        self.blocks.append(pygame.Rect(rect))

    def register(self, id, rect, action, value=None, kind='button', bounds=None, help='', clip=None):
        rect = pygame.Rect(rect)
        hit = rect.clip(clip) if clip else rect.copy()
        if hit.width > 0 and hit.height > 0:
            self.controls.append(dict(id=id, rect=rect, hit=hit, action=action, value=value, kind=kind, bounds=bounds, help=help))
        return hit.collidepoint(self.mouse)

    def button(self, s, id, rect, label, action, value=None, selected=False, help='', clip=None):
        if getattr(self, '_paper_inspector', False):
            return paper_style.button(self, s, id, rect, label, action, value, selected, help, clip)
        hover = self.register(id, rect, action, value, help=help, clip=clip)
        rect = pygame.Rect(rect)
        color = TEAL if selected else (227, 235, 225) if hover else (245, 239, 219)
        s.rect(color, rect, border_radius=6)
        s.rect(TEAL if selected or hover else (206, 198, 178), rect, 1, border_radius=6)
        n = 14 if self.fonts[14].size(label)[0] <= rect.width - 12 else 12
        self.text(s, label, (rect.centerx, rect.centery - 1), n, (255, 255, 246) if selected else INK, anchor='center')
        if hover:
            self.hover_help = help

    def toggle(self, s, id, x, y, width, label, enabled, field, explanation, clip):
        self.button(s, id, (x, y, width, 32), label, 'toggle', field, enabled, explanation, clip)
        ink = (255, 255, 246) if enabled else TEAL
        s.rect(ink, (x + 10, y + 10, 12, 12), 1, border_radius=2)
        if enabled:
            s.lines(ink, False, [(x + 12, y + 16), (x + 15, y + 19), (x + 20, y + 12)], 2)
        return y + 40

    def slider(self, s, id, x, y, width, label, value, low, high, action, clip, explanation='', formatted=None):
        if getattr(self, '_paper_inspector', False):
            return paper_style.slider(self, s, id, x, y, width, label, value, low, high, action, clip, explanation, formatted)
        self.text(s, label, (x, y), 14)
        val = formatted if formatted is not None else f'{value:.2f}'
        self.text(s, val, (x + width, y + 2), 12, TEAL, anchor='topright')
        rect = pygame.Rect(x, y + 22, width, 24)
        hover = self.register(id, rect, action, kind='slider', bounds=(low, high), help=explanation, clip=clip)
        t = np.clip((value - low) / (high - low), 0, 1)
        s.line((204, 201, 184), (x + 7, y + 34), (x + width - 7, y + 34), 5)
        s.line(TEAL, (x + 7, y + 34), (x + 7 + int(t * (width - 14)), y + 34), 5)
        s.circle((255, 253, 239), (x + 7 + int(t * (width - 14)), y + 34), 8)
        s.circle(TEAL, (x + 7 + int(t * (width - 14)), y + 34), 8, 2)
        if hover:
            self.hover_help = explanation
        return y + 56

    def section(self, s, title, x, y, width):
        if getattr(self, '_paper_inspector', False):
            paper_style.heading(self, s, title, (x, y), 14, paper_style.TEAL)
        else:
            self.text(s, title.upper(), (x, y), 12, TEAL)
        s.line((216, 208, 188), (x, y + 22), (x + width, y + 22))
        return y + 32

    def grid(self, s, id, labels, values, selected, action, x, y, width, cols=2, clip=None, help=''):
        cell = (width - (cols - 1) * 7) / cols
        for i, (label, value) in enumerate(zip(labels, values)):
            self.button(s, f'{id}_{value}', (x + i % cols * (cell + 7), y + i // cols * 35, cell, 29), label, action, value, selected == value, help, clip)
        return y + (len(labels) + cols - 1) // cols * 35

    def swatches(self, s, id, colors, selected, action, x, y, clip):
        for i, c in enumerate(colors):
            rect = pygame.Rect(x + i * 45, y, 35, 29)
            hover = self.register(f'{id}_{i}', rect, action, i, help='Aplica este color sin cambiar el material.', clip=clip)
            s.rect(tuple((int(v * 255) for v in c)), rect, border_radius=5)
            s.rect(TEAL if selected == i else (155, 149, 135), rect, 3 if selected == i else 1, border_radius=5)
            if hover:
                self.hover_help = 'Aplica este color sin cambiar el material.'
        return y + 40

    def material_content(self, s, state, x, y, width, clip):
        if state.scene == 'lights':
            return self.solid_content(s, state, x, y, width, clip)
        if getattr(state, 'scene', 'village') == 'garden':
            return self.garden_content(s, state, x, y, width, clip)
        if getattr(state, 'scene', 'village') == 'mirrors':
            self.text(s, 'Tres vistas del mismo mundo', (x, y), 22)
            y += 35
            y = self.wrap(s, 'Cada espejo vuelve a dibujar esta sala desde una cámara reflejada. Camina o cambia de vista para comprobar la perspectiva.', x, y, width) + 16
            y = self.toggle(s, 'room_mirrors', x, y, width, 'Activar reflejos de la sala', state.mirrors, 'mirrors', 'Compara las superficies con y sin la escena reflejada.', clip)
            y = self.toggle(s, 'room_motion', x, y, width, 'Pausar las esculturas', state.paused, 'paused', 'Detén el movimiento para observar el mismo objeto en varios espejos.', clip)
            y = self.section(s, 'Qué puedes demostrar', x, y, width)
            for title, body in (('Reflexión planar', 'La cámara se transforma respecto al plano de cada espejo.'), ('Visibilidad y recorte', 'El plano de corte elimina la geometría detrás del espejo. La profundidad resuelve los objetos que lo tapan.'), ('Transformaciones', 'Las esculturas giran y se reflejan al mismo tiempo.'), ('Alcance', 'Los espejos no se reflejan entre sí. Hay una sola profundidad de reflexión.')):
                self.text(s, title, (x, y), 16, TEAL)
                y = self.wrap(s, body, x, y + 27, width) + 17
            return y
        self.text(s, NAMES[state.sample_material], (x, y), 22)
        y += 32
        y = self.wrap(s, MATERIAL_HELP[state.sample_material], x, y, width) + 10
        if not self.last_lab:
            self.button(s, 'go_sample', (x, y, width, 32), 'Ver la pieza de estudio', 'view', 5, help='Acerca la cámara al objeto que puedes modificar.', clip=clip)
            y += 42
        y = self.grid(s, 'material', NAMES[1:], range(1, 8), state.sample_material, 'material', x, y, width, clip=clip, help='Cambia el acabado de la pieza central del taller.') + 10
        y = self.section(s, 'Forma y color de la pieza', x, y, width)
        y = self.grid(s, 'shape', ['Vasija', 'Esfera', 'Lámina', 'Estrella'], range(4), state.sample_shape, 'shape', x, y, width, clip=clip)
        y = self.swatches(s, 'tint', [COLORS[state.sample_material], *TINTS[1:]], state.tint_index, 'tint', x, y + 4, clip)
        rough = state.rough_override if state.rough_override >= 0 else ROUGHNESS[state.sample_material]
        y = self.slider(s, 'rough', x, y, width, 'Rugosidad', rough, 0.07, 0.98, 'rough_override', clip, 'Menor rugosidad: brillo más concentrado. Mayor: brillo más amplio.', formatted='Desde el mapa' if state.rough_override < 0 else f'{rough:.2f}')
        self.button(s, 'rough_auto', (x, y, width, 28), 'Restaurar rugosidad del mapa', 'rough_auto', help='Vuelve a utilizar la textura de rugosidad.', clip=clip)
        y += 39
        y = self.section(s, 'Cómo se construye el material', x, y, width)
        for j, (name, action, info) in enumerate([('Color', 'debug', 'La textura de color se multiplica por el tinte; esta vista elimina la luz.'), ('Normal', 'debug', 'El relieve modifica las normales usadas por la luz, sin añadir triángulos.'), ('Rugosidad', 'debug', 'El mapa controla dónde los reflejos son concentrados o dispersos.')]):
            xx = x + j * (width / 3)
            s.blit(self.thumb(state.sample_material, j, s.k), (xx, y))
            self.button(s, 'map_' + str(j), (xx, y + 68, width / 3 - 7, 27), name, action, [1, 2, 4][j], state.debug == [1, 2, 4][j], info, clip)
        y += 107
        for id, label, field, info in (('texture', 'Texturas de superficie', 'textures', 'Desactiva los mapas para comparar el color y acabado sin texturas.'), ('bump', 'Relieve con normales', 'bump', 'Hace visibles fibras, arrugas y tejido mediante la orientación de la luz.'), ('reflect', 'Reflejos del entorno', 'reflections', 'El aluminio refleja un entorno de estudio; no es un reflejo en tiempo real del mapa.'), ('rotate', 'Girar la pieza', 'rotate_sample', 'La rotación ayuda a observar cómo se desplaza el brillo.')):
            y = self.toggle(s, id, x, y, width, label, getattr(state, field), field, info, clip)
        self.button(s, 'beauty', (x, y, width, 30), 'Volver al resultado final', 'debug', 0, state.debug == 0, clip=clip)
        return y + 42

    def light_content(self, s, state, x, y, width, clip):
        if state.scene == 'lights':
            return self.solid_geometry_content(s, state, x, y, width, clip)
        return self.room_light_content(s, state, x, y, width, clip)

    def room_light_content(self, s, state, x, y, width, clip):
        museum = state.scene == 'museum'
        y = self.section(s, 'Iluminación de la sala' if museum else 'Iluminación de la habitación', x, y, width)
        y = self.grid(s, 'room_preset', [p[0] for p in ROOM_PRESETS], range(3), state.room_preset, 'room_preset', x, y, width, cols=3, clip=clip)
        y = self.slider(s, 'room_ambient', x, y, width, 'Luz ambiental', state.ambient, 0, 0.85, 'room_ambient', clip, 'Aclara toda la habitación. Es un término ambiente aproximado, no luz que rebota entre objetos.')
        y = self.slider(s, 'room_points', x, y, width, 'Potencia de las lámparas', state.point_power, 0, 16, 'room_point_power', clip, 'Aumenta la luz de los tres puntos visibles en la sala; cambia brillos y contraste.')
        y = self.slider(s, 'room_exposure', x, y, width, 'Exposición de la imagen', state.exposure, 0.35, 2.5, 'room_exposure', clip, 'Aclara la imagen final. A diferencia de una luz, no cambia las sombras.')
        if museum:
            y = self.section(s, 'Foco del taller', x, y, width)
            y = self.wrap(s, 'Este foco ilumina la pieza central y proyecta su propia sombra. Cuelga del riel del techo.', x, y, width) + 8
            self.button(s, 'lamp_enabled', (x, y, width, 30), 'Foco encendido' if state.lamp_power > 0 else 'Foco apagado', 'lamp_enabled', selected=state.lamp_power > 0, help='Enciende o apaga el foco desde este control.', clip=clip)
            y += 40
        else:
            y = self.section(s, 'Foco móvil', x, y, width)
        y = self.slider(s, 'room_power', x, y, width, 'Potencia del foco', state.lamp_power, 0, 60, 'room_lamp_power', clip, 'Aumenta o reduce la energía del foco; en cero queda apagado.' if museum else 'Ilumina las esculturas desde el foco que proyecta sombras.')
        y = self.slider(s, 'room_height', x, y, width, 'Altura del foco', state.lamp_height, 2.8, 6.0, 'room_lamp_height', clip, 'Sube o baja la fuente dentro de la habitación; observa cómo cambian las sombras.')
        y = self.slider(s, 'room_angle', x, y, width, 'Posición alrededor de la pieza' if museum else 'Posición alrededor de la sala', (state.lamp_angle + pi) % (2 * pi) - pi, -pi, pi, 'room_lamp_angle', clip, 'El brillo y la sombra se desplazan con la posición del foco.' if museum else 'Mueve el foco alrededor de las esculturas.', formatted=f'{int(state.lamp_angle * 180 / pi) % 360}°')
        self.text(s, 'Color del foco', (x, y), 14)
        y = self.swatches(s, 'lamp_color', LIGHT_COLORS, state.lamp_color_index, 'lamp_color', x, y + 23, clip)
        y = self.section(s, 'Comparar el resultado', x, y, width)
        for id, label, field, info in (('lit', 'Calcular iluminación', 'lighting', 'Compara color base e iluminación.'), ('shadows', 'Sombras del foco', 'shadows', 'Los tres puntos iluminan sin sombras individuales. El foco sí tiene mapa de sombras.'), ('mirrors', 'Reflejos de los espejos', 'mirrors', 'Activa las vistas reflejadas de la sala.')):
            if id == 'mirrors' and state.scene != 'mirrors':
                pass
            else:
                y = self.toggle(s, id, x, y, width, label, getattr(state, field), field, info, clip)
        self.button(s, 'room_reset', (x, y, width, 32), 'Restaurar iluminación clara', 'room_reset', help='Devuelve los parámetros de iluminación a sus valores iniciales.', clip=clip)
        return y + 44

    def garden_content(self, s, state, x, y, width, clip):
        self.text(s, 'Una mariposa, cuatro puntos', (x, y), 22)
        y += 35
        y = self.wrap(s, 'Arrastra P1 o P2 para dar forma a la curva amarilla. P0 y P3 son extremos fijos. Mantén Shift para mover con precisión.', x, y, width) + 12
        y = self.toggle(s, 'garden_auto', x, y, width, 'Recorrer la curva', state.garden_auto, 'garden_auto', 'La mariposa va y vuelve suavemente por la misma curva.', clip)
        y = self.slider(s, 'garden_t', x, y, width, 'Parámetro t', state.garden_t, 0, 1, 'garden_t', clip, 'Elige una posición entre P0 y P3. Ajustarlo detiene el recorrido.')
        y = self.toggle(s, 'garden_guides', x, y, width, 'Ver puntos de control', state.garden_guides, 'garden_guides', 'Muestra P0, P1, P2 y P3 y las líneas que los conectan.', clip)
        y = self.toggle(s, 'garden_construction', x, y, width, 'Construcción de Casteljau', state.garden_construction, 'garden_construction', 'Muestra las interpolaciones sucesivas que calculan el punto de la curva.', clip)
        y = self.slider(s, 'garden_lift', x, y, width, 'Altura de los controles', state.garden_lift, 1.8, 5.4, 'garden_lift', clip, 'Mueve P1 y P2 hacia arriba o abajo y cambia la trayectoria.')
        y = self.slider(s, 'garden_spread', x, y, width, 'Separación de los controles', state.garden_spread, 2, 6.5, 'garden_spread', clip, 'Acerca o aleja P1 y P2 respecto al centro.')
        y = self.slider(s, 'garden_speed', x, y, width, 'Velocidad de recorrido', state.garden_speed, 0.02, 0.3, 'garden_speed', clip, 'Cambia el ritmo del recorrido, no la geometría de la curva.')
        y = self.section(s, 'Punto de control seleccionado', x, y, width)
        y = self.grid(s, 'garden_select', ['P1', 'P2'], [1, 2], state.garden_selected, 'garden_select', x, y, width, clip=clip)
        selected = state_curve_points(state)[state.garden_selected]
        y = self.slider(s, 'garden_depth', x, y + 8, width, f'Profundidad de P{state.garden_selected}', float(selected[2]), -6.7, 3.0, 'garden_depth', clip, 'Mueve el punto seleccionado hacia delante o atrás; el arrastre sigue el plano de la pantalla.')
        self.button(s, 'garden_restore_point', (x, y, width, 29), f'Restaurar P{state.garden_selected}', 'garden_restore_point', clip=clip)
        y += 40
        y = self.section(s, 'Flores de papel', x, y, width)
        y = self.slider(s, 'petal_open', x, y, width, 'Apertura de las flores', state.petal_open, 0, 1, 'petal_open', clip, 'Cada pétalo gira desde su raíz y permanece unido al centro de la flor.')
        self.button(s, 'garden_reset', (x, y, width, 32), 'Restaurar jardín', 'garden_reset', clip=clip)
        return y + 44

    def solid_content(self, s, state, x, y, width, clip):
        self.text(s, 'Combina dos volúmenes', (x, y), 22)
        y += 35
        y = self.wrap(s, 'A es turquesa y B es naranja. La mesa muestra el sólido construido, incluidas las superficies de corte.', x, y, width) + 12
        y = self.section(s, 'Operación CSG', x, y, width)
        y = self.grid(s, 'solid_operation', OPERATIONS, range(4), state.solid_operation, 'solid_operation', x, y, width, clip=clip)
        y = self.section(s, 'Primitiva A', x, y + 8, width)
        y = self.grid(s, 'solid_a', PRIMITIVES, range(3), state.solid_a, 'solid_a', x, y, width, cols=3, clip=clip)
        y = self.section(s, 'Primitiva B', x, y + 8, width)
        y = self.grid(s, 'solid_b', PRIMITIVES, range(3), state.solid_b, 'solid_b', x, y, width, cols=3, clip=clip)
        y = self.slider(s, 'solid_scale', x, y + 8, width, 'Tamaño de B', state.solid_scale, 0.45, 1.5, 'solid_scale', clip, 'Amplía o reduce el segundo volumen antes de aplicar la operación.')
        y = self.toggle(s, 'solid_operands', x, y, width, 'Mostrar piezas A y B', state.solid_operands, 'solid_operands', 'Muestra las dos primitivas en las mesas del fondo.', clip)
        y = self.toggle(s, 'solid_preview', x, y, width, 'Superponer aristas de B', state.solid_preview, 'solid_preview', 'Muestra dónde se encuentra B respecto al resultado, sin tapar el corte.', clip)
        self.button(s, 'solid_reset', (x, y, width, 32), 'Restaurar ejemplo inicial', 'solid_reset', clip=clip)
        y += 44
        return self.wrap(s, 'Pulsa Editar arriba para transformar A o B con el mouse. En Análisis puedes inspeccionar la malla.', x, y, width) + 10

    def solid_geometry_content(self, s, state, x, y, width, clip):
        y = self.section(s, 'Transformación de B', x, y, width)
        for field, label, low, high in [('solid_x', 'Desplazamiento X', -1.8, 1.8), ('solid_y', 'Desplazamiento Y', -1.2, 1.2), ('solid_z', 'Desplazamiento Z', -1.8, 1.8), ('solid_angle', 'Giro X de B', -180, 180)]:
            y = self.slider(s, field, x, y, width, label, getattr(state, field), low, high, field, clip, 'La transformación se aplica antes de calcular la unión, intersección o diferencia.')
        y = self.section(s, 'Detalle de la frontera', x, y, width)
        y = self.grid(s, 'solid_quality', ['Rápida', 'Media', 'Fina'], [24, 36, 52], state.solid_quality, 'solid_quality', x, y, width, cols=3, clip=clip)
        y = self.wrap(s, 'La operación recorta las caras de las dos mallas y construye una frontera compartida. La calidad cambia el número de segmentos de las superficies curvas.', x, y + 8, width) + 12
        y = self.toggle(s, 'solid_spin', x, y, width, 'Girar el resultado completo', state.solid_spin, 'solid_spin', 'Gira la pieza construida sin cambiar la operación ni sus dimensiones.', clip)
        self.button(s, 'solid_reset_geometry', (x, y, width, 32), 'Restaurar ejemplo inicial', 'solid_reset', clip=clip)
        return y + 44

    def solid_analysis_content(self, s, state, x, y, width, clip):
        self.text(s, ['A ∪ B', 'A ∩ B', 'A − B', 'B − A'][state.solid_operation], (x, y), 28, TEAL)
        y += 42
        y = self.wrap(s, 'A: ' + PRIMITIVES[state.solid_a] + '   B: ' + PRIMITIVES[state.solid_b], x, y, width) + 12
        y = self.section(s, 'Representación de frontera', x, y, width)
        if state.solid_empty:
            y = self.wrap(s, 'Resultado vacío: los volúmenes no comparten interior o la diferencia elimina toda la pieza.', x, y, width) + 12
        for line in [f'Vértices: {state.solid_vertices:,}', f'Triángulos: {state.solid_triangles:,}', f'Volumen aproximado: {state.solid_volume:.3f} u³', f"Malla cerrada: {('Sí' if state.solid_closed else 'Revisar contacto')}", f'Último cálculo: {state.solid_build_ms:.0f} ms']:
            self.text(s, line, (x, y), 14)
            y += 26
        y += 12
        for id, label, field, info in [('solid_mesh', 'Ver aristas del resultado', 'solid_wire', 'Permite inspeccionar la triangulación sin convertir el cuarto en una malla.'), ('solid_normals', 'Mostrar normales', 'normals', 'Indican la orientación exterior de las superficies, incluidas las cavidades.'), ('solid_flat', 'Sombreado por cara', 'flat', 'Compara las caras de la malla con sus normales interpoladas.')]:
            y = self.toggle(s, id, x, y, width, label, getattr(state, field), field, info, clip)
        y = self.section(s, 'Del árbol al sólido', x, y + 6, width)
        y = self.wrap(s, OPERATIONS[state.solid_operation] + ' → A y B transformado → frontera triangular', x, y, width) + 12
        return self.wrap(s, 'Los cubos conservan sus caras planas; las esferas y los cilindros usan segmentos. Aumenta la calidad para ver un contorno más suave.', x, y, width) + 12

    def analysis_content(self, s, state, x, y, width, clip):
        if state.scene == 'lights':
            return self.solid_analysis_content(s, state, x, y, width, clip)
        y = self.section(s, 'Modelo de sombreado', x, y, width)
        y = self.grid(s, 'model', MODELS, range(5), state.shading, 'model', x, y, width, clip=clip)
        y = self.wrap(s, MODEL_HELP[state.shading], x, y + 5, width) + 15
        y = self.section(s, 'Separar el resultado', x, y, width)
        y = self.grid(s, 'debug', DEBUGS, range(7), state.debug, 'debug', x, y, width, clip=clip)
        y = self.wrap(s, DEBUG_HELP[state.debug], x, y + 5, width) + 15
        y = self.section(s, 'Geometría y normales', x, y, width)
        for id, label, field, info in [('wire', 'Ver triángulos de las mallas', 'wire', 'Muestra los triángulos enviados a OpenGL.'), ('normals', 'Mostrar vectores normales', 'normals', 'Indican la orientación de las superficies de estudio.'), ('flat', 'Sombreado por cara', 'flat', 'Cada triángulo usa su propia normal geométrica. Apágalo para interpolarlas.')]:
            y = self.toggle(s, id, x, y, width, label, getattr(state, field), field, info, clip)
        self.button(s, 'reset', (x, y, width, 30), 'Restaurar vista normal', 'reset_analysis', clip=clip)
        y += 46
        y = self.section(s, 'Cómo se forma la imagen', x, y, width)
        for title, body in [('1 · Color', 'El tinte y la textura definen el color del material.'), ('2 · Superficie', 'Las normales y la rugosidad describen cómo responde a la luz.'), ('3 · Iluminación', 'Se combinan luz difusa, brillo especular, reflejos y sombras.'), ('4 · Pantalla', 'La exposición y la conversión de color producen la imagen final.')]:
            self.text(s, title, (x, y), 14, TEAL)
            y = self.wrap(s, body, x, y + 23, width) + 12
        return y

    def update_context(self, state, player):
        zone = interaction_zone(state.scene, player, self.zone or 'village')
        if self.zone is not None and zone != self.zone:
            state.inspector = False
            self.active_slider = None
            self.pressed = None
            self.scroll = {tab: 0.0 for tab in self.scroll}
        self.zone = zone
        state.ui_zone = zone
        if not has_tools(zone):
            state.inspector = False
        return zone

    def draw(self, size, state, fps, player, view=None, projection=None, camera_mode=0):
        self._paper_inspector = False
        zone = self.update_context(state, player)
        f = getattr(self, 'ui_scale', 1.0)
        self.scale = min(1.0, size[0] / f / 1100, size[1] / f / 760) * f
        w, h = (round(size[0] / self.scale), round(size[1] / self.scale))
        s = Canvas((w, h), self.scale if self.scale > 1 else 1.0)
        self.controls = []
        self.blocks = []
        self.hover_help = ''
        self.help_rect = None
        self.modal_rect = None
        self.modal_kind = None
        self.mouse = tuple((v / self.scale for v in pygame.mouse.get_pos()))
        indoors = state.scene in INTERIORS
        self.last_lab = zone == 'museum'
        editing = state.scene == 'lights' and state.solid_edit
        if editing and self.solid_editor and (view is not None):
            self.solid_editor.draw(s, state, view, projection)
        if state.scene == 'garden' and getattr(self, 'garden_editor', None) and (view is not None):
            self.garden_editor.draw(s, state, view, projection)
        title = HOUSE_BY_SCENE[state.scene].title if indoors else 'ENTRE PLIEGUES'
        subtitle = {'mirrors': 'Casa azul', 'lights': 'Casa amarilla', 'garden': 'Casa coral', 'museum': 'Siete materiales y una pieza'}.get(state.scene, 'Un mundo para explorar')
        if state.scene == 'castle':
            from escenario.edificios.castle_layout import area_name
            subtitle = area_name(player)
        paper_style.title(self, s, title, subtitle, w - 350, 12)
        paper_style.button(self, s, 'menu', (22, 22, 90, 34), 'Menú', 'toggle', 'options', state.options)
        if editing:
            self.solid_toolbar(s, state, h)
        if state.scene == 'garden' and state.garden_guides:
            if view is not None:
                for i, point in enumerate(state_curve_points(state)):
                    point = projection @ view @ np.array([*point, 1])
                    ndc = point[:3] / max(point[3], 0.0001)
                    px = int((ndc[0] * 0.5 + 0.5) * w)
                    py = int((0.5 - ndc[1] * 0.5) * h)
                    if point[3] > 0:
                        if -1 < ndc[2] < 1:
                            if 30 < px < (w - 410 if state.inspector else w - 30):
                                if 95 < py < h - 130:
                                    self.text(s, f'P{i}' + (' · fijo' if i in (0, 3) else ''), (px + 16, py - 25), 14, TEAL)
        self._paper_inspector = zone in ('mirrors', 'garden', 'lights')
        if state.inspector and has_tools(zone):
            x = w - 402
            top = 94
            bottom = h - 108
            pw = 380
            self.panel(s, (x, top, pw, bottom - top))
            if self._paper_inspector:
                paper_style.house_marker(s, x, top, state.scene)
            heading = {'museum': 'Materiales del taller', 'mirrors': 'Espejos e iluminación', 'garden': 'Curva Bézier y flores', 'lights': 'Construcción de sólidos'}[zone]
            self.text(s, heading, (x + 38 if self._paper_inspector else x + 16, top + 15), 18)
            self.button(s, 'close_panel', (x + pw - 43, top + 10, 28, 27), '×', 'toggle', 'inspector', help='Cierra estas opciones. Puedes abrirlas desde el acceso de esta zona.')
            for i, tab in enumerate(['Material', 'Luces', 'Análisis']):
                label = {'mirrors': 'Espejos', 'garden': 'Geometría', 'lights': 'Sólidos'}.get(state.scene, 'Material') if tab == 'Material' else 'Geometría' if state.scene == 'lights' and tab == 'Luces' else tab
                self.button(s, 'tab_' + tab, (x + 16 + i * 116, top + 51, 109, 31), label, 'tab', tab, self.tab == tab)
            content = pygame.Rect(x + 12, top + 94, pw - 24, bottom - top - 133)
            self.content_rect = content
            old_clip = s.get_clip()
            s.set_clip(content)
            start = content.y - self.scroll[self.tab]
            cx = content.x + 4
            cw = content.width - 20
            fn = {'Material': self.material_content, 'Luces': self.light_content, 'Análisis': self.analysis_content}[self.tab]
            end = fn(s, state, cx, start, cw, content)
            s.set_clip(old_clip)
            total = end - start
            self.max_scroll = max(0, total - content.height + 8)
            self.scroll[self.tab] = min(self.scroll[self.tab], self.max_scroll)
            if self.max_scroll > 0:
                track = pygame.Rect(x + pw - 19, content.y, 4, content.height)
                s.rect((218, 210, 190), track, border_radius=2)
                thumb = max(28, int(content.height * content.height / (content.height + self.max_scroll)))
                yy = content.y + int((content.height - thumb) * self.scroll[self.tab] / self.max_scroll)
                s.rect(TEAL, (track.x, yy, 4, thumb), border_radius=2)
                self.register('scrollbar', (track.x - 5, track.y, 14, track.height), 'scroll', kind='scroll', bounds=(0, self.max_scroll, thumb))
                self.text(s, 'Desplaza para ver más opciones', (x + 16, bottom - 32), 12, MUTED)
        else:
            self.content_rect = None
        if state.interaction and (not editing):
            bw = 480
            x = (w - bw) / 2
            self.panel(s, (x, h - 91, bw, 64))
            self.button(s, 'interact', (x + 12, h - 79, bw - 24, 39), 'E  ·  ' + state.interaction, 'interact', selected=True, help='Pulsa E o haz clic para cruzar esta puerta.')
        elif has_tools(zone):
            if editing:
                bw = 630
                x = (w - bw) / 2
                self.panel(s, (x, h - 91, bw, 64))
                for i, label in enumerate(['Unión', 'Intersección', 'A − B', 'B − A']):
                    self.button(s, 'quick_' + str(i), (x + 10 + i * 98, h - 76, 91, 33), label, 'solid_operation', i, state.solid_operation == i)
                self.button(s, 'context_controls', (x + 408, h - 76, 104, 33), 'Opciones', 'open_controls')
                self.button(s, 'quick_cycle', (x + 522, h - 76, 98, 33), 'Pasear', 'solid_edit')
            else:
                bw = 535 if zone == 'lights' else 440
                x = (w - bw) / 2
                self.panel(s, (x, h - 91, bw, 64))
                label = {'museum': 'Ajustar materiales', 'mirrors': 'Ajustar espejos', 'garden': 'Explorar curva', 'lights': 'Opciones del sólido'}[zone]
                self.button(s, 'context_controls', (x + 12, h - 78, 225, 37), 'Cerrar opciones' if state.inspector else label, 'toggle' if state.inspector else 'open_controls', 'inspector' if state.inspector else None)
                focus = {'museum': (5, 'Ver pieza'), 'mirrors': (6, 'Ver espejo'), 'garden': (6, 'Ver curva'), 'lights': (6, 'Ver sólido')}[zone]
                self.button(s, 'context_focus', (x + 246, h - 78, 181 if zone != 'lights' else 128, 37), focus[1], 'view', focus[0])
                if zone == 'lights':
                    self.button(s, 'quick_cycle', (x + 385, h - 78, 138, 37), 'Editar con ratón', 'solid_edit')
        else:
            paper_style.controls(self, s, 22, h - 60)
        self._paper_inspector = False
        if self.hover_help:
            width = min(580, w - 460 if state.inspector else w - 60)
            xx = 22
            yy = h - 185
            tip = s.layer((width, 80))
            tip.rect((*PAPER, 248), (0, 0, width, 80), border_radius=8)
            self.wrap(tip, self.hover_help, 13, 10, width - 26, 14)
            s.blit_layer(tip, (xx, yy))
        if state.options:
            self.options_panel(s, state, w, h, fps)
        if state.help:
            self.help_panel(s, w, h)
        hovered = next((c for c in reversed(self.controls) if c['hit'].collidepoint(self.mouse)), None)
        desired = pygame.SYSTEM_CURSOR_HAND if hovered else pygame.SYSTEM_CURSOR_ARROW
        if desired != self.cursor:
            try: pygame.mouse.set_cursor(desired); self.cursor = desired
            except pygame.error:
                pass
        return self.present(s, size)

    def present(self, canvas, size):
        "Rasteriza los cambios del HUD y marca la textura completa o la región que debe actualizarse."
        target = tuple(size) if canvas.k > 1 else canvas.size
        if self._surface is None or self._surface.get_size() != target:
            self._surface = pygame.Surface(target, pygame.SRCALPHA)
            self._ops = None
        if canvas.ops == self._ops:
            self.dirty = False
            return self._presented
        region = canvas.changed_region(self._ops, target) if self._ops is not None and self.scale >= 1 else None
        self._ops = canvas.ops
        if region is not None and region[2] <= region[0]:
            self.dirty = False
            return self._presented
        canvas.render(self._surface, region)
        self._presented = pygame.transform.smoothscale(self._surface, size) if self.scale < 1 else self._surface
        self.dirty = True if region is None else region
        return self._presented

    def options_panel(self, s, state, w, h, fps):
        s.shade((15, 28, 32, 100))
        self.controls = []
        self.blocks = [pygame.Rect(0, 0, w, h)]
        self.content_rect = None
        x = 22
        y = 74
        ph = 350 if state.scene in ('village', 'castle') else 230
        self.modal_rect = pygame.Rect(x, y, 316, ph)
        self.modal_kind = 'options'
        paper_style.panel(self, s, self.modal_rect)
        paper_style.serif(self, s, 'Exploración', (x + 142, y + 30), 22, italic=True)
        s.line(paper_style.RULE, (x + 43, y + 47), (x + 241, y + 47))
        paper_style.button(self, s, 'menu_close', (x + 268, y + 13, 30, 28), '×', 'toggle', 'options')
        for i, (id, label, action, value) in enumerate([('menu_walk', 'Caminar', 'view', 1), ('menu_general', 'Ver el libro' if state.scene == 'village' else 'Ver el castillo' if state.scene == 'castle' else 'Ver la sala', 'view', 0)]):
            paper_style.button(self, s, id, (x + 18 + i * 143, y + 59, 135, 33), label, action, value)
        yy = y + 108
        if state.scene in ('village', 'castle'):
            paper_style.serif(self, s, 'Momento del día', (x + 158, yy + 8), 14, italic=True)
            yy += 27
            for i, label in enumerate(['Día', 'Tarde', 'Noche']):
                paper_style.button(self, s, 'quick_' + str(i), (x + 18 + i * 95, yy, 88, 31), label, 'preset', i, state.preset == i)
            yy += 42
            paper_style.button(self, s, 'menu_cycle', (x + 18, yy, 278, 31), 'Ciclo automático: ' + ('Sí' if state.day_cycle else 'No'), 'toggle', 'day_cycle', state.day_cycle)
            yy += 42
        paper_style.button(self, s, 'menu_pause', (x + 18, yy, 135, 31), 'Reanudar' if state.paused else 'Pausar', 'toggle', 'paused', state.paused)
        paper_style.button(self, s, 'scene_2', (x + 161, yy, 135, 31), 'Vista lateral', 'side', selected=state.side)
        yy += 43
        paper_style.button(self, s, 'menu_help', (x + 18, yy, 278, 32), 'Cómo explorar', 'toggle', 'help')
        yy += 42
        self.text(s, 'Esc o clic fuera para volver', (x + 18, yy), 12, MUTED)
        if fps:
            self.text(s, f'{fps:.0f} FPS', (x + 236, yy), 12, MUTED)

    def solid_toolbar(self, s, state, h):
        selected = state.solid_selected
        sizes = [getattr(state, ('solid_as' if selected == 'a' else 'solid_s') + a) for a in 'xyz']
        hint = 'Vista rápida; detalle al soltar el mouse.' if state.solid_dragging else 'La esfera sin deformar conserva su silueta al girar.' if state.solid_tool == 'rotate' and getattr(state, 'solid_' + selected) == 1 and (max(sizes) - min(sizes) < 1e-06) else ''
        description = 'Arrastra la pieza o el cuadrado central sobre la mesa. Flechas: un eje. Shift: precisión. Botón derecho: cámara.' if state.solid_tool == 'move' else 'Arrastra un aro para girar o un cubo para escalar. Shift: precisión. Botón derecho: cámara.'

        def lines(text, width, n):
            count = 1
            line = ''
            for word in text.split():
                trial = (line + ' ' + word).strip()
                if line and self.fonts[n].size(trial)[0] > width:
                    count += 1
                    line = word
                else:
                    line = trial
            return count * (self.fonts[n].get_linesize() + 2)
        y = 244 + lines(description, 272, 14) + 8
        if hint:
            y += lines(hint, 272, 12) + 8
        values_y = y
        y += 30
        status = getattr(state, 'solid_save_status', '') or 'Conservado durante esta sesión'
        status_height = lines(status, 272, 12)
        self.panel(s, (22, 117, 304, y + 202 + status_height - 117))
        self.text(s, 'EDITAR CON MOUSE', (38, 130), 14, TEAL)
        for i, operand in enumerate('ab'):
            self.button(s, 'edit_select_' + operand, (38 + i * 140, 158, 132, 30), 'Pieza ' + operand.upper(), 'solid_select', operand, state.solid_selected == operand)
        for i, (label, tool) in enumerate([('Mover', 'move'), ('Rotar', 'rotate'), ('Escalar', 'scale')]):
            self.button(s, 'edit_tool_' + tool, (38 + i * 93, 200, 86, 32), label, 'solid_tool', tool, state.solid_tool == tool)
        cursor = self.wrap(s, description, 38, 244, 272, 14) + 8
        if hint:
            self.wrap(s, hint, 38, cursor, 272, 12, TEAL)
        fields = self.solid_editor.fields(state)
        prefix = 'Posición' if state.solid_tool == 'move' else 'Ángulo' if state.solid_tool == 'rotate' else 'Escala'
        values = [getattr(state, fields[i], 0.0) for i in range(3)]
        self.text(s, prefix + '   ' + '   '.join((f'{a}: {v:.2f}' for a, v in zip('XYZ', values))), (38, values_y), 12, TEAL)
        self.button(s, 'edit_snap', (38, y, 272, 28), 'Pasos fijos: ' + ('Sí' if state.solid_snap else 'No'), 'solid_snap', selected=state.solid_snap, help='Traslación: 0.1 u · Rotación: 15° · Escala: 0.1.')
        y += 36
        self.button(s, 'edit_undo', (38, y, 132, 28), 'Deshacer', 'solid_undo', help='Ctrl+Z. El historial se conserva al volver a esta casa.')
        self.button(s, 'edit_redo', (178, y, 132, 28), 'Rehacer', 'solid_redo', help='Ctrl+Y o Ctrl+Shift+Z.')
        y += 36
        self.button(s, 'edit_restore', (38, y, 272, 28), 'Restablecer transformación de esta pieza', 'solid_restore')
        y += 38
        self.button(s, 'edit_focus', (38, y, 272, 27), 'Centrar la pieza seleccionada', 'solid_focus')
        y += 35
        self.button(s, 'edit_close', (38, y, 272, 27), 'Terminar edición · Volver a caminar', 'solid_edit')
        y += 35
        self.wrap(s, status, 38, y, 272, 12, TEAL)

    def help_panel(self, s, w, h):
        s.shade((15, 28, 32, 120))
        self.controls = []
        self.blocks = [pygame.Rect(0, 0, w, h)]
        self.content_rect = None
        x = (w - 470) // 2
        y = (h - 470) // 2
        self.help_rect = pygame.Rect(x, y, 470, 470)
        self.modal_rect = self.help_rect
        self.modal_kind = 'help'
        self.panel(s, self.help_rect)
        self.text(s, 'Explora a tu ritmo', (x + 20, y + 18), 22)
        yy = y + 64
        for title, body in (('Muévete', 'WASD para caminar, Shift para correr y Espacio para saltar. Arrastra fuera de los controles para mirar; usa la rueda para acercar.'), ('Descubre las casas', 'Acércate a una puerta y pulsa E o haz clic para entrar. Cada casa tiene sus propias herramientas.'), ('Prueba los materiales', 'Entra al museo, al final del camino de la derecha. Sus opciones aparecen al llegar; puedes abrirlas y cerrarlas cuando quieras.'), ('Atajos opcionales', 'F2: vuelo (E sube, Q baja). Tab: vista lateral. T: recorrido. P: pausa. H: ayuda. F12: captura. Esc cierra las opciones.')):
            self.text(s, title, (x + 20, yy), 14, TEAL)
            yy = self.wrap(s, body, x + 20, yy + 24, 430, 14) + 17
        self.button(s, 'help_close', (x + 20, y + 418, 430, 32), 'Volver a explorar', 'toggle', 'help')

    def _slider_value(self, control, pos):
        if control['kind'] == 'scroll':
            rect = control['rect']
            low, high, thumb = control['bounds']
            t = max(0, min(1, (pos[1] - rect.y - thumb / 2) / max(1, rect.height - thumb)))
            self.scroll[self.tab] = low + (high - low) * t
            return
        rect = control['rect']
        low, high = control['bounds']
        t = max(0, min(1, (pos[0] - rect.x - 7) / max(1, rect.width - 14)))
        self.pending.append((control['action'], float(low + (high - low) * t)))

    def take_actions(self):
        actions = self.pending
        self.pending = []
        return actions

    def handle_event(self, event):
        if self.modal_kind and event.type == pygame.MOUSEBUTTONDOWN:
            point = tuple((v / self.scale for v in getattr(event, 'pos', (0, 0))))
            if not self.modal_rect.collidepoint(point):
                self.pending.append(('toggle', self.modal_kind))
                return True
        if event.type in [pygame.WINDOWFOCUSLOST, pygame.WINDOWLEAVE]:
            self.active_slider = None
            self.pressed = None
            return False
        pos = getattr(event, 'pos', pygame.mouse.get_pos())
        pos = tuple((v / self.scale for v in pos))
        controls = self.controls
        if self.help_rect and self.help_rect.collidepoint(pos):
            controls = [c for c in controls if c['id'] == 'help_close']
        if event.type == pygame.MOUSEMOTION and self.active_slider:
            self._slider_value(self.active_slider, pos)
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            control = next((c for c in reversed(controls) if c['hit'].collidepoint(pos)), None)
            if control:
                self.pressed = control
                if control['kind'] in ['slider', 'scroll']:
                    self.active_slider = control
                    self._slider_value(control, pos)
                return True
            if any((r.collidepoint(pos) for r in self.blocks)):
                return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.active_slider:
                self._slider_value(self.active_slider, pos)
                self.active_slider = None
                self.pressed = None
                return True
            if self.pressed:
                control = self.pressed
                self.pressed = None
                if control['hit'].collidepoint(pos):
                    if control['action'] == 'tab':
                        self.tab = control['value']
                    else:
                        self.pending.append((control['action'], control['value']))
                return True
        if event.type == pygame.MOUSEWHEEL and any((r.collidepoint(pos) for r in self.blocks)):
            if self.content_rect and self.content_rect.collidepoint(pos):
                self.scroll[self.tab] = max(0, min(self.max_scroll, self.scroll[self.tab] - event.y * 52))
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and any((r.collidepoint(pos) for r in self.blocks)):
            return True
        return False
