'Casas del pueblo e identidad de cada interior.'
from dataclasses import dataclass
from escenario.village_layout import house as _layout

@dataclass(frozen=True)
class House:
    scene: str
    title: str
    sign: str
    position: tuple
    description: str
    topics: str
    elevation: float = 0.13

    @property
    def door(self):
        return (self.position[0], self.elevation, self.position[1] + 1.1)
HOUSES = (House('mirrors', 'Sala de espejos', 'CASA DE LOS ESPEJOS', (_layout('mirrors')['x'], _layout('mirrors')['z']), 'Casa azul: tres espejos y esculturas animadas.', 'Reflexión planar, cámaras, clipping y profundidad.'), House('lights', 'Taller de sólidos', 'CASA DE SÓLIDOS', (_layout('lights')['x'], _layout('lights')['z']), 'Casa amarilla: construye piezas con cubos, esferas y cilindros.', 'CSG, representación de fronteras y transformaciones.'), House('garden', 'Jardín de curvas', 'CASA DEL JARDÍN', (_layout('garden')['x'], _layout('garden')['z']), 'Casa coral: mariposa Bézier, flores y superficies paramétricas.', 'Bézier, de Casteljau, superficies y transformaciones.'))
from escenario.edificios.castle_layout import VILLAGE_X, VILLAGE_Z, bridge_height
CASTLE = House('castle', 'Castillo de los Pliegues', 'CASTILLO DE CARTON', (VILLAGE_X, VILLAGE_Z), 'Un puente conduce al patio, al salon y a las galerias del castillo.', 'Arquitectura procedural, jerarquias, materiales, sombras y camaras.', bridge_height(VILLAGE_Z + 1.1))
from escenario.village_layout import MUSEUM as _museum
MUSEUM = House('museum', 'Museo de materiales', 'MUSEO DE MATERIALES', (_museum['x'], _museum['front_z'] + 0.1 - 1.1), 'Edificio de columnas al final del camino: siete materiales y una pieza que puedes cambiar.', 'Materiales, texturas, normales, rugosidad, modelos de sombreado y sombras del foco.')
DESTINATIONS = (*HOUSES, CASTLE, MUSEUM)
TOOL_ROOMS = (*HOUSES, MUSEUM)
HOUSE_BY_SCENE = {h.scene: h for h in DESTINATIONS}
INTERIORS = frozenset(HOUSE_BY_SCENE)

def nearby_house(position, opening=1.0):
    x, y, z = position
    if opening <= 0.8:
        return None
    return next((h for h in DESTINATIONS if abs(y - h.elevation) < 0.4 and abs(x - h.position[0]) < 1.05 and (0.7 < z - h.position[1] < 2.4)), None)
