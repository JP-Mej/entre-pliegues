"""Casas del pueblo e identidad de cada interior."""
from dataclasses import dataclass

@dataclass(frozen=True)
class House:
    scene:str
    title:str
    sign:str
    position:tuple
    description:str
    topics:str

    @property
    def door(self):return (self.position[0],.13,self.position[1]+1.1)

HOUSES=(
    House('mirrors','Sala de espejos','CASA DE LOS ESPEJOS',(-7.,-4.),
          'Casa azul: tres espejos y esculturas animadas.',
          'Reflexión planar, cámaras, clipping y profundidad.'),
    House('lights','Taller de sólidos','CASA DE SÓLIDOS',(-12.,-3.),
          'Casa amarilla: construye piezas con cubos, esferas y cilindros.',
          'CSG, representación de fronteras y transformaciones.'),
    House('garden','Jardín de curvas','CASA DEL JARDÍN',(-16.,1.),
          'Casa coral: mariposa Bézier, flores y superficies paramétricas.',
          'Bézier, de Casteljau, superficies y transformaciones.'),
)
HOUSE_BY_SCENE={h.scene:h for h in HOUSES}
INTERIORS=frozenset(HOUSE_BY_SCENE)

def nearby_house(position,opening=1.):
    x,y,z=position
    if opening<=.8 or y>=.55:return None
    return next((h for h in HOUSES if abs(x-h.position[0])<1.05 and .7<z-h.position[1]<2.4),None)
