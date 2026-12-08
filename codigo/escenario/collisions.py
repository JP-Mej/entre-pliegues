'Huellas sólidas en XZ y margen del personaje, independientes de OpenGL.\n\nLas aspas y esculturas usan la envolvente de su animación para evitar que\nla geometría alcance al personaje incluso cuando este está quieto.\n'

from dataclasses import dataclass
from functools import lru_cache
from math import sin
from escenario.objetos.windmill import BOUNDS as WINDMILL_BOUNDS
from escenario.map_layout import FLOWERS
PLAYER_RADIUS = 0.56
from escenario.village_layout import (TREES, LAMPS, MARKERS, CRATES, SCULPTURE, PICNIC, houses_in_order)
from escenario.village_layout import (FOUNTAIN_RADIUS, PLAZA, SIGNS)

@dataclass(frozen=True)
class Obstacle:
    name: str
    x: float
    z: float
    hx: float
    hz: float
    round: bool = False
    def blocks(self, x, z, radius=PLAYER_RADIUS):
        if self.round:
            return (x - self.x) ** 2 + (z - self.z) ** 2 < (self.hx + radius) ** 2
        dx = max(abs(x - self.x) - self.hx, 0.0)
        dz = max(abs(z - self.z) - self.hz, 0.0)
        return dx * dx + dz * dz < radius * radius


def village_obstacles():
    o = []
    def add(name, x, z, hx, hz):
        o.append(Obstacle(name, x, z, hx, hz))

    for _, h in houses_in_order():
        add('Casa', h['x'], h['z'] - 0.8, h['width'] / 2, 0.82)
    for x, y, z in LAMPS:
        add('Farol', x, z, 0.075, 0.075)
    for x, z, h in TREES:
        add('Árbol', x, z, h * 0.27, 0.44)
    for x, z in MARKERS:
        add('Estrella de aluminio', x, z, 0.55, 0.09)
    for x, z in CRATES:
        add('Cajas', x, z, 0.43, 0.43)
    add('Molino: poste y barrido de aspas', *WINDMILL_BOUNDS)
    add('Escultura de aluminio', *SCULPTURE, 0.86, 0.35)
    o.append(Obstacle('Fuente de la plaza', *PLAZA, FOUNTAIN_RADIUS + 0.04, FOUNTAIN_RADIUS + 0.04, True))
    for (x, z), _ in SIGNS:
        add('Poste del cartel', x, z, 0.075, 0.075)
    px, pz = PICNIC
    for x in px - 2.1, px + 2.1:
        for z in pz - 1.4, pz + 1.4:
            add('Poste del toldo', x, z, 0.075, 0.075)
    add('Mesa del toldo', px, pz, 1.3, 0.55)
    for x, z, height in FLOWERS:
        o.append(Obstacle('Flor', x, z, 0.95, 0.95, True))
    for z, size in ((-4, 0.65), (6.5, 0.46)):
        add('Barco plegado', 0.6 * sin(z * 0.31), z, 0.7 * size, 1.0 * size)
    for z in (1.4, 3.4):
        add('Baranda del puente', 0, z, 2.85, 0.04)
    from escenario.edificios.castle_layout import (VILLAGE_X, VILLAGE_Z, VILLAGE_CASTLE_SCALE as k, BRIDGE_START, BRIDGE_END)
    add('Castillo de carton', VILLAGE_X, VILLAGE_Z - 1.2 * k, 3.25 * k, 1.5 * k)
    for x in VILLAGE_X - 0.9, VILLAGE_X + 0.9:
        add('Baranda del castillo', x, (BRIDGE_START + BRIDGE_END) / 2, 0.025, (BRIDGE_END - BRIDGE_START) / 2)
    from escenario.edificios.paper_museum import footprint
    for name, x, z, hx, hz in footprint():
        add(name, x, z, hx, hz)
    import escenario.objetos.paper_park_props as paper_park_props
    o += paper_park_props.obstacles()
    import escenario.objetos.paper_village_props as paper_village_props
    for name, x, z, hx, hz, r in paper_village_props.obstacles():
        o.append(Obstacle(name, x, z, hx, hz, r))
    return o

VILLAGE_OBSTACLES = village_obstacles()

def water_obstacles():
    import escenario.naturaleza.paper_water as paper_water
    return [Obstacle(name, x, z, r, r, True) for name, x, z, r in paper_water.obstacles()]

def blocked(obstacles, x, z):
    return any((o.blocks(x, z) for o in obstacles))



@lru_cache(maxsize=512)
def movement_obstacle(obstacle):
    """Ajusta la huella caminable sin cambiar la distribución visual de los adornos."""
    if obstacle.name in {'Juncos del río', 'Barco plegado'}:
        return None
    limit = {'Piedra': .30, 'Piedra del río': .30, 'Maceta': .20,
             'Arbusto': .35, 'Arbusto del parque': .35}.get(obstacle.name)
    if limit is not None and max(obstacle.hx, obstacle.hz) <= limit:
        return None
    if obstacle.name == 'Flor':
        return Obstacle(obstacle.name, obstacle.x, obstacle.z, .22, .22, True)
    return obstacle


def movement_blocked(obstacles, x, z):
    return any(solid.blocks(x, z) for obstacle in obstacles
               if (solid := movement_obstacle(obstacle)) is not None)
