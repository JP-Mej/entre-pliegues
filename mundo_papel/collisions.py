"""Huellas sólidas en XZ y margen del personaje, independientes de OpenGL.

Las aspas y esculturas usan la envolvente de su animación para evitar que
la geometría alcance al personaje incluso cuando este está quieto.
"""
from dataclasses import dataclass
from math import sin
from windmill import BOUNDS as WINDMILL_BOUNDS
from map_layout import FLOWERS

PLAYER_RADIUS=.56
TREES=((-18,5,3.8),(-5,-6.8,3.),(9.3,-3.3,3.8),(15,-4,4.6),(16.4,6.1,3.5),(6,6,2.8))
LAMPS=((-10,3.5,2),(3.6,3.5,3.5),(12,3.8,-2))
MARKERS=((6,-6),(16,4),(-18,-3))
CRATES=((-16,4.2),(-15,4.5),(-15.7,4.4))

@dataclass(frozen=True)
class Obstacle:
    name:str
    x:float
    z:float
    hx:float
    hz:float
    round:bool=False

    def blocks(self,x,z,radius=PLAYER_RADIUS):
        if self.round:return (x-self.x)**2+(z-self.z)**2<(self.hx+radius)**2
        # Disco contra rectángulo: esquinas redondeadas, sin cajas infladas.
        dx=max(abs(x-self.x)-self.hx,0.)
        dz=max(abs(z-self.z)-self.hz,0.)
        return dx*dx+dz*dz < radius*radius

def village_obstacles():
    o=[]
    def add(name,x,z,hx,hz):o.append(Obstacle(name,x,z,hx,hz))
    for x,z,w in [(-12,-3,3.3),(-7,-4,2.7),(-16,1,2.6)]:
        add('Casa',x,z-.8,w/2,.82)
    for x,y,z in LAMPS:add('Farol',x,z,.075,.075)
    for x,z,h in TREES:
        # La copa de cartulina comienza a la altura de la cabeza.
        add('Árbol',x,z,h*.27,.44)
    for x,z in MARKERS:add('Estrella de aluminio',x,z,.55,.09)
    for x,z in CRATES:add('Cajas',x,z,.43,.43)
    add('Molino: poste y barrido de aspas',*WINDMILL_BOUNDS)
    add('Escultura de la plaza',-4.4,1,.86,.35)
    add('Espejo y marco',-1.8,-5.55,2.95,.19)
    add('Estanque y borde',5.8,-3.5,2.4,1.78)
    for x in (9.9,14.1):
        for z in (4.6,7.4):add('Poste del toldo',x,z,.075,.075)
    add('Mesa del toldo',12,6,1.3,.55)
    for x,z,height in FLOWERS:o.append(Obstacle('Flor',x,z,.95,.95,True))
    for z,size in [(-4,.65),(6.5,.46)]:add('Barco plegado',.6*sin(z*.31),z,.7*size,1.*size)
    for z in (1.4,3.4):add('Baranda del puente',0,z,2.85,.04)
    for i in range(7):
        x=18.8+i*2.4
        add('Peana y muestras de material',x,-.1,1.,1.5)
    add('Pieza central y pedestal',26,3.3,1.65,1.25)
    add('Fondo del taller',26,-4.8,9.,.12)
    for x in (17.2,34.8):add('Marco del taller',x,-4.5,.07,.09)
    return o

VILLAGE_OBSTACLES=village_obstacles()

def blocked(obstacles,x,z):
    return any(o.blocks(x,z) for o in obstacles)
