"""Entre Pliegues: escenario original de recortes y estructuras desplegables."""
from math import sin,cos,pi,atan2
import numpy as np
import geometry as geo
import paper_geometry as pg
from renderer import Mesh
from math3d import translate as T,scale as S,rotate as R,bezier
from materials import COLORS
from planar import MIRRORS
from collisions import VILLAGE_OBSTACLES,Obstacle,blocked,TREES,LAMPS,MARKERS,CRATES
from landscape import HILL_X,HILL_Z,hill_rise,paper_base
from map_layout import FLOWERS,path_stones,reserved_access,river_banks

CREAM=(.97,.90,.71); EDGE=(.40,.26,.18); GRASS=(.65,.77,.38)
TEAL=(.12,.58,.57); CORAL=(.89,.30,.22); GOLD=(1.,.70,.22)

class PaperWorld:
    mirrors=MIRRORS
    def __init__(self):
        data={'cube':geo.cube(),'circle':pg.ellipse(),'leaf':pg.leaf(),'star':pg.star(),
              'triangle':pg.cutout([(-1,0),(1,0),(0,1.6)]),
              'panel':pg.cutout([(-.5,0),(.5,0),(.5,1),(-.5,1)]),
              'river':pg.river(),'petal':pg.petal(),'hill':pg.hill(),
              'wing':pg.cutout([(0,0),(1.8,.6),(1.1,-.4)]),
              'body':pg.cutout([(-.45,0),(.45,0),(.34,.9),(-.25,.9)]),
              'sphere':geo.sphere(48,32),'vase':geo.lathe(),
              'swatch':geo.surface(lambda u,v:((u-.5)*1.8,v*2.7,.22*sin(u*4*pi)+.12*cos(v*pi)),36,32),
              'canopy':geo.surface(lambda u,v:((u-.5)*4.2,2.9-.55*sin(pi*u)+.05*sin(v*4*pi),(v-.5)*2.8),32,20),
              'torus':geo.torus()}
        from paper_character import meshes as character_meshes
        data.update(character_meshes())
        self.meshes={k:Mesh(v) for k,v in data.items()};self.items=[]
        self._group='libro'
        self.colliders=[(-12,-3,1.9,2.6),(-7,-4,1.6,2.5),(-16,1,1.6,2.4)]
        self.obstacles=list(VILLAGE_OBSTACLES) if type(self) is PaperWorld else []
        self.static_build();self.material_stage();self.static=self.batch(self.items)
        self.items=[];self.structures(1.,0.)
        self.open_structures=self.batch(self.items)

    def add(self,name,m,color,**props):
        item=dict(mesh=self.meshes[name],model=m,color=color,rough=.95,material=1,group=self._group,book_part=getattr(self,'_building_book',False))
        item.update(props);self.items.append(item)
    def box(self,p,size,color,**props):self.add('cube',T(*p)@S(*size),color,**props)
    def panel(self,m,w,h,color,**props):self.add('panel',m@S(w,h,1),color,**props)
    def disk(self,m,x,y,color,**props):self.add('circle',m@S(x,y,1),color,**props)

    def batch(self,objects):
        groups={}
        for o in objects:
            key=tuple((k,str(o.get(k))) for k in ['color','rough','metal','emit','material','cast','inspect','lab','book_part','ceiling'])
            groups.setdefault(key,[]).append(o)
        result=[]
        for group in groups.values():
            data=pg.bake([((o['mesh'].vertices,o['mesh'].indices),o['model']) for o in group])
            mesh=Mesh(data);self.meshes['batch'+str(len(self.meshes))]=mesh
            result.append(dict(group[0],mesh=mesh,model=np.eye(4,dtype=np.float32)))
        return result

    def static_build(self):
        # Libro abierto: cubierta, capas de papel y línea central.
        from book_geometry import build_book
        build_book(self)
        # Islas de cartulina recortada.
        lawn=pg.cutout([(-18,-8),(-12,-9),(-4,-8),(-2,-3),(-3,6),(-9,9),(-18,7)])
        self.meshes['lawn']=Mesh(lawn)
        self.add('lawn',T(0,.035,0)@R(-pi/2,'x'),GRASS)
        self.add('lawn',T(1,.04,0)@R(pi,'y')@R(-pi/2,'x'),(.71,.80,.43))
        self.add('river',T(0,.045,0),(.22,.66,.76),material=3,rough=.23)
        self._group='senderos'
        # Senderos de pequeñas losas de papel.
        for x,z in path_stones():
            self.disk(T(x,.10,z)@R(-pi/2,'x')@R(.15*sin(x)),.65,.45,(.95,.81,.56))
        for x,z,yaw in river_banks():
            self.disk(T(x,.13,z)@R(yaw)@R(-pi/2,'x'),.23,.32,(.90,.82,.60))
        # Cordillera de pliegues: triángulos con caras que reciben distinta luz.
        for index,(x,h,c) in enumerate([(-16,5,(.29,.57,.53)),(-10,7,(.34,.64,.61)),(-3,5,(.49,.70,.57)),(5,7,(.36,.62,.62)),(13,6,(.27,.56,.58)),(18,4,(.47,.65,.53))]):
            self._group=f'montaña {x}'
            depth=-9.2-1.1*(index%2)
            self.add('triangle',T(x,.12,depth)@S(4,h/1.6,1),c)
            self.add('triangle',T(x,.12,depth+.04)@R(.42,'y')@S(2,h/1.6,1),tuple(v*.83 for v in c),inspect=True)
            self.add('triangle',T(x,h*.66,depth+.09)@S(1.25,h*.22/1.6,1),CREAM)
        # Arbustos y flores pequeñas de cartulina.
        rng=np.random.default_rng(42)
        for _ in range(28):
            x=float(rng.uniform(-18,18));z=float(rng.uniform(-6,8))
            if abs(x)<2.1 or (x<-5 and z<3):continue
            if x>16.6 and -6.4<z<5.5:continue
            if reserved_access(x,z):continue
            if blocked(self.obstacles,x,z):continue
            self._group=f'arbusto {x:.2f},{z:.2f}'
            root=T(x,paper_base(x,z,.3,.18),z)@R(float(rng.uniform(-.4,.4)))
            self.add('leaf',root@S(.24,.28,1),(.32,.59,.35))
            self.add('leaf',root@R(.5,'z')@S(.18,.2,1),(.47,.67,.37))
            self.obstacles.append(Obstacle('Arbusto',x,z,.16,.06))
        # Faroles: fuentes reales coincidentes con sus núcleos luminosos.
        for x,y,z in LAMPS:
            self._group=f'farol {x},{z}'
            base=paper_base(x,z,.06,.06)
            from lantern import parts
            for name,model,color,props in parts(x,y,z,base):
                self.add(name,model,color,**props)
        # Lomas y papel enrollado junto al jardín.
        self._group='loma'
        self.add('hill',T(HILL_X,.08,HILL_Z),(.52,.72,.39),inspect=True)
        for x,z in MARKERS:
            self._group=f'estrella {x},{z}'
            self.box((x,.45,z),(.25,.9,.15),EDGE,material=6)
            self.add('star',T(x,1.3,z+.1)@S(.5),(.94,.94,.98),material=4)
        self.craft_details()
        self.reflective_landmarks()

    def reflective_landmarks(self):
        # Marco de madera dorada: la superficie reflectante la dibuja Renderer.
        x,y,z=MIRRORS[0].center
        self._group='espejo plaza'
        for side in [-1,1]:
            self.box((x+side*2.78,2.45,z-.02),(.27,4.75,.28),(.66,.43,.20),material=6)
            self.box((x+side*2.62,2.45,z+.04),(.055,4.3,.05),GOLD,material=4)
        self.box((x,4.67,z-.02),(5.85,.25,.30),(.66,.43,.20),material=6)
        self.box((x,.27,z-.02),(5.85,.20,.35),(.66,.43,.20),material=6)
        self.add('triangle',T(x,4.78,z-.05)@S(1.1,.65,1),TEAL)
        self.add('star',T(x,5.16,z+.04)@S(.27),GOLD,material=4)
        # Estanque de papel espejado, delimitado por piedras de cartón.
        px,py,pz=MIRRORS[1].center
        self._group='estanque'
        self.box((px,.15,pz),(4.1,.20,3.0),(.18,.32,.33),material=3)
        for xx in np.linspace(px-2.1,px+2.1,10):
            for zz in [pz-1.55,pz+1.55]:self.disk(T(xx,.29,zz)@R(-pi/2,'x'),.27,.21,CREAM,material=2)
        for zz in np.linspace(pz-1.3,pz+1.3,6):
            for xx in [px-2.12,px+2.12]:self.disk(T(xx,.29,zz)@R(-pi/2,'x'),.27,.21,CREAM,material=2)
        # Escultura de aluminio en el paseo, fuera del taller.
        self._group='escultura plaza'
        self.box((-4.4,.3,1),(1.2,.6,1.1),EDGE,material=6)
        self.add('star',T(-4.4,1.35,1)@R(.22,'y')@S(.7),(.95,.96,.98),material=4,inspect=True)

    def craft_details(self):
        """Los mismos mapas del taller se usan en objetos de la maqueta."""
        self._group='toldo'
        self.add('canopy',T(12,.12,6),(.25,.57,.65),material=5,inspect=True)
        for x in [9.9,14.1]:
            for z in [4.6,7.4]:self.box((x,1.5,z),(.13,3,.13),(.62,.36,.17),material=6)
        self.box((12,.65,6),(2.6,.12,1.1),(.68,.43,.22),material=6)
        for x in [11,13]:
            for z in [5.7,6.3]:self.box((x,.31,z),(.12,.62,.12),EDGE,material=6)
        for x,z,c in [(-16,4.2,(.69,.48,.27)),(-15,4.5,(.74,.52,.30)),(-15.7,4.4,(.64,.41,.22))]:
            self._group='cajas'  # Apilamiento intencional de una misma composición.
            self.box((x,.42,z),(.8,.8,.8),c,material=2)
            self.box((x,.84,z),(.85,.04,.85),(.79,.59,.36),material=2)
        self._group='guirnalda'
        self.box((0,2.35,3.55),(6,.035,.035),CREAM)
        for i in range(9):
            self.add('triangle',T(-2.7+i*.65,2.3,3.56)@R(pi,'z')@S(.24,.27,1),[CORAL,TEAL,GOLD][i%3],material=5)
        # Barcos plegados: las caras de aluminio tienen normales diferentes.
        for z,size in [(-4,.65),(6.5,.46)]:
            self._group=f'barco {z}'
            x=.6*sin(z*.31);root=T(x,.22,z)@R(.28)
            for side in [-1,1]:
                self.add('triangle',root@R(side*.7,'x')@R(-pi/2,'z')@S(.45*size,1.6*size,1),(.87,.92,.97),material=4,inspect=True)
            self.box_matrix(root@T(0,.48*size,0),(.045,1.2*size,.045),EDGE,material=6)
            self.add('triangle',root@T(.27*size,.4*size,.03)@S(.30*size,.62*size,1),CREAM,material=5)

    def material_stage(self):
        # Una segunda página del libro funciona como taller de materiales.
        self._group='suelo taller'
        self.box((26,.08,-.5),(18,.16,11),(.19,.25,.30),material=7)
        self._group='taller fondo'
        self.box((26,2.182,-4.8),(18,4.04,.16),(.12,.19,.25),material=2)
        self.box((26,4.3,-4.8),(18,.18,.25),GOLD,material=4)
        for x in [17.2,34.8]:self.box((x,2.282,-4.5),(.12,4.24,.16),GOLD,material=4)
        for i,layer in enumerate([1,2,3,4,5,6,7]):
            self._group=f'muestrario {i}'
            x=18.8+i*2.4
            self.box((x,.387,-.1),(2,.45,3.),(.29,.36,.39),material=2)
            self.add('swatch',T(x,.637,-1),COLORS[layer],material=layer,inspect=True)
            self.add('sphere',T(x,1.142,.8)@S(.53),COLORS[layer],material=layer,inspect=True)
        # Pasarela de acceso y recortes de aluminio integrados al paisaje.
        self._group='senderos'
        # Entrada perpendicular al taller: se evita la hilera festoneada del borde.
        for z in (5.8,6.8,7.8):self.disk(T(26,.10,z)@R(-pi/2,'x'),.65,.38,CREAM)
        for x in [20,32]:
            self._group='taller fondo'
            self.add('star',T(x,2.2,-4.5)@S(.7),(.95,.95,.98),material=4)

    def house(self,x,z,w,h,color,opening,t):
        self._group=f'casa {x}'
        root=T(x,.12,z)@R(-(1-opening)*pi*.49,'x')
        # Fachada y paredes articuladas: pivotes en las aristas verticales.
        self.panel(root,w,h,color,inspect=True)
        for side in [-1,1]:
            side_m=root@T(side*w/2,0,0)@R(side*opening*pi/2)
            self.panel(side_m@T(side*.8,0,0),1.6,h,tuple(c*.84 for c in color))
        self.add('triangle',root@T(0,h,0)@S(w/2,h*.45/1.6,1),CORAL)
        # Dos superficies inclinadas forman un tejado real.
        roof_h=h*.45
        for side in [-1,1]:
            slope=atan2(roof_h,w/2)
            roof=root@T(side*w/4,h+roof_h/2,-.72)@R(-side*slope,'z')
            self.box_matrix(roof,(w*.63,.09,1.8),(.91,.93,.96) if x==-7 else (.73,.24,.20),material=4 if x==-7 else 7)
        door=root@T(0,.02,.055)
        self.panel(door,.72,h*.53,EDGE)
        self.panel(door@T(0,.07,.035),.53,h*.47,(.54,.34,.22))
        self.disk(door@T(.17,h*.25,.08),.045,.045,GOLD)
        for side in [-1,1]:
            win=root@T(side*w*.29,h*.55,.07)
            self.panel(win,.74,.86,CREAM)
            self.panel(win@T(0,.09,.035),.58,.66,(.24,.56,.63),emit=.08,material=3)
            self.box_matrix(win@T(0,.42,.08),(.055,.72,.025),CREAM)
            self.box_matrix(win@T(0,.42,.08),(.62,.045,.025),CREAM)
        # Alero y escalón con grosor visible.
        self.box_matrix(root@T(0,.07,.35),(1.1,.14,.6),CREAM)

    def box_matrix(self,m,size,color,**kw):self.add('cube',m@S(*size),color,**kw)

    def tree(self,x,z,h,t,opening):
        self._group=f'árbol {x},{z}'
        root=T(x,paper_base(x,z,.16,.05),z)@R((1-opening)*1.4,'x')
        self.panel(root,.32,h*.7,EDGE)
        colors=[(.89,.47,.24),(.94,.64,.28),(.77,.32,.23)] if x>0 else [(.25,.57,.39),(.43,.67,.35),(.60,.72,.35)]
        for i in range(3):
            m=root@T(0,h*.32,0)@R((i-1)*.7+.06*sin(t+x),'y')@R((i-1)*.16,'z')
            self.add('leaf',m@S(h*.43,h*.49,1),colors[i],inspect=True)

    def objects(self,t,opening,player,eye,walk,light_preset,state=None):
        self.opening=opening
        self.items=list(self.static)
        if opening>.998:self.items.extend(self.open_structures)
        else:self.structures(opening,t)
        for x,z,h in TREES:self.tree(x,z,h,t,opening)
        # Flores curvas: geometría paramétrica + movimiento de pétalos.
        for x,z,height in FLOWERS:
            self._group=f'flor {x},{z}'
            self.panel(T(x,.08,z),.13,height,(.27,.53,.28))
            root=T(x,height,z)@R(.08*sin(t*.7),'z')
            for i in range(7):
                m=root@R(i*2*pi/7)@R(-(1-opening)*1.3,'x')@S(.55)
                self.add('petal',m,(.91,.39+.035*i,.52),inspect=True)
            self.disk(root@R(-pi/2,'x')@T(0,0,.15),.4,.4,GOLD)
        # Mariposas: dos alas articuladas y trayectoria de Bézier.
        for i in range(3):
            self._group=f'mariposa {i}'
            u=(t*.045+i*.33)%1
            height=4.6+i*1.05  # Circuitos separados también al cruzarse en pantalla.
            pos=bezier([(6.2,height,1.5),(8,height,-.5),(15,height,6),(6.2,height,1.5)],u)
            root=T(*pos)@R(t*.3+i)
            self.disk(root,.07,.35,EDGE)
            for side in [-1,1]:
                self.add('wing',root@R(side*(.7+.55*sin(t*6+i)),'y')@S(side*.45,.6,1),[GOLD,CORAL,TEAL][i])
        self.character(player,eye,walk,t,state)
        # Molino de papel aluminio: las aspas cambian de orientación y reflejo.
        self._group='molino'
        from windmill import parts
        for name,model,color,props in parts(t):
            self.add(name,model,color,**props)
        # Las aspas tienen separación real del poste, no solo una colisión 2D.
        # Un eje y un botón volumétrico conectan el rotor con su soporte.
        # Ver windmill.py y test_windmill.py para la comprobación de giro completo.
        if state is not None:
            self._group='pieza taller'
            # Pieza central modificable, iluminada por un foco con su propio mapa de sombras.
            shapes=['vase','sphere','swatch','star']
            m=R(t*.22 if state.rotate_sample else 0)
            if state.sample_shape==0:m=m@S(1.35)
            elif state.sample_shape==1:m=m@S(1.1)
            elif state.sample_shape==2:m=np.eye(4,dtype=np.float32)
            points=self.meshes[shapes[state.sample_shape]].vertices[:,:3]@m[:3,:3].T
            m=T(26,.662-float(points[:,1].min()),3.3)@m
            self.add(shapes[state.sample_shape],m,state.sample_color,material=state.sample_material,lab=True,inspect=True)
            self.box((26,.412,3.3),(3.3,.5,2.5),(.18,.23,.28),material=2)
            lamp=(26+6*cos(state.lamp_angle),7.,4+6*sin(state.lamp_angle))
            self._group='foco taller'
            self.add('sphere',T(*lamp)@S(.22),state.lamp_color,emit=3 if state.lamp_power else 0,cast=False)
        return self.items

    def structures(self,opening,t):
        """Elementos que se pueden agrupar cuando termina su despliegue."""
        for x,z,w,h,c in [(-12,-3,3.3,3.2,(.96,.74,.34)),(-7,-4,2.7,2.7,(.38,.70,.72)),(-16,1,2.6,2.6,(.91,.51,.39))]:
            self.house(x,z,w,h,c,opening,t)
        # Puente de paneles: cada tablero gira alrededor de su arista.
        self._group='puente'
        for i in range(7):
            x=-2.4+i*.8;y=.18+.45*sin(pi*i/6)
            self.add('cube',T(x,y,2.4)@R((1-opening)*(-1 if i%2 else 1)*1.2,'z')@S(.84,.12,2.0),(.80,.49,.27),material=6)
            for side in [-1,1]:
                self.box((x,y+.4,2.4+side),(.055,.8,.055),CREAM)
                self.box((x,y+.8,2.4+side),(.85,.05,.055),CREAM)
    def character(self,p,eye,walk,t,state=None):
        from paper_character import draw
        self._group='personaje'
        draw(self,p,eye,walk,t,state)

    def ground(self,x,z):
        if x>17.1 and -6<z<5.1:return .24
        if getattr(self,'opening',1)>.8 and abs(x)<2.8 and abs(z-2.4)<.95:return .20+.44*cos(x/2.8*pi/2)
        return .13+hill_rise(x,z)

    def walkable(self,x,z):
        if not(-18.5<x<34.5 and -7<z<9.7):return False
        if any(m.blocks(x,z) for m in self.mirrors):return False
        return not blocked(getattr(self,'obstacles',VILLAGE_OBSTACLES),x,z)

    def close(self):
        for mesh in self.meshes.values():mesh.close()

def tour(t):
    shots=[([(40,26,39),(16,18,27),(-18,10,18),(-13,7,11)],(8,1,0)),
           ([(-13,7,11),(-5,7,15),(9,7,15),(17,7,12)],(-10,1.6,0)),
           ([(17,7,12),(20,7,14),(24,7,15),(26,7,15)],(11,1.6,2)),
           ([(26,7,15),(36,13,23),(45,24,34),(40,26,39)],(26,1.7,0))]
    shot=int(t//18)%4;u=(t%18)/18;s=u*u*(3-2*u)
    points,goal=shots[shot];following=shots[(shot+1)%4][1]
    return bezier(points,u),(1-s)*np.array(goal,np.float32)+s*np.array(following,np.float32)
