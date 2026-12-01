"""Interior explorable y viajes de ida y vuelta, sin alterar el pueblo."""
from math import sin,cos,pi
import copy
import numpy as np
from planar import Mirror
from world import PaperWorld
from math3d import translate as T,rotate as R,scale as S
from room_settings import room_preset,CEILING_BOTTOM
from scene_catalog import HOUSES,HOUSE_BY_SCENE,INTERIORS,nearby_house
from garden_math import garden_reset
from csg_geometry import solid_reset
from solid_storage import construction
from collisions import PLAYER_RADIUS
from book_animation import BOOK_DURATION

DOOR=np.array([-7.,.13,-2.9],np.float32)
ROOM_MIRRORS=[
    Mirror('Espejo central',(0,3.1,-7.80),(0,0,1),(7.2,4.3)),
    Mirror('Espejo izquierdo',(-7.80,3.1,-1.4),(1,0,0),(5.8,4.3)),
    Mirror('Espejo derecho',(7.80,3.1,-1.4),(-1,0,0),(5.8,4.3)),
]

def interaction(scene,position,free=False,opening=1.):
    if free:return ''
    x,y,z=position
    if scene=='village':
        house=nearby_house(position,opening)
        if house:return 'Entrar: '+house.title
    elif abs(x)<1.3 and z>5.3 and y<.55:
        return 'Volver al pueblo'
    return ''

class MirrorRoom(PaperWorld):
    mirrors=ROOM_MIRRORS
    display_positions=((-3,-3),(3,-3),(0,.5))
    wall_color=(.075,.24,.27)
    accent_color=(.85,.58,.23)

    def material_stage(self):pass
    def structures(self,opening,t):pass

    def static_build(self):
        self._group='recinto'
        # Recinto cerrado: la cámara permanece por debajo del techo sólido.
        ivory=(.85,.79,.65);teal=self.wall_color;gold=self.accent_color
        self.box((0,CEILING_BOTTOM+.15,0),(16.5,.30,16.5),ivory,material=1,ceiling=True)
        for z in [-7.65,-3.8,0,3.8,7.65]:
            self.box((0,6.40,z),(16.1,.24,.18),(.56,.37,.21),material=6)
        for x in [-7.65,7.65]:self.box((x,6.40,0),(.18,.24,16.1),(.56,.37,.21),material=6)
        self.box((0,-.18,0),(16.5,.5,16.5),(.13,.22,.25),material=2)
        for i in range(-4,4):
            for j in range(-4,4):
                color=(.76,.72,.62) if (i+j)%2 else (.86,.83,.73)
                self.box((i*2+1,.075,j*2+1),(1.97,.045,1.97),color,material=7)
        for x in [-8.05,8.05]:
            self.box((x,3.3,0),(.22,6.6,16.2),teal,material=1)
        self.box((0,3.3,-8.05),(16.3,6.6,.22),teal,material=1)
        for x in [-4.85,4.85]:
            self.box((x,3.3,8.05),(6.5,6.6,.22),teal,material=1)
        self.box((0,5.55,8.05),(3.2,2.1,.22),teal,material=1)
        self.box((0,2.1,8.13),(3.0,4.1,.16),(.43,.23,.13),material=6)
        for x in [-1.65,1.65]:self.box((x,2.2,7.94),(.18,4.4,.22),gold,material=7)
        self.box((0,4.4,7.94),(3.5,.22,.22),gold,material=7)
        self.box((.95,2,7.87),(.12,.12,.15),gold,material=4)
        for side in [-1,1]:
            for z in [-7.7,3.2,7.6]:
                self.box((side*7.66,3.2,z),(.32,6.4,.32),ivory,material=2)
            self.box((side*7.88,.45,0),(.18,.3,16),gold,material=7)
            self.box((side*7.88,5.8,0),(.18,.12,16),gold,material=7)
        self.box((0,5.8,-7.88),(16,.12,.18),gold,material=7)
        for mirror in self.mirrors:
            self._group='marco '+mirror.name
            base=mirror.model
            for x in [-.525,.525]:
                self.box_matrix(base@T(x,0,-.025),(.045,1.12,.22),gold,material=7)
            for y in [-.55,.55]:
                self.box_matrix(base@T(0,y,-.025),(1.10,.045,.22),gold,material=7)
            self.box_matrix(base@T(0,0,-.06),(1,1,.08),(.10,.18,.21),material=2)
        for x,z in self.display_positions:
            self._group=f'exposición {x},{z}'
            self.box((x,.425,z),(1.65,.65,1.65),(.10,.24,.27),material=2)
            self.box((x,.76,z),(1.78,.10,1.78),gold,material=7)
        for x in [-5.6,5.6]:
            self._group=f'lámpara {x}'
            self.box((x,2.35,5),(.12,4.5,.12),gold,material=7)
        self._group='lámpara techo'
        self.box((0,5.75,-5),(.055,1.5,.055),gold,material=7)
        # Camino de salida legible desde toda la habitación.
        self._group='recinto'
        for z in [5.5,6.3,7.1]:self.box((0,.11,z),(.75,.025,.08),gold,material=7)

    def objects(self,t,opening,player,eye,walk,light_preset,state=None):
        self.items=list(self.static)
        self._group='exposición -3,-3'
        self.add('vase',T(-3,2,-3)@R(t*.28)@S(1.15),(.23,.64,.66),material=7,inspect=True)
        self._group='exposición 3,-3'
        self.add('star',T(3,2.15,-3)@R(t*.45)@S(1.10),(.96,.78,.31),material=4,inspect=True)
        self._group='exposición 0,0.5'
        self.add('sphere',T(0,1.95+sin(t*.9)*.10,.5)@R(t*.35)@S(.92),(.83,.31,.21),material=7,inspect=True)
        glow=min(state.point_power/4,2.) if state is not None else 2.
        for p in [(-5.6,4.6,5),(5.6,4.6,5),(0,5,-5)]:
            self._group=f'lámpara {p[0]}' if p[0] else 'lámpara techo'
            self.add('sphere',T(*p)@S(.28),(.96,.77,.39),emit=glow,cast=False)
        if state is not None:
            self._group='indicador foco'
            self.add('sphere',T(4*cos(state.lamp_angle),state.lamp_height,4*sin(state.lamp_angle))@S(.15),state.lamp_color,emit=min(state.lamp_power/10,3.),cast=False)
        self.character(player,eye,walk,t,state)
        return self.items

    def walkable(self,x,z):
        if not(-7.45<x<7.45 and -7.45<z<7.45):return False
        if any(m.blocks(x,z,PLAYER_RADIUS) for m in self.mirrors):return False
        if any(abs(x-cx)<.1+PLAYER_RADIUS and abs(z-5)<.1+PLAYER_RADIUS for cx in [-5.6,5.6]):return False
        return not any(abs(x-cx)<(1.7 if cx==3 else 1.5) and abs(z-cz)<(1.7 if cx==3 else 1.5) for cx,cz in self.display_positions)

    def ground(self,x,z):return .13

class SceneSession:
    """Cambio en el punto medio de un fundido; conserva estado exterior y cámara."""
    def __init__(self,village,solid_store=None):
        self.village=village;self.room=None;self.active=village
        self.saved=None;self.timer=0.;self.pending=False;self.events=[];self.rooms={};self.destination=None
        self.solid_store=solid_store
        self.solid_state=solid_store.load() if solid_store is not None else None
        self.serial=0;self.book_title=''

    def save_solids(self,state,busy=False):
        if state.scene!='lights' or busy:return
        values=construction(state)
        if values==self.solid_state:return
        self.solid_state=values
        if self.solid_store is None:
            state.solid_save_status='Conservado durante esta sesión'
        elif self.solid_store.save(values):
            state.solid_save_status='Construcción guardada automáticamente'
        else:
            state.solid_save_status='No se pudo guardar en disco; se conserva en esta sesión'

    def request(self,state,motion,camera):
        if self.timer or not interaction(state.scene,motion.position,state.free,getattr(self.active,'opening',1.)):return False
        self.destination=nearby_house(motion.position).scene if state.scene=='village' else 'village'
        self.timer=BOOK_DURATION;self.pending=True;self.serial+=1
        self.book_title=HOUSE_BY_SCENE[self.destination].title if self.destination!='village' else 'El pueblo de papel'
        motion.velocity[:]=0;camera.velocity[:]=0
        return True

    @property
    def fade(self):return max(0.,1.-abs(self.timer-BOOK_DURATION/2)/(BOOK_DURATION/2)) if self.timer else 0.

    @property
    def progress(self):return 1-self.timer/BOOK_DURATION

    def update(self,dt,state,motion,camera):
        before=self.timer;self.timer=max(0.,self.timer-dt)
        if self.pending and before>BOOK_DURATION/2 and self.timer<=BOOK_DURATION/2:
            self.pending=False
            if state.scene=='village':
                self.saved=(copy.deepcopy(state.__dict__),copy.deepcopy(motion.__dict__),copy.deepcopy(camera.__dict__))
                scene=self.destination
                if scene not in self.rooms:
                    if scene=='mirrors':self.rooms[scene]=MirrorRoom();self.room=self.rooms[scene]
                    else:
                        from interiors import LightingRoom,GardenRoom
                        self.rooms[scene]=LightingRoom() if scene=='lights' else GardenRoom()
                self.active=self.rooms[scene];state.scene=scene;state.side=False;state.free=False;state.auto=False
                state.inspector=False;state.help=False;state.scenarios=False
                state.sky=(.055,.10,.13);room_preset(state,0)
                state.lighting=True;state.shadows=True;state.wire=False;state.normals=False;state.flat=False;state.debug=0;state.shading=0
                if scene=='lights':
                    solid_reset(state);state.ambient=.38;state.point_power=7.;state.lamp_power=28.;state.lamp_angle=.65;state.lamp_height=5.6;state.room_preset=-1
                    if self.solid_state is not None:
                        for key,value in self.solid_state.items():setattr(state,key,value)
                    state.solid_save_status=('Construcción recuperada' if self.solid_state is not None else 'Guardado automático activo') if self.solid_store is not None else 'Conservado durante esta sesión'
                elif scene=='garden':
                    state.ambient=.48;state.point_power=6.;state.lamp_power=18.;state.room_preset=-1;garden_reset(state)
                state.sun_color=(1.,.87,.65);state.sun_angle=.8;state.sun_height=1.4;state.day_cycle=False
                camera.mode=0;camera.distance=5.3;camera.yaw=.65;camera.pitch=.48;camera.side_amount=0.
                motion.position=np.array([0.,.13,4.7],np.float32)
                camera.target=np.array([0.,2.7,-1.5],np.float32);camera.eye=np.array([0.,3.7,7.3],np.float32)
                self.events.append('enter_'+scene)
            else:
                self.save_solids(state)
                size=state.size
                for target,snapshot in zip((state,motion,camera),self.saved):
                    target.__dict__.clear();target.__dict__.update(copy.deepcopy(snapshot))
                state.size=size;state.interaction='';state.scenarios=False
                self.active=self.village;self.events.append('return_village')
            motion.velocity[:]=0;motion.jump_speed=0;motion.jump_height=0
            camera.velocity[:]=0

    def close(self):
        for room in self.rooms.values():room.close()
