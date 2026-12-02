"""Protagonista original: recortes de cartulina, anverso/reverso y articulación."""
from math import sin,cos,pi,atan2,exp
import numpy as np
from paper_geometry import cutout
from math3d import translate as T,rotate as R,scale as S

PAPER=(.98,.93,.79);INK=(.13,.16,.18);SKIN=(.96,.73,.47)
COAT=(.08,.44,.46);BACK=(.08,.36,.38);SCARF=(.86,.24,.18)


def ellipse(rx,ry,n=40):return [(rx*cos(i*2*pi/n),ry*sin(i*2*pi/n)) for i in range(n)]


def meshes():
    contours={
        'coat':[(-.31,0),(.31,0),(.26,.58),(.14,.68),(-.14,.68),(-.26,.58)],
        'head':ellipse(.40,.39),
        'hat':[(-.34,0),(.34,0),(.30,.53),(.24,.57),(-.24,.57),(-.30,.53)],
        'brim':ellipse(.54,.085),
        'arm':[(-.075,0),(.075,0),(.10,-.30),(.065,-.34),(-.065,-.34),(-.10,-.30)],
        'leg':[(-.075,0),(.075,0),(.085,-.30),(-.085,-.30)],
        'shoe':ellipse(.205,.11),
        'hand':ellipse(.105,.14),
    }
    result={}
    for name,contour in contours.items():
        vertices,indices=cutout(contour,.038)
        result['char_'+name]=(vertices,indices)
        for side,label in ((1,'front'),(-1,'back')):
            faces=indices.reshape(-1,3)
            keep=np.all(vertices[faces,5]*side>.9,axis=1)
            data=vertices.copy();data[:,:2]*=.92;data[:,2]+=side*.002
            result['char_'+name+'_'+label]=(data,faces[keep].ravel())
    return result


def advance(state,dt,velocity,position,eye,distance):
    v=np.asarray(velocity,float).copy();v[1]=0;speed=float(np.linalg.norm(v))
    to_eye=np.asarray(eye,float)-position;to_eye[1]=0;to_eye/=max(np.linalg.norm(to_eye),1e-9)
    front=getattr(state,'character_front',True);side=getattr(state,'character_side',1)
    flip=max(0.,getattr(state,'character_flip',0.)-dt)
    if speed>.15:
        depth=float(v@to_eye)
        if abs(depth)>.4*speed:front=depth>0
        horizontal=float(v@np.array([to_eye[2],0,-to_eye[0]]))
        if abs(horizontal)>.45*speed:
            target=1 if horizontal>0 else -1
            if target!=side:flip=.24;side=target
    target=0. if front else pi;turn=getattr(state,'character_turn',0.)
    delta=(target-turn+pi)%(2*pi)-pi
    state.character_turn=turn+delta*(1-exp(-18*dt))
    state.character_front=front;state.character_side=side;state.character_flip=flip
    state.character_phase=float(distance)*2*pi/1.35


def draw(world,p,eye,walk,t,state=None):
    phase=getattr(state,'character_phase',t*12)
    turn=getattr(state,'character_turn',0.)
    flip=getattr(state,'character_flip',0.)
    if flip:turn+=.49*pi*sin(pi*(1-flip/.24))
    yaw=atan2(eye[0]-p[0],eye[2]-p[2])+turn
    root=T(*p)@R(yaw)@T(0,-.06+.025*abs(sin(phase))*walk,0)@R(.035*sin(phase)*walk,'z')
    def part(name,model,front,back=None):
        world.add('char_'+name,model,PAPER,material=1)
        world.add('char_'+name+'_front',model,front,material=1)
        world.add('char_'+name+'_back',model,back if back is not None else front,material=1)
    def mark(model,size,color):world.box_matrix(model,size,color,material=1)
    # Pantalones, botas y brazos giran desde sus uniones de papel.
    for side in (-1,1):
        leg=root@T(side*.16,.50,0)@R(side*.32*sin(phase)*walk,'z')
        part('leg',leg,(.62,.43,.25))
        part('shoe',leg@T(side*.025,-.38,.015),INK,(.19,.19,.17))
        arm=root@T(side*.29,1.04,-.015)@R(-side*.23*sin(phase)*walk,'z')
        part('arm',arm,COAT,BACK)
        part('hand',arm@T(side*.025,-.37,0),PAPER)
    part('coat',root@T(0,.42,.018),COAT,BACK)
    part('head',root@T(0,1.47,.015),SKIN,(.30,.20,.14))
    # Cara impresa; detrás hay pelo, orejas y detalles de la nuca.
    for side in (-1,1):
        world.disk(root@T(side*.13,1.49,.044),.027,.046,INK,material=1)
        world.disk(root@T(side*.245,1.38,.043),.052,.024,(.91,.48,.34),material=1)
        world.disk(root@T(side*.335,1.42,-.045),.040,.065,SKIN,material=1)
    for x in (-.17,0,.17):
        mark(root@T(x,1.51,-.014)@R(-.17,'z'),(.015,.25,.008),(.43,.29,.19))
    mark(root@T(0,1.33,.045),(.13,.015,.008),INK)
    world.add('triangle',root@T(.025,1.41,.045)@R(-pi/2,'z')@S(.025,.035,.15),(.80,.44,.24),material=1)
    # Costura de la espalda y pequeños pliegues del abrigo.
    mark(root@T(0,.72,-.008),(.014,.38,.012),(.37,.62,.57))
    for side in (-1,1):
        mark(root@T(side*.15,.56,-.010)@R(-side*.18,'z'),(.012,.14,.012),(.30,.53,.47))
    for y in (.67,.84):world.disk(root@T(0,y,.047),.025,.025,(.95,.73,.29),material=1)
    # Bufanda con cuello en ambas caras y nudo posterior.
    mark(root@T(0,1.105,0),(.59,.13,.095),SCARF)
    world.add('triangle',root@T(-.26,1.09,.055)@R(-1.9-.08*sin(phase)*walk,'z')@S(.10,.23,.8),SCARF,material=1)
    world.disk(root@T(.17,1.07,-.062),.085,.065,(.72,.18,.15),material=1)
    mark(root@T(.20,.96,-.067)@R(-.22,'z'),(.09,.20,.018),SCARF)
    # Sombrero de copa recortado: corona alta, ala y banda de color.
    hat=root@T(0,1.79,.02)@R(-.025*sin(phase)*walk,'z')
    part('hat',hat,INK,(.16,.18,.19))
    part('brim',hat@T(0,.01,.012),INK)
    mark(hat@T(0,.105,0),(.62,.11,.09),SCARF)
    mark(hat@T(-.22,.36,.045)@R(.07,'z'),(.027,.21,.008),(.36,.39,.38))
    mark(hat@T(.22,.36,-.045)@R(-.07,'z'),(.018,.20,.008),(.29,.32,.31))
