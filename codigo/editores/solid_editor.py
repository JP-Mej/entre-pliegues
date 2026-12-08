'Manipuladores proyectados, selección por rayo e historial del taller CSG.'
from math import pi,atan2,exp
import numpy as np
import pygame
from geometria.csg_geometry import (GEOMETRY_FIELDS,SOLID_DEFAULTS,EDIT_DEFAULTS,EXTENTS,
                          operand_matrix,workshop_root,sample_matrix,solid_parameter)
from geometria.math3d import rotate
from interfaz.ui_canvas import as_canvas

COLORS=[(228,83,77),(67,181,112),(76,139,240)]
def pixel(p):return tuple(round(float(x)) for x in p)

_fonts={};_labels={}


def label_image(label,color,size):
    # Conservar la caché: evita crear fuentes y superficies en cada cuadro.
    'Etiqueta de eje ya rasterizada; se reutiliza entre cuadros (también sirve para la firma del HUD).'
    key=label,color,size
    if key not in _labels:
        if size not in _fonts:_fonts[size]=pygame.font.SysFont('Segoe UI',size,bold=True)
        _labels[key]=_fonts[size].render(label,True,color,(25,34,35))
    return _labels[key]


def snapshot(state):
    return {k:getattr(state,k,SOLID_DEFAULTS[k]) for k in GEOMETRY_FIELDS}

def restore(state,values):
    for k,v in values.items():setattr(state,k,v)

def project(point,vp,size):
    p=vp@np.r_[point,1.]
    if p[3]<=0:return None
    q=p[:3]/p[3]
    if not -1<q[2]<1:return None
    return np.array([(q[0]+1)*size[0]/2,(1-q[1])*size[1]/2])

def screen_ray(pos,vp,size):
    inverse=np.linalg.inv(vp);x=2*pos[0]/size[0]-1;y=1-2*pos[1]/size[1]
    a=inverse@np.array([x,y,-1,1]);b=inverse@np.array([x,y,1,1]);a=a[:3]/a[3];b=b[:3]/b[3]
    return a,(b-a)/np.linalg.norm(b-a)

def plane_hit(pos,vp,size,point,normal):
    origin,direction=screen_ray(pos,vp,size)
    denominator=float(direction@normal)
    if abs(denominator)<1e-5:return None
    distance=float((point-origin)@normal)/denominator
    return origin+direction*distance if distance>=0 else None

def ray_primitive(origin,direction,matrix,kind):
    """Primer impacto exacto: caja, esfera o cilindro finito, tras invertir TRS."""
    inv=np.linalg.inv(matrix);o=(inv@np.r_[origin,1])[:3];d=(inv@np.r_[direction,0])[:3]
    low,high=0.,float('inf')
    def slab(axes,extents):
        nonlocal low,high
        for axis,extent in zip(axes,extents):
            if abs(d[axis])<1e-10:
                if abs(o[axis])>extent:return False
            else:
                a,b=sorted(((-extent-o[axis])/d[axis],(extent-o[axis])/d[axis]))
                low=max(low,a);high=min(high,b)
        return low<=high
    def radial(axes,radius):
        nonlocal low,high
        a=float(d[axes]@d[axes]);b=float(o[axes]@d[axes]);c=float(o[axes]@o[axes])-radius**2
        if a<1e-12:return c<=0
        disc=b*b-a*c
        if disc<0:return False
        root=np.sqrt(disc);low=max(low,(-b-root)/a);high=min(high,(-b+root)/a)
        return low<=high
    hit=slab([0,1,2],EXTENTS[0]) if kind==0 else radial([0,1,2],1.14) if kind==1 else radial([0,2],.9) and slab([1],[1.2])
    return low if hit and high>=0 else None

def distance_segment(p,a,b):
    v=b-a;t=np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-10),0,1)
    return float(np.linalg.norm(p-(a+t*v)))

class SolidEditor:
    def __init__(self):
        self.drag=None;self.handles=[];self.picks=[];self.known=None;self.undo_stack=[];self.redo_stack=[]
        self.vp=None;self.size=(1,1);self.last_scene=None;self.gesture_count=0

    def observe(self,state,busy=False):
        if state.scene!=self.last_scene:
            self.drag=None;self.handles=[];self.picks=[]
            state.solid_dragging=False;self.last_scene=state.scene
        if state.scene!='lights':return
        current=snapshot(state)
        if self.known is None:self.known=current
        elif current!=self.known and not busy:
            self.undo_stack.append(self.known);self.undo_stack=self.undo_stack[-60:]
            self.redo_stack=[];self.known=current

    def command(self,action,value,state,camera):
        if action=='solid_edit':
            state.solid_edit=not state.solid_edit;state.solid_dragging=False;self.drag=None
            if state.solid_edit:
                state.inspector=False;state.free=False;state.auto=False;state.side=False;state.solid_spin=False
                camera.editor_yaw=.35;camera.editor_pitch=.34;camera.editor_distance=8.5
                camera.editor_target=np.array([0.,2.35,.2])
        elif action=='solid_focus':
            camera.editor_target=(workshop_root(state)@operand_matrix(state,state.solid_selected))[:3,3].copy()
        elif action=='solid_select':state.solid_selected=value
        elif action=='solid_tool':state.solid_tool=value
        elif action=='solid_snap':state.solid_snap=not state.solid_snap
        elif action in ['solid_undo','solid_redo']:
            source=self.undo_stack if action=='solid_undo' else self.redo_stack
            dest=self.redo_stack if action=='solid_undo' else self.undo_stack
            if source:
                dest.append(snapshot(state));restore(state,source.pop());self.known=snapshot(state)
        elif action=='solid_restore':
            for tool in ['move','rotate','scale']:
                for key in self.fields(state,tool).values():setattr(state,key,SOLID_DEFAULTS[key])
            if state.solid_selected=='b':state.solid_scale=SOLID_DEFAULTS['solid_scale']
        else:return False
        return True

    def fields(self,state,tool=None):
        a=state.solid_selected=='a';tool=tool or state.solid_tool
        if tool=='move':return {i:('solid_a' if a else 'solid_')+axis for i,axis in enumerate('xyz')}
        if tool=='rotate':return {i:('solid_ar'+axis if a else 'solid_angle' if i==0 else 'solid_r'+axis) for i,axis in enumerate('xyz')}
        return {i:('solid_as' if a else 'solid_s')+axis for i,axis in enumerate('xyz')}

    def layout(self,state,view,projection,size):
        self.handles=[];self.picks=[];self.size=size;self.vp=projection@view
        if not state.solid_edit:return
        root=workshop_root(state)
        for operand in 'ab':
            matrix=root@operand_matrix(state,operand)
            self.picks.append((operand,matrix,getattr(state,'solid_'+operand),True))
            # Las muestras del fondo también se pueden seleccionar.
            from geometria.math3d import translate,scale
            if state.solid_operands:
                m=sample_matrix(state,operand)
                self.picks.append((operand,m,getattr(state,'solid_'+operand),False))
        matrix=root@operand_matrix(state,state.solid_selected);pivot=matrix[:3,3];center=project(pivot,self.vp,size)
        if center is None:return
        axes=np.eye(3)
        if state.solid_tool=='scale':axes=(matrix[:3,:3]/np.linalg.norm(matrix[:3,:3],axis=0)).T
        elif state.solid_tool=='rotate':
            fields=self.fields(state);y=getattr(state,fields[1],0)*pi/180;z=getattr(state,fields[2],0)*pi/180
            axes=np.array([(rotate(z,'z')@rotate(y,'y'))[:3,0],rotate(z,'z')[:3,1],[0,0,1]])
        unit=max(np.linalg.norm(project(pivot+np.array([0,.1,0]),self.vp,size)-center)*10,1.)
        radius=np.clip(100/unit,.65,2.3)
        for axis,direction in enumerate(axes):
            if state.solid_tool=='rotate':
                helper=np.eye(3)[np.argmin(np.abs(direction))];u=np.cross(direction,helper);u/=np.linalg.norm(u);v=np.cross(direction,u)
                angles=np.linspace(0,2*pi,97);points=[project(pivot+radius*(np.cos(t)*u+np.sin(t)*v),self.vp,size) for t in angles]
                if any(p is None for p in points):continue
                points=np.array(points)
                if np.linalg.svd(points-points.mean(axis=0),compute_uv=False)[-1]<18:continue
                self.handles.append(dict(axis=axis,points=points,angles=angles,center=center,radius=radius,pivot=pivot.copy(),normal=direction,u=u,v=v))
            else:
                end=project(pivot+direction*radius,self.vp,size)
                if end is None or np.linalg.norm(end-center)<24:continue
                self.handles.append(dict(axis=axis,start=center,end=end,center=center,radius=radius,pivot=pivot.copy(),direction=direction))
        if state.solid_tool=='scale':self.handles.append(dict(axis=3,start=center+np.array([15,15]),end=center+np.array([52,52]),center=center,radius=radius))
        if state.solid_tool=='move':self.handles.append(dict(axis=3,start=center,end=center+np.array([12,-12]),center=center,radius=radius,pivot=pivot.copy(),plane=True))

    def draw(self,s,state,view,projection):
        s=as_canvas(s)
        self.layout(state,view,projection,s.get_size())
        if not state.solid_edit:return
        font_size=14 if s.k==1 else int(14*s.k+.5)
        # Guías simples del volumen, sin cubrir el corte con miles de aristas.
        for operand in 'ab':
            selected=state.solid_selected==operand;color=(240,167,57) if operand=='b' else (32,174,181)
            kind=getattr(state,'solid_'+operand);matrix=workshop_root(state)@operand_matrix(state,operand)
            for path in primitive_paths(kind):
                points=[project((matrix@np.r_[p,1])[:3],self.vp,self.size) for p in path]
                if any(p is None for p in points):continue
                pixels=[s.pixel(p) for p in points]
                s.lines((24,39,40,155),False,pixels,4 if selected else 2)
                s.lines((*color,245 if selected else 150),False,pixels,2 if selected else 1)
        for handle in self.handles:
            axis=handle['axis'];color=COLORS[axis] if axis<3 else (249,202,73)
            if handle.get('plane'):
                s.rect((25,34,35),(*s.pixel(handle['center']-9),18,18),border_radius=3)
                s.rect((250,228,157),(*s.pixel(handle['center']-6),12,12),border_radius=2)
                continue
            if 'points' in handle:
                points=handle['points'];path=points.tolist();s.lines((24,32,35),False,path,6);s.lines(color,False,path,3)
                p=points[int(len(points)*.12)];label='XYZ'[axis]
            else:
                a,b=handle['start'],handle['end'];s.line((24,32,35),s.pixel(a),s.pixel(b),7);s.line(color,s.pixel(a),s.pixel(b),3)
                if state.solid_tool=='scale':s.rect(color,(*s.pixel(b-6),12,12),border_radius=2)
                else:
                    d=(b-a)/np.linalg.norm(b-a);n=np.array([-d[1],d[0]])
                    s.polygon(color,[s.pixel(p) for p in [b+5*d,b-13*d+6*n,b-13*d-6*n]])
                p=b+np.array([9,-21]);label='XYZ'[axis] if axis<3 else 'Todo'
            s.blit(label_image(label,color,font_size),s.pixel(p))
        if self.handles:
            center=self.handles[0]['center'];s.circle((255,245,206),s.pixel(center),6,2)

    def hit_handle(self,pos):
        candidates=[]
        for handle in self.handles:
            if 'points' in handle:
                distance=min(distance_segment(pos,a,b) for a,b in zip(handle['points'][:-1],handle['points'][1:]))
            else:distance=distance_segment(pos,handle['start']+(.3 if handle['axis']<3 else 0)*(handle['end']-handle['start']),handle['end'])
            if handle.get('plane'):distance=float(np.linalg.norm(pos-handle['center']))
            if distance<15:candidates.append((distance,handle['axis'],handle))
        return min(candidates,key=lambda c:(c[0],-c[1]))[2] if candidates else None

    def handle_event(self,event,state,scale=1.):
        if state.scene!='lights' or not state.solid_edit:return False
        if event.type in [pygame.WINDOWFOCUSLOST,pygame.WINDOWLEAVE,pygame.WINDOWRESIZED]:
            if self.drag:self.cancel(state)
            return False
        if event.type==pygame.KEYDOWN:
            if event.key==pygame.K_ESCAPE:
                if self.drag:self.cancel(state)
                else:state.solid_edit=False
                return True
            if getattr(event,'mod',0) & pygame.KMOD_CTRL and event.key in [pygame.K_z,pygame.K_y]:
                if not self.drag:self.command('solid_redo' if event.key==pygame.K_y or event.mod & pygame.KMOD_SHIFT else 'solid_undo',None,state,None)
                return True
            if event.key!=pygame.K_F12:return True
        pos=np.array(getattr(event,'pos',(0,0)),float)/scale
        if event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
            h=self.hit_handle(pos)
            if h:
                self.drag=dict(handle=h,pos=pos,values=snapshot(state),fields=self.fields(state),tool=state.solid_tool,last_angle=None,angle=0.)
                d=self.drag;d['vp']=self.vp.copy();d['size']=self.size;d['changed']=False
                if d['tool']=='rotate':
                    p=plane_hit(pos,d['vp'],d['size'],h['pivot'],h['normal'])
                    if p is None:self.drag=None;return True
                    v=p-h['pivot'];d['last_angle']=atan2(v@h['v'],v@h['u'])
                elif d['tool']=='move':
                    # Un eje usa un plano que contiene ese eje y mira a la cámara.
                    if h.get('plane'):normal=np.array([0.,1.,0.])
                    else:
                        _,ray=screen_ray(pos,d['vp'],d['size']);normal=ray-h['direction']*(ray@h['direction']);normal/=np.linalg.norm(normal)
                    d['normal']=normal;d['grab']=plane_hit(pos,d['vp'],d['size'],h['pivot'],normal)
                state.solid_dragging=True;return True
            if self.vp is not None:
                origin,direction=screen_ray(pos,self.vp,self.size);hits=[]
                for operand,matrix,kind,direct in self.picks:
                    distance=ray_primitive(origin,direction,matrix,kind)
                    if distance is not None:hits.append((distance,operand,direct))
                if hits:
                    state.solid_selected=min(hits)[1]
                    if state.solid_tool=='move' and min(hits)[2]:
                        pivot=(workshop_root(state)@operand_matrix(state,state.solid_selected))[:3,3]
                        normal=np.array([0.,1.,0.]);grab=plane_hit(pos,self.vp,self.size,pivot,normal)
                        if grab is not None:
                            self.drag=dict(handle=dict(axis=3,pivot=pivot.copy(),plane=True),pos=pos,values=snapshot(state),fields=self.fields(state),tool='move',vp=self.vp.copy(),size=self.size,normal=normal,grab=grab,changed=False)
                            state.solid_dragging=True
            return True  # Un clic vacío nunca inicia una cámara oculta.
        if event.type==pygame.MOUSEMOTION and self.drag:
            d=self.drag;h=d['handle'];axis=h['axis'];values=d['values'];fields=d['fields'];delta=pos-d['pos'];snap=state.solid_snap
            modifiers=getattr(event,'mod',None)
            if modifiers is None:modifiers=pygame.key.get_mods() if pygame.display.get_init() else 0
            precision=.2 if modifiers & pygame.KMOD_SHIFT else 1.
            if np.linalg.norm(delta)<3 and not d.get('changed'):return True
            if d['tool']=='rotate':
                point=plane_hit(pos,d['vp'],d['size'],h['pivot'],h['normal'])
                if point is None:return True
                v=point-h['pivot'];angle=atan2(v@h['v'],v@h['u'])
                d['angle']+=((angle-d['last_angle']+pi)%(2*pi)-pi)*precision;d['last_angle']=angle
                value=values[fields[axis]]+d['angle']*180/pi
                if snap:value=round(value/15)*15
                solid_parameter(state,fields[axis],(value+180)%360-180)
            elif d['tool']=='move':
                point=plane_hit(pos,d['vp'],d['size'],h['pivot'],d['normal'])
                if point is None or d['grab'] is None:return True
                movement=d.get('movement',np.zeros(3))+(point-d.get('last_point',d['grab']))*precision/.85
                d['movement']=movement;d['last_point']=point
                for i in ([0,2] if h.get('plane') else [axis]):
                    value=values[fields[i]]+movement[i]
                    solid_parameter(state,fields[i],round(value/.1)*.1 if snap else value)
            else:
                direction=h['end']-h['start'];increment=pos-d.get('last_pos',d['pos'])
                amount=d.get('amount',0.)+float(np.dot(increment,direction)/np.dot(direction,direction))*precision
                d['amount']=amount;d['last_pos']=pos
                factor=exp(np.clip(amount,-2,2))
                for i in (range(3) if axis==3 else [axis]):
                    value=values[fields[i]]*factor
                    solid_parameter(state,fields[i],round(value/.1)*.1 if snap else value)
            d['changed']=snapshot(state)!=values
            return True
        if event.type==pygame.MOUSEBUTTONUP and event.button==1:
            if self.drag and self.drag.get('changed'):self.gesture_count+=1
            self.drag=None;state.solid_dragging=False;return True
        return False

    def cancel(self,state):
        restore(state,self.drag['values']);self.drag=None;state.solid_dragging=False

def primitive_paths(kind):
    if kind==0:
        corners=np.array([[x,y,z] for x in [-1.12,1.12] for y in [-1.12,1.12] for z in [-1.12,1.12]])
        return [[a,b] for i,a in enumerate(corners) for b in corners[i+1:] if np.count_nonzero(a!=b)==1]
    t=np.linspace(0,2*pi,65);c=np.cos(t);s=np.sin(t);zero=np.zeros_like(t)
    if kind==1:return [np.column_stack((c,s,zero))*1.14,np.column_stack((c,zero,s))*1.14,np.column_stack((zero,c,s))*1.14]
    return [np.column_stack((.9*c,zero+y,.9*s)) for y in [-1.2,1.2]]+[[[.9*np.cos(a),-1.2,.9*np.sin(a)],[.9*np.cos(a),1.2,.9*np.sin(a)]] for a in [0,pi/2,pi,pi*1.5]]
