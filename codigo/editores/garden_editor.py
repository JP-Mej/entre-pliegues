'Arrastre de P1/P2 sobre el plano de la pantalla; extremos bloqueados.'
import numpy as np
import pygame
from geometria.garden_math import state_curve_points,set_control
from editores.solid_editor import project,plane_hit
from interfaz.ui_canvas import as_canvas


class GardenEditor:
    def __init__(self):
        self.drag=None;self.points={};self.vp=None;self.size=(1,1)
        self.view=None;self.projection=None;self.gesture_count=0

    def layout(self,state,view,projection,size):
        self.points={};self.size=size
        if state.scene!='garden' or not state.garden_guides or state.options or state.help:
            if self.drag:self.cancel(state)
            return
        if not self.drag:
            self.view=view.copy();self.projection=projection.copy();self.vp=projection@view
        self.points={i:project(p,self.vp,size) for i,p in enumerate(state_curve_points(state))}

    def cancel(self,state):
        if self.drag:
            setattr(state,'garden_p'+str(self.drag['index']),self.drag['before'])
        self.drag=None

    def handle_event(self,event,state,scale=1.):
        if state.scene!='garden':
            self.cancel(state);return False
        if self.drag:
            if event.type in (pygame.WINDOWFOCUSLOST,pygame.WINDOWRESIZED) or event.type==pygame.KEYDOWN and event.key==pygame.K_ESCAPE:
                self.cancel(state);return True
            if event.type==pygame.MOUSEBUTTONUP and event.button==1:
                self.drag=None;self.gesture_count+=1;return True
            if event.type==pygame.MOUSEMOTION:
                hit=plane_hit(np.asarray(event.pos)/scale,self.vp,self.size,self.drag['start'],self.drag['normal'])
                if hit is not None:
                    # Acumular incrementos permite alternar precisión sin saltos.
                    precision=.2 if pygame.key.get_mods()&pygame.KMOD_SHIFT else 1.
                    now=state_curve_points(state)[self.drag['index']]
                    set_control(state,self.drag['index'],now+(hit-self.drag['last'])*precision)
                    self.drag['last']=hit
                return True
            if event.type in (pygame.MOUSEBUTTONDOWN,pygame.MOUSEWHEEL):return True
        if not state.garden_guides or state.options or state.help or self.vp is None:return False
        if event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
            pos=np.asarray(event.pos)/scale
            visible=[(float(np.linalg.norm(pos-p)),i) for i,p in self.points.items() if p is not None]
            if not visible:return False
            distance,index=min(visible)
            if distance>18:return False
            if index in (0,3):return True
            state.garden_selected=index
            start=state_curve_points(state)[index].astype(float)
            normal=np.linalg.inv(self.view)[:3,2]
            hit=plane_hit(pos,self.vp,self.size,start,normal)
            if hit is None:return True
            self.drag=dict(index=index,start=start,normal=normal,last=hit,
                           before=getattr(state,'garden_p'+str(index),None))
            return True
        return False

    def draw(self,surface,state,view,projection):
        surface=as_canvas(surface)
        self.layout(state,view,projection,surface.get_size())
        for index,pos in self.points.items():
            if pos is None or index not in (1,2):continue
            center=surface.pixel(pos)
            surface.circle((251,245,223),center,14,2)
            if index==state.garden_selected:
                surface.circle((28,120,123),center,18,2)
