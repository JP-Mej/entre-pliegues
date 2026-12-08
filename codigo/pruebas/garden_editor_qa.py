"""Verificación de P1/P2 con eventos sobre la ventana OpenGL real."""
import numpy as np
import pygame
from geometria.garden_math import state_curve_points
from aplicacion.runtime_paths import output_directory


class GardenEditorQA:
    def __init__(self):self.moves={};self.original=None
    def update(self,frame,state,hud,steps,failures):
        editor=hud.garden_editor
        def post(kind,pos=None,**kwargs):
            if pos is not None:kwargs['pos']=tuple(round(v*hud.scale) for v in pos)
            pygame.event.post(pygame.event.Event(kind,**kwargs))
        if frame==10:self.original=state_curve_points(state).copy()
        for start,index,offset in ((20,1,(75,45)),(50,2,(-65,40)),(80,1,(25,-20))):
            if frame==start:
                p=editor.points.get(index)
                if p is None:failures.append('control_no_visible_'+str(index));continue
                q=p+offset;self.moves[start]=(p,q,state_curve_points(state).copy())
                post(pygame.MOUSEBUTTONDOWN,p,button=1)
            if start not in self.moves:continue
            p,q,before=self.moves[start]
            if frame==start+2:post(pygame.MOUSEMOTION,q,rel=offset,buttons=(1,0,0))
            if frame==start+4:
                if start==80:post(pygame.KEYDOWN,key=pygame.K_ESCAPE,mod=0)
                else:post(pygame.MOUSEBUTTONUP,q,button=1)
            if frame==start+7:
                now=state_curve_points(state)
                if start==80:
                    if not np.allclose(now,before):failures.append('garden_cancel')
                elif np.allclose(now[index],before[index]):failures.append('control_sin_cambio_'+str(index))
                if not np.array_equal(now[[0,3]],self.original[[0,3]]):failures.append('extremos_movidos')
                steps.append('punto_'+str(index)+('_cancelar' if start==80 else '_arrastre'))
        if frame==100:
            if editor.drag or editor.gesture_count!=2:failures.append('garden_gesture_count')
        if frame in (40,70,105):return output_directory()/'capturas'/f'curva_editable_{frame}.png'
