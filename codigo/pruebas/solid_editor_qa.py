"""Recorrido reproducible de eventos de mouse por el editor OpenGL real."""
from pathlib import Path
import numpy as np
import pygame
from aplicacion.runtime_paths import output_directory
from geometria.csg_geometry import workshop_root,operand_matrix
from editores.solid_editor import project

class EditorQA:
    def __init__(self):self.moves={};self.expected={};self.cancel_before=None
    def update(self,frame,state,hud,steps,failures):
        editor=hud.solid_editor
        def post(kind,pos=None,**kw):
            if pos is not None:kw['pos']=tuple(round(v*hud.scale) for v in pos)
            pygame.event.post(pygame.event.Event(kind,**kw))
        clicks={30:'quick_cycle',55:'edit_select_a',88:'edit_select_b',125:'edit_tool_rotate',160:'edit_tool_scale',220:'edit_tool_move',250:'edit_undo',260:'edit_redo'}
        if frame in clicks:
            id=clicks[frame];c=next((c for c in hud.controls if c['id']==id),None)
            if c:
                for kind in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:post(kind,c['hit'].center,button=1)
                steps.append(id)
            else:failures.append(id)
        for start,axis in [(65,0),(100,1),(135,2),(170,3),(195,0),(230,0)]:
            if frame==start:
                h=next((h for h in editor.handles if h['axis']==axis),None)
                if not h:failures.append('gizmo_'+str(start));continue
                if 'points' in h:
                    choices=[i for i,p in enumerate(h['points'][:-12]) if editor.hit_handle(p) is h and p[0]>340 and p[1]>120]
                    if not choices:failures.append('ring_unreachable');continue
                    i=choices[len(choices)//2];p=h['points'][i];q=h['points'][i+8]
                else:p=h['start']+.8*(h['end']-h['start']);q=p+.25*(h['end']-h['start'])
                field=editor.fields(state)[axis if axis<3 else 0]
                self.moves[start]=(p,q,field,getattr(state,field));post(pygame.MOUSEBUTTONDOWN,p,button=1)
            if start not in self.moves:continue
            p,q,field,before=self.moves[start]
            if frame in [start+2,start+3]:post(pygame.MOUSEMOTION,q,rel=(0,0),buttons=(1,0,0))
            if frame==start+4:
                if start==230:post(pygame.KEYDOWN,key=pygame.K_ESCAPE,mod=0)
                else:post(pygame.MOUSEBUTTONUP,q,button=1)
            if frame==start+7:
                if start==230:
                    if getattr(state,field)!=before:failures.append('cancel_did_not_restore')
                elif abs(getattr(state,field)-before)<.01:failures.append('drag_did_not_change_'+field)
                steps.append('drag_'+str(start))
        if frame==280:
            if editor.gesture_count!=5:failures.append('gesture_count_'+str(editor.gesture_count))
            if state.solid_dragging:failures.append('stuck_drag')
            if not state.solid_edit:failures.append('editor_inactive')
        if frame==300:
            matrix=workshop_root(state)@operand_matrix(state,state.solid_selected)
            p=project(matrix[:3,3]+np.array([0,-.40,.65]),editor.vp,editor.size)
            self.direct=(p,p+np.array([25.,-8.]),state.solid_x,state.solid_z)
            if editor.hit_handle(p):failures.append('direct_pick_on_handle')
            post(pygame.MOUSEBUTTONDOWN,p,button=1)
        if frame in [302,303] and hasattr(self,'direct'):
            post(pygame.MOUSEMOTION,self.direct[1],rel=(25,-8),buttons=(1,0,0))
        if frame==304 and hasattr(self,'direct'):post(pygame.MOUSEBUTTONUP,self.direct[1],button=1)
        if frame==310 and hasattr(self,'direct'):
            if (state.solid_x,state.solid_z)==self.direct[2:]:failures.append('direct_drag_unchanged')
            if editor.gesture_count!=6:failures.append('direct_gesture_count_'+str(editor.gesture_count))
            steps.append('direct_drag_xz')
        if frame in [78,150,210,310]:return output_directory()/'capturas'/f'editor_mouse_{frame}.png'
