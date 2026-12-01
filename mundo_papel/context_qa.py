"""Recorrido reproducible de apertura local y cierre al abandonar una zona."""
import numpy as np
import pygame
from runtime_paths import output_directory


class ContextQA:
    def update(self,frame,state,hud,motion,camera,world,steps,failures):
        if frame%4:return
        frame//=4
        if frame==55:
            motion.position=np.array([25,.13,5.4],np.float32);camera.select_view(4)
        if frame==100:motion.position=np.array([10,.13,5.4],np.float32)
        if frame==125:
            motion.position=np.array([-7,.13,-2.9],np.float32);world.opening=1.
        if frame==225:motion.position=np.array([0,.13,6.4],np.float32)
        clicks={20:'menu',30:'quick_1',40:'menu_close',70:'context_controls',
                80:'material_5',165:'context_controls',185:'tab_Luces',210:'close_panel',230:'interact'}
        if frame in clicks:
            name=clicks[frame];control=next((c for c in hud.controls if c['id']==name),None)
            if control:
                point=tuple(round(v*hud.scale) for v in control['hit'].center)
                for kind in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:pygame.event.post(pygame.event.Event(kind,pos=point,button=1))
                steps.append(name)
            else:failures.append(name)
        if frame==130:pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=pygame.K_e))
        ids={c['id'] for c in hud.controls}
        if frame in [10,115,270] and (state.inspector or 'material_4' in ids or 'context_controls' in ids):failures.append('remote_controls_'+str(frame))
        if frame==60 and ('context_controls' not in ids or state.inspector):failures.append('workshop_not_contextual')
        if frame==160 and (state.scene!='mirrors' or state.inspector):failures.append('room_entry_not_clean')
        if frame==270 and state.scene!='village':failures.append('return_failed')
        if frame in [10,25,62,90,115,173,250]:return output_directory()/'capturas'/f'contexto_ui_{frame}.png'
