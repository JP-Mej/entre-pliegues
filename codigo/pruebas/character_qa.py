"""Recorrido reproducible para revisar marcha, espalda, giro y salto."""
from aplicacion.runtime_paths import output_directory


def axes(frame):
    if 20<=frame<55:return (1,0,0)
    if 55<=frame<90:return (-1,0,0)
    if 95<=frame<135:return (0,1,0)
    if 140<=frame<175:return (0,-1,0)
    return (0,0,0)


class CharacterQA:
    def __init__(self):self.checks=[]
    def update(self,frame,state,failures):
        if frame in (40,75,125,165,185):
            self.checks.append({'frame':frame,'frente':getattr(state,'character_front',True),
                                'fase':getattr(state,'character_phase',0.),'giro':getattr(state,'character_flip',0.)})
            return output_directory()/'capturas'/f'personaje_animado_{frame}.png'
        if frame==200:
            if not any(not c['frente'] for c in self.checks):failures.append('espalda_no_mostrada')
            if not self.checks or self.checks[-1]['fase']<1:failures.append('marcha_no_animada')
