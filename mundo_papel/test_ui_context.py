"""Disponibilidad real de herramientas, transición de zonas y apertura voluntaria."""
import unittest
import pygame
from main import State,Camera
from hud import HUD
from ui_context import interaction_zone
from ui_actions import apply_action


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):pygame.init();pygame.display.set_mode((1200,750))
    @classmethod
    def tearDownClass(cls):pygame.quit()
    def setUp(self):self.s=State();self.h=HUD();self.c=Camera()
    def draw(self,p=(-5,.13,6.5),mode=0,size=(1200,750)):
        return self.h.draw(size,self.s,60,p,camera_mode=mode)
    def ids(self):return {c['id'] for c in self.h.controls}
    def click(self,id):
        c=next(c for c in self.h.controls if c['id']==id)
        point=tuple(int(v*self.h.scale) for v in c['hit'].center)
        for t in [pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP]:self.h.handle_event(pygame.event.Event(t,pos=point,button=1))
        for a,v in self.h.take_actions():apply_action(a,v,self.s,self.c)
    def test_start_exposes_only_menu(self):
        self.draw();self.assertEqual(self.ids(),{'menu'});self.assertFalse(self.s.inspector)
    def test_camera_pointing_at_workshop_does_not_unlock_remote_tools(self):
        self.s.inspector=True;self.draw(mode=5)
        self.assertEqual(self.ids(),{'menu'});self.assertFalse(self.s.inspector)
    def test_arriving_offers_tools_without_opening_panel(self):
        self.draw((25,.13,5));self.assertIn('context_controls',self.ids())
        self.assertNotIn('material_4',self.ids());self.assertFalse(self.s.inspector)
    def test_opening_workshop_then_walking_away_closes_and_cancels_slider(self):
        self.draw((25,.13,5));self.click('context_controls');self.draw((25,.13,5))
        self.assertIn('material_4',self.ids())
        self.h.active_slider=next(c for c in self.h.controls if c['id']=='rough')
        self.draw((10,.13,5))
        self.assertFalse(self.s.inspector);self.assertIsNone(self.h.active_slider)
        self.assertEqual(self.ids(),{'menu'})
    def test_house_entry_is_a_local_prompt(self):
        self.s.interaction='Entrar: Sala de espejos';self.draw((-7,.13,-2.9))
        self.assertEqual(self.ids(),{'menu','interact'})
    def test_interior_arrival_does_not_open_a_large_panel(self):
        for scene in ['mirrors','lights','garden']:
            self.s.scene=scene;self.draw((0,.13,4.7))
            self.assertFalse(self.s.inspector);self.assertIn('context_controls',self.ids())
            self.assertNotIn('tab_Material',self.ids())
    def test_menu_is_modal_and_outside_click_closes_without_camera_drag(self):
        self.draw();self.click('menu');self.draw()
        self.assertIn('menu_pause',self.ids())
        self.assertTrue(self.h.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN,pos=(400,450),button=1)))
        for a,v in self.h.take_actions():apply_action(a,v,self.s,self.c)
        self.assertFalse(self.s.options)
    def test_menu_button_can_span_multiple_frames(self):
        self.draw();point=next(c for c in self.h.controls if c['id']=='menu')['hit'].center
        self.h.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN,pos=point,button=1));self.draw()
        self.h.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP,pos=point,button=1))
        for a,v in self.h.take_actions():apply_action(a,v,self.s,self.c)
        self.assertTrue(self.s.options)
    def test_workshop_boundary_has_hysteresis_without_leaking_far_away(self):
        self.assertEqual(interaction_zone('village',(16.7,.13,5),'village'),'village')
        self.assertEqual(interaction_zone('village',(16.7,.13,5),'workshop'),'workshop')
        self.assertEqual(interaction_zone('village',(15,.13,5),'workshop'),'village')
        self.assertEqual(interaction_zone('village',(25,.13,9),'village'),'village')
    def test_open_command_cannot_force_tools_in_the_village(self):
        apply_action('open_controls',None,self.s,self.c);self.assertFalse(self.s.inspector)
    def test_small_window_keeps_minimal_start_and_local_access(self):
        self.draw(size=(800,560));self.assertEqual(self.ids(),{'menu'})
        self.draw((25,.13,5),size=(800,560));self.click('context_controls')
        self.draw((25,.13,5),size=(800,560));self.assertIn('tab_Material',self.ids())


if __name__=='__main__':unittest.main()
