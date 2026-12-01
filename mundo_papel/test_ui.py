"""Eventos de ratón reales de pygame, sin necesitar una pantalla OpenGL."""
import os
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
import unittest
import pygame
from main import State,Camera
from hud import HUD
from ui_actions import apply_action
from materials import COLORS

class ClickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init();pygame.display.set_mode((1440,900))

    @classmethod
    def tearDownClass(cls):pygame.quit()

    def setUp(self):
        self.state=State();self.state.inspector=True;self.camera=Camera();self.camera.mode=4;self.hud=HUD();self.draw()

    def draw(self,size=(1440,900)):
        self.hud.draw(size,self.state,60,[26,.13,5],camera_mode=self.camera.mode)

    def control(self,id):return next(c for c in self.hud.controls if c['id']==id)

    def event(self,type,pos,**kwargs):
        return pygame.event.Event(type,pos=tuple(int(v*self.hud.scale) for v in pos),**kwargs)

    def dispatch(self):
        return [apply_action(a,v,self.state,self.camera) for a,v in self.hud.take_actions()]

    def click(self,id):
        pos=self.control(id)['hit'].center
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,pos,button=1)))
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEBUTTONUP,pos,button=1)))
        self.dispatch();self.draw()

    def test_material_and_shape_are_selectable(self):
        self.click('material_5');self.assertEqual(self.state.sample_material,5);self.assertEqual(self.state.sample_color,COLORS[5])
        self.click('shape_1');self.assertEqual(self.state.sample_shape,1)

    def test_slider_captures_drag_until_release_outside_panel(self):
        c=self.control('rough');p=c['rect'].midleft
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,p,button=1)))
        far=(c['rect'].right+200,p[1])
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEMOTION,far,rel=(200,0),buttons=(1,0,0))))
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEBUTTONUP,far,button=1)))
        self.dispatch();self.assertAlmostEqual(self.state.rough_override,.98)
        self.assertIsNone(self.hud.active_slider)

    def test_releasing_outside_button_does_not_activate_it(self):
        c=self.control('material_5')
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,c['hit'].center,button=1))
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONUP,(500,700),button=1))
        self.assertEqual(self.hud.take_actions(),[]);self.assertEqual(self.state.sample_material,4)

    def test_tabs_and_lighting_presets(self):
        self.click('tab_Luces');self.assertEqual(self.hud.tab,'Luces')
        self.click('preset_2');self.assertEqual(self.state.hour,0.)
        self.click('cycle');self.assertTrue(self.state.day_cycle)
        self.click('menu');self.click('quick_0');self.assertFalse(self.state.day_cycle);self.assertEqual(self.state.hour,11.)

    def test_analysis_models_and_separate_components(self):
        self.click('tab_Análisis');self.click('model_2');self.assertEqual(self.state.shading,2)
        self.click('debug_5');self.assertEqual(self.state.debug,5)

    def test_navigation_and_camera_button(self):
        self.click('context_focus');self.assertEqual(self.camera.mode,5)
        self.click('menu');self.click('menu_walk');self.assertFalse(self.state.free);self.assertEqual(self.camera.mode,1)

    def test_scroll_reveals_texture_switches(self):
        c=self.hud.content_rect.center
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEWHEEL,c,y=-12,x=0)))
        self.draw();self.assertGreater(self.hud.scroll['Material'],0)
        self.click('bump');self.assertFalse(self.state.bump)

    def test_scene_events_pass_through_and_panel_events_do_not(self):
        self.assertFalse(self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,(500,600),button=1)))
        self.assertTrue(self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,(1048,150),button=3)))
        self.assertEqual(self.hud.take_actions(),[])

    def test_scaled_interface_matches_click_coordinates(self):
        self.draw((900,650));self.assertLess(self.hud.scale,1)
        self.click('menu');c=self.control('quick_2');pos=c['hit'].center
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,pos,button=1))
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONUP,pos,button=1))
        self.dispatch();self.assertEqual(self.state.hour,0.)

    def test_focus_loss_cancels_slider(self):
        p=self.control('rough')['hit'].center
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,p,button=1))
        self.hud.handle_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        self.assertIsNone(self.hud.active_slider);self.assertIsNone(self.hud.pressed)

    def test_scrollbar_can_be_dragged(self):
        c=self.control('scrollbar');start=c['rect'].midtop;end=c['rect'].midbottom
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONDOWN,start,button=1))
        self.hud.handle_event(self.event(pygame.MOUSEMOTION,end,rel=(0,400),buttons=(1,0,0)))
        self.hud.handle_event(self.event(pygame.MOUSEBUTTONUP,end,button=1))
        self.assertAlmostEqual(self.hud.scroll['Material'],self.hud.max_scroll)

    def test_side_view_button_is_reversible(self):
        self.click('menu');self.click('scene_2');self.assertTrue(self.state.side)
        self.click('scene_2');self.assertFalse(self.state.side)

if __name__=='__main__':unittest.main()
