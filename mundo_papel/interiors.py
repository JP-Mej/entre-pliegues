"""Habitación de luz y jardín de curvas, con controles y geometría propios."""
from math import sin,cos,pi,atan2
import numpy as np
from scenes import MirrorRoom
from renderer import Mesh
from math3d import translate as T,rotate as R,scale as S,segment,bezier
from paper_geometry import bake
from garden_math import state_curve_points,casteljau_levels

from solids_room import SolidWorkshop
# El identificador interno de la puerta amarilla se conserva para rutas y pruebas.
LightingRoom=SolidWorkshop

class GardenRoom(MirrorRoom):
    mirrors=[]
    display_positions=((-3,-6.1),(3,-6.1))
    wall_color=(.13,.30,.23)
    accent_color=(.74,.57,.30)

    def static_build(self):
        super().static_build()
        self._group='recinto'
        # Jardín interior cerrado, con celosías y plantas de papel en las paredes.
        for x in np.linspace(-6.8,6.8,12):
            self.box((float(x),3.1,-7.75),(.045,4.5,.06),(.62,.45,.26),material=6)
        for y in [1.2,2.5,3.8,5.1]:self.box((0,y,-7.70),(14.,.045,.06),(.62,.45,.26),material=6)
        for x in [-6.,-3.,0.,3.,6.]:
            self.add('leaf',T(x,1.6,-7.60)@R(.18*sin(x),'z')@S(.50,.92,1),(.38,.58,.24),material=1)
        for x in [-3,3]:
            self._group=f'exposición {x},-6.1'
            self.box((x,.92,-6.1),(1.75,.3,1.75),(.56,.32,.18),material=6)
            self.box((x,1.08,-6.1),(1.50,.035,1.50),(.25,.20,.12),material=2)
        self._garden_signature=None

    def _replace_mesh(self,key,data):
        new=Mesh(data)
        if key in self.meshes:self.meshes[key].close()
        self.meshes[key]=new

    def _update_geometry(self,state):
        signature=(state.garden_lift,state.garden_spread,state.garden_p1,state.garden_p2)
        if signature==self._garden_signature:return
        points=state_curve_points(state)
        samples=[bezier(points,u) for u in np.linspace(0,1,65)]
        cube=(self.meshes['cube'].vertices,self.meshes['cube'].indices)
        self._replace_mesh('garden_path',bake([(cube,segment(a,b,.025)) for a,b in zip(samples[:-1],samples[1:])]))
        self._garden_signature=signature

    def line(self,a,b,color,radius=.018):
        if np.linalg.norm(np.asarray(a)-b)>1e-5:
            self.add('cube',segment(a,b,radius),color,material=7,cast=False,emit=.15)

    def objects(self,t,opening,player,eye,walk,light_preset,state=None):
        self._update_geometry(state);self.items=list(self.static)
        # Dos flores: pétalos paramétricos y apertura por jerarquía de matrices.
        for x,color in [(-3,(.92,.40,.42)),(3,(.95,.70,.24))]:
            self._group=f'exposición {x},-6.1'
            self.box((x,1.75,-6.1),(.10,1.30,.10),(.23,.48,.24),material=1)
            root=T(x,2.4,-6.1)
            for i in range(7):
                model=root@R(i*2*pi/7)@R(-(1-state.petal_open)*1.32,'x')@S(.68)
                self.add('petal',model,color,material=1,inspect=True)
            self.add('sphere',root@S(.23),(.95,.75,.25),material=7)
            self.add('leaf',T(x,1.3,-6.1)@R(-.6,'z')@S(.35,.45,1),(.32,.58,.25),material=1)
        self._group='curva y construcción'
        points=state_curve_points(state)
        self.add('garden_path',np.eye(4,dtype=np.float32),(.98,.82,.32),material=7,cast=False,emit=.22)
        if state.garden_guides:
            for i,p in enumerate(points):
                self.add('sphere',T(*p)@S(.13),[(.95,.48,.23),(.39,.75,.91),(.39,.75,.91),(.95,.48,.23)][i],material=7,cast=False)
            for a,b in zip(points[:-1],points[1:]):self.line(a,b,(.36,.70,.83),.015)
        if state.garden_construction:
            for level,color in zip(casteljau_levels(points,state.garden_t)[1:],[(.45,.86,.66),(.92,.54,.80),(.98,.96,.74)]):
                for a,b in zip(level[:-1],level[1:]):self.line(a,b,color,.025)
                for p in level:self.add('sphere',T(*p)@S(.085),color,material=7,cast=False,emit=.2)
        p=bezier(points,state.garden_t)
        tangent=bezier(points,min(1,state.garden_t+.005))-bezier(points,max(0,state.garden_t-.005))
        root=T(*p)@R(atan2(tangent[0],tangent[2])*.25)
        self.add('circle',root@S(.06,.24,1),(.19,.17,.13),material=1)
        for side in [-1,1]:
            self.add('wing',root@R(side*(.55+.3*sin(t*7)),'y')@S(side*.32,.48,1),(.95,.57,.24),material=7,inspect=True)
        glow=min(state.point_power/4,2.)
        for p in [(-5.6,4.6,5),(5.6,4.6,5),(0,5,-5)]:
            self._group=f'lámpara {p[0]}' if p[0] else 'lámpara techo'
            self.add('sphere',T(*p)@S(.24),(.96,.84,.56),emit=glow,cast=False)
        self.character(player,eye,walk,t,state)
        return self.items
