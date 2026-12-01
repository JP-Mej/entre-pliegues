"""Taller de sólidos de la casa amarilla. Las otras salas no se modifican."""
from math import sin,cos,pi
from time import perf_counter
import numpy as np
from scenes import MirrorRoom
from renderer import Mesh
from math3d import translate as T,rotate as R,scale as S
from room_settings import CEILING_BOTTOM
from csg_geometry import build_solid,primitive_mesh,operand_matrix,workshop_root,sample_matrix,GEOMETRY_FIELDS

A_COLOR=(.13,.63,.65);B_COLOR=(.95,.46,.18)

class SolidWorkshop(MirrorRoom):
    mirrors=[]

    def static_build(self):
        self._solids_signature=None;self._primitive_cache=set()
        self.box((0,-.18,0),(16.5,.5,16.5),(.33,.35,.33),material=2)
        self.box((0,CEILING_BOTTOM+.15,0),(16.5,.3,16.5),(.86,.83,.71),material=1)
        for z in [-7.7,-3.8,0,3.8,7.7]:self.box((0,6.38,z),(16,.24,.19),(.47,.30,.18),material=6)
        for x in [-8.05,8.05]:self.box((x,3.3,0),(.22,6.6,16.2),(.55,.62,.52),material=1)
        self.box((0,3.3,-8.05),(16.3,6.6,.22),(.55,.62,.52),material=1)
        for x in [-4.85,4.85]:self.box((x,3.3,8.05),(6.5,6.6,.22),(.55,.62,.52),material=1)
        self.box((0,5.55,8.05),(3.2,2.1,.22),(.55,.62,.52),material=1)
        self.box((0,2.1,8.13),(3.,4.1,.16),(.43,.23,.13),material=6)
        for x in [-1.65,1.65]:self.box((x,2.2,7.94),(.18,4.4,.22),(.85,.62,.26),material=7)
        self.box((0,4.4,7.94),(3.5,.22,.22),(.85,.62,.26),material=7)
        self.box((.95,2,7.87),(.12,.12,.15),(.95,.73,.27),material=4)
        for x in range(-6,7,2):self.box((x,.08,0),(.025,.02,16),(.49,.49,.41),material=1)
        for z in range(-6,7,2):self.box((0,.08,z),(16,.02,.025),(.49,.49,.41),material=1)
        # Mesa central de construcción, distinta de las peanas de la sala anterior.
        self.box((0,.88,.2),(6.6,.24,4.5),(.62,.41,.22),material=6)
        self.box((0,1.015,.2),(6.3,.025,4.2),(.83,.78,.61),material=1)
        for x in [-2.9,2.9]:
            for z in [-1.6,2.]:self.box((x,.43,z),(.24,.86,.24),(.28,.32,.29),material=7)
        for x,color in [(-4,A_COLOR),(4,B_COLOR)]:
            self.box((x,.75,-4.3),(2.5,.25,2.5),(.53,.36,.21),material=6)
            self.box((x,.91,-4.3),(2.3,.07,2.3),color,material=1)
            for side in [-1,1]:self.box((x+side*.95,.34,-4.3),(.16,.68,1.9),(.30,.32,.27),material=7)
        self.box((0,3.4,-7.8),(13.8,4.6,.1),(.20,.29,.27),material=1)
        for x in np.linspace(-6.5,6.5,14):self.box((float(x),3.4,-7.71),(.018,4.3,.03),(.36,.44,.38),material=7)
        for y in [1.4,2.4,3.4,4.4,5.4]:self.box((0,y,-7.71),(13.5,.018,.03),(.36,.44,.38),material=7)
        for x in [-5.6,5.6]:
            self.box((x,5.6,5),(.04,1.7,.04),(.49,.35,.20),material=6)
        self.box((0,5.75,-5),(.04,1.5,.04),(.49,.35,.20),material=6)
        for z in [5.5,6.3,7.1]:self.box((0,.11,z),(.75,.025,.08),(.89,.68,.28),material=7)

    def _replace(self,key,data):
        new=Mesh(data) if len(data[1]) else None
        if key in self.meshes:self.meshes.pop(key).close()
        if new is not None:self.meshes[key]=new

    def _update_geometry(self,state):
        dragging=getattr(state,'solid_dragging',False)
        quality=24 if dragging else state.solid_quality
        signature=tuple(getattr(state,k,0.) for k in GEOMETRY_FIELDS)+(quality,dragging)
        if signature==self._solids_signature:
            for key,value in self._mesh_stats.items():setattr(state,key,value)
            return
        start=perf_counter()
        mesh=build_solid(state.solid_a,state.solid_b,state.solid_operation,
                         (state.solid_x,state.solid_y,state.solid_z),state.solid_scale,state.solid_angle,quality,
                         transform_a=operand_matrix(state,'a'),transform_b=operand_matrix(state,'b'),refine=not dragging)
        self._replace('solid_result_a',(mesh.vertices,mesh.indices_a));self._replace('solid_result_b',(mesh.vertices,mesh.indices_b))
        for kind in [state.solid_a,state.solid_b]:
            if kind not in self._primitive_cache:
                self.meshes['solid_primitive_'+str(kind)]=Mesh(primitive_mesh(kind));self._primitive_cache.add(kind)
        state.solid_vertices=len(mesh.vertices);state.solid_triangles=mesh.triangles
        self._result_min_y=float(mesh.vertices[:,1].min()) if len(mesh.vertices) else 0.
        state.solid_volume=mesh.volume;state.solid_closed=mesh.closed;state.solid_empty=mesh.triangles==0
        state.solid_build_ms=(perf_counter()-start)*1000
        self._mesh_stats={key:getattr(state,key) for key in ['solid_vertices','solid_triangles','solid_volume','solid_closed','solid_empty','solid_build_ms']}
        self._solids_signature=signature

    def objects(self,t,opening,player,eye,walk,light_preset,state=None):
        self._update_geometry(state);self.items=list(self.static)
        if state.solid_operands:
            for operand,color in [('a',A_COLOR),('b',B_COLOR)]:
                self.add('solid_primitive_'+str(getattr(state,'solid_'+operand)),sample_matrix(state,operand),color,material=1)
        root=T(0,1.055-.85*self._result_min_y,.2)@R(t*.25 if state.solid_spin else 0)@S(.85)
        if getattr(state,'solid_edit',False):root=workshop_root(state)
        for key,color in [('solid_result_a',A_COLOR),('solid_result_b',B_COLOR)]:
            if key in self.meshes:self.add(key,root,color,material=1,inspect=True,wire=state.solid_wire)
        for operand,color in [('a',A_COLOR),('b',B_COLOR)]:
            editing=getattr(state,'solid_edit',False)
            if not editing and state.solid_preview and operand=='b':
                kind=getattr(state,'solid_'+operand);selected=getattr(state,'solid_selected','b')==operand
                self.add('solid_primitive_'+str(kind),root@operand_matrix(state,operand),color,material=7,wire=True,cast=False,emit=.65 if editing and selected else .1)
        for p in [(-5.6,4.6,5),(5.6,4.6,5),(0,5,-5)]:
            self.add('sphere',T(*p)@S(.25),(.96,.82,.45),emit=1.5,cast=False)
        self.character(player,eye,walk,t,state)
        return self.items

    def walkable(self,x,z):
        if not(-7.45<x<7.45 and -7.45<z<7.45):return False
        if abs(x)<3.3+.56 and abs(z-.2)<2.25+.56:return False
        return not any(abs(x-cx)<1.25+.56 and abs(z+4.3)<1.25+.56 for cx in [-4,4])
