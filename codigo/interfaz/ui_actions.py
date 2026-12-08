"""Acciones de interfaz independientes del dibujo y de los eventos de cámara."""
from renderizado.materials import COLORS
from salas.room_settings import room_preset,room_parameter
from geometria.garden_math import garden_parameter,garden_reset,state_curve_points,set_control
from salas.scene_catalog import HOUSE_BY_SCENE
from geometria.csg_geometry import solid_parameter,solid_reset
from interfaz.ui_context import has_tools

TINTS=[None,(.18,.65,.73),(.82,.30,.15),(.75,.55,.88),(1.,1.,1.)]
LIGHT_COLORS=[(1.,.83,.60),(.30,.60,1.),(1.,.18,.10),(.20,1.,.45)]

def apply_action(action,value,state,camera):
    if action=='view':
        camera.select_view(int(value));state.free=False;state.auto=False;state.side=value==2
        state.options=False
    elif action=='side':
        state.side=not state.side;camera.mode=1;state.free=False;state.auto=False
    elif action=='free':
        state.free=not state.free;state.auto=False;state.side=False
        if state.free:camera.enter_free()
        else:camera.mode=1
    elif action=='tour':state.auto=not state.auto;state.free=False
    elif action=='open_controls':
        if has_tools(getattr(state,'ui_zone','village')):
            state.inspector=True
            return 'open_controls'
    elif action=='toggle':
        if value not in {'textures','bump','reflections','mirrors','rotate_sample','day_cycle','lighting','shadows','wire','normals','flat','paused','help','inspector','scenarios','options','garden_auto','garden_guides','garden_construction','solid_operands','solid_preview','solid_wire','solid_spin'}:raise ValueError(value)
        if value=='help' and not state.help:state.options=False
        if value=='garden_auto' and not state.garden_auto:
            from math import acos,pi
            state.garden_phase=acos(1-2*state.garden_t)/(2*pi)
        setattr(state,value,not getattr(state,value))
    elif action=='material':
        state.sample_material=int(value);state.sample_color=COLORS[int(value)];state.tint_index=0
    elif action=='shape':state.sample_shape=int(value)
    elif action=='tint':
        state.tint_index=int(value);state.sample_color=TINTS[int(value)] or COLORS[state.sample_material]
    elif action=='model':state.shading=int(value)
    elif action=='debug':state.debug=int(value)
    elif action=='preset':state.light(int(value))
    elif action=='locate':
        if value is not None:
            if value not in HOUSE_BY_SCENE:raise ValueError(value)
            state.locate_scene=value
        return 'locate'
    elif action=='garden_controls':state.inspector=True;return 'garden_controls'
    elif action=='solid_controls':state.inspector=True;return 'solid_controls'
    elif action=='solid_reset':solid_reset(state)
    elif action.startswith('solid_'):solid_parameter(state,action,value)
    elif action=='garden_reset':garden_reset(state)
    elif action=='garden_select':
        if value not in (1,2):raise ValueError(value)
        state.garden_selected=int(value);state.garden_guides=True
    elif action=='garden_depth':
        point=state_curve_points(state)[state.garden_selected].copy();point[2]=float(value)
        set_control(state,state.garden_selected,point)
    elif action=='garden_restore_point':setattr(state,'garden_p'+str(state.garden_selected),None)
    elif action.startswith('garden_') or action=='petal_open':garden_parameter(state,action,value)
    elif action=='room_preset':room_preset(state,int(value))
    elif action=='room_reset':room_preset(state,0)
    elif action=='room_lights':state.inspector=True;return 'room_lights'
    elif action.startswith('room_'):room_parameter(state,action[5:],value)
    elif action=='hour':state.day_cycle=False;state.set_hour(float(value))
    elif action in {'sun_angle','sun_height'}:
        state.day_cycle=False;setattr(state,action,float(value))
    elif action in {'lamp_angle','lamp_power','exposure','rough_override'}:setattr(state,action,float(value))
    elif action=='rough_auto':state.rough_override=-1.
    elif action=='lamp_enabled':state.lamp_power=0. if state.lamp_power>0 else 18.
    elif action=='lamp_color':state.lamp_color_index=int(value);state.lamp_color=LIGHT_COLORS[int(value)]
    elif action=='reset_analysis':state.debug=0;state.wire=False;state.normals=False;state.flat=False
    elif action in {'capture','interact','locate'}:return action
    else:raise ValueError(f'Acción desconocida: {action}')
    return None
