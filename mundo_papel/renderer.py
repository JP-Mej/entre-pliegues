"""Pipeline OpenGL 3.3: mallas indexadas, GLSL, shadow map y HUD."""
import ctypes
import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GL.shaders import compileShader, compileProgram
from math3d import look_at,ortho,perspective
from pathlib import Path
from materials import generate,environment
from planar import MIRRORS,reflection_matrix

VERT='''#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
uniform mat4 model,view,projection,lightVP;
uniform vec4 clipPlane;uniform int clipEnabled;
out vec3 worldPos; out vec3 N; out vec2 UV; out vec4 lightPos;
void main(){vec4 p=model*vec4(position,1); worldPos=p.xyz;
N=mat3(transpose(inverse(model)))*normal; UV=uv; lightPos=lightVP*p;
gl_ClipDistance[0]=clipEnabled==1?dot(p,clipPlane):1.;
gl_Position=projection*view*p;}
'''
FRAG=(Path(__file__).parent/'material.frag').read_text(encoding='utf-8')
DEPTH_VERT='''#version 330 core
layout(location=0) in vec3 position;
uniform mat4 model,lightVP;
void main(){gl_Position=lightVP*model*vec4(position,1);}
'''
DEPTH_FRAG='''#version 330 core
void main(){}
'''
HUD_VERT='''#version 330 core
layout(location=0) in vec2 p;out vec2 uv;
void main(){uv=p*.5+.5;gl_Position=vec4(p,0,1);}
'''
HUD_FRAG='''#version 330 core
in vec2 uv;uniform sampler2D image;out vec4 frag;
void main(){frag=texture(image,uv);}
'''
LINE_FRAG='''#version 330 core
out vec4 frag;void main(){frag=vec4(.2,1.,.8,1.);}
'''
MIRROR_VERT='''#version 330 core
layout(location=0) in vec3 position;
uniform mat4 model,view,projection,reflectionVP;
out vec4 reflectedPosition;out vec3 world;
void main(){vec4 p=model*vec4(position,1);world=p.xyz;reflectedPosition=reflectionVP*p;
gl_Position=projection*view*p;}
'''
MIRROR_FRAG='''#version 330 core
in vec4 reflectedPosition;in vec3 world;
out vec4 frag;uniform sampler2D reflectedImage;uniform int enabled,water;
void main(){
 vec2 uv=reflectedPosition.xy/reflectedPosition.w*.5+.5;
 vec3 base=water==1?vec3(.11,.29,.32):vec3(.32,.38,.41);
 vec3 reflected=texture(reflectedImage,clamp(uv,vec2(.001),vec2(.999))).rgb;
 frag=vec4(enabled==1?mix(base,reflected,water==1?.88:.98):base,1.);
}
'''

class Mesh:
    def __init__(self,data):
        v,idx=data;self.count=len(idx);self.vertices=v;self.indices=idx
        self.vao=glGenVertexArrays(1);glBindVertexArray(self.vao)
        self.vbo=glGenBuffers(1);glBindBuffer(GL_ARRAY_BUFFER,self.vbo);glBufferData(GL_ARRAY_BUFFER,v.nbytes,v,GL_STATIC_DRAW)
        self.ebo=glGenBuffers(1);glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,self.ebo);glBufferData(GL_ELEMENT_ARRAY_BUFFER,idx.nbytes,idx,GL_STATIC_DRAW)
        for loc,size,offset in [(0,3,0),(1,3,12),(2,2,24)]:
            glEnableVertexAttribArray(loc);glVertexAttribPointer(loc,size,GL_FLOAT,GL_FALSE,32,ctypes.c_void_p(offset))
        glBindVertexArray(0)
        lines=[]
        for vertex in v[::max(1,len(v)//220)]:
            p=vertex[:3];n=vertex[3:6]
            lines.extend([(*p,0,0,0,0,0),(*(p+n*.18),0,0,0,0,0)])
        a=np.array(lines,np.float32);self.line_count=len(a)
        self.line_vao=glGenVertexArrays(1);glBindVertexArray(self.line_vao)
        self.line_vbo=glGenBuffers(1);glBindBuffer(GL_ARRAY_BUFFER,self.line_vbo);glBufferData(GL_ARRAY_BUFFER,a.nbytes,a,GL_STATIC_DRAW)
        glEnableVertexAttribArray(0);glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,32,None)

    def draw(self):
        glBindVertexArray(self.vao);glDrawElements(GL_TRIANGLES,self.count,GL_UNSIGNED_INT,None)

    def close(self):
        glDeleteBuffers(3,[self.vbo,self.ebo,self.line_vbo]);glDeleteVertexArrays(2,[self.vao,self.line_vao])

class Renderer:
    def __init__(self):
        self.program=compileProgram(compileShader(VERT,GL_VERTEX_SHADER),compileShader(FRAG,GL_FRAGMENT_SHADER),validate=False)
        self.depth=compileProgram(compileShader(DEPTH_VERT,GL_VERTEX_SHADER),compileShader(DEPTH_FRAG,GL_FRAGMENT_SHADER))
        self.lines=compileProgram(compileShader(DEPTH_VERT.replace('lightVP*model','projection*view*model').replace('uniform mat4 model,lightVP;','uniform mat4 model,view,projection;'),GL_VERTEX_SHADER),compileShader(LINE_FRAG,GL_FRAGMENT_SHADER))
        self.hud=compileProgram(compileShader(HUD_VERT,GL_VERTEX_SHADER),compileShader(HUD_FRAG,GL_FRAGMENT_SHADER))
        self.mirror_program=compileProgram(compileShader(MIRROR_VERT,GL_VERTEX_SHADER),compileShader(MIRROR_FRAG,GL_FRAGMENT_SHADER))
        vertices=np.array([[-.5,-.5,0,0,0,1,0,0],[.5,-.5,0,0,0,1,1,0],[.5,.5,0,0,0,1,1,1],[-.5,.5,0,0,0,1,0,1]],np.float32)
        self.mirror_mesh=Mesh((vertices,np.array([0,1,2,0,2,3],np.uint32)))
        self.mirror_targets=[];self.mirror_size=None;self.mirror_passes=0
        self.locations={}
        self.validated=False
        self.material_textures=[]
        glPixelStorei(GL_UNPACK_ALIGNMENT,1)
        for data in generate():
            tex=glGenTextures(1);self.material_textures.append(tex);glBindTexture(GL_TEXTURE_2D_ARRAY,tex)
            glTexImage3D(GL_TEXTURE_2D_ARRAY,0,GL_RGB8,data.shape[2],data.shape[1],data.shape[0],0,GL_RGB,GL_UNSIGNED_BYTE,data)
            glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR)
            glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_MAG_FILTER,GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_WRAP_S,GL_REPEAT);glTexParameteri(GL_TEXTURE_2D_ARRAY,GL_TEXTURE_WRAP_T,GL_REPEAT)
            glGenerateMipmap(GL_TEXTURE_2D_ARRAY)
        self.env_tex=glGenTextures(1);glBindTexture(GL_TEXTURE_CUBE_MAP,self.env_tex)
        for i,data in enumerate(environment()):glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X+i,0,GL_RGB16F,data.shape[1],data.shape[0],0,GL_RGB,GL_FLOAT,data)
        glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);glTexParameteri(GL_TEXTURE_CUBE_MAP,GL_TEXTURE_MAG_FILTER,GL_LINEAR)
        for axis in [GL_TEXTURE_WRAP_S,GL_TEXTURE_WRAP_T,GL_TEXTURE_WRAP_R]:glTexParameteri(GL_TEXTURE_CUBE_MAP,axis,GL_CLAMP_TO_EDGE)
        glGenerateMipmap(GL_TEXTURE_CUBE_MAP);glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)
        self.spot_tex=glGenTextures(1);glBindTexture(GL_TEXTURE_2D,self.spot_tex)
        glTexImage2D(GL_TEXTURE_2D,0,GL_DEPTH_COMPONENT24,1024,1024,0,GL_DEPTH_COMPONENT,GL_FLOAT,None)
        for prop in [GL_TEXTURE_MIN_FILTER,GL_TEXTURE_MAG_FILTER]:glTexParameteri(GL_TEXTURE_2D,prop,GL_NEAREST)
        for prop in [GL_TEXTURE_WRAP_S,GL_TEXTURE_WRAP_T]:glTexParameteri(GL_TEXTURE_2D,prop,GL_CLAMP_TO_BORDER)
        glTexParameterfv(GL_TEXTURE_2D,GL_TEXTURE_BORDER_COLOR,[1,1,1,1])
        self.spot_fbo=glGenFramebuffers(1);glBindFramebuffer(GL_FRAMEBUFFER,self.spot_fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_TEXTURE_2D,self.spot_tex,0)
        glDrawBuffer(GL_NONE);glReadBuffer(GL_NONE)
        if glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE:raise RuntimeError('Spot framebuffer incompleto')
        glBindFramebuffer(GL_FRAMEBUFFER,0)
        self.light_vp=ortho(-29,29,-22,22,1,90)@look_at((-18,32,20),(0,0,0))
        self.shadow_tex=glGenTextures(1);glBindTexture(GL_TEXTURE_2D,self.shadow_tex)
        glTexImage2D(GL_TEXTURE_2D,0,GL_DEPTH_COMPONENT24,2048,2048,0,GL_DEPTH_COMPONENT,GL_FLOAT,None)
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_BORDER);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_BORDER)
        glTexParameterfv(GL_TEXTURE_2D,GL_TEXTURE_BORDER_COLOR,[1,1,1,1])
        self.fbo=glGenFramebuffers(1);glBindFramebuffer(GL_FRAMEBUFFER,self.fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_TEXTURE_2D,self.shadow_tex,0)
        glDrawBuffer(GL_NONE);glReadBuffer(GL_NONE)
        if glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE:raise RuntimeError('Shadow framebuffer incompleto')
        glBindFramebuffer(GL_FRAMEBUFFER,0)
        self.hud_tex=glGenTextures(1);glBindTexture(GL_TEXTURE_2D,self.hud_tex)
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR)
        self.hud_vao=glGenVertexArrays(1);glBindVertexArray(self.hud_vao)
        self.hud_vbo=glGenBuffers(1);glBindBuffer(GL_ARRAY_BUFFER,self.hud_vbo)
        quad=np.array([-1,-1,1,-1,-1,1,1,1],np.float32);glBufferData(GL_ARRAY_BUFFER,quad.nbytes,quad,GL_STATIC_DRAW)
        glEnableVertexAttribArray(0);glVertexAttribPointer(0,2,GL_FLOAT,GL_FALSE,8,None)
        glEnable(GL_DEPTH_TEST);glEnable(GL_MULTISAMPLE)
        from book_transition import BookTransition
        self.book=BookTransition(self)

    def uniform(self,p,name,value):
        key=(p,name)
        if key not in self.locations:self.locations[key]=glGetUniformLocation(p,name)
        loc=self.locations[key]
        if isinstance(value,np.ndarray) and value.shape==(4,4):glUniformMatrix4fv(loc,1,GL_TRUE,value)
        elif isinstance(value,(tuple,list,np.ndarray)):
            if len(value)==4:glUniform4f(loc,*value)
            else:glUniform3f(loc,*value)
        elif isinstance(value,(int,bool)):glUniform1i(loc,int(value))
        else:glUniform1f(loc,float(value))

    def render(self,objects,view,projection,eye,size,state,t=0,mirrors=None):
        from math import sin,cos
        self.scene_mirrors=MIRRORS if mirrors is None else mirrors
        indoors=getattr(state,'scene','village')!='village'
        direction=np.array([cos(state.sun_angle)*.8,state.sun_height,sin(state.sun_angle)*.8],np.float32)
        direction/=np.linalg.norm(direction)
        center=np.array([0,0,0] if indoors else [7,0,0])
        self.light_vp=(ortho(-13,13,-13,13,1,90) if indoors else ortho(-37,37,-29,29,1,125))@look_at(direction*55+center,center)
        spot=(4*cos(state.lamp_angle),state.lamp_height,4*sin(state.lamp_angle)) if indoors else (26+6*cos(state.lamp_angle),7.,4+6*sin(state.lamp_angle))
        spot_vp=perspective(82,1,.4,35)@look_at(spot,(0,1,0) if indoors else (26,1,0))
        if state.shadows:
            glBindFramebuffer(GL_FRAMEBUFFER,self.fbo);glViewport(0,0,2048,2048);glClear(GL_DEPTH_BUFFER_BIT);glUseProgram(self.depth)
            self.uniform(self.depth,'lightVP',self.light_vp)
            glEnable(GL_POLYGON_OFFSET_FILL);glPolygonOffset(2,4)
            for o in objects:
                if not o.get('cast',True):continue
                self.uniform(self.depth,'model',o['model']);o['mesh'].draw()
            self._draw_mirror_depth()
            glDisable(GL_POLYGON_OFFSET_FILL);glBindFramebuffer(GL_FRAMEBUFFER,0)
            if state.lamp_power>0:
                glBindFramebuffer(GL_FRAMEBUFFER,self.spot_fbo);glViewport(0,0,1024,1024);glClear(GL_DEPTH_BUFFER_BIT)
                self.uniform(self.depth,'lightVP',spot_vp)
                glEnable(GL_POLYGON_OFFSET_FILL);glPolygonOffset(2,3)
                for o in objects:
                    if not o.get('cast',True):continue
                    self.uniform(self.depth,'model',o['model']);o['mesh'].draw()
                self._draw_mirror_depth()
                glDisable(GL_POLYGON_OFFSET_FILL);glBindFramebuffer(GL_FRAMEBUFFER,0)
        self._ensure_mirror_targets(size)
        self.mirror_passes=0
        reflected=[]
        for mirror,target in zip(self.scene_mirrors,self.mirror_targets):
            active=state.mirrors and mirror.visible(projection@view,eye)
            reflected_view=view@reflection_matrix(mirror.plane)
            reflected.append((mirror,target,projection@reflected_view,active))
            if not active:continue
            reflected_eye=(reflection_matrix(mirror.plane)@np.array([*eye,1],np.float32))[:3]
            clip=mirror.plane.copy();clip[3]-=.02
            glBindFramebuffer(GL_FRAMEBUFFER,target['fbo'])
            glEnable(GL_CLIP_DISTANCE0);glFrontFace(GL_CW)
            try:self._draw_color(objects,reflected_view,projection,reflected_eye,self.mirror_size,state,direction,spot,spot_vp,clip)
            finally:glFrontFace(GL_CCW);glDisable(GL_CLIP_DISTANCE0);glBindFramebuffer(GL_FRAMEBUFFER,0)
            self.mirror_passes+=1
        self._draw_color(objects,view,projection,eye,size,state,direction,spot,spot_vp)
        glUseProgram(self.mirror_program)
        for mirror,target,reflection_vp,active in reflected:
            for key,value in dict(model=mirror.model,view=view,projection=projection,reflectionVP=reflection_vp,reflectedImage=6,enabled=int(active),water=int(mirror.water)).items():self.uniform(self.mirror_program,key,value)
            glActiveTexture(GL_TEXTURE6);glBindTexture(GL_TEXTURE_2D,target['texture']);self.mirror_mesh.draw()
        if state.normals:
            glUseProgram(self.lines);self.uniform(self.lines,'view',view);self.uniform(self.lines,'projection',projection)
            for o in objects:
                if not o.get('inspect',False):continue
                self.uniform(self.lines,'model',o['model']);glBindVertexArray(o['mesh'].line_vao);glDrawArrays(GL_LINES,0,o['mesh'].line_count)

    def _draw_color(self,objects,view,projection,eye,size,state,direction,spot,spot_vp,clip_plane=None):
        glViewport(0,0,*size);glClearColor(*state.sky,1);glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)
        p=self.program;glUseProgram(p)
        values=dict(view=view,projection=projection,lightVP=self.light_vp,eye=eye,
                    lightDir=direction,sunColor=state.sun_color,ambient=state.ambient,
                    sunPower=state.sun_power,pointPower=state.point_power,
                    lighting=state.lighting,shadows=state.shadows,flatMode=state.flat,shadowMap=0,
                    spotVP=spot_vp,spotPosition=spot,spotColor=state.lamp_color,spotPower=state.lamp_power,spotShadow=1,
                    colorMaps=2,normalMaps=3,roughMaps=4,environmentMap=5,useTextures=state.textures,useNormals=state.bump,
                    useEnvironment=state.reflections,modelMode=state.shading,debugMode=state.debug,roughOverride=state.rough_override,exposure=state.exposure,
                    clipEnabled=clip_plane is not None,clipPlane=tuple(clip_plane) if clip_plane is not None else (0.,0.,0.,1.),
                    spotTarget=(0,1,0) if getattr(state,'scene','village')!='village' else (26,1,0),
                    point0=(-5.6,4.6,5) if getattr(state,'scene','village')!='village' else (-10,3.5,2),
                    point1=(5.6,4.6,5) if getattr(state,'scene','village')!='village' else (3.6,3.5,3.5),
                    point2=(0,5,-5) if getattr(state,'scene','village')!='village' else (12,3.8,-2))
        for k,v in values.items():self.uniform(p,k,v)
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,self.shadow_tex)
        glActiveTexture(GL_TEXTURE1);glBindTexture(GL_TEXTURE_2D,self.spot_tex)
        for i,tex in enumerate(self.material_textures):glActiveTexture(GL_TEXTURE2+i);glBindTexture(GL_TEXTURE_2D_ARRAY,tex)
        glActiveTexture(GL_TEXTURE5);glBindTexture(GL_TEXTURE_CUBE_MAP,self.env_tex)
        if not self.validated:
            glValidateProgram(p)
            if not glGetProgramiv(p,GL_VALIDATE_STATUS):raise RuntimeError(glGetProgramInfoLog(p))
            self.validated=True
        if state.wire:glPolygonMode(GL_FRONT_AND_BACK,GL_LINE)
        current_wire=state.wire
        for o in objects:
            desired_wire=state.wire or o.get('wire',False)
            if desired_wire!=current_wire:
                glPolygonMode(GL_FRONT_AND_BACK,GL_LINE if desired_wire else GL_FILL);current_wire=desired_wire
            for k,v in dict(model=o['model'],color=o['color'],metallic=o.get('metal',0.),roughness=o.get('rough',.35),emission=float(o.get('emit',0.)),material=o.get('material',0),labObject=o.get('lab',False)).items():self.uniform(p,k,v)
            o['mesh'].draw()
        glPolygonMode(GL_FRONT_AND_BACK,GL_FILL)

    def _draw_mirror_depth(self):
        for mirror in self.scene_mirrors:
            self.uniform(self.depth,'model',mirror.model);self.mirror_mesh.draw()

    def _ensure_mirror_targets(self,size):
        desired=(max(128,int(size[0]*.75)),max(128,int(size[1]*.75)))
        if desired==self.mirror_size and len(self.mirror_targets)==len(self.scene_mirrors):return
        self._free_mirror_targets();self.mirror_size=desired
        for mirror in self.scene_mirrors:
            texture=glGenTextures(1);glBindTexture(GL_TEXTURE_2D,texture)
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGB8,*desired,0,GL_RGB,GL_UNSIGNED_BYTE,None)
            for prop in [GL_TEXTURE_MIN_FILTER,GL_TEXTURE_MAG_FILTER]:glTexParameteri(GL_TEXTURE_2D,prop,GL_LINEAR)
            for prop in [GL_TEXTURE_WRAP_S,GL_TEXTURE_WRAP_T]:glTexParameteri(GL_TEXTURE_2D,prop,GL_CLAMP_TO_EDGE)
            fbo=glGenFramebuffers(1);glBindFramebuffer(GL_FRAMEBUFFER,fbo)
            depth=glGenRenderbuffers(1);glBindRenderbuffer(GL_RENDERBUFFER,depth)
            glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH_COMPONENT24,*desired)
            glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0)
            glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth)
            glDrawBuffer(GL_COLOR_ATTACHMENT0);glReadBuffer(GL_COLOR_ATTACHMENT0)
            if glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE:raise RuntimeError('Framebuffer del espejo incompleto')
            self.mirror_targets.append(dict(fbo=fbo,texture=texture,depth=depth))
        glBindFramebuffer(GL_FRAMEBUFFER,0)

    def _free_mirror_targets(self):
        for target in self.mirror_targets:
            glDeleteTextures([target['texture']]);glDeleteFramebuffers(1,[target['fbo']]);glDeleteRenderbuffers(1,[target['depth']])
        self.mirror_targets=[]

    def overlay(self,surface):
        glDisable(GL_DEPTH_TEST);glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA)
        glUseProgram(self.hud);glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,self.hud_tex)
        data=pygame.image.tobytes(surface,'RGBA',True)
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA,*surface.get_size(),0,GL_RGBA,GL_UNSIGNED_BYTE,data)
        glUniform1i(glGetUniformLocation(self.hud,'image'),0);glBindVertexArray(self.hud_vao);glDrawArrays(GL_TRIANGLE_STRIP,0,4)
        glDisable(GL_BLEND);glEnable(GL_DEPTH_TEST)

    def close(self):
        self.book.close()
        self._free_mirror_targets();self.mirror_mesh.close()
        for p in [self.program,self.depth,self.hud,self.lines,self.mirror_program]:glDeleteProgram(p)
        glDeleteTextures([self.shadow_tex,self.hud_tex,self.spot_tex,self.env_tex]+self.material_textures);glDeleteFramebuffers(2,[self.fbo,self.spot_fbo])
        glDeleteBuffers(1,[self.hud_vbo]);glDeleteVertexArrays(1,[self.hud_vao])
