"Calcula oclusión ambiental desde la profundidad y la suaviza respetando los bordes."

import ctypes
import numpy as np
from OpenGL.GL import *
from OpenGL.GL.shaders import compileShader, compileProgram
from escenario.edificios.castle_layout import SCALE as CASTLE_SCALE
from renderizado.gl_fast import _prototype
from renderizado.render_targets import _texture
RADIUS = 1.6
STRENGTH = 4.5
MAX_DARK = 0.3
TINT = (0.82, 0.95, 1.18)
BIAS = 0.15
SAMPLES = 16
MAX_PIXELS = 220.0

def contact_radius(state):
    '''Radio en unidades del mundo según la escena (el castillo está escalado por castle_layout.SCALE).'''

    return RADIUS * (CASTLE_SCALE if getattr(state, 'scene', 'village') == 'castle' else 1.0)

_FULLSCREEN = '#version 330 core\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}\n'
_COMMON = '#version 330 core\nuniform sampler2D depthMap;uniform mat4 invProjection;uniform vec2 fullSize;\nfloat depthAt(ivec2 p){return texelFetch(depthMap,clamp(p,ivec2(0),ivec2(fullSize)-1),0).r;}\nvec3 viewFrom(vec2 pixel,float d){\n vec4 v=invProjection*vec4(pixel/fullSize*2.-1.,d*2.-1.,1.);return v.xyz/v.w;}\nvec3 viewAt(ivec2 p){return viewFrom(vec2(p)+.5,depthAt(p));}\nconst float SKY_Z=-1e6;\n'
_AO_FRAG = _COMMON + '\nuniform mat4 projection;uniform float radius;\nout vec2 result;\nconst int SAMPLES=%d;const float BIAS=%r,MAX_PIXELS=%r;\nvoid main(){\n ivec2 p=ivec2(gl_FragCoord.xy)*2;\n float d=depthAt(p);\n if(d>=1.){result=vec2(0.,SKY_Z);return;}\n vec3 P=viewFrom(vec2(p)+.5,d);\n // Normal desde la profundidad: en cada eje se usa el vecino más parecido, así los bordes no la tuercen.\n vec3 r=viewAt(p+ivec2(1,0))-P,l=P-viewAt(p-ivec2(1,0));\n vec3 u=viewAt(p+ivec2(0,1))-P,b=P-viewAt(p-ivec2(0,1));\n vec3 N=normalize(cross(abs(r.z)<abs(l.z)?r:l,abs(u.z)<abs(b.z)?u:b));\n vec3 toEye=viewFrom(vec2(p)+.5,0.)-P;\n if(dot(N,toEye)<0.)N=-N;\n // Radio del disco en píxeles: el radio del mundo proyectado a la distancia de este punto.\n float w=(projection*vec4(P,1.)).w;\n float pixels=min(radius*projection[1][1]/w*fullSize.y*.5,MAX_PIXELS);\n if(pixels<1.5){result=vec2(0.,P.z);return;}\n // Ruido por píxel (gradiente entrelazado): gira la espiral; el desenfoque lo borra después.\n float noise=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n float angle=noise*6.2831853,step2=1./float(SAMPLES);\n float R2=radius*radius,occlusion=0.;\n for(int i=0;i<SAMPLES;i++){\n  float t=(float(i)+fract(noise*3.7+.5))*step2;\n  vec2 dir=vec2(cos(angle),sin(angle));angle+=2.3999632;\n  ivec2 q=p+ivec2(dir*t*pixels);\n  if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,ivec2(fullSize))))continue;   // fuera de la imagen\n  float sd=depthAt(q);\n  if(sd>=1.)continue;                                   // el cielo no ocluye\n  vec3 v=viewFrom(vec2(q)+.5,sd)-P;\n  float dist2=dot(v,v);\n  if(dist2<1e-8)continue;\n  float cosine=dot(v,N)*inversesqrt(dist2);\n  occlusion+=max(cosine-BIAS,0.)*max(1.-dist2/R2,0.);\n }\n result=vec2(occlusion*step2/(1.-BIAS),P.z);\n}\n' % (SAMPLES, BIAS, MAX_PIXELS)
_BLUR_FRAG = '#version 330 core\nuniform sampler2D aoMap;\nout vec2 result;\nconst ivec2 direction=ivec2(%d,%d);\nvoid main(){\n ivec2 p=ivec2(gl_FragCoord.xy),last=textureSize(aoMap,0)-1;\n vec2 c=texelFetch(aoMap,p,0).rg;\n if(c.g<-1e5){result=c;return;}\n float sum=0.,total=0.;\n for(int i=-4;i<=4;i++){\n  vec2 s=texelFetch(aoMap,clamp(p+direction*i,ivec2(0),last),0).rg;\n  float tolerance=.02*abs(c.g)*(1.+.5*abs(float(i)));\n  float w=exp(-float(i*i)/12.)*max(1.-abs(s.g-c.g)/tolerance,0.);\n  sum+=s.r*w;total+=w;\n }\n result=vec2(sum/max(total,1e-4),c.g);\n}\n'
_UPSAMPLE_FRAG = _COMMON + '\nuniform sampler2D aoMap;\nout vec4 frag;\nconst float strength=%r,minimum=%r;const vec3 tint=vec3(%r,%r,%r);\nvoid main(){\n ivec2 p=ivec2(gl_FragCoord.xy);\n float d=depthAt(p);\n if(d>=1.){frag=vec4(1.);return;}\n float z=viewFrom(vec2(p)+.5,d).z;\n ivec2 last=textureSize(aoMap,0)-1;\n vec2 h=vec2(p)*.5;            // el texel k de media resolución se calculó en el píxel 2k\n ivec2 base=ivec2(floor(h));vec2 f=h-vec2(base);\n float sum=0.,total=0.,nearest=1e9,fallback=0.;\n for(int k=0;k<4;k++){\n  ivec2 o=ivec2(k&1,k>>1);\n  vec2 s=texelFetch(aoMap,clamp(base+o,ivec2(0),last),0).rg;\n  float bil=(o.x==1?f.x:1.-f.x)*(o.y==1?f.y:1.-f.y);\n  float dz=abs(s.g-z);\n  float w=bil*exp(-dz/(.015*abs(z)+1e-3))+1e-5*bil;\n  if(dz<nearest){nearest=dz;fallback=s.r;}\n  sum+=s.r*w;total+=w;\n }\n float occlusion=total>1e-3?sum/total:fallback;\n float factor=max(1.-strength*occlusion,minimum);\n frag=vec4(pow(vec3(factor),tint),1.);\n}\n' % (STRENGTH, MAX_DARK, *TINT)

def _program(fragment):
    return compileProgram(compileShader(_FULLSCREEN, GL_VERTEX_SHADER), compileShader(fragment, GL_FRAGMENT_SHADER), validate=False)

def _target(texture):
    fbo = glGenFramebuffers(1)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo)
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0)
    glDrawBuffer(GL_COLOR_ATTACHMENT0)
    if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError('Framebuffer incompleto: sombras de contacto')
    return int(fbo)

class _Calls:
    '''Las llamadas de cada cuadro, directas por ctypes (como gl_fast); PyOpenGL si no se pueden obtener.'''

    def __init__(self):
        u, i, f, ptr = ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_void_p
        signatures = dict(glUseProgram=(u,), glBindFramebuffer=(u, u), glBindTexture=(u, u), glActiveTexture=(u,), glViewport=(i, i, i, i), glDrawArrays=(u, i, i), glEnable=(u,), glDisable=(u,), glBindVertexArray=(u,), glUniform1f=(i, f), glUniformMatrix4fv=(i, i, ctypes.c_ubyte, ptr))
        try:
            for name, args in signatures.items():
                setattr(self, name, _prototype(name, *args))
        except (OSError, AttributeError, TypeError):
            import OpenGL.GL as GL
            for name in signatures:
                setattr(self, name, getattr(GL, name))
            self.glUniformMatrix4fv = lambda loc, n, t, p: GL.glUniformMatrix4fv(loc, n, t, ctypes.cast(p, ctypes.POINTER(ctypes.c_float)))


class ContactShadows:
    '''Calcula, a partir de la profundidad resuelta, la textura `texture` (factor RGB por píxel).'''

    def __init__(self):
        self.ao_program = _program(_AO_FRAG)
        self.blur_programs = [_program(_BLUR_FRAG % d) for d in ((1, 0), (0, 1))]
        self.upsample_program = _program(_UPSAMPLE_FRAG)
        self.programs = [self.ao_program, *self.blur_programs, self.upsample_program]
        for p in self.programs:
            glUseProgram(p)
            for name, unit in (('depthMap', 0), ('aoMap', 1)):
                location = glGetUniformLocation(p, name)
                if location >= 0:
                    glUniform1i(location, unit)
        glUseProgram(0)
        self.locations = {name: glGetUniformLocation(self.ao_program, name) for name in ('invProjection', 'projection', 'radius')}
        self.upsample_inverse = glGetUniformLocation(self.upsample_program, 'invProjection')
        self.vao = int(glGenVertexArrays(1))
        self.gl = _Calls()
        self.size = None
        self.textures, self.fbos = [], []
        self.texture = None

    def _resize(self, size):
        self._free()
        self.size = tuple(size)
        self.half = (size[0] + 1) // 2, (size[1] + 1) // 2
        self.textures = [int(_texture(GL_RG32F, self.half, GL_RG, GL_FLOAT, GL_NEAREST)), int(_texture(GL_RG32F, self.half, GL_RG, GL_FLOAT, GL_NEAREST)), int(_texture(GL_RGBA8, size, GL_RGBA, GL_UNSIGNED_BYTE, GL_NEAREST))]
        self.fbos = [_target(t) for t in self.textures]
        self.texture = self.textures[2]
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        for p in self.ao_program, self.upsample_program:
            glUseProgram(p)
            glUniform2f(glGetUniformLocation(p, 'fullSize'), float(size[0]), float(size[1]))
        glUseProgram(0)

    def compute(self, depth_texture, projection, size, state):
        '''Deja en `self.texture` el factor de contacto para este cuadro y lo devuelve.'''

        if self.size != tuple(size):
            self._resize(size)
        gl, loc = self.gl, self.locations
        projection = np.ascontiguousarray(projection, np.float32)
        inverse = np.ascontiguousarray(np.linalg.inv(projection.astype(np.float64)), np.float32)
        gl.glDisable(GL_DEPTH_TEST)
        gl.glBindVertexArray(self.vao)
        gl.glActiveTexture(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, int(depth_texture))
        gl.glActiveTexture(GL_TEXTURE1)
        gl.glUseProgram(self.ao_program)
        gl.glUniformMatrix4fv(loc['invProjection'], 1, 1, inverse.ctypes.data)
        gl.glUniformMatrix4fv(loc['projection'], 1, 1, projection.ctypes.data)
        gl.glUniform1f(loc['radius'], contact_radius(state))
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbos[0])
        gl.glViewport(0, 0, *self.half)
        gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        for program, source, target in zip(self.blur_programs, (0, 1), (1, 0)):
            gl.glUseProgram(program)
            gl.glBindTexture(GL_TEXTURE_2D, self.textures[source])
            gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbos[target])
            gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        gl.glUseProgram(self.upsample_program)
        gl.glUniformMatrix4fv(self.upsample_inverse, 1, 1, inverse.ctypes.data)
        gl.glBindTexture(GL_TEXTURE_2D, self.textures[0])
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self.fbos[2])
        gl.glViewport(0, 0, *self.size)
        gl.glDrawArrays(GL_TRIANGLES, 0, 3)
        gl.glBindFramebuffer(GL_FRAMEBUFFER, 0)
        gl.glActiveTexture(GL_TEXTURE0)
        gl.glEnable(GL_DEPTH_TEST)
        return self.texture

    def _free(self):
        if self.textures:
            glDeleteFramebuffers(len(self.fbos), self.fbos)
            glDeleteTextures(self.textures)
        self.textures, self.fbos, self.texture = [], [], None

    def close(self):
        self._free()
        for p in self.programs:
            glDeleteProgram(p)
        glDeleteVertexArrays(1, [self.vao])
