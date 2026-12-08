"Aplica fondo, profundidad de campo y acabado de color a la escena de maqueta."

import time
import numpy as np
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
APERTURE_NEAR = 0.22
APERTURE_FAR = 0.65
FOCUS_NEAR, FOCUS_FAR = 12.0, 45.0
MAX_COC_FRACTION = 0.008
BLUR_SAMPLES = 32
FOCUS_SPEED = 5.0
FOCUS_FALLBACK = 40.0
BACKDROP_DESATURATE = 0.0
BACKDROP_TOP = 0.8
BACKDROP_BOTTOM = 1.06
BACKDROP_GLOW = 0.3
BACKDROP_GLOW_FLOOR = (0.045, 0.04, 0.034)
GLOW_CENTER = (0.5, 0.56)
BACKDROP_SHADOW = 0.4
WARM = (1.0175, 1.0, 0.9775)
LIFT = (0.011, 0.009, 0.007)
SATURATION = 1.04
VIGNETTE = 0.16
GRAIN = 0.01
_VERT = '#version 330 core\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}\n'
_LENS = '\nuniform mat4 miniInvProjection;   // inversa de la proyección: profundidad de pantalla -> distancia a la cámara\nuniform vec2 miniFullSize;        // tamaño de la imagen completa en píxeles\nuniform vec4 miniLens;            // apertura cerca, apertura lejos, foco "cerca", foco "lejos"\nuniform float miniMaxCoc;         // radio máximo de desenfoque en píxeles de pantalla completa\nfloat miniViewDepth(vec2 uv,float d){\n vec4 q=miniInvProjection*vec4(uv*2.-1.,d*2.-1.,1.);\n return max(-q.z/q.w,1e-3);\n}\n// Radio de desenfoque con signo: negativo delante del plano de foco, positivo detrás.\nfloat miniCoc(float z,float zf){\n float aperture=mix(miniLens.x,miniLens.y,smoothstep(miniLens.z,miniLens.w,zf));\n return clamp((1.-zf/z)*aperture,-1.,1.)*miniMaxCoc;\n}\n'
_BACKDROP = '\nuniform vec3 miniBackTop,miniBackBottom,miniBackGlow;\nuniform vec2 miniGlowCenter;\nuniform float miniShadow;\nuniform sampler2D miniMask;       // cobertura de la geometría a 1/4 de resolución, con mipmaps\nvec3 miniBackdrop(vec2 uv){\n float aspect=miniFullSize.x/miniFullSize.y;\n vec3 c=mix(miniBackBottom,miniBackTop,smoothstep(0.,1.,uv.y));\n vec2 d=(uv-miniGlowCenter)*vec2(aspect,1.);\n c+=miniBackGlow*exp(-dot(d,d)*2.2);\n // Sombra difusa del libro: la luz viene de arriba, así que cada punto mira la máscara un poco más arriba.\n vec2 s=uv+vec2(0.,.035);\n float m=.55*textureLod(miniMask,s,3.).r+.45*textureLod(miniMask,s+vec2(0.,.03),4.5).r;\n c*=1.-miniShadow*m;\n return -log(max(1.-pow(clamp(c,0.,.985),vec3(2.2)),vec3(1e-4)));\n}\n'
_MASK_FRAG = '#version 330 core\nuniform sampler2D sceneDepth;\nout vec4 frag;\nvoid main(){\n ivec2 base=ivec2(gl_FragCoord.xy)*4+1;ivec2 lim=textureSize(sceneDepth,0)-1;\n float m=0.;\n for(int i=0;i<4;i++)m+=texelFetch(sceneDepth,min(base+2*ivec2(i&1,i>>1),lim),0).r<1.?.25:0.;\n frag=vec4(m);\n}\n'
_FOCUS_FRAG = '#version 330 core\nuniform sampler2D sceneDepth,previousFocus;\nuniform vec2 focusPoint;          // punto de enfoque en coordenadas de pantalla (0..1)\nuniform float blend,fallback;\nuniform float hint;               // distancia al objetivo de la cámara si se conoce (0 = medir en la imagen)\nout vec4 frag;\n' + _LENS + '\nvoid main(){\n float aspect=miniFullSize.x/miniFullSize.y;\n float inverse=0.,weight=0.;\n for(int i=0;i<25;i++){\n  float r=.045*sqrt(float(i)/24.);float a=float(i)*2.39996323;\n  vec2 uv=clamp(focusPoint+r*vec2(cos(a)/aspect,sin(a)),vec2(0.),vec2(1.));\n  float d=textureLod(sceneDepth,uv,0.).r;\n  if(d>=1.)continue;\n  float w=1.-r*12.;               // el centro pesa más que el borde del círculo\n  inverse+=w/miniViewDepth(uv,d);weight+=w;\n }\n float previous=texelFetch(previousFocus,ivec2(0),0).r;\n float z=hint>0.?hint:weight>0.?weight/inverse:(blend>=1.?fallback:previous);\n frag=vec4(blend>=1.?z:mix(previous,z,blend));\n}\n'
_PREPARE_FRAG = '#version 330 core\nuniform sampler2D sceneColor,sceneDepth,miniFocus;\nuniform sampler2D contactMap;uniform int contactEnabled;  // sombras de contacto (paso2-contacto)\nout vec4 frag;\n' + _LENS + _BACKDROP + '\nvoid main(){\n ivec2 base=ivec2(gl_FragCoord.xy)*2;ivec2 lim=ivec2(miniFullSize)-1;\n float zf=texelFetch(miniFocus,ivec2(0),0).r;\n vec3 sum=vec3(0.);float nearest=2.,coc=0.;\n for(int i=0;i<4;i++){\n  ivec2 p=min(base+ivec2(i&1,i>>1),lim);vec2 uv=(vec2(p)+.5)/miniFullSize;\n  float d=texelFetch(sceneDepth,p,0).r;\n  vec3 s=texelFetch(sceneColor,p,0).rgb;\n  if(contactEnabled==1)s*=texelFetch(contactMap,p,0).rgb;\n  sum+=d<1.?s:miniBackdrop(uv);\n  if(d<nearest){nearest=d;coc=miniCoc(miniViewDepth(uv,d),zf);}\n }\n frag=vec4(sum*.25,coc);\n}\n'
_BLUR_FRAG = '#version 330 core\nuniform sampler2D miniHalf;\nuniform float radius;             // radio máximo en píxeles de media resolución\nout vec4 frag;\nconst int N=' + str(BLUR_SAMPLES) + ';\nfloat bright(vec3 c){return 1.+.25*min(dot(c,vec3(.2126,.7152,.0722)),6.);}\nvoid main(){\n ivec2 p=ivec2(gl_FragCoord.xy);ivec2 lim=textureSize(miniHalf,0)-1;\n vec4 c0=texelFetch(miniHalf,p,0);float cc=abs(c0.a)*.5;\n float w0=bright(c0.rgb);vec3 sum=c0.rgb*w0;float total=w0,spread=0.;\n for(int i=0;i<N;i++){\n  float r=radius*sqrt((float(i)+.5)/float(N));float a=float(i)*2.39996323;\n  ivec2 q=clamp(p+ivec2(floor(r*vec2(cos(a),sin(a))+.5)),ivec2(0),lim);\n  vec4 s=texelFetch(miniHalf,q,0);float cs=abs(s.a)*.5;\n  bool behind=s.a>c0.a+.25;\n  float cover=clamp((behind?min(cs,cc):cs)-r+1.,0.,1.);\n  float w=cover*bright(s.rgb);\n  sum+=s.rgb*w;total+=w;\n  if(!behind)spread=max(spread,cover*smoothstep(.5,1.5,cs));\n }\n frag=vec4(sum/total,spread);\n}\n'
COMPOSITE_GLSL = _LENS + _BACKDROP + '\nuniform int miniEnabled,miniDof;\nuniform sampler2D miniFocus,miniHalf,miniBlur;\nuniform vec3 miniWarm,miniLift;\nuniform vec3 miniLook;            // saturación, viñeta, grano\n// Color HDR de la escena con telón de estudio y profundidad de campo.\nvec3 miniatureScene(ivec2 p,vec3 c){\n if(miniEnabled==0)return c;\n vec2 uv=(vec2(p)+.5)/miniFullSize;\n float d=texelFetch(sceneDepth,p,0).r;\n if(d>=1.)c=miniBackdrop(uv);\n if(miniDof==0)return c;\n float coc=miniCoc(miniViewDepth(uv,d),texelFetch(miniFocus,ivec2(0),0).r);\n // Subida bilateral desde media resolución: se prefieren los texels con un radio parecido al de este píxel,\n // para que el color de un plano no se cuele en el borde de otro.\n vec2 h=(vec2(p)+.5)*.5-.5;ivec2 b=ivec2(floor(h));vec2 f=h-vec2(b);ivec2 lim=textureSize(miniHalf,0)-1;\n vec3 blur=vec3(0.);float total=0.,spread=0.;\n for(int i=0;i<4;i++){\n  ivec2 o=ivec2(i&1,i>>1);ivec2 q=clamp(b+o,ivec2(0),lim);\n  float bw=(o.x==1?f.x:1.-f.x)*(o.y==1?f.y:1.-f.y);\n  vec4 s=texelFetch(miniBlur,q,0);\n  float w=bw/(.35+abs(texelFetch(miniHalf,q,0).a-coc))+1e-6;\n  blur+=s.rgb*w;total+=w;spread+=s.a*bw;\n }\n float amount=max(smoothstep(.5,1.6,abs(coc)),spread);\n return mix(c,blur/total,amount);\n}\nfloat miniHash(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}\n// Gradación de estudio sobre colores de pantalla (después del tono).\nvec3 miniatureGrade(vec3 c,ivec2 p){\n if(miniEnabled==0)return c;\n vec2 uv=(vec2(p)+.5)/miniFullSize;\n c*=miniWarm;\n float l=dot(c,vec3(.2126,.7152,.0722));\n c=mix(vec3(l),c,miniLook.x);\n c=miniLift+c*(1.-miniLift);\n float aspect=miniFullSize.x/miniFullSize.y;\n float r=length((uv-.5)*vec2(aspect,1.))/length(vec2(aspect,1.)*.5);\n c*=vec3(1.)-miniLook.y*smoothstep(.35,1.05,r)*vec3(.88,1.,1.12);   // esquinas algo más cálidas que azules\n vec2 g=vec2(p);\n c+=(miniHash(g)+miniHash(g+vec2(37.,17.))-1.)*miniLook.z;          // grano triangular, fijo en pantalla\n return clamp(c,0.,1.);\n}\n'

def _program(fragment):
    return compileProgram(compileShader(_VERT, GL_VERTEX_SHADER), compileShader(fragment, GL_FRAGMENT_SHADER), validate=False)

def _texture(internal, size, fmt, kind, min_filter=GL_LINEAR, mag_filter=GL_LINEAR):
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, internal, size[0], size[1], 0, fmt, kind, None)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min_filter)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, mag_filter)
    for prop in GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T:
        glTexParameteri(GL_TEXTURE_2D, prop, GL_CLAMP_TO_EDGE)
    return int(tex)

def _framebuffer(texture):
    fbo = glGenFramebuffers(1)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo)
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0)
    glDrawBuffer(GL_COLOR_ATTACHMENT0)
    if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError('Framebuffer incompleto: miniatura')
    glBindFramebuffer(GL_FRAMEBUFFER, 0)
    return int(fbo)

def backdrop_colors(sky):
    '''Colores de pantalla del telón (arriba, abajo, resplandor) a partir del color de cielo del estado.'''

    sky = np.clip(np.asarray(sky[:3], np.float64), 0, 1)
    luma = float(sky @ (0.2126, 0.7152, 0.0722))
    base = sky * (1 - BACKDROP_DESATURATE) + luma * BACKDROP_DESATURATE
    top = base * BACKDROP_TOP
    bottom = np.clip(base * BACKDROP_BOTTOM, 0, 0.97)
    glow = base * BACKDROP_GLOW + BACKDROP_GLOW_FLOOR
    return tuple(top), tuple(bottom), tuple(glow)

class Miniature:
    '''Pasadas de ambiente (telón, profundidad de campo, gradación). Se crea con el contexto OpenGL activo.'''

    def __init__(self, renderer):
        self.renderer = renderer
        self.mask_program = _program(_MASK_FRAG)
        self.focus_program = _program(_FOCUS_FRAG)
        self.prepare_program = _program(_PREPARE_FRAG)
        self.blur_program = _program(_BLUR_FRAG)
        self.vao = glGenVertexArrays(1)
        self.focus_textures = [_texture(GL_R32F, (1, 1), GL_RED, GL_FLOAT, GL_NEAREST, GL_NEAREST) for _ in range(2)]
        self.focus_fbos = [_framebuffer(t) for t in self.focus_textures]
        self.focus_turn = 0
        self.focus_time = None
        self.size = None
        self.sized = []
        self.enabled = self.dof = False

    def _ensure_size(self, size):
        if self.size == tuple(size):
            return
        self._free_sized()
        self.size = tuple(size)
        w, h = size
        self.half_size = max(1, (w + 1) // 2), max(1, (h + 1) // 2)
        self.mask_size = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
        self.mask = _texture(GL_R8, self.mask_size, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR_MIPMAP_LINEAR)
        glGenerateMipmap(GL_TEXTURE_2D)
        self.half = _texture(GL_RGBA16F, self.half_size, GL_RGBA, GL_FLOAT, GL_NEAREST, GL_NEAREST)
        self.blur = _texture(GL_RGBA16F, self.half_size, GL_RGBA, GL_FLOAT, GL_NEAREST, GL_NEAREST)
        self.mask_fbo, self.half_fbo, self.blur_fbo = (_framebuffer(t) for t in (self.mask, self.half, self.blur))
        self.sized = [self.mask, self.half, self.blur], [self.mask_fbo, self.half_fbo, self.blur_fbo]
        self.focus_time = None

    def _free_sized(self):
        if self.sized:
            textures, fbos = self.sized
            glDeleteTextures(textures)
            glDeleteFramebuffers(len(fbos), fbos)
        self.sized = []

    def _set(self, program, name, value):
        r = self.renderer
        if isinstance(value, (tuple, list, np.ndarray)) and np.shape(value) == (2,):
            glUniform2f(r.location(program, name), float(value[0]), float(value[1]))
            return
        r.uniform(program, name, value)

    def _common(self, program, backdrop=False):
        for name, value in self.lens.items():
            self._set(program, name, value)
        if backdrop:
            for name, value in self.backdrop.items():
                self._set(program, name, value)

    def prepare(self, state, view, projection, size, hdr, contact_map=None):
        '''Pasadas propias, justo después de resolver la escena y antes de la pasada final.'''

        self.enabled = bool(hdr and getattr(state, 'miniature', True))
        self.dof = self.enabled and bool(getattr(state, 'dof', True)) and not getattr(state, 'wire', False)
        if not self.enabled:
            self.focus_time = None
            return
        self._ensure_size(size)
        w, h = size
        projection = np.asarray(projection, np.float64)
        self.lens = dict(miniInvProjection=np.linalg.inv(projection).astype(np.float32), miniFullSize=(float(w), float(h)), miniLens=(APERTURE_NEAR, APERTURE_FAR, FOCUS_NEAR, FOCUS_FAR), miniMaxCoc=MAX_COC_FRACTION * h)
        top, bottom, glow = backdrop_colors(state.sky)
        self.backdrop = dict(miniBackTop=top, miniBackBottom=bottom, miniBackGlow=glow, miniGlowCenter=GLOW_CENTER, miniShadow=BACKDROP_SHADOW, miniMask=5)
        scene = self.renderer.scene_target
        glDisable(GL_DEPTH_TEST)
        glBindVertexArray(self.vao)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, scene.depth)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, scene.color)
        glBindFramebuffer(GL_FRAMEBUFFER, self.mask_fbo)
        glViewport(0, 0, *self.mask_size)
        glUseProgram(self.mask_program)
        self._set(self.mask_program, 'sceneDepth', 1)
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glActiveTexture(GL_TEXTURE5)
        glBindTexture(GL_TEXTURE_2D, self.mask)
        glGenerateMipmap(GL_TEXTURE_2D)
        if self.dof:
            self._focus(state, view, projection)
            glActiveTexture(GL_TEXTURE2)
            glBindTexture(GL_TEXTURE_2D, self.focus_textures[self.focus_turn])
            glBindFramebuffer(GL_FRAMEBUFFER, self.half_fbo)
            glViewport(0, 0, *self.half_size)
            p = self.prepare_program
            glUseProgram(p)
            self._common(p, backdrop=True)
            for name, unit in (('sceneColor', 0), ('sceneDepth', 1), ('miniFocus', 2)):
                self._set(p, name, unit)
            self._set(p, 'contactEnabled', int(contact_map is not None))
            if contact_map is not None:
                glActiveTexture(GL_TEXTURE7)
                glBindTexture(GL_TEXTURE_2D, contact_map)
                glActiveTexture(GL_TEXTURE0)
                self._set(p, 'contactMap', 7)
            glDrawArrays(GL_TRIANGLES, 0, 3)
            glActiveTexture(GL_TEXTURE3)
            glBindTexture(GL_TEXTURE_2D, self.half)
            glBindFramebuffer(GL_FRAMEBUFFER, self.blur_fbo)
            p = self.blur_program
            glUseProgram(p)
            self._set(p, 'miniHalf', 3)
            self._set(p, 'radius', MAX_COC_FRACTION * h * 0.5)
            glDrawArrays(GL_TRIANGLES, 0, 3)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glActiveTexture(GL_TEXTURE0)
        glEnable(GL_DEPTH_TEST)

    def _focus(self, state, view, projection):
        '''Actualiza la distancia de foco en la GPU, suavizada con el tiempo real entre cuadros.'''

        now = time.perf_counter()
        gap = None if self.focus_time is None else now - self.focus_time
        self.focus_time = now
        blend = 1.0 if gap is None or gap > 0.5 else 1 - np.exp(-FOCUS_SPEED * gap)
        clip = projection @ np.array([0.0, 0.0, -10.0, 1.0])
        axis = clip[:2] / clip[3]
        point = np.clip(axis * 0.5 + 0.5, 0.15, 0.85)
        hint = 0.0
        target = getattr(state, 'focus_target', None)
        if target is not None and not getattr(state, 'free', False):
            v = np.asarray(view, np.float64) @ np.array([*np.asarray(target, np.float64)[:3], 1.0])
            c = projection @ v
            if -v[2] > 2.0 and c[3] > 0 and np.abs(c[:2] / c[3] - axis).max() < 0.05:
                hint = float(-v[2])
        previous, target = self.focus_textures[self.focus_turn], 1 - self.focus_turn
        glBindFramebuffer(GL_FRAMEBUFFER, self.focus_fbos[target])
        glViewport(0, 0, 1, 1)
        p = self.focus_program
        glUseProgram(p)
        self._common(p)
        glActiveTexture(GL_TEXTURE2)
        glBindTexture(GL_TEXTURE_2D, previous)
        for name, value in ('sceneDepth', 1), ('previousFocus', 2), ('focusPoint', point), ('blend', float(blend)), ('fallback', FOCUS_FALLBACK), ('hint', hint):
            self._set(p, name, value)
        glDrawArrays(GL_TRIANGLES, 0, 3)
        self.focus_turn = target

    def bind(self, program):
        '''Uniformes y texturas de la pasada final (llamar con el programa final activo).'''

        self._set(program, 'miniEnabled', int(self.enabled))
        self._set(program, 'miniDof', int(self.dof))
        if not self.enabled:
            return
        self._common(program, backdrop=True)
        for name, value in ('miniFocus', 2), ('miniHalf', 3), ('miniBlur', 4), ('miniWarm', WARM), ('miniLift', LIFT), ('miniLook', (SATURATION, VIGNETTE, GRAIN)):
            self._set(program, name, value)
        glActiveTexture(GL_TEXTURE2)
        glBindTexture(GL_TEXTURE_2D, self.focus_textures[self.focus_turn])
        glActiveTexture(GL_TEXTURE3)
        glBindTexture(GL_TEXTURE_2D, self.half)
        glActiveTexture(GL_TEXTURE4)
        glBindTexture(GL_TEXTURE_2D, self.blur)
        glActiveTexture(GL_TEXTURE5)
        glBindTexture(GL_TEXTURE_2D, self.mask)
        glActiveTexture(GL_TEXTURE0)

    def close(self):
        self._free_sized()
        glDeleteTextures(self.focus_textures)
        glDeleteFramebuffers(2, self.focus_fbos)
        for p in self.mask_program, self.focus_program, self.prepare_program, self.blur_program:
            glDeleteProgram(p)
        glDeleteVertexArrays(1, [self.vao])
