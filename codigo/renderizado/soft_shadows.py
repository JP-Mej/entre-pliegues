"Suaviza las sombras con PCSS sobre los mapas de profundidad del sol y del foco."

from math import (cos, sin, sqrt)
from OpenGL.GL import *
SOFT_SIZES = (4096, 2048)
HARD_SIZES = (2048, 1024)
SUN_MIN_UNIT = 12
SPOT_MIN_UNIT = 13
SUN_COMPARE_UNIT = 14
SPOT_COMPARE_UNIT = 15
MIN_BLOCK = 4
REDUCE_VERT = '#version 330 core\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}\n'
REDUCE_FRAG = '#version 330 core\nuniform sampler2D depthMap;uniform int block;out float nearest;\nvoid main(){\n ivec2 p=ivec2(gl_FragCoord.xy)*block;\n nearest=1.;\n for(int y=0;y<block;y++)for(int x=0;x<block;x++)nearest=min(nearest,texelFetch(depthMap,p+ivec2(x,y),0).r);\n}\n'
SUN_SPREAD = 0.018
SUN_SEARCH = 0.32
SPOT_RADIUS = 0.32
SPOT_SEARCH = 0.45
SEARCH_TAPS = 16
FILTER_TAPS = 24
SMALL_TAPS = 12
MARKER = '// paso2-sombras: aquí soft_shadows.inject() inserta las sombras suaves (PCSS)'
GLSL = '\n// ---- paso2-sombras: sombras suaves PCSS (soft_shadows.py) ----\nuniform sampler2DShadow sunCompare,spotCompare;\nuniform sampler2D sunMin,spotMin;   // mínimos por bloques (ver MIN_BLOCK) para buscar oclusores\nuniform int softShadows;\nuniform float sunSpread,sunSearch,spotRadius,spotSearch;\nuniform mat4 lightVP;\n@DISKS@\n// Ruido de gradiente intercalado: gira el disco de muestras distinto en cada píxel.\nfloat shadowNoise(vec2 shift){return fract(52.9829189*fract(dot(gl_FragCoord.xy+shift,vec2(.06711056,.00583715))));}\nmat2 shadowRotation(vec2 shift){float a=6.2831853*shadowNoise(shift);float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}\n// Plano receptor: cuánto se aleja de la luz la superficie del propio receptor al desplazarse una unidad de\n// mundo en los ejes x/y del mapa. Se calcula con la normal geométrica (sin derivadas de pantalla, que fallan\n// en los bordes de los triángulos). ng va orientada hacia la luz; ray apunta de la luz al punto.\nvec2 receiverSlope(vec3 ng,vec3 ray,vec3 sx,vec3 sy){\n float nr=min(dot(ng,ray),-.24);           // limitado a ~76 grados de inclinación (pendiente 4:1)\n return -vec2(dot(ng,sx),dot(ng,sy))/nr;\n}\nvec3 towardLight(vec3 ng,vec3 l){return dot(ng,l)<0.?-ng:ng;}\n// Sol: proyección ortográfica, la profundidad es lineal. Escalas sacadas de las filas de lightVP.\nfloat softSunVisibility(vec3 ng,vec3 l){\n ng=towardLight(ng,l);\n vec3 a0=.5*vec3(lightVP[0][0],lightVP[1][0],lightVP[2][0]);\n vec3 a1=.5*vec3(lightVP[0][1],lightVP[1][1],lightVP[2][1]);\n vec3 a2=.5*vec3(lightVP[0][2],lightVP[1][2],lightVP[2][2]);\n vec2 uvPerWorld=vec2(length(a0),length(a1));\n float depthPerWorld=length(a2);\n float texelWorld=1./(float(textureSize(shadowMap,0).x)*min(uvPerWorld.x,uvPerWorld.y));\n // Desplazamiento según la normal: más grande cuanto más rasante llega la luz.\n float ndl=dot(ng,l);\n vec3 p=(lightVP*vec4(worldPos+ng*texelWorld*(.5+1.5*sqrt(max(1.-ndl*ndl,0.))),1.)).xyz*.5+.5;\n if(p.z>1.||p.z<0.||any(lessThan(p.xy,vec2(0)))||any(greaterThan(p.xy,vec2(1))))return 1.;\n // Pendiente del receptor en profundidad por unidad de uv.\n vec2 slope=receiverSlope(ng,a2/depthPerWorld,a0/uvPerWorld.x,a1/uvPerWorld.y)*depthPerWorld/uvPerWorld;\n float bias=texelWorld*.8*depthPerWorld+length(slope)*.6/float(textureSize(shadowMap,0).x);\n // 1) Oclusores dentro del radio máximo, con el disco girado por píxel (otro giro que el del filtro).\n // Se leen los mínimos por bloque: el sesgo extra cubre la inclinación del propio receptor dentro del bloque.\n mat2 S=shadowRotation(vec2(23.,41.)),R=shadowRotation(vec2(0));\n vec2 searchUV=sunSearch*uvPerWorld;\n float blockers=0.,sum=0.,searchBias=bias+length(slope)*1.2/float(textureSize(sunMin,0).x);\n for(int i=0;i<SEARCH_TAPS;i++){\n  vec2 o=S*SEARCH_DISK[i]*searchUV;\n  float d=texture(sunMin,p.xy+o).r,zr=p.z+dot(slope,o)-searchBias;\n  if(d<zr){sum+=zr-d;blockers+=1.;}\n }\n // Sin oclusores en el mapa de mínimos: puede quedar uno pegadísimo al receptor (menos que el sesgo del\n // bloque, p. ej. un alero sobre la pared); una muestra exacta en el centro lo confirma o termina aquí.\n // Todo el disco tapado: sombra plena (la penumbra nunca supera ese radio).\n if(blockers==0.&&texture(sunCompare,vec3(p.xy,p.z-bias))>=1.)return 1.;\n if(blockers==float(SEARCH_TAPS))return 0.;\n // 2) Penumbra proporcional a la distancia oclusor-receptor (en unidades de mundo); mínima si está pegado.\n float radius=blockers==0.?texelWorld*1.5:clamp(sunSpread*sum/blockers/depthPerWorld,texelWorld*1.5,sunSearch);\n // 3) PCF con comparación bilineal en un disco girado por píxel, contra el plano del receptor.\n vec2 radiusUV=radius*uvPerWorld;\n float lit=0.;\n if(radius<texelWorld*3.){\n  for(int i=0;i<SMALL_TAPS;i++){\n   vec2 o=R*SMALL_DISK[i]*radiusUV;\n   lit+=texture(sunCompare,vec3(p.xy+o,p.z+dot(slope,o)-bias));\n  }\n  return lit/float(SMALL_TAPS);\n }\n for(int i=0;i<FILTER_TAPS;i++){\n  vec2 o=R*FILTER_DISK[i]*radiusUV;\n  lit+=texture(sunCompare,vec3(p.xy+o,p.z+dot(slope,o)-bias));\n }\n return lit/float(FILTER_TAPS);\n}\n// Foco: proyección perspectiva. La distancia lineal w sale de la propia matriz: z_ndc = a + b/w.\nfloat softSpotVisibility(vec3 ng,vec3 l){\n ng=towardLight(ng,l);\n vec4 r0=vec4(spotVP[0][0],spotVP[1][0],spotVP[2][0],spotVP[3][0]);\n vec4 r1=vec4(spotVP[0][1],spotVP[1][1],spotVP[2][1],spotVP[3][1]);\n vec4 r2=vec4(spotVP[0][2],spotVP[1][2],spotVP[2][2],spotVP[3][2]);\n vec4 r3=vec4(spotVP[0][3],spotVP[1][3],spotVP[2][3],spotVP[3][3]);\n float a=dot(r2.xyz,r3.xyz)/dot(r3.xyz,r3.xyz),b=r2.w-a*r3.w;\n float focal=length(r0.xyz)/length(r3.xyz),size=float(textureSize(spotShadow,0).x);\n float w0=dot(r3,vec4(worldPos,1.));\n if(w0<=0.)return 1.;\n float texelWorld=2.*w0/(focal*size),ndl=dot(ng,l);\n vec4 c=spotVP*vec4(worldPos+ng*texelWorld*(.5+1.5*sqrt(max(1.-ndl*ndl,0.))),1.);\n if(c.w<=0.)return 1.;\n vec3 p=c.xyz/c.w*.5+.5;\n if(p.z>1.||p.z<0.||any(lessThan(p.xy,vec2(0)))||any(greaterThan(p.xy,vec2(1))))return 1.;\n float w=c.w,uvPerWorld=.5*focal/w;\n // Pendiente del receptor en unidades de mundo de w por unidad de uv (aproximación local).\n vec2 slope=receiverSlope(ng,-l,normalize(r0.xyz),normalize(r1.xyz))/uvPerWorld;\n float bias=texelWorld*.8+length(slope)*.6/size;\n mat2 S=shadowRotation(vec2(23.,41.)),R=shadowRotation(vec2(0));\n float blockers=0.,sum=0.,searchBias=bias+length(slope)*1.2/float(textureSize(spotMin,0).x);\n for(int i=0;i<SEARCH_TAPS;i++){\n  vec2 o=S*SEARCH_DISK[i]*spotSearch*uvPerWorld;\n  float d=texture(spotMin,p.xy+o).r,wr=w+dot(slope,o)-searchBias;\n  float wb=b/(d*2.-1.-a);\n  if(wb<wr){sum+=wb/wr;blockers+=1.;}\n }\n if(blockers==0.&&texture(spotCompare,vec3(p.xy,.5*(a+b/max(w-bias,.01))+.5))>=1.)return 1.;\n if(blockers==float(SEARCH_TAPS))return 0.;\n // Fuente de tamaño spotRadius: penumbra = radio * (receptor - oclusor) / oclusor.\n float ratio=blockers==0.?1.:sum/blockers;\n float radius=clamp(spotRadius*(1.-ratio)/max(ratio,.02),texelWorld*1.5,spotSearch);\n float lit=0.;\n int taps=radius<texelWorld*3.?SMALL_TAPS:FILTER_TAPS;\n for(int i=0;i<taps;i++){\n  vec2 o=R*(taps==SMALL_TAPS?SMALL_DISK[i]:FILTER_DISK[i])*radius*uvPerWorld;\n  float wr=max(w+dot(slope,o)-bias,.01);\n  lit+=texture(spotCompare,vec3(p.xy+o,.5*(a+b/wr)+.5));\n }\n return lit/float(taps);\n}\n// ---- fin paso2-sombras ----\n'

def _disk(name, count):
    '''Disco de Vogel (espiral del ángulo áureo) como arreglo constante de GLSL: muestras repartidas
    uniformemente en el círculo unidad, calculadas aquí para no gastar senos y cosenos por píxel.'''

    points = []
    for i in range(count):
        r, a = sqrt((i + 0.5) / count), i * 2.39996323
        points.append(f'vec2({r * cos(a):.5f},{r * sin(a):.5f})')
    return f'const vec2 {name}[{count}]=vec2[{count}]({",".join(points)});'

def inject(source):
    '''Inserta las funciones GLSL en material.frag en la línea marcada.'''

    if MARKER not in source:
        raise RuntimeError('material.frag no tiene la marca de paso2-sombras')
    disks = []
    for name, count in ('SEARCH', SEARCH_TAPS), ('FILTER', FILTER_TAPS), ('SMALL', SMALL_TAPS):
        disks += [f'const int {name}_TAPS={count};', _disk(name + '_DISK', count)]
    disks = '\n'.join(disks)
    return source.replace(MARKER, GLSL.replace('@DISKS@', disks))

def _min_target(size):
    '''Textura R32F de resolución reducida con su framebuffer, para el mapa de mínimos.'''

    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, size, size, 0, GL_RED, GL_FLOAT, None)
    for prop in GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER:
        glTexParameteri(GL_TEXTURE_2D, prop, GL_NEAREST)
    for prop in GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T:
        glTexParameteri(GL_TEXTURE_2D, prop, GL_CLAMP_TO_BORDER)
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, [1, 1, 1, 1])
    fbo = glGenFramebuffers(1)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo)
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0)
    if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError('Framebuffer de mínimos de sombra incompleto')
    glBindFramebuffer(GL_FRAMEBUFFER, 0)
    return tex, fbo, size

def _compare_sampler():
    sampler = glGenSamplers(1)
    glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER)
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER)
    glSamplerParameterfv(sampler, GL_TEXTURE_BORDER_COLOR, [1, 1, 1, 1])
    glSamplerParameteri(sampler, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE)
    glSamplerParameteri(sampler, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL)
    return sampler

class SoftShadows:
    '''Tamaño de los mapas según el modo, mapas de mínimos, muestreadores con comparación y uniformes.'''

    def __init__(self, renderer):
        from OpenGL.GL.shaders import compileProgram, compileShader
        self.renderer = renderer
        self.sizes = HARD_SIZES
        self.min_targets = []
        self.samplers = [_compare_sampler(), _compare_sampler()]
        self.reduce_program = compileProgram(compileShader(REDUCE_VERT, GL_VERTEX_SHADER), compileShader(REDUCE_FRAG, GL_FRAGMENT_SHADER), validate=False)
        p = renderer.program
        glUseProgram(p)
        for name, unit in ('sunCompare', SUN_COMPARE_UNIT), ('spotCompare', SPOT_COMPARE_UNIT), ('sunMin', SUN_MIN_UNIT), ('spotMin', SPOT_MIN_UNIT):
            glUniform1i(renderer.location(p, name), unit)
        glUseProgram(self.reduce_program)
        glUniform1i(glGetUniformLocation(self.reduce_program, 'depthMap'), 0)
        glUniform1i(glGetUniformLocation(self.reduce_program, 'block'), MIN_BLOCK)
        glUseProgram(0)

    def soft(self, state):
        return getattr(state, 'soft_shadows', True)

    def prepare(self, state):
        '''Reserva de nuevo los mapas si cambió el modo. Devuelve (tamaño del sol, tamaño del foco).'''

        sizes = SOFT_SIZES if self.soft(state) else HARD_SIZES
        if sizes != self.sizes:
            r = self.renderer
            glDeleteTextures([r.shadow_tex, r.spot_tex])
            glDeleteFramebuffers(2, [r.fbo, r.spot_fbo])
            r.shadow_tex, r.fbo = r._depth_target(sizes[0], 'Shadow framebuffer incompleto')
            r.spot_tex, r.spot_fbo = r._depth_target(sizes[1], 'Spot framebuffer incompleto')
            self._free_min_targets()
            if sizes == SOFT_SIZES:
                self.min_targets = [_min_target(sizes[0] // MIN_BLOCK), _min_target(sizes[1] // MIN_BLOCK)]
            self.sizes = sizes
        return self.sizes

    def reduce(self, state, spot=True):
        "Calcula mapas de profundidad mínima para buscar oclusores; spot activa el mapa del foco."

        if not self.min_targets or not self.soft(state):
            return
        r = self.renderer
        maps = [(r.shadow_tex, self.min_targets[0])]
        if spot and state.lamp_power > 0:
            maps.append((r.spot_tex, self.min_targets[1]))
        glUseProgram(self.reduce_program)
        glDisable(GL_DEPTH_TEST)
        glActiveTexture(GL_TEXTURE0)
        glBindVertexArray(r.empty_vao)
        for source, (_, fbo, size) in maps:
            glBindFramebuffer(GL_FRAMEBUFFER, fbo)
            glViewport(0, 0, size, size)
            glBindTexture(GL_TEXTURE_2D, source)
            glDrawArrays(GL_TRIANGLES, 0, 3)
        glEnable(GL_DEPTH_TEST)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def bind(self, state):
        '''Uniformes y texturas de las sombras suaves para el programa de materiales (ya en uso).'''

        r, p = self.renderer, self.renderer.program
        soft = self.soft(state) and self.sizes == SOFT_SIZES and bool(self.min_targets)
        scale = 1.0
        if getattr(state, 'scene', 'village') == 'castle':
            from escenario.edificios.castle_layout import SCALE
            scale = SCALE
        for name, value in ('softShadows', int(soft)), ('sunSpread', SUN_SPREAD), ('sunSearch', SUN_SEARCH * scale), ('spotRadius', SPOT_RADIUS * scale), ('spotSearch', SPOT_SEARCH * scale):
            r.uniform(p, name, value)
        for unit, tex, sampler in (SUN_COMPARE_UNIT, r.shadow_tex, self.samplers[0]), (SPOT_COMPARE_UNIT, r.spot_tex, self.samplers[1]):
            glActiveTexture(GL_TEXTURE0 + unit)
            glBindTexture(GL_TEXTURE_2D, tex)
            glBindSampler(unit, sampler)
        if soft:
            for unit, (tex, _, _) in zip((SUN_MIN_UNIT, SPOT_MIN_UNIT), self.min_targets):
                glActiveTexture(GL_TEXTURE0 + unit)
                glBindTexture(GL_TEXTURE_2D, tex)
        glActiveTexture(GL_TEXTURE0)

    def _free_min_targets(self):
        for tex, fbo, _ in self.min_targets:
            glDeleteTextures([tex])
            glDeleteFramebuffers(1, [fbo])
        self.min_targets = []

    def close(self):
        self._free_min_targets()
        glDeleteSamplers(2, self.samplers)
        glDeleteProgram(self.reduce_program)
