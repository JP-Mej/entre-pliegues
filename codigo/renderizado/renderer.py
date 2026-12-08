"Gestiona mallas, shaders y pasadas de sombras, reflejos, escena e interfaz con OpenGL 3.3."
import ctypes
from pathlib import Path
import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GL.shaders import compileShader, compileProgram
from renderizado.contact_shadows import ContactShadows
from renderizado.entry_effect import FRAGMENT as ENTRY_FRAG
from renderizado.gl_fast import FastGL
import renderizado.paper_edges as paper_edges
from renderizado.materials import generate, environment
from renderizado.miniature import COMPOSITE_GLSL, Miniature
from geometria.planar import reflection_matrix
from renderizado.render_targets import ColorTarget, SceneTarget
from renderizado.scene_lighting import scene_lights
import renderizado.texture_quality as texture_quality
import renderizado.soft_shadows as soft_shadows
from aplicacion.recursos import recurso
SHADOW_SIZE = 2048
SPOT_SHADOW_SIZE = 1024
LAB_FLAG = 64.0
INSTANCE_FLOATS = 24
INSTANCE_STRIDE = INSTANCE_FLOATS * 4
_instance_vbo = None
_mesh_groups = {}
_next_group = [0]

def instance_buffer():
    """Búfer compartido con los datos de instancia del cuadro. Todas las mallas lo enlazan en su VAO
    (atributos 3 a 8, uno por instancia); se rellena en cada pasada con los objetos visibles agrupados por malla."""
    global _instance_vbo
    if _instance_vbo is None:
        _instance_vbo = int(glGenBuffers(1))
        glBindBuffer(GL_ARRAY_BUFFER, _instance_vbo)
        filler = np.zeros((64, INSTANCE_FLOATS), np.float32)
        glBufferData(GL_ARRAY_BUFFER, filler.nbytes, filler, GL_STATIC_DRAW)
    return _instance_vbo
# El shader transforma los vértices con las matrices de modelo, vista y proyección.
VERT = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
// Por instancia (dibujo agrupado por malla): filas de la matriz del modelo, color y superficie del objeto.
layout(location=3) in vec4 row0;layout(location=4) in vec4 row1;layout(location=5) in vec4 row2;layout(location=6) in vec4 row3;
layout(location=7) in vec4 instanceColor;layout(location=8) in vec4 instanceSurface;
uniform mat4 model,view,projection,lightVP;
uniform vec3 objectColor;uniform vec4 objectSurface;uniform int instanced;
uniform vec4 clipPlane;uniform int clipEnabled;
out vec3 worldPos; out vec3 N; out vec2 UV; out vec4 lightPos;
flat out vec3 color; flat out vec4 surface;
void main(){mat4 M=instanced==1?transpose(mat4(row0,row1,row2,row3)):model;
color=instanced==1?instanceColor.rgb:objectColor;surface=instanced==1?instanceSurface:objectSurface;
vec4 p=M*vec4(position,1); worldPos=p.xyz;
N=mat3(transpose(inverse(M)))*normal; UV=uv; lightPos=lightVP*p;
gl_ClipDistance[0]=clipEnabled==1?dot(p,clipPlane):1.;
gl_Position=projection*view*p;}
"""
FRAG = paper_edges.inject((recurso('renderizado', 'shaders', 'material.frag')).read_text(encoding='utf-8'))
FRAG = soft_shadows.inject(FRAG)
DEPTH_VERT = """#version 330 core
layout(location=0) in vec3 position;
layout(location=3) in vec4 row0;layout(location=4) in vec4 row1;layout(location=5) in vec4 row2;layout(location=6) in vec4 row3;
uniform mat4 model,lightVP;uniform int instanced;
void main(){mat4 M=instanced==1?transpose(mat4(row0,row1,row2,row3)):model;gl_Position=lightVP*M*vec4(position,1);}
"""
LINES_VERT = """#version 330 core
layout(location=0) in vec3 position;
uniform mat4 model,view,projection;
void main(){gl_Position=projection*view*model*vec4(position,1);}
"""
DEPTH_FRAG = """#version 330 core
void main(){}
"""
HUD_VERT = """#version 330 core
layout(location=0) in vec2 p;out vec2 uv;
void main(){uv=vec2(p.x*.5+.5,.5-p.y*.5);gl_Position=vec4(p,0,1);}
"""
HUD_FRAG = """#version 330 core
in vec2 uv;uniform sampler2D image;out vec4 frag;
void main(){frag=texture(image,uv);}
"""
LINE_FRAG = """#version 330 core
out vec4 frag;void main(){frag=vec4(.2,1.,.8,1.);}
"""
MIRROR_VERT = """#version 330 core
layout(location=0) in vec3 position;
uniform mat4 model,view,projection,reflectionVP;
out vec4 reflectedPosition;out vec3 world;
void main(){vec4 p=model*vec4(position,1);world=p.xyz;reflectedPosition=reflectionVP*p;
gl_Position=projection*view*p;}
"""
MIRROR_FRAG = """#version 330 core
in vec4 reflectedPosition;in vec3 world;
out vec4 frag;uniform sampler2D reflectedImage;uniform int enabled,hdrOutput;
vec3 display(vec3 x){return hdrOutput==1?pow(1.-exp(-max(x,vec3(0))),vec3(1./2.2)):x;}
void main(){
 vec2 uv=reflectedPosition.xy/reflectedPosition.w*.5+.5;
 vec3 base=vec3(.32,.38,.41);
 vec3 reflected=display(texture(reflectedImage,clamp(uv,vec2(.001),vec2(.999))).rgb);
 vec3 c=enabled==1?mix(base,reflected,.98):base;
 if(hdrOutput==1)c=-log(max(1.-pow(c,vec3(2.2)),vec3(1e-4)));
 frag=vec4(c,1.);
}
"""
FULLSCREEN_VERT = """#version 330 core
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}
"""
COMPOSITE_FRAG = """#version 330 core
uniform sampler2D sceneColor,sceneDepth;uniform int passthrough;
uniform sampler2D contactMap;uniform int contactEnabled;  // paso2-contacto
out vec4 frag;
""" + COMPOSITE_GLSL + """
void main(){
 ivec2 p=ivec2(gl_FragCoord.xy);
 vec3 c=texelFetch(sceneColor,p,0).rgb;
 if(passthrough==0){
  if(contactEnabled==1)c*=texelFetch(contactMap,p,0).rgb;  // paso2-contacto
  c=miniatureScene(p,c);  // paso2-ambiente: telón de estudio y profundidad de campo (color HDR)
  c=pow(1.-exp(-max(c,vec3(0))),vec3(1./2.2));
  c=miniatureGrade(c,p);  // paso2-ambiente: gradación, viñeta y grano (colores de pantalla)
 }
 frag=vec4(c,1.);
 gl_FragDepth=texelFetch(sceneDepth,p,0).r;
}
"""

def _program(vertex, fragment, validate=True):
    return compileProgram(compileShader(vertex, GL_VERTEX_SHADER), compileShader(fragment, GL_FRAGMENT_SHADER), validate=validate)

def _to_hdr(color):
    """Color de pantalla -> valor HDR que la pasada final vuelve a convertir en ese mismo color."""
    c = np.clip(np.asarray(color[:3], np.float64), 0, 1) ** 2.2
    return tuple((float(v) for v in -np.log(np.maximum(1 - c, 0.0001))))

def _frustum_planes(view_projection):
    m = np.asarray(view_projection, np.float32)
    planes = np.stack([m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1], m[3] + m[2], m[3] - m[2]])
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)

class Frame:
    """Objetos de un cuadro empaquetados para las pasadas (ver Renderer._pack)."""

# Malla en GPU: el VAO describe atributos, el VBO guarda vértices y el EBO guarda índices.
class Mesh:

    def __init__(self, data):
        v, idx = data
        self.count = len(idx)
        self.vertices = v
        self.indices = idx
        if len(v):
            lo, hi = (v[:, :3].min(0), v[:, :3].max(0))
            self.center = (lo + hi) / 2
            self.half_extent = (hi - lo) / 2
            self.radius = float(np.linalg.norm(v[:, :3] - self.center, axis=1).max())
        else:
            self.center, self.radius = (np.zeros(3, np.float32), 0.0)
            self.half_extent = np.zeros(3, np.float32)
        self.vao = glGenVertexArrays(1)
        self.vao_id = int(self.vao)
        self.group = _next_group[0]
        _next_group[0] += 1
        _mesh_groups[self.group] = (self.vao_id, self.count)
        glBindVertexArray(self.vao)
        self.vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, v.nbytes, v, GL_STATIC_DRAW)
        self.ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL_STATIC_DRAW)
        for loc, size, offset in ((0, 3, 0), (1, 3, 12), (2, 2, 24)):
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, 32, ctypes.c_void_p(offset))
        glBindBuffer(GL_ARRAY_BUFFER, instance_buffer())
        for k in range(6):
            glEnableVertexAttribArray(3 + k)
            glVertexAttribPointer(3 + k, 4, GL_FLOAT, GL_FALSE, INSTANCE_STRIDE, ctypes.c_void_p(16 * k))
            glVertexAttribDivisor(3 + k, 1)
        glBindVertexArray(0)
        sample = np.asarray(v[::max(1, len(v) // 220)], np.float32)
        a = np.zeros((2 * len(sample), 8), np.float32)
        if len(sample):
            a[0::2, :3] = sample[:, :3]
            a[1::2, :3] = sample[:, :3] + sample[:, 3:6] * np.float32(0.18)
        self.line_count = len(a)
        self.line_vao = glGenVertexArrays(1)
        glBindVertexArray(self.line_vao)
        self.line_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.line_vbo)
        glBufferData(GL_ARRAY_BUFFER, a.nbytes, a, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 32, None)

    def draw(self):
        # Dibujo real: usa los vértices del VBO y los índices del EBO.

        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.count, GL_UNSIGNED_INT, None)

    def close(self):
        _mesh_groups.pop(self.group, None)
        glDeleteBuffers(3, [self.vbo, self.ebo, self.line_vbo])
        glDeleteVertexArrays(2, [self.vao, self.line_vao])

class Renderer:

    def __init__(self):
        self.program = _program(VERT, FRAG, validate=False)
        self.entry_program = _program(VERT, ENTRY_FRAG)
        self.depth = _program(DEPTH_VERT, DEPTH_FRAG)
        self.lines = _program(LINES_VERT, LINE_FRAG)
        self.hud = _program(HUD_VERT, HUD_FRAG)
        self.mirror_program = _program(MIRROR_VERT, MIRROR_FRAG)
        self.composite = _program(FULLSCREEN_VERT, COMPOSITE_FRAG, validate=False)
        self.contact = ContactShadows()
        self.contact_map = None
        self.miniature = Miniature(self)
        self.gl = FastGL()
        self.empty_vao = glGenVertexArrays(1)
        vertices = np.array([[-0.5, -0.5, 0, 0, 0, 1, 0, 0], [0.5, -0.5, 0, 0, 0, 1, 1, 0], [0.5, 0.5, 0, 0, 0, 1, 1, 1], [-0.5, 0.5, 0, 0, 0, 1, 0, 1]], np.float32)
        self.mirror_mesh = Mesh((vertices, np.array([0, 1, 2, 0, 2, 3], np.uint32)))
        self.mirror_targets = []
        self.mirror_size = None
        self.mirror_passes = 0
        self.scene_target = None
        self.locations = {}
        self.uniform_values = {}
        self.validated = False
        self.drawn = 0
        self.culled = 0
        self.material_textures = []
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        for data in texture_quality.material_maps():
            tex = glGenTextures(1)
            self.material_textures.append(tex)
            glBindTexture(GL_TEXTURE_2D_ARRAY, tex)
            glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGB8, data.shape[2], data.shape[1], data.shape[0], 0, GL_RGB, GL_UNSIGNED_BYTE, data)
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT)
            glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT)
            glGenerateMipmap(GL_TEXTURE_2D_ARRAY)
            if not texture_quality.low_textures():
                texture_quality.configure_sampler(GL_TEXTURE_2D_ARRAY)
        self.env_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_CUBE_MAP, self.env_tex)
        for i, data in enumerate(environment()):
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_RGB16F, data.shape[1], data.shape[0], 0, GL_RGB, GL_FLOAT, data)
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        for axis in (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R):
            glTexParameteri(GL_TEXTURE_CUBE_MAP, axis, GL_CLAMP_TO_EDGE)
        glGenerateMipmap(GL_TEXTURE_CUBE_MAP)
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)
        self.spot_tex, self.spot_fbo = self._depth_target(SPOT_SHADOW_SIZE, 'Spot framebuffer incompleto')
        self.shadow_tex, self.fbo = self._depth_target(SHADOW_SIZE, 'Shadow framebuffer incompleto')
        self.light_vp = None
        self.soft_shadows = soft_shadows.SoftShadows(self)
        self.hud_textures = [int(t) for t in glGenTextures(2)]
        self.hud_sizes = [None, None]
        self.hud_turn = 0
        for tex in self.hud_textures:
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        self.hud_vao = glGenVertexArrays(1)
        glBindVertexArray(self.hud_vao)
        self.hud_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.hud_vbo)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, None)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_MULTISAMPLE)
        from animaciones.book_transition import BookTransition
        self.book = BookTransition(self)

    @staticmethod
    def _depth_target(size, error):
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, size, size, 0, GL_DEPTH_COMPONENT, GL_FLOAT, None)
        for prop in (GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER):
            glTexParameteri(GL_TEXTURE_2D, prop, GL_NEAREST)
        for prop in (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T):
            glTexParameteri(GL_TEXTURE_2D, prop, GL_CLAMP_TO_BORDER)
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, [1, 1, 1, 1])
        fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex, 0)
        glDrawBuffer(GL_NONE)
        glReadBuffer(GL_NONE)
        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(error)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        return (tex, fbo)

    def location(self, p, name):
        key = (p, name)
        if key not in self.locations:
            self.locations[key] = glGetUniformLocation(p, name)
        return self.locations[key]

    # La caché evita enviar a la GPU valores escalares que no cambiaron.
    def uniform(self, p, name, value):
        loc = self.location(p, name)
        gl = self.gl
        if not isinstance(value, np.ndarray):
            key = (p, name)
            simple = tuple(value) if isinstance(value, list) else value
            if self.uniform_values.get(key, self) == simple:
                return
            self.uniform_values[key] = simple
        if isinstance(value, np.ndarray) and value.shape == (4, 4):
            matrix = np.ascontiguousarray(value, np.float32)
            gl.uniform_matrix4(loc, 1, 1, matrix.ctypes.data)
        elif isinstance(value, (tuple, list, np.ndarray)):
            if len(value) == 4:
                gl.uniform4f(loc, *(float(v) for v in value))
            else:
                gl.uniform3f(loc, *(float(v) for v in value))
        elif isinstance(value, (int, bool)):
            gl.uniform1i(loc, int(value))
        else:
            gl.uniform1f(loc, float(value))

    @staticmethod
    # Agrupar matrices, colores y materiales permite dibujar muchas instancias juntas.
    def _pack(objects):
        """Datos del cuadro en arreglos contiguos: por objeto, su fila de instancia (matriz, color, superficie),
        su grupo (malla y modo alambre: grupo*2 + alambre) y su esfera envolvente en el mundo."""
        n = len(objects)
        frame = Frame()
        frame.objects = objects
        tag = paper_edges.tag
        meshes = [o['mesh'] for o in objects]
        frame.models = np.array([o['model'] for o in objects], np.float32).reshape(n, 4, 4)
        frame.instances = np.empty((n, INSTANCE_FLOATS), np.float32)
        frame.instances[:, :16] = frame.models.reshape(n, 16)
        frame.instances[:, 16:] = np.array([(*o['color'][:3], 0.0, o.get('metal', 0.0), o.get('rough', 0.35), float(o.get('emit', 0.0)), o.get('material', 0) + (LAB_FLAG if o.get('lab', False) else 0.0) + tag(o.get('paper_edge'))) for o in objects], np.float32).reshape(n, 8)
        frame.keys = np.array([m.group * 2 + (1 if o.get('wire', False) else 0) for m, o in zip(meshes, objects)], np.int64)
        centers = np.array([m.center for m in meshes], np.float32).reshape(n, 3)
        radii = np.array([m.radius for m in meshes], np.float32)
        frame.centers = np.einsum('nij,nj->ni', frame.models[:, :3, :3], centers) + frame.models[:, :3, 3]
        frame.radii = radii * np.linalg.norm(frame.models[:, :3, :3], axis=1).max(1) if n else radii
        frame.casts = np.array([o.get('cast', True) for o in objects], bool)
        frame.pads = np.array([bool(o.get('entry_pad')) for o in objects], bool)
        frame.count = n
        frame.cursor = 0
        return frame

    def _begin_instances(self, frame, passes):
        """Reserva (huérfano) el búfer de instancias para todas las pasadas del cuadro."""
        glBindBuffer(GL_ARRAY_BUFFER, instance_buffer())
        glBufferData(GL_ARRAY_BUFFER, max(64, frame.count * passes) * INSTANCE_STRIDE, None, GL_STREAM_DRAW)
        frame.capacity = max(64, frame.count * passes)

    def _instances(self, frame, selection):
        """Sube las instancias de `selection` agrupadas por malla y devuelve [(grupo, instancia base, cantidad)]."""
        if not len(selection):
            return []
        keys = frame.keys[selection]
        order = np.argsort(keys, kind='stable')
        selection, keys = (selection[order], keys[order])
        data = np.ascontiguousarray(frame.instances[selection])
        if frame.cursor + len(selection) > frame.capacity:
            self._begin_instances(frame, 2)
            frame.capacity = frame.count * 2
        base = frame.cursor
        glBindBuffer(GL_ARRAY_BUFFER, instance_buffer())
        glBufferSubData(GL_ARRAY_BUFFER, base * INSTANCE_STRIDE, data.nbytes, data)
        frame.cursor += len(selection)
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        counts = np.diff(np.r_[starts, len(keys)])
        return [((*_mesh_groups[k >> 1], bool(k & 1)), base + s, c) for k, s, c in zip(keys[starts].tolist(), starts.tolist(), counts.tolist())]

    # Dibujo por instancias: una llamada GPU puede representar varios objetos.
    def _draw_groups(self, groups, wire_default=None):
        """Una llamada por grupo de objetos con la misma malla. wire_default: alambre global (None = no tocar)."""
        gl = self.gl
        current = wire_default
        for (vao, count, wire), first, instances in groups:
            if wire_default is not None:
                desired = wire_default or wire
                if desired != current:
                    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if desired else GL_FILL)
                    current = desired
            gl.bind_vertex_array(vao)
            if gl.draw_instanced_base is not None:
                gl.draw_instanced_base(GL_TRIANGLES, count, GL_UNSIGNED_INT, None, instances, first)
            else:
                glBindBuffer(GL_ARRAY_BUFFER, instance_buffer())
                for k in range(6):
                    glVertexAttribPointer(3 + k, 4, GL_FLOAT, GL_FALSE, INSTANCE_STRIDE, ctypes.c_void_p(first * INSTANCE_STRIDE + 16 * k))
                glDrawElementsInstanced(GL_TRIANGLES, count, GL_UNSIGNED_INT, None, instances)
            self.drawn += instances

    # Descartar las esferas envolventes fuera de cámara evita dibujo innecesario.
    def _visible(self, frame, view_projection, clip_plane=None):
        """Índices de los objetos cuya esfera envolvente toca el volumen visible (y el lado útil del espejo)."""
        if not frame.count:
            return np.zeros(0, int)
        planes = _frustum_planes(view_projection)
        inside = (frame.centers @ planes[:, :3].T + planes[:, 3] > -frame.radii[:, None]).all(1)
        if clip_plane is not None:
            inside &= frame.centers @ clip_plane[:3] + clip_plane[3] > -frame.radii
        self.culled += int(len(inside) - inside.sum())
        return np.flatnonzero(inside)

    # Pasadas del cuadro: sombras, reflejos, escena HDR, composición y depuración.
    def render(self, objects, view, projection, eye, size, state, t=0, mirrors=None):
        self.scene_mirrors = [] if mirrors is None else mirrors
        self.entry_time = float(t)
        self.drawn = self.culled = 0
        lights = scene_lights(state)
        self.light_vp = lights.light_vp
        hdr = state.debug == 0
        frame = self._pack(objects)
        self._begin_instances(frame, 3 + len(self.scene_mirrors))
        if state.shadows:
            sun_size, spot_size = self.soft_shadows.prepare(state)
            self._shadow_pass(frame, self.fbo, sun_size, lights.light_vp, (2, 4))
            if lights.spot_power > 0:
                self._shadow_pass(frame, self.spot_fbo, spot_size, lights.spot_vp, (2, 3))
            self.soft_shadows.reduce(state, lights.spot_power > 0)
        self._ensure_mirror_targets(size)
        self.mirror_passes = 0
        reflected = []
        for mirror, target in zip(self.scene_mirrors, self.mirror_targets):
            active = state.mirrors and mirror.visible(projection @ view, eye)
            reflected_view = view @ reflection_matrix(mirror.plane)
            reflected.append((mirror, target, projection @ reflected_view, active))
            if not active:
                continue
            reflected_eye = (reflection_matrix(mirror.plane) @ np.array([*eye, 1], np.float32))[:3]
            clip = mirror.plane.copy()
            clip[3] -= 0.02
            visible = self._visible(frame, projection @ reflected_view, clip)
            glBindFramebuffer(GL_FRAMEBUFFER, target.fbo)
            glEnable(GL_CLIP_DISTANCE0)
            glFrontFace(GL_CW)
            try:
                self._draw_color(frame, visible, reflected_view, projection, reflected_eye, self.mirror_size, state, lights, hdr, clip)
                self._draw_entry_pads(frame, visible, reflected_view, projection, reflected_eye, clip, hdr)
            finally:
                glFrontFace(GL_CCW)
                glDisable(GL_CLIP_DISTANCE0)
                glBindFramebuffer(GL_FRAMEBUFFER, 0)
            self.mirror_passes += 1
        if self.scene_target is None or self.scene_target.size != tuple(size):
            if self.scene_target:
                self.scene_target.close()
            self.scene_target = SceneTarget(size)
        visible = self._visible(frame, projection @ view)
        self.scene_target.bind()
        self._draw_color(frame, visible, view, projection, eye, size, state, lights, hdr)
        glUseProgram(self.mirror_program)
        for mirror, target, reflection_vp, active in reflected:
            for key, value in dict(model=mirror.model, view=view, projection=projection, reflectionVP=reflection_vp, reflectedImage=6, enabled=int(active), hdrOutput=int(hdr)).items():
                self.uniform(self.mirror_program, key, value)
            glActiveTexture(GL_TEXTURE6)
            glBindTexture(GL_TEXTURE_2D, target.texture)
            self.mirror_mesh.draw()
        self.scene_target.resolve()
        self.contact_map = self.contact.compute(self.scene_target.depth, projection, size, state) if hdr and getattr(state, 'ao', True) and (not state.wire) else None
        self.miniature.prepare(state, view, projection, size, hdr, self.contact_map)
        self._composite(size, hdr)
        self._draw_entry_pads(frame, visible, view, projection, eye, None, False)
        if state.normals:
            glUseProgram(self.lines)
            self.uniform(self.lines, 'view', view)
            self.uniform(self.lines, 'projection', projection)
            for o in (objects[i] for i in visible):
                if not o.get('inspect', False):
                    continue
                self.uniform(self.lines, 'model', o['model'])
                glBindVertexArray(o['mesh'].line_vao)
                glDrawArrays(GL_LINES, 0, o['mesh'].line_count)

    def _shadow_pass(self, frame, fbo, size, light_vp, offset):
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        glViewport(0, 0, size, size)
        glClear(GL_DEPTH_BUFFER_BIT)
        glUseProgram(self.depth)
        self.uniform(self.depth, 'lightVP', light_vp)
        self.uniform(self.depth, 'instanced', 1)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(*offset)
        visible = self._visible(frame, light_vp)
        self._draw_groups(self._instances(frame, visible[frame.casts[visible]]))
        self.uniform(self.depth, 'instanced', 0)
        self._draw_mirror_depth()
        glDisable(GL_POLYGON_OFFSET_FILL)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def _composite(self, size, hdr):
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, *size)
        glDepthFunc(GL_ALWAYS)
        glUseProgram(self.composite)
        self.uniform(self.composite, 'sceneColor', 0)
        self.uniform(self.composite, 'sceneDepth', 1)
        self.uniform(self.composite, 'passthrough', int(not hdr))
        self.uniform(self.composite, 'contactMap', 7)
        self.uniform(self.composite, 'contactEnabled', self.contact_map is not None)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.scene_target.color)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self.scene_target.depth)
        self.miniature.bind(self.composite)
        if self.contact_map is not None:
            glActiveTexture(GL_TEXTURE7)
            glBindTexture(GL_TEXTURE_2D, self.contact_map)
            glActiveTexture(GL_TEXTURE0)
        glBindVertexArray(self.empty_vao)
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glDepthFunc(GL_LESS)

    # Enviar matrices y luces al shader, enlazar texturas y dibujar los grupos visibles.
    def _draw_color(self, frame, visible, view, projection, eye, size, state, lights, hdr, clip_plane=None):
        glViewport(0, 0, *size)
        sky = _to_hdr(state.sky) if hdr else tuple(state.sky)
        glClearColor(*sky, 1)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        p = self.program
        glUseProgram(p)
        values = dict(view=view, projection=projection, lightVP=lights.light_vp, eye=eye, lightDir=lights.direction, sunColor=state.sun_color, ambient=state.ambient, sunPower=state.sun_power, pointPower=lights.point_power, lighting=state.lighting, shadows=state.shadows, flatMode=state.flat, shadowMap=0, spotVP=lights.spot_vp, spotPosition=lights.spot, spotColor=state.lamp_color, spotPower=lights.spot_power, spotShadow=1, colorMaps=2, normalMaps=3, roughMaps=4, environmentMap=5, useTextures=state.textures, useNormals=state.bump, useEnvironment=state.reflections, modelMode=state.shading, debugMode=state.debug, roughOverride=state.rough_override, exposure=state.exposure, hdrOutput=int(hdr), clipEnabled=clip_plane is not None, clipPlane=tuple(clip_plane) if clip_plane is not None else (0.0, 0.0, 0.0, 1.0), spotTarget=lights.spot_target, point0=lights.points[0], point1=lights.points[1], point2=lights.points[2], extraRange=lights.extra_range)
        values['paperEdges'] = state.paper_edges and (not state.wire)
        for i, light in enumerate(lights.extra):
            values['extraLight' + str(i)] = light
        values['specularAA'] = int(not state.low_textures)
        for k, v in values.items():
            self.uniform(p, k, v)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.shadow_tex)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self.spot_tex)
        for i, tex in enumerate(self.material_textures):
            glActiveTexture(GL_TEXTURE2 + i)
            glBindTexture(GL_TEXTURE_2D_ARRAY, tex)
        glActiveTexture(GL_TEXTURE5)
        glBindTexture(GL_TEXTURE_CUBE_MAP, self.env_tex)
        self.soft_shadows.bind(state)
        if not self.validated:
            glValidateProgram(p)
            if not glGetProgramiv(p, GL_VALIDATE_STATUS):
                raise RuntimeError(glGetProgramInfoLog(p))
            self.validated = True
        if state.wire:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        self.uniform(p, 'instanced', 1)
        self._draw_groups(self._instances(frame, visible[~frame.pads[visible]]), bool(state.wire))
        self.uniform(p, 'instanced', 0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

    # Los accesos transparentes conservan profundidad y restauran el estado con finally.
    def _draw_entry_pads(self, frame, visible, view, projection, eye, clip_plane, hdr):
        pads = visible[frame.pads[visible]].tolist()
        if not pads:
            return
        p = self.entry_program
        glUseProgram(p)
        for key, value in dict(view=view, projection=projection, eye=eye, phase=self.entry_time, hdrOutput=int(hdr), clipEnabled=clip_plane is not None, clipPlane=tuple(clip_plane) if clip_plane is not None else (0.0, 0.0, 0.0, 1.0)).items():
            self.uniform(p, key, value)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        try:
            gl, models = (self.gl, frame.models.ctypes.data)
            loc_model, loc_near, loc_rising = (self.location(p, n) for n in ('model', 'proximity', 'rising'))
            for i in pads:
                o = frame.objects[i]
                gl.uniform_matrix4(loc_model, 1, 1, models + 64 * i)
                gl.uniform1f(loc_near, float(o.get('entry_near', 0.0)))
                gl.uniform1i(loc_rising, int(bool(o.get('entry_rising', False))))
                gl.bind_vertex_array(o['mesh'].vao_id)
                gl.draw_elements(GL_TRIANGLES, o['mesh'].count, GL_UNSIGNED_INT, None)
        finally:
            glDepthMask(GL_TRUE)
            glDisable(GL_BLEND)

    def _draw_mirror_depth(self):
        for mirror in self.scene_mirrors:
            self.uniform(self.depth, 'model', mirror.model)
            self.mirror_mesh.draw()

    def _ensure_mirror_targets(self, size):
        desired = (max(128, int(size[0] * 0.75)), max(128, int(size[1] * 0.75)))
        if desired == self.mirror_size and len(self.mirror_targets) == len(self.scene_mirrors):
            return
        self._free_mirror_targets()
        self.mirror_size = desired
        self.mirror_targets = [ColorTarget(desired) for _ in self.scene_mirrors]

    def _free_mirror_targets(self):
        for target in self.mirror_targets:
            target.close()
        self.mirror_targets = []

    def overlay(self, surface, dirty=True):
        """Dibuja la superficie del HUD sobre la imagen. Se sube sin copias intermedias cuando el formato lo permite.
        hud-nitido: dirty indica qué subir (False: nada, True: todo, o la zona que cambió); ver hud_upload.py."""
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glUseProgram(self.hud)
        glActiveTexture(GL_TEXTURE0)
        if not hasattr(self, 'hud_upload'):
            from interfaz.hud_upload import HudUpload
            self.hud_upload = HudUpload(self)
        self.hud_upload.bind(surface, dirty)
        glUniform1i(self.location(self.hud, 'image'), 0)
        glBindVertexArray(self.hud_vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)

    def close(self):
        self.soft_shadows.close()
        self.book.close()
        self.miniature.close()
        self.contact.close()
        self._free_mirror_targets()
        self.mirror_mesh.close()
        if self.scene_target:
            self.scene_target.close()
        for p in (self.program, self.depth, self.hud, self.lines, self.mirror_program, self.entry_program, self.composite):
            glDeleteProgram(p)
        glDeleteTextures([self.shadow_tex, self.spot_tex, self.env_tex] + self.hud_textures + self.material_textures)
        glDeleteFramebuffers(2, [self.fbo, self.spot_fbo])
        glDeleteBuffers(1, [self.hud_vbo])
        glDeleteVertexArrays(2, [self.hud_vao, self.empty_vao])
