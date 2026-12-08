"Clasifica los cantos de cartulina y ajusta su color en el shader de materiales."

import numpy as np
MARKER = '// paso2-cantos: aquí se inserta paper_edges.GLSL'
CORE_COLORS = [(0.95, 0.93, 0.88), (0.97, 0.93, 0.83), (0.86, 0.73, 0.54), (0.95, 0.93, 0.86), (1.0, 1.0, 1.0), (0.93, 0.89, 0.8), (0.88, 0.74, 0.55), (0.97, 0.94, 0.86)]
CORE_STRENGTH = [0.62, 0.7, 0.5, 0.55, 0.0, 0.18, 0.35, 0.68]
SLAB_THICKNESS = (0.018, 0.13)
SLAB_RATIO = 3.5
FLAT_CURVATURE = (0.25, 0.6)
PROJECTED_UV_PREFIXES = ('solid_',)
NO_EDGES = -1.0
TAG_OFF = 0.05
TAG_SLAB = 0.1

def is_slab(model):
    '''Grosor de la caja unitaria transformada por `model` si es una losa (tejado, tapa, puerta); si no, 0.'''

    sizes = np.sort(np.linalg.norm(np.asarray(model, np.float64)[:3, :3], axis=0))
    if SLAB_THICKNESS[0] <= sizes[0] <= SLAB_THICKNESS[1] and sizes[1] >= SLAB_RATIO * sizes[0]:
        return float(sizes[0])
    return 0.0

def classify(mesh_name, model):
    """Propiedad 'paper_edge' de un objeto nuevo: grosor si es una losa, NO_EDGES si no lleva cantos, o None."""

    if mesh_name.startswith(PROJECTED_UV_PREFIXES):
        return NO_EDGES
    if mesh_name == 'cube':
        thickness = is_slab(model)
        return round(thickness, 3) if thickness else None

def tag(edge):
    """Valor que se suma a la capa de material según la propiedad 'paper_edge' del objeto."""

    if edge is None:
        return 0.0
    return TAG_OFF if edge < 0 else TAG_SLAB + edge

def _vec3_array(name, values):
    items = ','.join((f'vec3({r:.3f},{g:.3f},{b:.3f})' for r, g, b in values))
    return f'const vec3 {name}[8]=vec3[8]({items});'

def _float_array(name, values):
    return f'const float {name}[8]=float[8]({",".join((f"{v:.3f}" for v in values))});'

GLSL = '\n'.join(['// ---- paso2-cantos: cantos de papel (ver paper_edges.py) ----', 'uniform int paperEdges;', _vec3_array('PAPER_CORE', CORE_COLORS), _float_array('PAPER_CORE_STRENGTH', CORE_STRENGTH), f'\n// Peso 0..1 de "este fragmento es el canto de una cartulina". slab: grosor de la losa (0 si no es losa).\nfloat paperEdgeWeight(vec3 normal,vec2 uv,float slab){{\n vec3 dp1=dFdx(worldPos),dp2=dFdy(worldPos);\n vec2 duv1=dFdx(uv),duv2=dFdy(uv);\n vec3 dn1=dFdx(normal),dn2=dFdy(normal);\n vec3 face=cross(dp1,dp2);float area=length(face);\n if(area<1e-14)return 0.;\n face/=area;\n // Marco cotangente: gradiente de u y de v sobre el plano del triángulo, en unidades del mundo.\n vec3 r1=cross(dp2,face),r2=cross(face,dp1);\n vec3 gu=(r1*duv1.x+r2*duv2.x)/area,gv=(r1*duv1.y+r2*duv2.y)/area;\n float lu=length(gu),lv=length(gv);\n // Superficie curva (esferas, tornos, colinas): no es un recorte plano.\n float curvature=max(length(dn1)/max(length(dp1),1e-9),length(dn2)/max(length(dp2),1e-9));\n float planar=1.-smoothstep({FLAT_CURVATURE[0]:.3f},{FLAT_CURVATURE[1]:.3f},curvature);\n // Seno del ángulo entre los gradientes: 0 si la UV no cambia en una dirección (cara lateral de un recorte).\n // Una coordenada constante no da derivada cero exacta sino ruido de redondeo (~1e-7 por píxel) con\n // dirección al azar; se suma ese piso de ruido, llevado a unidades del mundo, para que no salpique.\n float noise=4e-6*(length(dp1)+length(dp2))/area;\n float s=length(cross(gu,gv))/((lu+noise)*(lv+noise));\n float side=1.-smoothstep(.15,.35,s);\n // Losa: la cara cuyo lado corto mide el grosor es el canto; las caras grandes miden al menos\n // {SLAB_RATIO} grosores en ambos lados.\n float thin=1./max(max(lu,lv),1e-9);\n float edge=slab>0.?(1.-smoothstep(slab*1.4,slab*2.2,thin))*smoothstep(.7,.9,s):0.;\n return max(side,edge)*planar;\n}}\n// Acerca el albedo del canto al tono del alma del papel, conservando la textura de la fibra.\nvec3 paperEdge(vec3 base,vec3 albedo,vec2 uv,vec3 normal,int layer,int lab){{\n float tag=fract(surface.w);\n float w=paperEdgeWeight(normal,uv,tag>{(TAG_OFF + TAG_SLAB) / 2:.3f}?tag-{TAG_SLAB:.3f}:0.);\n if(paperEdges==0||lab==1||(tag>{TAG_OFF / 2:.3f}&&tag<{(TAG_OFF + TAG_SLAB) / 2:.3f}))return base;\n vec3 core=max(pow(PAPER_CORE[layer]*albedo,vec3(2.2)),base);\n return mix(base,core,w*PAPER_CORE_STRENGTH[layer]);\n}}\n// ---- fin paso2-cantos ----\n'])

def inject(fragment_source):
    '''Inserta el código de los cantos en material.frag, en la línea del marcador.'''

    if MARKER not in fragment_source:
        raise RuntimeError('material.frag no tiene el marcador de paper_edges')
    return fragment_source.replace(MARKER, GLSL)
