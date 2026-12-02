"""Python sigue generando el mundo. Este puente exporta datos, no transpila Python.

No necesita ventana ni contexto OpenGL. Sustituye únicamente la subida de mallas
a la GPU por una captura de sus arrays originales. Requiere Python 3.11 mientras
haya módulos recuperados .pyc. Los modelos y sus algoritmos no se modifican.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=Path(__file__).parent / 'original')
args = parser.parse_args()
sys.path.insert(0, str(args.source.resolve()))
import renderer


class CapturedMesh:
    serial = 0

    def __init__(self, data):
        self.vertices = np.ascontiguousarray(data[0], dtype='<f4')
        self.indices = np.ascontiguousarray(data[1], dtype='<u4')
        self.count = len(self.indices)
        self.center = (self.vertices[:, :3].min(0) + self.vertices[:, :3].max(0)) * .5 if len(self.vertices) else np.zeros(3)
        self.radius = float(np.linalg.norm(self.vertices[:, :3] - self.center, axis=1).max()) if len(self.vertices) else 0.
        self.group = self.vao = self.vao_id = CapturedMesh.serial
        CapturedMesh.serial += 1

    def close(self):
        pass


renderer.Mesh = CapturedMesh
import main
from world import PaperWorld
from scenes import MirrorRoom
from interiors import LightingRoom, GardenRoom
from castle import CastleRoom
from museum_room import MuseumRoom
import scene_catalog
import materials
import texture_quality
import paper_edges
from scene_lighting import scene_lights
from room_settings import room_preset

OUT = ROOT / 'public' / 'data'
OUT.mkdir(parents=True, exist_ok=True)
meshes, mesh_hashes = [], {}
binary = bytearray()


def store(array):
    while len(binary) % 4:
        binary.append(0)
    offset = len(binary)
    raw = array.tobytes()
    binary.extend(raw)
    return {'offset': offset, 'bytes': len(raw), 'count': int(array.size)}


def mesh_id(mesh):
    digest = hashlib.sha256(mesh.vertices.tobytes() + mesh.indices.tobytes()).hexdigest()
    if digest not in mesh_hashes:
        mesh_hashes[digest] = len(meshes)
        meshes.append({'vertices': store(mesh.vertices), 'indices': store(mesh.indices),
                       'center': mesh.center.tolist(), 'radius': mesh.radius})
    return mesh_hashes[digest]


def serialize(objects):
    records = []
    for obj in objects:
        if not obj['mesh'].count:
            continue
        record = {'mesh': mesh_id(obj['mesh']), 'model': np.asarray(obj['model']).T.ravel().tolist(),
                  'color': list(obj['color'][:3]), 'metal': float(obj.get('metal', 0)),
                  'rough': float(obj.get('rough', .35)), 'emit': float(obj.get('emit', 0)),
                  'material': int(obj.get('material', 0)), 'cast': bool(obj.get('cast', True)),
                  'lab': bool(obj.get('lab', False)), 'name': str(getattr(obj['mesh'], 'label', obj.get('name', ''))),
                  'edge': float(paper_edges.tag(obj.get('paper_edge'))),
                  'character': obj.get('group') == 'personaje'}
        records.append(record)
    return records


catalog = {}
factories = {'village': PaperWorld, 'castle': CastleRoom, 'garden': GardenRoom,
             'lights': LightingRoom, 'mirrors': MirrorRoom, 'museum': MuseumRoom}
for key, factory in factories.items():
    print('Exportando', key, flush=True)
    state = main.State()
    state.scene = key
    if key in ('lights', 'mirrors', 'garden', 'museum'):
        room_preset(state, 0)
    state.garden_guides = True
    state.garden_construction = False
    room = factory()
    for label, mesh in room.meshes.items():
        mesh.label = label
    player = np.array([-8., .13, 6.9] if key == 'village' else [0., .13, 4.], np.float32)
    eye = np.array([30., 26., 40.] if key == 'village' else [13., 11., 17.], np.float32)
    frames = []
    for t in (0., .5, 1., 1.5, 2.):
        objs = room.objects(t, 1., player, eye, 0., 0, state)
        frames.append(serialize(objs))
    first = frames[0]
    # Las mallas se deduplican por contenido; los cambios de posición conservan
    # matrices de fotogramas clave y se interpolan en el navegador.
    animation, geometry_animation = [], []
    if all(len(f) == len(first) for f in frames):
        for i, obj in enumerate(first):
            if all(f[i]['mesh'] == obj['mesh'] for f in frames):
                matrices = [f[i]['model'] for f in frames]
                if any(not np.allclose(matrices[0], m) for m in matrices[1:]):
                    animation.append({'object': i, 'matrices': matrices})
            else:
                ids = [f[i]['mesh'] for f in frames]
                topology = [bytes(binary[meshes[m]['indices']['offset']:meshes[m]['indices']['offset']+meshes[m]['indices']['bytes']]) for m in ids]
                if len({(meshes[m]['vertices']['count'], meshes[m]['indices']['count']) for m in ids}) == 1 and all(t == topology[0] for t in topology):
                    geometry_animation.append({'object': i, 'meshes': ids})
                    first[i]['dynamic'] = True
    mirrors = []
    for m in getattr(room, 'mirrors', []):
        mirrors.append({'name': m.name, 'center': list(m.center), 'normal': list(m.normal), 'size': list(m.size)})
    # Exportar también el terreno y la colisión desde la implementación Python.
    bounds = (-31., -18., 34., 20.) if key == 'village' else (-20., -20., 20., 20.)
    nx, nz = (131, 77) if key == 'village' else (81, 81)
    ground, walkable = [], []
    for z in np.linspace(bounds[1], bounds[3], nz):
        for x in np.linspace(bounds[0], bounds[2], nx):
            ground.append(float(room.ground(float(x), float(z))))
            walkable.append(int(room.walkable(float(x), float(z))))
    light = scene_lights(state)
    lights = {name: (value.T.ravel().tolist() if isinstance(value, np.ndarray) else value)
              for name, value in vars(light).items()}
    catalog[key] = {'objects': first, 'animation': animation, 'geometryAnimation': geometry_animation,
                    'actorOrigin': player.tolist(),
                    'duration': 4., 'mirrors': mirrors,
                    'lights': lights, 'sky': list(state.sky), 'sunColor': list(state.sun_color),
                    'ambient': float(state.ambient), 'sunPower': float(state.sun_power),
                    'navigation': {'bounds': bounds, 'nx': nx, 'nz': nz,
                                   'height': store(np.array(ground, dtype='<f4')),
                                   'walkable': store(np.array(walkable, dtype='u1'))}}
    print('  objetos:', len(first), 'animados:', len(animation), flush=True)
    room.close()

# Mapas originales, sin texturas sustitutas ni reconstrucción visual aproximada.
import geometry
primitives = {name: mesh_id(CapturedMesh(generator())) for name, generator in
              [('cube', geometry.cube), ('sphere', geometry.sphere), ('vase', lambda: geometry.lathe('vase')),
               ('torus', geometry.torus), ('wave', geometry.wave)]}
maps = materials.generate(256)
texture_records = []
for value in maps:
    texture_records.append({'shape': list(value.shape), **store(np.ascontiguousarray(value, dtype='u1'))})

destinations = [{'scene': h.scene, 'title': h.title, 'position': list(h.position), 'door':list(h.door), 'topics': h.topics}
                for h in scene_catalog.DESTINATIONS]
document = {'version': 2, 'scenes': catalog, 'meshes': meshes, 'textures': texture_records,
            'destinations': destinations, 'source': 'Python 3.11 / Entre Pliegues',
            'primitives':primitives,
            'materials':[{'name':name,'color':materials.COLORS[i],'roughness':materials.ROUGHNESS[i]} for i,name in enumerate(materials.NAMES)],
            'binaryBytes': len(binary)}
document_text=json.dumps(document, ensure_ascii=False, separators=(',', ':'))
(OUT / 'mundo.json').write_text(document_text, encoding='utf-8')
version=hashlib.sha256(document_text.encode('utf-8')+binary).hexdigest()[:16]
(ROOT/'src'/'data-version.js').write_text('export const DATA_VERSION = '+json.dumps(version)+';\n',encoding='utf-8')
with gzip.GzipFile(filename=str(OUT / 'mundo.pack'), mode='wb', mtime=0) as target:
    target.write(binary)
print('Mallas únicas:', len(meshes), 'Binario:', len(binary), 'Comprimido:', (OUT/'mundo.pack').stat().st_size)

shader_dir = ROOT / 'src' / 'shaders'
shader_dir.mkdir(parents=True, exist_ok=True)
fragment = (args.source / 'material.frag').read_text(encoding='utf-8')
fragment = paper_edges.inject(fragment)
fragment = fragment.replace('#version 330 core', '#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2DArray;')
# WebGL no admite gl_ClipDistance: clipping equivalente en el fragment shader.
fragment = fragment.replace('void main(){', 'uniform vec4 clipPlane;\nuniform int clipEnabled;\nvoid main(){\n if(clipEnabled==1 && dot(vec4(worldPos,1),clipPlane)<0.)discard;')
(shader_dir / 'material.frag').write_text(fragment, encoding='utf-8')
vertex = renderer.VERT.replace('#version 330 core', '#version 300 es\nprecision highp float;')
vertex = vertex.replace('gl_ClipDistance[0]=clipEnabled==1?dot(p,clipPlane):1.;', '')
(shader_dir / 'material.vert').write_text(vertex, encoding='utf-8')
