"Articulación del libro real y de las mallas del escenario sobre sus páginas."
from copy import copy
from math import pi
import numpy as np
from geometria.math3d import translate as T, scale as S, rotate as R, look_at, perspective, bezier
from animaciones.book_geometry import SPINE
from animaciones.book_animation import closure, compression, camera_away
ROOM_TRANSFORM = T(SPINE, 0.55, 0) @ S(1.2)
CHUNK_TRIANGLES = 15000
CHUNK_GROUPS = 16
FRAME_BUDGET = 0.012
PROPS = ('color', 'rough', 'metal', 'emit', 'material', 'lab', 'paper_edge', 'cast', 'wire', 'ceiling', 'book_part')

def room_transform(scene):
    if scene == 'castle':
        from escenario.edificios.castle_layout import SCALE
        return T(SPINE, 0.55, 2.0) @ S(1 / SCALE)
    return ROOM_TRANSFORM if scene != 'village' else np.eye(4)

def _world_geometry(parts):
    """[(vértices, índices, matriz)] -> vértices en el mundo (normales normalizadas) y triángulos, todo junto."""
    counts = np.array([len(v) for v, _, _ in parts])
    v = np.concatenate([np.asarray(v, np.float32) for v, _, _ in parts]).copy()
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    triangles = np.concatenate([np.asarray(i).reshape(-1).astype(np.int64) + o for (_, i, _), o in zip(parts, offsets)]).reshape(-1, 3)
    models = np.array([np.asarray(m)[:4, :4] for _, _, m in parts], np.float32)
    if len(parts) == 1:
        m = models[0]
        v[:, :3] = v[:, :3] @ m[:3, :3].T + m[:3, 3]
        v[:, 3:6] = v[:, 3:6] @ np.linalg.inv(m[:3, :3])
    else:
        owner = np.repeat(np.arange(len(parts)), counts)
        rotation = models[:, :3, :3]
        inverse = np.linalg.inv(rotation).astype(np.float32)
        p = v[:, :3].copy()
        n = v[:, 3:6].copy()
        v[:, :3] = sum((rotation[owner, :, k] * p[:, k:k + 1] for k in range(3))) + models[owner, :3, 3]
        v[:, 3:6] = sum((inverse[owner, k, :] * n[:, k:k + 1] for k in range(3)))
    v[:, 3:6] /= np.maximum(np.linalg.norm(v[:, 3:6], axis=1, keepdims=True), 1e-08)
    return (v, triangles)

def _split_groups(v, triangles, side, starts):
    "Recorta triángulos en el lomo e interpola sus UV y normales, para varios grupos a la vez."
    groups = len(starts)
    width = v.shape[1]
    label = np.repeat(np.arange(groups), np.diff(np.r_[starts, len(triangles)]))
    x = (v[triangles, 0] - SPINE) * side
    pure_mask = (x >= -1e-06).all(axis=1)
    mixed_mask = (x.min(axis=1) < -1e-06) & (x.max(axis=1) > 1e-06)
    pure = triangles[pure_mask]
    pure_label = label[pure_mask]
    used, local = np.unique(pure.ravel(), return_inverse=True)
    local = local.reshape(-1, 3)
    vertex_label = np.empty(len(used), np.int64)
    vertex_label[local.ravel()] = np.repeat(pure_label, 3)
    points = v[used]
    mixed = triangles[mixed_mask]
    mixed_label = label[mixed_mask]
    if len(mixed):
        a = v[mixed]
        b = np.roll(a, -1, axis=1)
        da = (a[:, :, 0] - SPINE) * side
        db = (b[:, :, 0] - SPINE) * side
        inside = da >= 0
        crossing = inside != (db >= 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            cut = a + (b - a) * (da / (da - db))[:, :, None]
        candidates = np.stack([a, cut], axis=2).reshape(len(mixed), 6, width)
        valid = np.stack([inside, crossing], axis=2).reshape(len(mixed), 6)
        order = np.argsort(~valid, axis=1, kind='stable')[:, :4]
        polygon = np.take_along_axis(candidates, order[:, :, None], axis=1)
        fan = np.stack([polygon[:, [0, 1, 2]], polygon[:, [0, 2, 3]]], axis=1)
        keep = np.stack([np.ones(len(mixed), bool), valid.sum(axis=1) == 4], axis=1)
        extra = fan[keep].reshape(-1, width)
        extra_label = np.repeat(mixed_label[:, None], 2, axis=1)[keep]
    else:
        extra = np.zeros((0, width), np.float32)
        extra_label = np.zeros(0, np.int64)
    out = []
    for g in range(groups):
        a, b = np.searchsorted(pure_label, (g, g + 1))
        c, d = np.searchsorted(vertex_label, (g, g + 1))
        e, f = np.searchsorted(extra_label, (g, g + 1))
        if d == c and f == e:
            out.append(None)
            continue
        vertices = np.concatenate([points[c:d], extra[3 * e:3 * f]]).astype(np.float32)
        vertices[:, 3:6] /= np.maximum(np.linalg.norm(vertices[:, 3:6], axis=1, keepdims=True), 1e-08)
        indices = np.concatenate([local[a:b].ravel() - c, np.arange(3 * (f - e)) + (d - c)]).astype(np.uint32)
        out.append((vertices, indices))
        continue
    return out

def split_geometry(vertices, indices, model, side):
    """Recorta triángulos en el lomo e interpola sus UV y normales."""
    return _split_groups(*_world_geometry([(vertices, indices, model)]), side, [0])[0]

def fold_matrix(side, progress, book_part=False):
    angle = closure(progress) * pi / 2
    return T(SPINE + side * 0.04 * closure(progress), 0, 0) @ R(side * angle, 'z') @ T(-SPINE, 0, 0) @ S(1, 1 if book_part else compression(progress), 1)

def _value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try: return tuple((float(x) for x in value))
    except TypeError:
        return float(value)

def _batch_key(item):
    if item.get('entry_pad'):
        return ('entry_pad', id(item))
    return tuple((_value(item.get(k)) for k in PROPS))

def chunks(sources):
    """Parte `sources` en trozos de lotes completos (mismas propiedades), para cortarlos en cuadros distintos."""
    groups = {}
    for item in sources:
        groups.setdefault(_batch_key(item), []).append(item)
    result = []
    current = []
    triangles = 0
    count = 0
    for group in groups.values():
        current.extend(group)
        triangles += sum((o['mesh'].count // 3 for o in group))
        count += 1
        if triangles >= CHUNK_TRIANGLES or count >= CHUNK_GROUPS:
            result.append(current)
            current = []
            triangles = 0
            count = 0
    if current:
        result.append(current)
    return result

def cut_batches(sources, transform):
    """Mitades (lado -1 y 1) de `sources`, juntas por propiedades de material: [dict(..., mesh=(vértices, índices), side)].
    Sin OpenGL; `BookTransition` las sube a la GPU."""
    groups = {}
    for item in sources:
        groups.setdefault(_batch_key(item), []).append(item)
    groups = list(groups.values())
    if not groups:
        return []
    parts = [(o['mesh'].vertices, o['mesh'].indices, o['model'] if o.get('book_part') else transform @ o['model']) for group in groups for o in group]
    v, triangles = _world_geometry(parts)
    sizes = np.array([len(o['mesh'].indices) // 3 for group in groups for o in group])
    ends = np.cumsum([len(group) for group in groups])
    starts = np.r_[0, np.cumsum(sizes)][np.r_[0, ends[:-1]]]
    result = []
    for side in (-1, 1):
        for group, data in zip(groups, _split_groups(v, triangles, side, starts)):
            if data is not None:
                result.append(dict(group[0], mesh=data, side=side, model=np.eye(4, dtype=np.float32)))
    return result

class BookTransition:

    def __init__(self, renderer):
        self.renderer = renderer
        self.items = []
        self.serial = None
        self.scene = None
        self.captures = 0
        self.start_eye = None
        self.start_target = None
        self.end_eye = None
        self.end_target = None
        self.dynamic = []
        self.pending = []
        self.cache = {}

    @staticmethod
    def _static_lists(scene, world, village):
        """[(clave, objetos)] estáticos de la escena: los de la escena (sin las piezas del libro) y las del libro."""
        static = getattr(world, 'static_drawn', None) or getattr(world, 'static', ())
        lists = [((scene, 'static'), [o for o in static if not (o.get('book_part') and world is village)])]
        if getattr(world, 'open_structures', None):
            lists.append(((scene, 'open'), list(world.open_structures)))
        if village is not None:
            lists.append((('book',), [o for o in getattr(village, 'static', ()) if o.get('book_part')]))
        return [(key, [o for o in items if not o.get('sky')]) for key, items in lists]

    def _upload(self, batches):
        from renderizado.renderer import Mesh
        return [dict(item, mesh=Mesh(item['mesh'])) for item in batches]

    def _cached(self, key, sources, transform):
        entry = self.cache.get(key)
        if entry is not None:
            signature, items = entry
            if len(signature) == len(sources):
                if all((o is s and (o['mesh'] is m and o['model'] is model) for (o, m, model), s in zip(signature, sources))):
                    return items
            for item in items:
                item['mesh'].close()
        items = self._upload(cut_batches(sources, transform))
        self.cache[key] = ([(o, o['mesh'], o['model']) for o in sources], items)
        return items

    def precompute(self, scene, world, village=None):
        "Deja cortado y subido lo estático de `scene` (cuyo mundo es `world`) para que su primer libro no se detenga."
        if village is None and scene == 'village':
            village = world
        transform = room_transform(scene)
        return sum((len(self._cached(key, items, transform)) for key, items in self._static_lists(scene, world, village)))

    def _fold_items(self, scene, session, objects):
        """Mitades de todo lo que se pliega en esta escena: lo estático desde el caché y el resto recién cortado."""
        world = session.active
        transform = room_transform(scene)
        present = {id(o) for o in objects}
        items = []
        done = set()
        for key, sources in self._static_lists(scene, world, session.village):
            if key != ('book',):
                if not all((id(o) in present for o in sources)):
                    continue
            items.extend(self._cached(key, sources, transform))
            done.update((id(o) for o in sources))
        source = [o for o in objects if not o.get('sky') if id(o) not in done]
        for mirror in session.active.mirrors:
            source.append(dict(mesh=self.renderer.mirror_mesh, model=mirror.model, color=(0.62, 0.76, 0.76), material=4, rough=0.22, book_part=False))
        self.pending = [(chunk, transform) for chunk in chunks(source)]
        return items

    def _advance(self, progress):
        """Corta trozos pendientes: los que quepan en FRAME_BUDGET mientras el escenario sigue en pie sin plegar (al
        salir) u oculto con el libro cerrado (al llegar); todos de una vez si este cuadro ya los pliega."""
        from time import perf_counter
        needed = not (closure(progress) > 0.98 or self._standing(progress))
        start = perf_counter()
        while self.pending and (needed or perf_counter() - start < FRAME_BUDGET):
            sources, transform = self.pending.pop(0)
            batch = self._upload(cut_batches(sources, transform))
            self.dynamic.extend(batch)
            self.items.extend(batch)

    @staticmethod
    def _standing(progress):
        """El pliegue todavía es la identidad (lado y tipo da igual): se puede dibujar el objeto sin cortar."""
        return closure(progress) == 0 and compression(progress) >= 1

    def prepare(self, session, state, objects, camera, size, scene_projection):
        if self.serial != session.serial:
            self.start_eye, self.start_target = self._camera(camera, state.scene)
            self.serial = session.serial
            self.scene = None
        if self.scene != state.scene:
            self._release_dynamic()
            self.scene = state.scene
            self.captures += 1
            self.end_eye, self.end_target = self._camera(camera, state.scene)
            self.items = self._fold_items(state.scene, session, objects)
        p = session.progress
        if self.pending:
            self._advance(p)
        overview_eye = np.array([53.0, 40.0, 42.0])
        overview_target = np.array([SPINE, 8.0, 0.0])
        away = camera_away(p)
        if away >= 1:
            eye = overview_eye
            target = overview_target
        elif p < 0.5:
            eye = bezier([self.start_eye, self.start_eye + [0, 25, 0], overview_eye + [0, 8, 0], overview_eye], away)
            target = (1 - away) * self.start_target + away * overview_target
        else:
            q = 1 - away
            eye = bezier([overview_eye, [SPINE, 40, 0], self.end_eye + [0, 25, 0], self.end_eye], q)
            target = (1 - q) * overview_target + q * self.end_target
        local_eye = (np.linalg.inv(room_transform(state.scene)) @ np.r_[eye, 1])[:3]
        from escenario.edificios.castle_layout import SCALE
        local_eye = local_eye / (SCALE if state.scene == 'castle' else 1.0)
        roof_visible = abs(local_eye[0]) < 7.9 and abs(local_eye[2]) < 7.9 and (local_eye[1] < 6.5)
        rendered = []
        folds = {}
        closed = closure(p) > 0.98
        for item in self.items:
            if item.get('ceiling') and (not roof_visible):
                continue
            if closed and (not item.get('book_part')):
                continue
            key = (item['side'], bool(item.get('book_part', False)))
            if key not in folds:
                folds[key] = fold_matrix(item['side'], p, key[1])
            rendered.append(dict(item, model=folds[key]))
        for sources, transform in self.pending:
            for item in sources:
                if item.get('ceiling') and (not roof_visible):
                    continue
                if closed and (not item.get('book_part')):
                    continue
                rendered.append(dict(item, model=item['model'] if item.get('book_part') else transform @ item['model']))
        scene_state = copy(state)
        scene_state.scene = 'village'
        scene_state.sky = (0.73, 0.81, 0.78)
        scene_state.ambient = 0.56
        scene_state.sun_power = 0.85
        scene_state.sun_color = (1.0, 0.95, 0.85)
        scene_state.sun_angle = 0.8
        scene_state.sun_height = 1.4
        scene_state.point_power = 0.0
        scene_state.lamp_power = 0.0
        scene_state.wire = False
        scene_state.normals = False
        scene_state.debug = 0
        scene_state.lighting = True
        scene_state.shadows = compression(p) >= 1
        near = 0.1 + 1.9 * away
        projection = perspective(48, size[0] / max(size[1], 1), near, 180)
        blend = 1 - away
        projection[:2] = (1 - blend) * projection[:2] + blend * scene_projection[:2]
        return (rendered, look_at(eye, target), projection, eye, scene_state)

    def _camera(self, camera, scene):
        transform = room_transform(scene)
        return tuple(((transform @ np.r_[p, 1])[:3] for p in (camera.eye, camera.target)))

    def _release_dynamic(self):
        for item in self.dynamic:
            item['mesh'].close()
        self.dynamic = []
        self.items = []
        self.pending = []

    def close(self):
        """Libera todas las mallas del libro, también las guardadas por escena."""
        self._release_dynamic()
        for _, items in self.cache.values():
            for item in items:
                item['mesh'].close()
        self.cache = {}
