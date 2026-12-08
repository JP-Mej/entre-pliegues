'Texturas reproducibles: color, normal y rugosidad generadas en Python.'

from pathlib import Path
import numpy as np
from PIL import Image
from aplicacion.recursos import recurso
NAMES = ['Liso', 'Papel de fibras', 'Cartón corrugado', 'Papel encerado', 'Aluminio arrugado', 'Tela tejida', 'Madera', 'Pintura satinada']
COLORS = [(0.8, 0.8, 0.8), (0.95, 0.86, 0.67), (0.69, 0.45, 0.23), (0.89, 0.88, 0.77), (0.92, 0.94, 0.97), (0.3, 0.57, 0.65), (0.67, 0.35, 0.16), (0.77, 0.2, 0.16)]
ROUGHNESS = [0.6, 0.88, 0.95, 0.23, 0.24, 0.92, 0.57, 0.18]

def wrinkle_waves(rng):
    '''Ondas del aluminio arrugado (frecuencias y fases); el orden de sorteo fija la semilla.'''

    waves = []
    for _ in range(20):
        fx, fy = rng.integers(1, 15, 2)
        phase = rng.uniform(0, 6.28)
        waves.append((fx, fy, phase))
    return waves

def layer_fields(x, y, noise, wrinkle):
    '''Relieve y tono de las 8 capas en coordenadas de textura [0,1).

    Se comparte con texture_quality.py, que evalúa las mismas fórmulas a mayor resolución.'''

    weave = np.sin(x * 2 * np.pi * 40) * np.sin(y * 2 * np.pi * 40)
    wood = np.sin(x * 2 * np.pi * 9 + 2 * np.sin(y * 2 * np.pi) + 0.5 * np.sin(y * 2 * np.pi * 5))
    heights = [noise * 0.005, noise * 0.045 + 0.015 * np.sin(y * 2 * np.pi * 80), 0.12 * np.cos(x * 2 * np.pi * 20) + noise * 0.025, noise * 0.012, 0.1 * wrinkle, weave * 0.05 + noise * 0.014, 0.025 * wood + noise * 0.008, noise * 0.006]
    tones = [1 + noise * 0.02, 1 + noise * 0.2, 0.88 + 0.1 * np.cos(x * 2 * np.pi * 20) + noise * 0.08, 0.98 + noise * 0.03, 0.95 + 0.04 * wrinkle, 0.84 + 0.13 * weave + noise * 0.08, 0.76 + 0.2 * wood + noise * 0.07, 0.98 + noise * 0.025]
    return heights, tones

def generate(size=256):
    rng = np.random.default_rng(29)
    y, x = np.mgrid[0:size, 0:size] / size
    noise = rng.random((size, size)) - 0.5
    wrinkle = np.zeros_like(x)
    for fx, fy, phase in wrinkle_waves(rng):
        wrinkle += np.abs(np.sin((x * fx + y * fy) * np.pi * 2 + phase)) / (fx + fy) ** 0.6
    wrinkle = (wrinkle - wrinkle.mean()) / max(wrinkle.std(), 0.001)
    heights, tones = layer_fields(x, y, noise, wrinkle)
    albedo = []
    normals = []
    rough = []
    for i, (height, tone) in enumerate(zip(heights, tones)):
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 10
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 10
        n = np.dstack((-dx, -dy, np.ones_like(dx)))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        albedo.append(np.uint8(np.clip(np.repeat(tone[:, :, None], 3, axis=2), 0, 1) * 255))
        normals.append(np.uint8(np.clip(n * 0.5 + 0.5, 0, 1) * 255))
        r = ROUGHNESS[i] + noise * 0.045 + (np.abs(wrinkle) * 0.1 if i == 4 else 0)
        rough.append(np.uint8(np.repeat(np.clip(r, 0.05, 1)[:, :, None], 3, axis=2) * 255))
        continue
    return np.array(albedo), np.array(normals), np.array(rough)

def export_maps(root=None):
    root = Path(root or recurso('assets', 'materiales'))
    root.mkdir(parents=True, exist_ok=True)
    arrays = generate()
    for layer in range(len(NAMES)):
        for name, data in zip(['color', 'normal', 'rugosidad'], arrays):
            Image.fromarray(data[layer]).save(root / f'{layer}_{name}.png')
    return arrays

def environment(size=128):
    '''Cubemap de estudio sintético: cielo, suelo y ventanas luminosas.'''

    coords = np.linspace(-1, 1, size, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)
    faces = []
    for face in range(6):
        if face == 0:
            d = np.dstack((np.ones_like(u), -v, -u))
        elif face == 1:
            d = np.dstack((-np.ones_like(u), -v, u))
        elif face == 2:
            d = np.dstack((u, np.ones_like(u), v))
        elif face == 3:
            d = np.dstack((u, -np.ones_like(u), -v))
        elif face == 4:
            d = np.dstack((u, -v, np.ones_like(u)))
        else:
            d = np.dstack((-u, -v, -np.ones_like(u)))
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        t = np.clip(d[:, :, 1] * 0.5 + 0.5, 0, 1)[:, :, None]
        color = np.array([0.12, 0.085, 0.06]) * (1 - t) + np.array([0.35, 0.5, 0.68]) * t
        for direction, power, tint in (((-0.5, 0.65, 0.5), 55, (1.0, 0.93, 0.8)), ((0.8, 0.3, -0.2), 95, (0.65, 0.82, 1.0)), ((0, 0.2, 1), 25, (1.0, 0.5, 0.23))):
            axis = np.array(direction)
            axis /= np.linalg.norm(axis)
            beam = np.maximum(np.sum(d * axis, axis=2), 0) ** power
            color += beam[:, :, None] * np.array(tint) * 2.7
        faces.append(color.astype(np.float32))
        continue
    return faces

if __name__ == '__main__':
    export_maps()
    print('24 mapas exportados en assets/materiales')
