"Genera mapas de color, normales y rugosidad y configura el filtrado de texturas."
import numpy as np
import renderizado.materials as materials
HIGH_SIZE = 1024
BASE_SIZE = 256
MAX_ANISOTROPY = 16.0
FIBER_SEED = 2911
FIBER_AMOUNT = {0: (0.004, 0.0005), 1: (0.01, 0.002), 2: (0.008, 0.0015), 3: (0.005, 0.0006)}
NOISE_RELIEF = 0.55
_low = False

def configure(low):
    global _low
    _low = bool(low)

def low_textures():
    return _low

def periodic_cubic(field, size):
    "Ampliación periódica Catmull-Rom, separable y alineada con los centros de texel (como el bilineal de GL)."
    n = field.shape[0]
    factor = size // n
    t = (np.arange(size) + 0.5) / factor - 0.5
    k = np.floor(t).astype(np.int64)
    w = (t - k).astype(np.float32)
    weights = [((-w + 2) * w - 1) * w / 2, ((3 * w - 5) * w * w + 2) / 2, ((-3 * w + 4) * w + 1) * w / 2, (w - 1) * w * w / 2]
    matrix = np.zeros((size, n), np.float32)
    rows = np.arange(size)
    for offset, weight in zip((-1, 0, 1, 2), weights):
        np.add.at(matrix, (rows, (k + offset) % n), weight)
    return matrix @ field.astype(np.float32) @ matrix.T

def fiber_field(size, seed=FIBER_SEED):
    """Fibras de papel: trazos cortos y finos en direcciones al azar, periódicos y de media cero."""
    rng = np.random.default_rng(seed)
    count = int(7 * size * size / 1024)
    length = rng.uniform(0.006, 0.02, count) * size
    angle = rng.uniform(0, np.pi, count)
    start = rng.uniform(0, size, (count, 2))
    weight = rng.uniform(0.4, 1.0, count) * rng.choice([-1.0, 1.0], count)
    steps = np.linspace(0.0, 1.0, 24, dtype=np.float32)
    px = (start[:, 0:1] + np.cos(angle)[:, None] * length[:, None] * steps) % size
    py = (start[:, 1:2] + np.sin(angle)[:, None] * length[:, None] * steps) % size
    grid = np.zeros(size * size, np.float64)
    np.add.at(grid, (py.astype(np.int64) * size + px.astype(np.int64)).ravel(), np.repeat(weight, steps.size))
    grid = grid.reshape(size, size)
    f = np.fft.fftfreq(size)[:, None] ** 2 + np.fft.rfftfreq(size)[None, :] ** 2
    grid = np.fft.irfft2(np.fft.rfft2(grid) * np.exp(-2 * (np.pi * 0.7) ** 2 * f), s=(size, size))
    grid -= grid.mean()
    return (grid / max(grid.std(), 1e-06)).astype(np.float32)

def generate_detailed(size=HIGH_SIZE):
    """Mismas capas que materials.generate(), evaluadas a `size` px. Devuelve (color, normal, rugosidad)."""
    if size < BASE_SIZE or size % BASE_SIZE:
        raise ValueError(f'size debe ser múltiplo de {BASE_SIZE}')
    rng = np.random.default_rng(29)
    noise = periodic_cubic(rng.random((BASE_SIZE, BASE_SIZE)) - 0.5, size)
    waves = materials.wrinkle_waves(rng)
    coords = np.arange(size, dtype=np.float32) / size
    x, y = (coords[None, :], coords[:, None])
    wrinkle = np.zeros((size, size), np.float32)
    work = np.empty((size, size), np.float32)
    other = np.empty((size, size), np.float32)
    for fx, fy, phase in waves:
        a = (x * float(fx) * 2 * np.pi + phase).astype(np.float32)
        b = (y * float(fy) * 2 * np.pi).astype(np.float32)
        weight = np.float32(1 / (fx + fy) ** 0.6)
        np.multiply(np.cos(b), np.sin(a) * weight, out=work)
        np.multiply(np.sin(b), np.cos(a) * weight, out=other)
        work += other
        wrinkle += np.abs(work, out=work)
        continue
    wrinkle -= wrinkle.mean()
    wrinkle /= max(float(wrinkle.std()), 0.001)
    _, tones = materials.layer_fields(x, y, noise, wrinkle)
    heights, _ = materials.layer_fields(x, y, noise * np.float32(NOISE_RELIEF), wrinkle)
    fibers = fiber_field(size)
    layers = len(heights)
    albedo = np.empty((layers, size, size, 3), np.uint8)
    normal = np.empty((layers, size, size, 3), np.uint8)
    rough = np.empty((layers, size, size, 3), np.uint8)
    dx = np.empty((size, size), np.float32)
    dy = np.empty((size, size), np.float32)
    slope = np.float32(10.0 * size / BASE_SIZE)
    for i in range(layers):
        height = np.broadcast_to(heights[i], (size, size)).astype(np.float32)
        tone = np.broadcast_to(tones[i], (size, size)).astype(np.float32)
        if i in FIBER_AMOUNT:
            tone_amount, relief_amount = FIBER_AMOUNT[i]
            np.multiply(fibers, np.float32(tone_amount), out=work)
            tone += work
            np.multiply(fibers, np.float32(relief_amount), out=work)
            height += work
        np.subtract(height[:, 2:], height[:, :-2], out=dx[:, 1:-1])
        dx[:, 0] = height[:, 1] - height[:, -1]
        dx[:, -1] = height[:, 0] - height[:, -2]
        np.subtract(height[2:], height[:-2], out=dy[1:-1])
        dy[0] = height[1] - height[-1]
        dy[-1] = height[0] - height[-2]
        dx *= slope
        dy *= slope
        np.multiply(dx, dx, out=other)
        np.multiply(dy, dy, out=work)
        other += work
        other += 1
        np.sqrt(other, out=other)
        np.divide(1, other, out=other)
        for channel, value in enumerate((dx, dy)):
            np.multiply(value, other, out=work)
            work *= -127.5
            work += 127.5
            normal[i, :, :, channel] = np.clip(work, 0, 255, out=work)
        np.multiply(other, 127.5, out=work)
        work += 127.5
        normal[i, :, :, 2] = np.clip(work, 0, 255, out=work)
        np.clip(tone, 0, 1, out=tone)
        tone *= 255
        albedo[i] = tone[:, :, None]
        np.multiply(noise, np.float32(0.045), out=work)
        work += np.float32(materials.ROUGHNESS[i])
        if i == 4:
            work += np.abs(wrinkle) * np.float32(0.1)
        np.clip(work, 0.05, 1, out=work)
        work *= 255
        rough[i] = work[:, :, None]
        continue
    return (albedo, normal, rough)

def material_maps(low=None, size=HIGH_SIZE):
    """Arreglos (color, normal, rugosidad) de 8 capas para el renderer."""
    if _low if low is None else low:
        return materials.generate()
    return generate_detailed(size)
_anisotropy = None

def anisotropy_limit():
    """Máxima anisotropía del controlador, o 0 si no existe la extensión (EXT/ARB_texture_filter_anisotropic;
    en un contexto 3.3 core no es parte del núcleo, por eso se pregunta)."""
    global _anisotropy
    if _anisotropy is not None:
        return _anisotropy
    from OpenGL.GL import glGetIntegerv, glGetStringi, glGetFloatv, GL_NUM_EXTENSIONS, GL_EXTENSIONS
    names = {glGetStringi(GL_EXTENSIONS, i) for i in range(int(glGetIntegerv(GL_NUM_EXTENSIONS)))}
    names = {n.decode() if isinstance(n, bytes) else str(n) for n in names}
    _anisotropy = 0.0
    if names & {'GL_EXT_texture_filter_anisotropic', 'GL_ARB_texture_filter_anisotropic'}:
        _anisotropy = float(glGetFloatv(34047))
    return _anisotropy

def configure_sampler(target):
    """Filtrado de la textura enlazada en `target`: trilineal (ya activo) más anisotrópico."""
    from OpenGL.GL import glTexParameterf
    limit = anisotropy_limit()
    if limit > 1.0:
        glTexParameterf(target, 34046, min(MAX_ANISOTROPY, limit))
    return limit
