"Configura el muestreo de geometría y efectos según el perfil de rendimiento."
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Calidad:
    sombras: tuple
    busqueda: int
    filtro: int
    filtro_corto: int
    desenfoque: int
    reflejos: float


PERFILES = {
    'alta': Calidad((4096, 2048), 16, 24, 12, 32, .75),
    'equilibrada': Calidad((2048, 1024), 8, 12, 8, 16, .50),
    'ligera': Calidad((1024, 512), 8, 8, 4, 12, .375),
}


def aplicar(nombre):
    import renderizado.soft_shadows as soft_shadows
    import renderizado.miniature as miniature
    import renderizado.renderer as renderer

    calidad = PERFILES[nombre]
    soft_shadows.SOFT_SIZES = calidad.sombras
    soft_shadows.HARD_SIZES = tuple(min(a, b) for a, b in zip(calidad.sombras, (2048, 1024)))
    soft_shadows.SEARCH_TAPS = calidad.busqueda
    soft_shadows.FILTER_TAPS = calidad.filtro
    soft_shadows.SMALL_TAPS = calidad.filtro_corto
    # renderer ensambla el shader al importar: regenerar la sección PCSS con el
    # perfil elegido, manteniendo el resto de inyecciones del renderizador.
    # Detectar el nombre público del shader sin depender de posiciones del pyc.
    assembled = [(key, value) for key, value in vars(renderer).items()
                 if isinstance(value, str) and 'softSunVisibility' in value and 'void main()' in value]
    if len(assembled) != 1:
        raise RuntimeError('No se pudo identificar de forma única el shader de materiales.')
    key, previous = assembled[0]
    # Ajusta el muestreo sin reemplazar los efectos de cantos y texturas.

    for tag, count, old in [('SEARCH', calidad.busqueda, 16),
                            ('FILTER', calidad.filtro, 24),
                            ('SMALL', calidad.filtro_corto, 12)]:
        previous = previous.replace(f'const int {tag}_TAPS={old};', f'const int {tag}_TAPS={count};')
        previous = previous.replace(soft_shadows._disk(tag + '_DISK', old),
                                    soft_shadows._disk(tag + '_DISK', count))
    setattr(renderer, key, previous)
    miniature._BLUR_FRAG = miniature._BLUR_FRAG.replace('const int N=32;', f'const int N={calidad.desenfoque};')

    def asegurar_reflejos(self, size):
        desired = tuple(max(128, int(axis * calidad.reflejos)) for axis in size)
        if desired == self.mirror_size and len(self.mirror_targets) == len(self.scene_mirrors):
            return
        self._free_mirror_targets()
        self.mirror_size = desired
        self.mirror_targets = [renderer.ColorTarget(desired) for _ in self.scene_mirrors]

    renderer.Renderer._ensure_mirror_targets = asegurar_reflejos
    return asdict(calidad)
