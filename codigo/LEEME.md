# Código del juego

Para ejecutarlo desde esta carpeta, usa Python 3.11 con `iniciar.py`. Ese es el único archivo Python de entrada en esta carpeta.

## Dónde leer cada parte

| Carpeta | Contenido |
| --- | --- |
| `aplicacion/` | Programa principal, ventana, calidad y rutas de recursos/guardados. |
| `geometria/` | Figuras, vértices, matrices, curvas y cálculos CSG. |
| `renderizado/` | OpenGL, materiales, iluminación, sombras, reflejos y shaders. |
| `escenario/` | Mundo y distribución; subcarpetas de edificios, naturaleza, objetos y personaje. |
| `salas/` | Interiores, museo, taller y cambios entre escenas. |
| `interfaz/` | Menús, botones y aviso de origami por proximidad. |
| `editores/` | Edición del jardín y los sólidos, y guardado del taller. |
| `animaciones/` | Libro y puertas. |
| `pruebas/` | Comprobaciones y ejercicios automáticos del juego. |
| `assets/` | Imágenes y texturas. |

## Para la explicación de clase

1. [Programa principal](aplicacion/main.py): `init`, `reshape`, `teclado`, `animar`, `display` y `main`.
2. [Figuras](geometria/geometry.py): vértices y caras del cubo.
3. [Transformaciones](geometria/math3d.py): rotaciones, proyección e interpolación.
4. [Dibujo OpenGL](renderizado/renderer.py): buffers y llamadas de dibujo.

El shader de materiales está en `renderizado/shaders/material.frag`.

`__init__.py` identifica los paquetes de Python. `__pycache__` es una caché generada automáticamente. `estructura.json` es el índice de ubicaciones usado en la compilación y las comprobaciones.

Los `.pyc` antiguos están archivados fuera del código activo, en `recuperacion/orden_carpetas_20261207/bytecode_referencia/`. Los guardados continúan en `datos/guardados/`.
