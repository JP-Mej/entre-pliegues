# Preparación de la actualización de PC

La estructura local está organizada y las rutas de inicio y compilación están
adaptadas. Este documento sirve para revisar futuros
commits y actualizaciones antes de publicarlos. Esta organización no incluye el port web.

## Contenido que se debe revisar

- `README.md` y `documentacion/`: instrucciones y estructura nuevas.
- `pc/codigo/`: versión de PC recuperada y ajustes de optimización.
- `pc/ejecutable/`: binario reconstruido con las rutas de datos nuevas.
- `pc/lanzadores/`: accesos con rutas relativas.
- `pc/compilacion/`: especificación de PyInstaller y dependencias.
- `.gitignore`: incluye los `.pyc` necesarios de `pc/codigo`, pero excluye
  `pc/datos`, entornos virtuales, cachés y resultados de compilación.

## Antes de crear el commit

1. Revisar `git status` y `git diff --cached --stat` desde la raíz.
2. Confirmar que las eliminaciones en `mundo_papel` y del ejecutable de la raíz
   corresponden a sus nuevas ubicaciones bajo `pc`.
3. Confirmar que los 73 `.pyc` recuperados aparecen como archivos para incluir;
   no son cachés opcionales de esta entrega.
4. Mantener fuera del commit guardados, capturas, entornos y respaldos locales.
5. Crear el commit y subirlo cuando se decida publicar esta actualización.

Los respaldos de las fuentes anteriores se conservaron fuera del repositorio.
No se requiere mezclar esta actualización con la rama del port WebGL.
