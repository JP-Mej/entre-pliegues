# Entre Pliegues · versión PC actualizada

Proyecto de Computación Visual en Python y OpenGL 3.3. Esta carpeta contiene la
versión de PC recuperada del ejecutable del compañero, con las optimizaciones
comprobadas en la RX 560. La versión web se trabaja por separado.

## Abrir el juego

Abre `pc/ejecutable/Entre Pliegues.exe`. Incluye Python y sus dependencias y usa
calidad equilibrada. No necesitas instalar Python para usar el ejecutable.
También puedes abrir `pc/lanzadores/Calidad_Alta.cmd` o `pc/lanzadores/Calidad_Ligera.cmd`.

Los perfiles conservan los cinco modelos de sombreado, la geometría, las sombras,
los espejos, las texturas, la oclusión ambiental y el desenfoque. Cambian resolución
y muestras de algunos efectos. Se conserva MSAA 4×.

## Estado del código recuperado

`pc/codigo/` contiene **18 módulos recuperados con fuente**, **73 módulos
compilados originales `.pyc`**, dos archivos Python de inicio/optimización y los
recursos. **Todavía no es el código fuente editable completo de la versión del
compañero.** Los `.pyc` requieren Python 3.11 de 64 bits.

Las fuentes anteriores se respaldaron antes de actualizar. No se dejan archivos
`.py` antiguos junto a los `.pyc` del mismo nombre: Python daría prioridad a esas
fuentes y mezclaría versiones.

El inicio es `pc/codigo/iniciar.py`; ejecuta el `main.pyc` original y aplica el
perfil seleccionado. `rendimiento.py` y `material.frag` contienen los ajustes
editables. Los módulos recuperados siguen siendo necesarios para el juego.

## Ejecutar con Python

Desde la raíz, con Python 3.11 instalado:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r pc\codigo\requirements.txt
.\.venv\Scripts\python.exe pc\codigo\iniciar.py
```

Para elegir perfil, añade `--calidad alta` o `--calidad ligera`.
`pc/lanzadores/Iniciar_codigo.cmd` utiliza el entorno del repositorio si existe y admite
los argumentos originales, como `--scene`, `--frames`, `--shading` y `--no-save`.

## Escenas y controles

Se conservan pueblo, castillo, jardín de curvas, taller CSG, sala de espejos y
museo de materiales. Los modelos son GGX/PBR, Blinn-Phong, Phong, Lambert y toon.

| Acción | Control |
| --- | --- |
| Caminar | WASD |
| Correr / saltar | Shift / Espacio |
| Cámara / acercar | Arrastrar / rueda |
| Entrar, salir o interactuar | E / botones junto a la puerta |
| Plegar el pueblo | U |
| Sombreado / análisis | B / F4 |
| Malla / normales / plano | F / N / G |
| Vuelo | F2; E/Q para subir/bajar |
| Captura | F12 |

El taller conserva operaciones booleanas, edición con ratón, transformaciones,
historial y guardado. El jardín conserva Bézier, de Casteljau y edición de puntos.

## Optimización

El shader evita cálculos de luces con potencia cero y cálculos especulares que
no aportan a Lambert o toon. Alta mantiene el muestreo original. Equilibrada
reduce las sombras de 4096/2048 a 2048/1024 y el desenfoque de 32 a 16 muestras.

La prueba previa a 1280×720 en una RX 560 registró:

| Escena | Original | Equilibrada |
| --- | ---: | ---: |
| Pueblo | 35,8 FPS | 58,8 FPS |
| Castillo | 48,5 FPS | 60,4 FPS |
| Espejos | 51,7 FPS | 60,3 FPS |

Son mediciones de esa máquina, no garantías para otros equipos o condiciones.
Para comprobar el inicio sin alterar el guardado:

```powershell
.\.venv\Scripts\python.exe pc\codigo\iniciar.py --frames 60 --no-save
```

Las pruebas de la versión fuente anterior se conservaron en el respaldo local y
no se presentan como pruebas de esta entrega recuperada.

## Compilar el ejecutable

Con Python 3.11, desde la raíz:

```powershell
.\.venv\Scripts\python.exe -m pip install -r pc\compilacion\requirements-build.txt
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --distpath pc/ejecutable --workpath build/pc pc\compilacion\Entre_Pliegues.spec
```

La configuración usa rutas relativas al proyecto. La salida es
`pc/ejecutable/Entre Pliegues.exe`.

## Datos locales y distribución

`runtime_paths.py` y `solid_storage.py` se ajustaron para compartir
`pc/datos/guardados/taller_solidos.json` al abrir el código o el ejecutable.
Las capturas anteriores se conservaron en las subcarpetas `ejecutable_anteriores`
y `codigo_anteriores` de `pc/datos/capturas`.

Si se distribuye únicamente el `.exe`, sin el árbol del repositorio, sus datos
se crean en una carpeta `datos` junto a ese ejecutable.

Los recursos `assets` permanecen junto al código porque varios módulos
recuperados usan rutas relativas a sus propios archivos.
