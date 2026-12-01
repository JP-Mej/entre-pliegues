# Entre Pliegues

Un mundo interactivo de papel desarrollado en Python y OpenGL 3.3. Proyecto de Computación Visual del Grupo 5.

## Características

- Pueblo sobre un libro con casas desplegables y transiciones al entrar o salir.
- Personaje de papel con anverso, reverso, sombrero de copa y animación de marcha.
- Exploración con cámara libre, paseo, vista lateral y ciclo de día y noche.
- Taller exterior con papel, cartón, aluminio, tela, madera y otros acabados.
- Casa amarilla: unión, intersección y diferencias de sólidos; edición con ratón y guardado automático.
- Casa azul: espejos, esculturas animadas y controles de iluminación.
- Casa coral: curva Bézier editable, construcción de Casteljau y flores articuladas.
- Materiales con mapas de color, normales y rugosidad; luces, sombras y análisis del sombreado.

## Requisitos

Para abrir el ejecutable necesitas Windows de 64 bits y una GPU compatible con OpenGL 3.3. No requiere instalar Python.

## Ejecutar sin instalar Python

1. [Descarga Entre Pliegues.exe](https://github.com/JP-Mej/entre-pliegues/raw/refs/heads/main/Entre%20Pliegues.exe), o descarga el repositorio completo con **Code → Download ZIP** y extráelo.
2. Guarda el ejecutable en una carpeta con permiso de escritura y ábrelo con doble clic.
3. La aplicación creará sus carpetas de guardado y capturas al utilizarlas.

El archivo `Entre Pliegues.exe`, en la raíz del repositorio, incluye Python, el shader, los materiales y las dependencias de la aplicación.

## Ejecutar el código

Para trabajar con el código, utiliza Python 3.11 de 64 bits. Las dependencias están en `mundo_papel/requirements.txt`. Desde la raíz del proyecto, en PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r mundo_papel\requirements.txt
.\.venv\Scripts\python.exe mundo_papel\main.py
```

También puedes abrir `mundo_papel/Iniciar.cmd`. La primera preparación del entorno necesita acceso a Internet.

## Controles

| Acción | Control |
| --- | --- |
| Caminar | W, A, S y D |
| Correr / saltar | Shift / Espacio |
| Mover la cámara | Arrastrar fuera de los paneles |
| Acercar o alejar | Rueda del ratón fuera de los paneles |
| Leer un panel largo | Rueda sobre el panel o su barra lateral |
| Entrar o salir de una casa | E o botón junto a la puerta |
| Opciones de exploración y día/noche | Menú |
| Captura de pantalla | F12 |
| Vuelo opcional | F2; WASD para desplazarse, E/Q para subir/bajar |

Las herramientas se muestran al llegar a su zona. En el taller de sólidos, pulsa **Editar con ratón**, selecciona A o B y utiliza **Mover**, **Rotar** o **Escalar**. El botón derecho orbita la cámara, Shift mejora la precisión y Esc cancela un arrastre. Deshacer y Rehacer también admiten Ctrl+Z y Ctrl+Y.

En el jardín, arrastra P1 y P2 para modificar la curva; P0 y P3 permanecen fijos. El panel permite cambiar la profundidad de los controles y la apertura de las flores.

## Guardado y capturas

El taller conserva la construcción en `guardados/taller_solidos.json`, en la raíz del proyecto. Al ejecutar desde el código, las capturas se guardan en `mundo_papel/capturas/`. En el ejecutable, `guardados/` y `capturas/` se crean junto al archivo `.exe`.

El historial de edición dura durante la sesión. Las pruebas y los recorridos con `--frames` no leen ni modifican el guardado personal. También existe `--no-save` para ejecutar sin persistencia.

## Estructura

```text
entre-pliegues/
├── README.md
├── .gitignore
├── Entre Pliegues.exe       # Aplicación lista para ejecutar en Windows
└── mundo_papel/
    ├── main.py              # Estado, cámara y bucle de la aplicación
    ├── world.py             # Pueblo y objetos del escenario
    ├── renderer.py          # Pipeline OpenGL, sombras y reflejos
    ├── material.frag        # Sombreado de materiales
    ├── csg_boundary.py      # Operaciones booleanas entre mallas
    ├── solid_editor.py      # Selección y manipuladores
    ├── paper_character.py   # Recortes y animación del personaje
    ├── garden_editor.py     # Edición de P1 y P2
    ├── assets/              # Texturas, icono y avisos de dependencias
    ├── test_*.py            # Pruebas
    ├── requirements.txt
    └── Entre_Pliegues.spec
```

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s mundo_papel -v
```

Las pruebas incluyen geometría, materiales, transformaciones, CSG, colisiones, cámaras, controles, persistencia y animación del libro. Algunas crean una ventana de pygame.

Para comprobar interacciones en la aplicación:

```powershell
.\.venv\Scripts\python.exe mundo_papel\main.py --scene garden --view 6 --exercise-garden-editor --frames 115
.\.venv\Scripts\python.exe mundo_papel\main.py --scene lights --exercise-solid-editor --frames 325
```

## Crear un ejecutable

```powershell
.\.venv\Scripts\python.exe -m pip install -r mundo_papel\requirements-build.txt
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --distpath dist --workpath build mundo_papel\Entre_Pliegues.spec
```

El resultado se genera en `dist/Entre_Pliegues.exe`. El paquete incorpora el shader, los recursos y las bibliotecas necesarias.

## Dependencias

Se utilizan pygame-ce, PyOpenGL, NumPy, Pillow y Manifold. Manifold calcula las operaciones booleanas sobre mallas en CPU; OpenGL realiza el renderizado. Los avisos de Manifold incluidos en la distribución se encuentran en `mundo_papel/assets/licenses/`.
