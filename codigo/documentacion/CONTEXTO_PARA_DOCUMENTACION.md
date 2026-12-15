# Contexto técnico para documentar Entre Pliegues

**Destinatario:** responsable de la documentación y de la explicación técnica.
**Fecha de referencia:** 8 de diciembre de 2026.
**Repositorio:** https://github.com/JP-Mej/entre-pliegues
**Versión revisada:** commit `5c34a9c84319597d5520aca550c42db093fe6950`.
**Ramas en esa entrega:** `main` y `pc` apuntan al mismo commit.

Este documento describe la implementación actual y ofrece una ruta para comprobar cada explicación en el código. No es una especificación de funciones futuras. Los nombres de archivos y funciones son referencias; los números de línea pueden cambiar.

> **Actualización local del 15 de diciembre de 2026:** las fuentes de entrega ya no incluyen `/codigo/pruebas/`, sus recorridos automatizados en `/codigo/aplicacion/main.py`, `/codigo/escenario/world_folding.py` ni el exportador de mapas PNG de `/codigo/renderizado/materials.py`. El índice actual contiene 88 módulos. Los mapas se siguen generando en memoria. Pillow sigue utilizándose para guardar capturas desde `/codigo/aplicacion/main.py`. Las comprobaciones mencionadas más abajo describen el desarrollo y los respaldos locales, no una carpeta de pruebas incluida en la entrega. Esta limpieza está incorporada al ejecutable recompilado el 15 de diciembre de 2026; los cambios locales aún no están publicados en GitHub.

## 1. Qué es el proyecto

Entre Pliegues es un juego de exploración 3D con estética de maqueta de papel. El usuario recorre un pueblo, entra en espacios temáticos e interactúa con demostraciones de computación visual: reflexión en espejos, curvas de Bézier, construcción de sólidos y materiales e iluminación. El castillo es otra escena explorable.

La escena se construye en buena parte de forma procedural: funciones de Python generan vértices e índices y componen muchas piezas con transformaciones. Las imágenes de interfaz y los mapas de materiales complementan esa geometría.

Para documentar el proyecto hay que conectar tres niveles: **los datos geométricos**, **la lógica que los organiza y modifica** y **el renderizado que produce la imagen**.

## 2. Estructura vigente de la entrega

```text
Entre Pliegues.exe             Ejecutable de Windows con el icono del proyecto
README.md                     Instrucciones generales
codigo/
  iniciar.py                  Entrada para ejecutar desde Python
  requirements.txt            Dependencias de ejecución
  estructura.json             Índice de módulos
  LEEME.md                    Guía del código
  aplicacion/
  geometria/
  escenario/
    edificios/
    naturaleza/
    objetos/
    personaje/
  renderizado/
    shaders/material.frag
  salas/
  interfaz/
  editores/
  animaciones/
  assets/
```

**Ya no hay una carpeta intermedia `pc/`.** Las rutas antiguas como `pc/codigo/main.py` o `pc/codigo/aplicacion/main.py` no describen esta entrega. El archivo principal vigente es `codigo/aplicacion/main.py`.

El nombre de rama `pc` identifica la versión de escritorio. `main` también contiene esta entrega. El repositorio conserva su historial, pero las versiones se pueden separar mediante ramas.

`datos/`, `.venv/`, las cachés y `recuperacion/` son elementos locales excluidos de Git. Los scripts y prototipos de recuperación no deben presentarse como componentes del juego distribuido. El ejecutable se compiló al cerrar esta entrega; editar un `.py` posteriormente no lo actualiza automáticamente.

## 3. Responsabilidad de cada tecnología

| Tecnología | Función real en este proyecto |
| --- | --- |
| Python | Ejecuta la lógica, genera geometría, actualiza estado y coordina el programa. |
| Pygame | Crea la ventana y solicita el contexto OpenGL, recibe entradas, mide tiempos, compone imágenes y textos de interfaz y presenta el fotograma. |
| PyOpenGL | Permite llamar a la API OpenGL desde Python. |
| OpenGL 3.3 Core | Proporciona las operaciones gráficas: buffers, texturas, shaders, dibujo, profundidad y framebuffers. |
| GLSL | Lenguaje de los programas de vértices y fragmentos que ejecuta la GPU. |
| NumPy | Representa y procesa matrices, posiciones y otros datos numéricos. |
| Pillow | Ayuda a cargar y procesar recursos de imagen. |
| manifold3d | Resuelve operaciones booleanas sobre sólidos en el módulo de geometría CSG. |
| PyInstaller | Empaqueta Python, dependencias y recursos en el ejecutable; no es el motor gráfico. |

OpenGL es una **API de renderizado**, no el sistema de colisiones, el controlador del personaje ni un motor completo de videojuegos. Pygame tampoco calcula automáticamente esas reglas: las implementa nuestro código.

## 4. Mapa de carpetas y responsabilidades

| Carpeta | Responsabilidad | Puntos de entrada útiles |
| --- | --- | --- |
| `aplicacion` | Arranque gráfico, eventos, estado, movimiento, cámara, perfiles y rutas. | `main.py`, `rendimiento.py`, `recursos.py`, `runtime_paths.py` |
| `geometria` | Mallas, matrices, recortes, extrusión, superficies, curvas y CSG. | `geometry.py`, `math3d.py`, `paper_geometry.py`, `paper_kit.py`, `garden_math.py`, `csg_geometry.py`, `csg_boundary.py` |
| `escenario` | Construcción y distribución del pueblo, personaje y colisiones. | `world.py`, `collisions.py`, `village_layout.py`, `map_layout.py` |
| `salas` | Escena activa, accesos, interiores, configuración e intercambio entre escenas. | `scenes.py`, `scene_catalog.py`, `room_settings.py` |
| `renderizado` | Recursos GPU y pasadas que producen la imagen. | `renderer.py`, `shaders/material.frag` y los auxiliares descritos abajo |
| `interfaz` | Menús, paneles, acciones, lienzo, transferencia del HUD y tarjetas de proximidad. | `hud.py`, `ui_actions.py`, `ui_canvas.py`, `hud_upload.py`, `paper_style.py`, `interaction_prompt.py` |
| `editores` | Interacción con curvas y sólidos, historial y guardado de construcciones. | `garden_editor.py`, `solid_editor.py`, `solid_storage.py` |
| `animaciones` | Cruce de puertas y transición visual del libro. | `door_animation.py`, `book_animation.py`, `book_geometry.py`, `book_transition.py` |
| `assets` | Icono, imágenes, mapas de materiales y avisos de licencias. | `ui/interaction_origami.png`, `materiales/`, `licenses/` |

`__init__.py` identifica un paquete. `__pycache__` y los `.pyc` generados automáticamente no son el código que se debe estudiar.

## 5. Traza global: desde el arranque hasta un fotograma

```text
codigo/iniciar.py : main()
  -> selecciona el perfil de calidad
  -> instala las tarjetas de interacción sobre el HUD
  -> aplicacion/main.py : main()
     -> interpreta argumentos de ejecución
     -> run(args)
        -> init(args): ventana y contexto OpenGL
        -> Renderer(): recursos y estados gráficos
        -> mundo, sesión, HUD, cámara y control del personaje
        -> bucle principal:
           entradas -> actualización -> objetos y matrices
           -> display() -> Renderer.render()
           -> HUD.draw() -> Renderer.overlay()
           -> pygame.display.flip()
```

Esta es una guía del recorrido, no una transcripción completa del orden de cada instrucción. Hay ramas para editores, capturas, pausa y transiciones. La sesión determina qué mundo aporta los objetos; no se dibuja siempre el pueblo.

### Inicialización de OpenGL

En `aplicacion/main.py`, `init(args)`:

1. Inicializa Pygame y la adaptación de escala de pantalla.
2. Solicita OpenGL **3.3 Core**, profundidad de **24 bits** y MSAA de **4 muestras**.
3. Calcula tamaño y posición de la ventana.
4. Llama a `pygame.display.set_mode(..., pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE, ...)`. **Aquí se crea la ventana y su contexto OpenGL.**
5. Si falla ese intento, vuelve a intentarlo sin el MSAA solicitado.
6. Configura el icono y llama a `reshape()`, que utiliza `glViewport()`.
7. Consulta versión, renderizador y muestras efectivas con funciones OpenGL.

Importar `OpenGL.GL` no crea el contexto. Solicitar un búfer de profundidad tampoco activa por sí solo la prueba de profundidad: `Renderer` la activa con `glEnable(GL_DEPTH_TEST)`.

`reshape()` define el área de dibujo; no construye la perspectiva. Las matrices de cámara se calculan por separado.

### Actualización del juego

En el mismo archivo:

- `State` conserva opciones, parámetros y estado de interacción.
- `teclado()` convierte teclas mantenidas en ejes de entrada; `run()` procesa además eventos puntuales.
- `Motion.update()` calcula desplazamientos, comprueba zonas transitables y actualiza altura y salto.
- `Camera.update()` calcula posición de cámara y matrices de vista y proyección.
- `animar()` avanza el tiempo de animación cuando corresponde.
- `SceneSession.update()` coordina los cambios de escena y las puertas.
- `display()` delega el dibujo 3D en `Renderer.render()`.

La lógica utiliza `dt`, tiempo transcurrido entre cuadros. No debe confundirse la actualización del movimiento con el renderizado de una imagen.

## 6. Traza central para explicar OpenGL

### A. Crear geometría: `geometria/geometry.py`

Empezar por `cube()`. Devuelve dos arreglos: vértices e índices.

Cada registro de vértice contiene:

```text
x, y, z, nx, ny, nz, u, v
posición | normal | coordenadas de textura
```

El cubo tiene seis caras, dos triángulos por cara, 36 índices y 24 registros de vértice. Se repiten las esquinas entre caras para asignar normales y coordenadas UV independientes. No afirmar que utiliza 24 posiciones geométricas distintas.

`paper_geometry.py` y `paper_kit.py` amplían esta idea a recortes con grosor, cantos, superficies y piezas plegadas. `paper_geometry.bake()` transforma y combina geometrías para agruparlas en una malla.

### B. Subir datos: `renderizado/renderer.py`, clase `Mesh`

| Recurso | Qué contiene o configura | Llamadas que se deben localizar |
| --- | --- | --- |
| VBO | Datos de los vértices. | `glGenBuffers`, `glBindBuffer`, `glBufferData` |
| EBO | Índices que unen los vértices en triángulos. | `GL_ELEMENT_ARRAY_BUFFER`, `glBufferData` |
| VAO | Asociaciones de buffers y formato de los atributos. | `glGenVertexArrays`, `glBindVertexArray`, `glVertexAttribPointer` |

Los ocho valores de un vértice ocupan 32 bytes: tres flotantes de posición, tres de normal y dos de UV. La clase configura esos atributos para que los shaders interpreten correctamente el buffer.

### C. Crear objetos: `escenario/world.py`

`PaperWorld.add()` registra una instancia con una malla, una matriz de modelo, un color y propiedades de superficie. `box()` y otros ayudantes facilitan componer piezas. Los módulos de edificios, naturaleza, objetos y personaje utilizan este mecanismo.

Hay que distinguir **malla** de **objeto/instancia**: varias piezas pueden reutilizar la misma malla con transformaciones distintas. `PaperWorld.batch()` combina objetos compatibles para reducir trabajo de dibujo.

### D. Transformar: `geometria/math3d.py`

Funciones principales: `translate()`, `rotate()`, `scale()`, `look_at()`, `perspective()` y `ortho()`.

```text
posición en clip = P × V × M × posición local
```

- **M, modelo:** lleva la pieza al mundo.
- **V, vista:** expresa el mundo respecto de la cámara.
- **P, proyección:** representa la escena con perspectiva o proyección ortográfica.

Con vectores columna, `T @ R @ S` aplica primero escala, luego rotación y finalmente traslación. `rotate()` recibe radianes. La transformación a coordenadas de pantalla también requiere división por la coordenada homogénea y aplicación del viewport; no decir que multiplicar por P produce directamente píxeles.

### E. Procesar vértices: `renderer.py`, variable `VERT`

El vertex shader está escrito en GLSL dentro de una cadena de Python. Obtiene la matriz del objeto —uniforme o atributos de instancia— y calcula, entre otras operaciones:

```glsl
vec4 p = M * vec4(position, 1);
gl_Position = projection * view * p;
```

También transforma normales mediante la inversa transpuesta, transmite UV y prepara datos para iluminación, sombras y recorte. `_program()` compila y enlaza shaders con las utilidades de PyOpenGL.

### F. Dibujar y calcular apariencia

`Mesh.draw()` contiene `glDrawElements(GL_TRIANGLES, ...)`. La escena principal también utiliza **dibujo instanciado**, mediante `_instances()` y `_draw_groups()`, para agrupar instancias de una malla.

Después del procesamiento de vértices, OpenGL rasteriza los triángulos y genera fragmentos. El shader `renderizado/shaders/material.frag` calcula sus colores a partir de materiales, luces y texturas. Las pruebas y operaciones posteriores, como profundidad y mezcla, determinan su contribución a la imagen.

Un fragmento no es necesariamente un píxel final visible. La GPU ejecuta el trabajo gráfico; Python prepara los datos y emite las órdenes.

### G. Presentar

El renderizador compone la escena y superpone el HUD. Finalmente `pygame.display.flip()` solicita presentar el fotograma mediante el intercambio de los búferes de la ventana.

## 7. Todos los archivos de renderizado

| Archivo | Papel dentro de la implementación |
| --- | --- |
| `renderer.py` | Coordina mallas, shaders, parámetros, visibilidad, instancias y pasadas de dibujo. |
| `shaders/material.frag` | Calcula la apariencia de las superficies. Incluye selección de modelos de sombreado y modos de inspección. |
| `materials.py` | Genera mapas básicos y el entorno de materiales. |
| `texture_quality.py` | Prepara mapas de color, normales y rugosidad y configura su muestreo y filtrado. |
| `scene_lighting.py` | Calcula datos de luces y matrices desde las luces según el estado de la escena. |
| `render_targets.py` | Crea destinos de renderizado fuera de pantalla con color HDR, profundidad y MSAA. |
| `soft_shadows.py` | Complementa los mapas de sombras con cálculo y filtrado de sombras suaves PCSS. |
| `contact_shadows.py` | Calcula oclusión ambiental en espacio de pantalla a partir de la profundidad y la suaviza respetando bordes. |
| `paper_edges.py` | Clasifica cantos y añade lógica al shader para distinguir la cara pintada del borde de cartulina. |
| `miniature.py` | Prepara efectos de acabado de maqueta, fondo y profundidad de campo. |
| `entry_effect.py` | Shader de los círculos y estelas de acceso. |
| `gl_fast.py` | Acceso a funciones OpenGL mediante `ctypes` para reducir intermediación de llamadas desde Python. |
| `__init__.py` | Identifica el paquete; no ejecuta una pasada gráfica. |

### Orden general de las pasadas de `Renderer.render()`

1. Prepara luces, datos de objetos e instancias y selecciona visibilidad.
2. Cuando están habilitadas, dibuja mapas de profundidad del sol y del foco para las sombras.
3. Para cada superficie reflectante activa y visible, renderiza una vista reflejada en otro framebuffer, con un plano de recorte.
4. Dibuja la escena principal y las superficies de espejo en el destino HDR/MSAA.
5. Resuelve el multimuestreo a texturas de color y profundidad.
6. Cuando corresponde, calcula oclusión ambiental y prepara el acabado de maqueta.
7. Ejecuta la composición final, incluidos ajustes de tono y gamma según el modo.
8. Dibuja efectos de acceso y depuración que correspondan.
9. Fuera de `render()`, `overlay()` superpone la interfaz.

Este orden depende de los interruptores y del modo de inspección. No afirmar que todos los efectos se ejecutan siempre. Los reflejos planares no son trazado de rayos. El mapa de normales modifica la normal utilizada para sombrear, no desplaza por sí solo los vértices. La oclusión ambiental de pantalla no equivale a una simulación completa de iluminación global.

## 8. Trazabilidad por función visible

| Función que ve el usuario | Recorrido que debe comprobarse |
| --- | --- |
| Caminar y saltar | Pygame en `main.run()` → `teclado()` y eventos → `Motion.update()` → `world.walkable()`/`can_step()` cuando existe/`ground()` → transformación del personaje. |
| Entrar o salir de una sala | `salas.scenes.interaction()` → tecla E o acción del HUD → `SceneSession.request()` y `update()` → puerta y transición del libro → cambio de mundo activo. |
| Ver un espejo | Geometría de la sala y definición del espejo → `geometria.planar.reflection_matrix()` → pasada reflejada de `Renderer.render()` → textura dibujada en la superficie. |
| Editar la curva | `interfaz.hud` y `ui_actions`/`editores.garden_editor` → estado de control → `geometria.garden_math` y `math3d.bezier()` → geometría/posición animada → renderizador. |
| Construir un sólido | HUD y `solid_editor` → parámetros de operandos → `csg_geometry` → `csg_boundary`/manifold3d → malla resultante → renderizado. |
| Guardar una construcción | `editores.solid_storage` → validación y lectura/escritura local → `aplicacion.runtime_paths.output_directory()`. |
| Cambiar iluminación | HUD/`ui_actions` y `room_settings` → `State` → `scene_lighting` → parámetros del shader. |

En cada explicación deben identificarse **entrada, transformación de datos, salida y consumidor**. El renderizador no decide las reglas de interacción ni calcula las operaciones booleanas del taller.

## 9. Interfaz y tarjetas de papel

Hay dos técnicas visuales diferentes:

- `interfaz/paper_style.py` dibuja fondos, tipografía y adornos de libro/cuaderno con Pygame y conserva fondos rasterizados en caché. El título usa un libro sencillo arriba a la derecha; Menú queda a la izquierda. Las opciones tienen acabado editorial y los controles una tira de cuaderno.
- `interfaz/interaction_prompt.py` reutiliza `assets/ui/interaction_origami.png` como ilustración de papel. El título del destino, la acción y la tecla E se añaden como texto y formas dinámicas.

La tarjeta de acceso es **una superposición 2D vinculada a un punto 3D**, no una hoja de geometría 3D dentro de la escena. `project()` calcula su posición mediante vista y proyección; `projected_width()` aproxima su ancho en pantalla según un tamaño del mundo. Tiene un límite de tamaño cercano, se atenúa al quedar pequeña y se oculta a mayor distancia o cuando no puede proyectarse en la vista. Por esos límites no es un escalado físico ilimitado.

La proximidad del personaje determina si hay interacción; la cámara determina posición y tamaño visual del aviso. Alejar la cámara no equivale a alejar al personaje. La tarjeta permite E o clic, y desaparece al salir de la zona de interacción.

La ruta del HUD es `HUD.draw()` → órdenes de `Canvas` → superficie Pygame → `HudUpload`/textura OpenGL → `Renderer.overlay()`. `interaction_prompt.install()` adapta métodos del HUD al arrancar; no es una segunda escena independiente.

## 10. Colisiones y estado del plegado

Las colisiones se calculan en Python. `escenario/collisions.py` define huellas rectangulares o redondas en XZ con margen para el personaje. `movement_obstacle()` adapta las huellas caminables: permite atravesar ciertos adornos pequeños y reduce las flores a su base. La distribución visual utiliza sus referencias geométricas sin esos cambios de movimiento.

El castillo tiene reglas adicionales de altura y escalera en `castle_layout.py` y `castle.py`, además de las dependencias de sus alas. Las barandillas, el pasillo ensanchado y los límites de cámara fueron ajustados.

**La opción de plegar manualmente todo el pueblo se retiró.** No se debe documentar la tecla U ni un botón de plegado como funciones disponibles. El mundo principal permanece desplegado. Se conservan las transiciones del libro al cambiar entre salas; eso es un mecanismo diferente. Puede quedar código auxiliar de plegado, pero su existencia no demuestra que haya un control activo para el usuario. Las pruebas descartadas de plegado de castillo no forman parte de esta entrega.

## 11. Fuentes `.py`, bytecode y ejecutable

Las primeras versiones distribuían numerosos módulos `.pyc`; se recuperaron fuentes legibles y posteriormente se reorganizaron y modificaron. No debe afirmarse que el código actual sea idéntico byte por byte al de la primera versión.

Al ejecutar fuentes, Python las compila a bytecode y puede conservar cachés `.pyc`. Tener un `.pyc` previamente compilado puede ahorrar compilación durante la carga, pero no mejora por sí solo los FPS frente al mismo código fuente. El ejecutable contiene el entorno y recursos empaquetados; no traduce automáticamente todo el juego a instrucciones nativas optimizadas ni recibe las ediciones posteriores de los `.py`.

La recuperación permite leer y explicar el programa. No debe presentarse como una reescritura con GLUT o como un motor basado en `glBegin/glEnd`.

## 12. Comparación con OpenGL tradicional

Si se necesitan relacionar los conceptos del curso con esta implementación:

| Concepto | Implementación actual |
| --- | --- |
| Definir vértices y caras | Arreglos en geometría y buffers GPU. |
| Dibujar primitivas | `glDrawElements` y dibujo instanciado con triángulos. |
| Trasladar, girar y escalar | Matrices explícitas de `math3d.py`. |
| Colocar la cámara y proyectar | `look_at()`, `perspective()` y `ortho()`; matrices enviadas a shaders. |
| Calcular luz y material | Código GLSL del shader de fragmentos. |
| Función de dibujo | `display()` delega en `Renderer.render()`. |

Son correspondencias conceptuales; no son llamadas intercambiables en el contexto Core. No insertar funciones antiguas únicamente para que parezca otro estilo de implementación.

## 13. Validación y límites de lo comprobado

Al preparar el commit de referencia se comprobó:

- Sintaxis e importación de los 97 módulos del índice, incluido el punto de entrada.
- Rutas de recursos y datos después de eliminar la carpeta intermedia `pc/`.
- Ejecutable con 96 módulos del índice empaquetados, además del punto de entrada.
- Recursos del icono incorporados al ejecutable.
- Arranque y capturas reales del ejecutable en pueblo, castillo y jardín, sin errores OpenGL reportados en esas pruebas.

Durante las modificaciones también se probaron controles de las interfaces, tarjetas, circulación por la escalera y el pasillo y paso junto a adornos. Las pruebas de movimiento con `dt` equivalente a 30/60/144 FPS **no son un benchmark de FPS alcanzados por la aplicación**. No prometer una tasa de fotogramas universal ni ausencia absoluta de errores. El comportamiento depende del equipo, resolución y perfil.

Los informes y capturas auxiliares se guardaron localmente en `recuperacion/`, que está excluida de Git. Quien solo descargue el repositorio debe reproducir las comprobaciones que necesite citar; no referenciar esos respaldos como anexos públicos disponibles.

Una captura verifica una vista; no prueba por sí sola todas las colisiones. `gl_errors: []` indica que no se recogieron errores OpenGL en ese recorrido, no que toda la aplicación esté libre de defectos.

## 14. Ruta de estudio y propuesta de documentación

Orden recomendado de lectura:

1. `iniciar.py` y `main.py`: arranque, `init()`, `reshape()`, `State`, bucle y `display()`.
2. `geometry.cube()` y `math3d.py`: un caso pequeño de geometría y transformaciones.
3. `renderer.Mesh`, `VERT`, `_program()` y `material.frag`: carga y procesamiento GPU.
4. `PaperWorld.add()`, `batch()` y `objects()`: composición de muchas piezas.
5. `Renderer.render()`: conectar el caso básico con sombras, reflejos y composición.
6. Salas y editores: explicar cada demostración siguiendo la tabla de trazabilidad.
7. HUD y tarjetas: separar superposición 2D de geometría 3D.
8. Pruebas y limitaciones: respaldar los resultados observados.

Para cada sección del informe incluir: propósito, archivos y funciones concretos, datos de entrada y salida, concepto de computación visual, captura o comprobación reproducible y límites. Priorizar ejemplos pequeños del código real sobre listados completos.

Ejemplo de trazabilidad para un cubo: `geometry.cube()` produce vértices/índices → `Mesh` los carga → un objeto aporta M y material → cámara aporta V/P → shader transforma → llamada de dibujo genera triángulos → fragment shader calcula apariencia → se compone y presenta la imagen.

## 15. Indicaciones para quien redacte

- Tomar el commit indicado como referencia y registrar si se trabaja sobre uno posterior.
- Usar rutas relativas vigentes; no rutas personales de Windows ni la estructura antigua `pc/codigo`.
- Separar función del archivo, concepto matemático y llamada gráfica. No atribuir a OpenGL lo que realiza Python.
- No confundir los distintos archivos llamados `main()` ni afirmar que `init()` sea una función incorporada de OpenGL.
- Mantener las explicaciones y comentarios técnicos claros y concisos. Evitar comparaciones personales como «esto está hecho como el profesor».
- Describir las bibliotecas que intervienen realmente, incluida manifold3d en CSG. No atribuir a código propio la implementación interna de esas bibliotecas.
- Conservar los archivos de licencias de `licencias/`.
- No presentar prototipos retirados, opciones inexistentes ni respaldos locales como funciones actuales.
- No reconstruir ni modificar el juego solo para redactar la documentación. Si una afirmación no puede vincularse a código o prueba, verificarla antes de incluirla.

## 16. Cómo ejecutar la versión de referencia

Para jugar sin preparar Python: abrir `Entre Pliegues.exe` desde la raíz.

Para ejecutar las fuentes desde la raíz del repositorio, en PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r codigo/requirements.txt
.\.venv\Scripts\python.exe codigo/iniciar.py
```

Ejemplo de captura reproducible desde fuentes:

```powershell
.\.venv\Scripts\python.exe codigo/iniciar.py --scene garden --controls --frames 4 --screenshot garden.png --report garden.json
```

Para una escena concreta, revisar las opciones aceptadas por `main.py`. Las capturas de pocos cuadros no representan una evaluación de rendimiento estable. No buscar un lanzador en `lanzadores/`: esa carpeta ya no forma parte de la entrega pública actual.

