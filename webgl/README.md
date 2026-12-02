# Entre Pliegues · WebGL 2

Port web del proyecto Python/OpenGL, preparado para Vercel. La GPU del visitante
renderiza las escenas; el servidor entrega archivos estáticos. No hay transmisión
de vídeo ni un servidor Python ejecutando el juego.

## Abrir y regenerar

- `Ver_en_local.cmd`: instala las dependencias web si faltan y abre un servidor local.
- `Convertir_Python_a_Web.cmd`: vuelve a exportar el proyecto Python y genera `dist/`.
- En terminal: `npm ci`, `npm run dev`, `npm run build`.
- Sólo regenerar datos y shaders: `npm run export:python`.

El conversor busca Python **3.11**, necesario para los módulos `.pyc` recuperados.
Si faltan dependencias Python, prepara un entorno aislado `.python-env`. Para la
web se necesita Node.js 22.12 o posterior. La versión desplegada no requiere
Python ni Node en la computadora del visitante.

`python/original/` conserva la versión Python recuperada: 18 módulos con fuente
verificada, 73 módulos compilados originales y los añadidos de optimización.
Las otras entregas Python del escritorio se mantienen independientes.

## Jugar

La web inicia siguiendo al personaje, con el panel de herramientas cerrado.

| Control | Acción |
| --- | --- |
| WASD / flechas | Caminar con colisiones y terreno |
| Shift | Correr |
| Espacio | Saltar |
| E | Entrar, salir o abrir las herramientas cercanas |
| Arrastrar / rueda | Girar la cámara / acercar |
| Tab | Alternar seguimiento, primera persona y vista general |
| U | Plegar / desplegar el pueblo |
| B / F4 | Cambiar sombreado / modo de análisis |
| F / N / G | Malla, normales / sombreado plano |
| I / K / X / C / R | Iluminación, sombras, texturas, normales y entorno |
| P / T | Pausa / recorrido de cámara |
| Escape | Abrir / cerrar el menú |
| F12 | Guardar captura |

Los rótulos sobre las puertas permiten caminar automáticamente hasta la casa,
rodeando obstáculos. Pulsa E al llegar. Al salir se conserva la posición junto a
la puerta. El museo permite cambiar forma y material; el taller CSG permite mover
ambas piezas, deshacer, rehacer y recuperar el último estado desde el navegador.
En pantallas táctiles aparecen botones de movimiento y salto.

## Qué conserva el port

- Seis escenas y geometría exportada del programa: pueblo, castillo, jardín,
  taller de sólidos, sala de espejos y museo de materiales.
- Los cinco modelos originales: GGX/PBR, Blinn-Phong, Phong, Lambert y toon.
- Análisis de albedo, normales, UV, rugosidad, especular y difusa; modo plano,
  malla de alambre y dibujo de normales.
- Mapas originales de color, normales y rugosidad, y los cantos de papel.
- Sombras PCF y PCSS, tres reflejos planares, MSAA, HDR cuando la GPU lo permite,
  oclusión ambiental y profundidad de campo.
- Cámara de seguimiento, orbital y primera persona, proyecciones perspectiva/ortográfica, colisiones,
  controles de luz y calidad, captura PNG y entrada a escenarios.
- Taller CSG con unión, intersección y diferencias entre cubo, esfera y cilindro,
  ejecutado en un Worker con **Manifold 3.5.5**, el mismo núcleo de Python.
- Bézier cúbica y de Casteljau, con controles de altura, amplitud y parámetro t.

## Cómo funciona la conversión

`python/exportar.py` ejecuta los generadores originales sustituyendo la subida de
mallas a OpenGL por una captura de arrays. Deduplica mallas por SHA-256 y exporta
matrices, materiales, terreno, colisiones, luces, espejos y fotogramas clave.
También adapta los shaders GLSL 330 a GLSL ES 300.

La escena binaria comprimida se guarda en `public/data/mundo.pack`; su índice es
`mundo.json`. La aplicación descomprime con `DecompressionStream`. Los datos se
generan antes de desplegar: Vercel no necesita ejecutar los `.pyc`.

El motor web está en `src/renderer.js`. Agrupa toda la geometría inmóvil y combina
el personaje en una malla con animación en el shader. Una prepasada de profundidad
evita ejecutar materiales costosos sobre superficies ocultas. Las sombras
estáticas se reutilizan; los efectos AO/DOF se calculan a media resolución. La
resolución adaptativa ajusta la carga sin apagar los efectos ni los cinco modelos.
Se puede desactivar en el panel para conservar una resolución de render fija.

En una prueba local de referencia a 1280×720, en la misma vista del pueblo, el
promedio pasó de 6,8 a 40,2 FPS; el perfil ligero obtuvo 50,8 FPS a 960×540. Las
llamadas de dibujo en reposo pasaron de 88 a 4. Es una medición aislada en Chrome
sin interfaz visible, no una garantía para otras escenas o dispositivos. El
perfil equilibrado usa MSAA 2×; Alta mantiene 4×. El muestreo y la apariencia del
postprocesado cambian respecto al primer port.

**No es un transpilador general de Python a JavaScript.** Los cambios de geometría,
materiales y shaders se regeneran con el conversor; las nuevas reglas de juego y
controles se adaptan en JavaScript. Las animaciones exportadas se interpolan entre
fotogramas clave. El movimiento, el plegado visual y las transiciones web están
adaptados; no reproducen cada detalle de las animaciones y editores nativos.
El historial y el guardado CSG web son locales al navegador. PCSS, ambiente, entorno y desenfoque tienen una
implementación adaptada al navegador, no una equivalencia visual píxel a píxel.

## Despliegue

`vercel.json` configura Vite y la salida estática `dist`. El proyecto Vercel se llama
`entre-pliegues-webgl`, en el equipo `pixel-f502`. En GitHub, el port está separado
en `webgl/`, rama `webgl-port`, dentro de `JP-Mej/entre-pliegues`.

Para regenerar y volver a desplegar desde una copia independiente, ejecuta
`npm run convert`, vincula el directorio con `vercel link` y usa `vercel deploy`.
Si el proyecto se configura con raíz `webgl`, despliega desde la raíz del repositorio.
La conexión de despliegue automático GitHub–Vercel requiere que la aplicación de
Vercel tenga acceso al repositorio; subir código a GitHub no concede ese acceso.

## Verificación

`npm run check` valida sintaxis, tamaños, índices, números finitos, colisiones,
salto, búsqueda de caminos y proximidad a puertas.
`tools/browser-check.mjs` comprueba las seis escenas, los cinco modelos, modos de
malla/normales/plano, cambio de calidad, movimiento y una operación CSG real, en
una sesión aislada de Chrome. Los resultados se guardan en `qa/`, fuera de Git.
No usa ni modifica la sesión personal del navegador.
`tools/gameplay-check.mjs` recorre un camino real, entra con E, regresa a la puerta,
pliega el pueblo y prueba el museo y el historial CSG. `tools/benchmark.mjs` mide
la vista de referencia manteniendo una resolución fija y todos los efectos activos.

Requiere WebGL 2 y aceleración gráfica. El rendimiento depende de la GPU, el tamaño
de la ventana y la calidad seleccionada. Las mediciones de la aplicación nativa
no son un benchmark de esta versión web.
