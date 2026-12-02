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

## Qué conserva el port

- Seis escenas y geometría exportada del programa: pueblo, castillo, jardín,
  taller de sólidos, sala de espejos y museo de materiales.
- Los cinco modelos originales: GGX/PBR, Blinn-Phong, Phong, Lambert y toon.
- Análisis de albedo, normales, UV, rugosidad, especular y difusa; modo plano,
  malla de alambre y dibujo de normales.
- Mapas originales de color, normales y rugosidad, y los cantos de papel.
- Sombras PCF y PCSS, tres reflejos planares, MSAA, HDR cuando la GPU lo permite,
  oclusión ambiental y profundidad de campo.
- Cámara orbital y al caminar, proyecciones perspectiva/ortográfica, colisiones,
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

El motor web está en `src/renderer.js`. Agrupa la geometría estática, usa instancias
para objetos dinámicos y reutiliza sombras mientras la escena no cambie. Los
perfiles ajustan resolución y muestreo, conservando los métodos de iluminación.

**No es un transpilador general de Python a JavaScript.** Los cambios de geometría,
materiales y shaders se regeneran con el conversor; las nuevas reglas de juego y
controles se adaptan en JavaScript. Las animaciones exportadas se interpolan entre
fotogramas clave; esta versión no reproduce cada interacción o transición de libro
de la aplicación nativa. El editor CSG web tampoco reemplaza todo su sistema de
edición, deshacer y guardado. PCSS, ambiente, entorno y desenfoque tienen una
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

`npm run check` valida sintaxis, tamaños, índices y números finitos de la geometría.
`tools/browser-check.mjs` comprueba las seis escenas, los cinco modelos, modos de
malla/normales/plano, cambio de calidad, movimiento y una operación CSG real, en
una sesión aislada de Chrome. Los resultados se guardan en `qa/`, fuera de Git.
No usa ni modifica la sesión personal del navegador.

Requiere WebGL 2 y aceleración gráfica. El rendimiento depende de la GPU, el tamaño
de la ventana y la calidad seleccionada. Las mediciones de la aplicación nativa
no son un benchmark de esta versión web.
