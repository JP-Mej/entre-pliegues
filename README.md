# Entre Pliegues — PC

Juego de exploración de papel desarrollado con Python, Pygame y OpenGL 3.3.
La versión de escritorio se mantiene en la rama `pc`.

## Entrega

- **`Entre Pliegues.exe`**: ejecutable actualizado para Windows con el icono del proyecto. No requiere instalar Python.
- **`codigo/`**: fuentes Python, recursos y documentación técnica del juego.
- **`licencias/`**: licencia y autores de Manifold incluidos en la distribución.

Los guardados y las capturas se crean en `datos/` y están excluidos de Git.
Los respaldos, las herramientas locales y el entorno virtual tampoco forman parte de la entrega.

## Ejecutar las fuentes

Requiere Python 3.11 y soporte para OpenGL 3.3. Desde la raíz, en PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r codigo/requirements.txt
.\.venv\Scripts\python.exe codigo/iniciar.py
```

Los perfiles se seleccionan con `--calidad alta`, `--calidad equilibrada` o `--calidad ligera`.
El ejecutable no se actualiza automáticamente al editar los `.py`.

## Estudiar el código

Empieza en [codigo/LEEME.md](codigo/LEEME.md).
El programa principal está en [aplicacion/main.py](codigo/aplicacion/main.py),
las figuras y matrices en `codigo/geometria/` y el renderizado OpenGL en `codigo/renderizado/`.

## Cambios incluidos

- Fuentes `.py` recuperadas y organizadas en paquetes.
- Títulos de libro, opciones de papel y controles de cuaderno.
- Tarjetas de interacción por proximidad y ajustadas a la perspectiva.
- Mejoras de colisiones, barandillas, pasillo y cámara del castillo.
- Decoración pequeña atravesable y bases de flores ajustadas.
- Mundo principal desplegado y transiciones del libro entre salas.

Las fuentes de entrega no incluyen recorridos automatizados ni módulos de pruebas.
Los mapas de materiales se generan en memoria; no necesitan PNG exportados.


## Controles principales

- WASD: caminar; Shift: correr; Espacio: saltar.
- E: interactuar con una puerta cercana.
- Arrastrar: mirar; rueda del ratón: acercar o ajustar la velocidad de vuelo.
- F2: activar la cámara libre; E/Q: subir y bajar durante el vuelo.
- Tab: vista lateral; T: recorrido automático.
- P: pausa; H: ayuda; Esc: cerrar opciones o salir.
- F12: guardar una captura.
- Ctrl+Z / Ctrl+Y: deshacer y rehacer al editar sólidos.

Los materiales, luces, modos de sombreado y parámetros geométricos se ajustan desde los paneles de cada sala.
