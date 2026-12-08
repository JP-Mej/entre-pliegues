# Entre Pliegues — PC

Juego de exploración de papel desarrollado con Python, Pygame y OpenGL 3.3.
La versión de escritorio se mantiene en la rama `pc`.

## Entrega

- **`Entre Pliegues.exe`**: ejecutable actualizado para Windows con el icono del proyecto. No requiere instalar Python.
- **`codigo/`**: fuentes Python y recursos del juego, organizados por función.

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
