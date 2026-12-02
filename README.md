# Entre Pliegues

Proyecto de Computación Visual en Python y OpenGL 3.3, organizado para la entrega de PC.

## Ejecutar

Abre [Entre Pliegues.exe](pc/ejecutable/Entre%20Pliegues.exe), sin instalar Python.
Los perfiles Alta, Equilibrada y Ligera están en [pc/lanzadores](pc/lanzadores).
Para ejecutar con Python 3.11, utiliza `pc/lanzadores/Iniciar_codigo.cmd` o sigue
la [guía de PC](documentacion/PC.md).

## Carpetas

```text
pc/
  codigo/          Módulos Python, bytecode recuperado, shaders y recursos
  ejecutable/      Aplicación de Windows lista para abrir
  lanzadores/      Accesos para iniciar el código y elegir calidad
  compilacion/     Configuración de PyInstaller y dependencias de compilación
  datos/           Guardados y capturas locales; excluidos de Git
documentacion/    Guía de PC y preparación de la actualización
```

Los módulos `.py`, `.pyc` y `assets` se mantienen juntos dentro de `pc/codigo`
porque la aplicación los importa desde esa carpeta. Todavía no se ha recuperado
el código fuente editable completo: 73 módulos permanecen en bytecode de Python 3.11.

El código y el ejecutable comparten la partida de `pc/datos/guardados`. Las
capturas se conservan en `pc/datos/capturas`. Esa carpeta se crea al ejecutar y
no se publica en GitHub.

- [Controles, instalación y compilación](documentacion/PC.md)
- [Preparación para actualizar GitHub](documentacion/PREPARACION_GITHUB.md)
