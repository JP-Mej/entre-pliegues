"""Recursos empaquetados y salidas persistentes fuera del temporal de PyInstaller."""
import sys
from pathlib import Path

def output_directory():
    if getattr(sys,'frozen',False):
        base = Path(sys.executable).resolve().parent
        # El ejecutable y el código comparten la carpeta de datos del proyecto.
        # Un exe descargado solo conserva los datos en su propia carpeta.
        if (base.parent / 'codigo' / 'iniciar.py').is_file():
            base = base.parent
    else:
        base = Path(__file__).resolve().parents[2]
    directory = base / 'datos'
    directory.mkdir(parents=True, exist_ok=True)
    return directory
