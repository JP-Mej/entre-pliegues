"""Recursos empaquetados y salidas persistentes fuera del temporal de PyInstaller."""
import sys
from pathlib import Path

def output_directory():
    if getattr(sys,'frozen',False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent
