"""Ubicación única de recursos, tanto en Python como en el ejecutable."""
from pathlib import Path
import sys

def recurso(*partes):
    raiz = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
    return raiz.joinpath(*partes)
