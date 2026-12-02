"""Inicio editable de la versión recuperada con perfiles de rendimiento."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--calidad', choices=['alta', 'equilibrada', 'ligera'], default='equilibrada')
    options, remaining = parser.parse_known_args()
    from rendimiento import aplicar
    settings = aplicar(options.calidad)
    print('Calidad:', options.calidad, json.dumps(settings), flush=True)
    # La resolución, los métodos de sombreado y sus controles siguen siendo
    # los del programa. No se desactiva ningún efecto ni se fuerza un modelo.
    sys.argv = ['main.pyc', *remaining]
    runpy.run_path(str(root / 'main.pyc'), run_name='__main__')


if __name__ == '__main__':
    main()
