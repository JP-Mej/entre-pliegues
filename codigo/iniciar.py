"Inicia el juego con el perfil de rendimiento y la interfaz de interacción."
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--calidad', choices=['alta', 'equilibrada', 'ligera'], default='equilibrada')
    options, remaining = parser.parse_known_args()
    from aplicacion.rendimiento import aplicar
    settings = aplicar(options.calidad)
    from interfaz.interaction_prompt import install
    install()
    print('Calidad:', options.calidad, json.dumps(settings), flush=True)
    # La resolución, los métodos de sombreado y sus controles siguen siendo
    # los del programa. No se desactiva ningún efecto ni se fuerza un modelo.
    sys.argv = ['main.py', *remaining]
    from aplicacion.main import main as ejecutar
    ejecutar()


if __name__ == '__main__':
    main()
