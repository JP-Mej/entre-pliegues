"""Conserva la construcción CSG mediante un JSON validado y escritura atómica."""
from pathlib import Path
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
from csg_geometry import SOLID_DEFAULTS, solid_parameter
from runtime_paths import output_directory


def construction(state):
    return {key: getattr(state, key, default) for key, default in SOLID_DEFAULTS.items()}


def validate(values):
    if not isinstance(values, dict):
        raise ValueError('La construcción debe ser un objeto JSON.')
    state = SimpleNamespace(**SOLID_DEFAULTS)
    for key, value in values.items():
        if key not in SOLID_DEFAULTS:
            continue
        if isinstance(SOLID_DEFAULTS[key], bool):
            if not isinstance(value, bool):
                raise ValueError('Opción inválida: ' + key)
            setattr(state, key, value)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('Número inválido: ' + key)
            solid_parameter(state, key, value)
    return construction(state)


class SolidStorage:
    def __init__(self, path=None):
        # Fuente y ejecutable comparten el guardado de la misma carpeta entregada.
        root = output_directory() if getattr(sys, 'frozen', False) else output_directory().parent
        self.path = Path(path) if path is not None else root / 'guardados' / 'taller_solidos.json'
        self.error = ''
        self.invalid = False

    def load(self):
        self.error = ''
        if not self.path.exists():
            return None
        try:
            document = json.loads(self.path.read_text(encoding='utf-8-sig'))
            if not isinstance(document, dict) or document.get('version') != 1:
                raise ValueError('Versión de guardado no compatible.')
            return validate(document['construction'])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.invalid = True
            self.error = 'No se pudo cargar la construcción: ' + str(exc)
            return None

    def save(self, values):
        temporary = None
        try:
            data = {'version': 1, 'construction': validate(values)}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.invalid and self.path.exists():
                backup = self.path.with_suffix('.invalido.json')
                number = 1
                while backup.exists():
                    backup = self.path.with_suffix(f'.invalido_{number}.json')
                    number += 1
                shutil.copy2(self.path, backup)
                self.invalid = False
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             prefix='.solidos_', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            self.error = ''
            return True
        except (OSError, ValueError, TypeError) as exc:
            self.error = 'No se pudo guardar: ' + str(exc)
            return False
        finally:
            if temporary is not None and temporary.exists():
                try:temporary.unlink()
                except OSError:pass
