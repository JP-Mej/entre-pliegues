# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

project = Path(SPECPATH).parent / 'codigo'
data, binaries, imports = collect_all('manifold3d')
data += [(str(project / 'main.pyc'), '.'),
         (str(project / 'material.frag'), '.'),
         (str(project / 'assets'), 'assets')]
a = Analysis([str(project / 'iniciar.py')], pathex=[str(project)],
             binaries=binaries, datas=data, hiddenimports=['main', *imports],
             hookspath=[], hooksconfig={}, runtime_hooks=[], excludes=[],
             noarchive=False, optimize=0)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [],
          name='Entre Pliegues', debug=False,
          bootloader_ignore_signals=False, strip=False, upx=True,
          upx_exclude=[], runtime_tmpdir=None, console=False,
          disable_windowed_traceback=False, argv_emulation=False,
          target_arch=None, codesign_identity=None, entitlements_file=None)
