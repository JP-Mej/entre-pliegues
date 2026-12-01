# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules
from pathlib import Path
from importlib.metadata import distribution
root = Path(SPECPATH)
manifold = distribution('manifold3d')
manifold_dlls = [(str(manifold.locate_file(p)), '.') for p in manifold.files if p.suffix.lower()=='.dll']

hiddenimports = []
hiddenimports += collect_submodules('OpenGL.arrays')
hiddenimports += collect_submodules('OpenGL.platform')


a = Analysis(
    [str(root / 'main.py')],
    pathex=[],
    binaries=manifold_dlls,
    datas=[(str(root / 'material.frag'), '.'), (str(root / 'assets'), 'assets')],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['OpenGL.Tk', 'tkinter'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Entre_Pliegues',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(root / 'assets' / 'entre_pliegues.ico')],
)
