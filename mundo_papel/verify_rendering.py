"""Verifica en la GPU que normal mapping y reflejos cambian la imagen.

Ejecutar desde esta carpeta: python verify_rendering.py
"""
import subprocess
import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image

root=Path(__file__).parent
shots=[('aluminio',[]),('aluminio_sin_relieve',['--no-bump']),('aluminio_sin_reflejo',['--no-reflections'])]
for name,flags in shots:
    command=[sys.executable,str(root/'main.py'),'--width','1200','--height','750','--view','5','--light','2','--no-hud',*flags,'--screenshot',str(root/'capturas'/f'{name}.png')]
    result=subprocess.run(command,capture_output=True,text=True)
    if result.returncode:
        print(result.stdout,result.stderr);raise SystemExit(result.returncode)
def crop(name):
    data=np.asarray(Image.open(root/'capturas'/f'{name}.png'),dtype=float)
    h,w=data.shape[:2]
    return data[int(h*.25):int(h*.90),int(w*.29):int(w*.69),:3]
reference=crop('aluminio');results={}
for feature,name in [('normal_map','aluminio_sin_relieve'),('environment_map','aluminio_sin_reflejo')]:
    difference=float(np.abs(reference-crop(name)).mean())
    if difference<=1:raise AssertionError(f'{feature}: no produce un cambio visual suficiente ({difference})')
    results[feature]=round(difference,3)
(root/'qa_comparacion_imagenes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print('Comparación visual aprobada; diferencia media RGB en región central:',results)
