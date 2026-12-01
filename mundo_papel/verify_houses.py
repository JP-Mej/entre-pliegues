"""Comprobaciones GPU de sombras, materiales y parámetros del jardín."""
from pathlib import Path
import subprocess
import sys
import json
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
def shot(name,scene,view=0,*flags):
    output=ROOT/'capturas'/f'casas_{name}.png';report=ROOT/f'qa_casas_{name}.json'
    result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--scene',scene,'--view',str(view),
        '--width','1200','--height','750','--no-hud','--screenshot',str(output),'--report',str(report),*flags],cwd=ROOT,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    data=json.loads(report.read_text(encoding='utf-8'))
    assert not data['gl_errors'] and data['ceiling'] and data['scene']==scene,data
    assert data['mirror_passes']==0,data
    return np.asarray(Image.open(output),dtype=float)
def difference(a,b):return round(float(np.abs(a-b).mean()),3)

light=shot('luces','lights',6)
no_shadow=shot('sin_sombras','lights',6,'--no-shadows')
paper=shot('union','lights',6,'--solid-operation','0')
garden=shot('jardin','garden',0,'--garden-t','.35')
curve=shot('curva_baja','garden',0,'--garden-t','.35','--garden-lift','1.8','--garden-spread','2')
closed=shot('flores_cerradas','garden',0,'--garden-t','.35','--petal-open','0')
results={'shadows':difference(light,no_shadow),'csg_operation':difference(light,paper),
         'curve_controls':difference(garden,curve),'petal_opening':difference(garden,closed),'gl_errors':[]}
for name,value in results.items():
    if name!='gl_errors':assert value>.2,(name,value)
(ROOT/'qa_casas_comparacion.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
