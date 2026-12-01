"""Pruebas GPU reproducibles del interior, imágenes y límites de ventana."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
def run(name,*flags):
    report=ROOT/f'qa_sala_{name}.json';shot=ROOT/'capturas'/f'sala_{name}.png'
    command=[sys.executable,str(ROOT/'main.py'),'--scene','mirrors','--view','6',
             '--screenshot',str(shot),'--report',str(report),*flags]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    data=json.loads(report.read_text(encoding='utf-8'))
    assert not data['gl_errors'],data
    assert data['scene']=='mirrors'
    assert data['window_size'][0]<=data['work_area'][2]-32
    assert data['window_size'][1]<=data['work_area'][3]-64
    assert Image.open(shot).size==tuple(data['window_size'])
    return data,np.asarray(Image.open(shot),dtype=float)

on,a=run('reflejos_activos','--width','1200','--height','750','--no-hud')
off,b=run('reflejos_apagados','--width','1200','--height','750','--no-hud','--no-mirrors')
assert on['mirror_passes']>0 and off['mirror_passes']==0
h,w=a.shape[:2];region=(slice(int(h*.12),int(h*.65)),slice(int(w*.25),int(w*.75)))
difference=float(np.abs(a[region]-b[region]).mean())
assert difference>10,('Reflejo sin efecto visible',difference)
small,_=run('ventana_pequena','--width','800','--height','560')
large,_=run('ventana_acotada','--width','4096','--height','2160')
summary={'reflection_mean_rgb_difference':round(difference,3),'small_window':small['window_size'],
         'oversized_request_clamped_to':large['window_size'],'gpu':on['gpu'],'gl_errors':[]}
night,n=run('noche','--width','1200','--height','750','--no-hud','--room-preset','2')
assert float(a.mean())>float(n.mean())+5,('Presets sin cambio de brillo',a.mean(),n.mean())
bright,c=run('ambiente_alto','--width','1200','--height','750','--no-hud','--ambient','.8')
assert float(c.mean())>float(a.mean())+1,('Ambiente sin efecto',c.mean(),a.mean())
low,d=run('foco_bajo','--width','1200','--height','750','--no-hud','--lamp-height','3.2')
height_difference=float(np.abs(a-d).mean())
assert height_difference>.2,('Altura del foco sin efecto',height_difference)
summary.update(clear_mean_rgb=round(float(a.mean()),3),night_mean_rgb=round(float(n.mean()),3),
               high_ambient_mean_rgb=round(float(c.mean()),3),spot_height_mean_rgb_difference=round(height_difference,3),ceiling=True)
(ROOT/'qa_sala_comparacion.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
