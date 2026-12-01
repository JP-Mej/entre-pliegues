"""Verifica imágenes CSG, resultados vacíos y conservación de las otras casas."""
import subprocess,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
def shot(name,*flags):
    image=ROOT/'capturas'/f'solidos_{name}.png';report=ROOT/f'qa_solidos_{name}.json'
    result=subprocess.run([sys.executable,str(ROOT/'main.py'),'--scene','lights','--view','0','--no-hud',
        '--screenshot',str(image),'--report',str(report),*flags],cwd=ROOT,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    data=json.loads(report.read_text(encoding='utf-8'));assert not data['gl_errors']
    assert data['scene']=='lights' and data['mirror_passes']==0
    return data,np.asarray(Image.open(image),float)
results={};base=None
for operation in range(4):
    data,image=shot('operacion_'+str(operation),'--solid-operation',str(operation))
    assert data['solid_triangles']>0 and data['solid_closed'],data
    if base is None:base=image
    else:
        delta=float(np.abs(base-image).mean());assert delta>.5,(operation,delta)
        results['union_vs_'+str(operation)]=round(delta,3)
empty,_=shot('vacio','--solid-a','0','--solid-b','0','--solid-x','0','--solid-y','0','--solid-z','0','--solid-operation','2')
assert empty['solid_empty'] and empty['solid_triangles']==0 and empty['solid_volume']==0
small,_=shot('ventana_pequena','--width','800','--height','560','--controls')
results['empty_result_valid']=True;results['small_window']=small['window_size']
for name in ['espejos','jardin']:
    before=np.asarray(Image.open(ROOT/'capturas'/f'regresion_{name}_antes.png'))
    after=np.asarray(Image.open(ROOT/'capturas'/f'regresion_{name}_despues.png'))
    assert np.array_equal(before,after),name
    results[name+'_unchanged']=True
results['gl_errors']=[]
(ROOT/'qa_solidos_comparacion.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
