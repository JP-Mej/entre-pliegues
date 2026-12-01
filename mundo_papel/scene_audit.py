"""Auditoría CPU de cruces entre objetos distintos, con sus mallas reales.

Descarta capas del libro/suelo y uniones dentro de un mismo ensamble. No incluye
el taller CSG. Usa AABB de triángulos y pruebas segmento-triángulo en el espacio
del mundo; no confunde simplemente dos cajas envolventes solapadas con un cruce.
"""
from unittest.mock import patch
from itertools import combinations
import json
from pathlib import Path
import numpy as np

class CpuMesh:
    def __init__(self,data):self.vertices,self.indices=data
    def close(self):pass

def groups(objects):
    grouped={}
    for item in objects:
        group=item.get('group','')
        if group in {'libro','senderos','personaje'}:continue
        vertices=item['mesh'].vertices[:,:3];matrix=item['model']
        points=vertices@matrix[:3,:3].T+matrix[:3,3]
        grouped.setdefault(group,[]).append(points[item['mesh'].indices.reshape(-1,3)])
    return {name:np.concatenate(parts) for name,parts in grouped.items()}

def segment_hits(start,end,tri):
    edge1=tri[:,1]-tri[:,0];edge2=tri[:,2]-tri[:,0];direction=end-start
    h=np.cross(direction,edge2);det=(edge1*h).sum(axis=1)
    valid=abs(det)>1e-8;inverse=np.zeros_like(det);inverse[valid]=1/det[valid]
    s=start-tri[:,0];u=inverse*(s*h).sum(axis=1);q=np.cross(s,edge1)
    v=inverse*(direction*q).sum(axis=1);t=inverse*(edge2*q).sum(axis=1)
    return valid&(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)&(t>1e-5)&(t<1-1e-5)

def intersections(a,b):
    amin,amax=a.min(axis=1),a.max(axis=1);bmin,bmax=b.min(axis=1),b.max(axis=1)
    hits=0
    for start in range(0,len(a),128):
        mask=((amax[start:start+128,None,:]>=bmin[None,:,:]-1e-6)&(amin[start:start+128,None,:]<=bmax[None,:,:]+1e-6)).all(axis=2)
        i,j=np.nonzero(mask)
        if not len(i):continue
        aa=a[start+i];bb=b[j];cross=np.zeros(len(i),bool)
        for axis in range(3):
            cross|=segment_hits(aa[:,axis],aa[:,(axis+1)%3],bb)
            cross|=segment_hits(bb[:,axis],bb[:,(axis+1)%3],aa)
        hits+=int(cross.sum())
    return hits

def audit(world,state,t):
    objects=world.objects(t,1,np.array([-5,.13,6.5]),np.array([20,15,25]),0,0,state)
    meshes=groups(objects);bounds={n:(m.min(axis=(0,1)),m.max(axis=(0,1))) for n,m in meshes.items()}
    found=[]
    for a,b in combinations(meshes,2):
        lo,hi=bounds[a];other_lo,other_hi=bounds[b]
        if np.any(hi<other_lo) or np.any(other_hi<lo):continue
        count=intersections(meshes[a],meshes[b])
        if count:found.append({'a':a,'b':b,'triangulos_cruzados':count})
    return found

def run(times=(0,1,3.4,8),interiors=False):
    import world
    from main import State
    results={}
    with patch.object(world,'Mesh',CpuMesh),patch.object(world.PaperWorld,'batch',lambda self,items:list(items)):
        scene=world.PaperWorld();state=State()
        for t in times:results[str(t)]=audit(scene,state,t)
        if interiors:
            from scenes import MirrorRoom
            import interiors
            from interiors import GardenRoom
            for key,room_type in [('mirrors',MirrorRoom),('garden',GardenRoom)]:
                room=room_type();state.scene=key
                with patch.object(interiors,'Mesh',CpuMesh):
                    for t in times:results[key+' '+str(t)]=audit(room,state,t)
    return results

if __name__=='__main__':
    results=run();Path('qa_cruces_mallas.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))
