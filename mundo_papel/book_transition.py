"""Articulación del libro real y de las mallas del escenario sobre sus páginas."""
from copy import copy
from math import pi
import numpy as np
from math3d import translate as T,scale as S,rotate as R,look_at,perspective,bezier
from book_geometry import SPINE
from book_animation import smooth,closure

ROOM_TRANSFORM=T(SPINE,.55,0)@S(1.2)

def split_geometry(vertices,indices,model,side):
    """Recorta triángulos en el lomo e interpola sus UV y normales."""
    v=vertices.copy();v[:,:3]=v[:,:3]@model[:3,:3].T+model[:3,3]
    v[:,3:6]=v[:,3:6]@np.linalg.inv(model[:3,:3]);v[:,3:6]/=np.maximum(np.linalg.norm(v[:,3:6],axis=1,keepdims=True),1e-8)
    triangles=indices.reshape(-1,3);x=(v[triangles,0]-SPINE)*side
    pure=triangles[(x>=-1e-6).all(axis=1)]
    mixed=triangles[(x.min(axis=1)<-1e-6)&(x.max(axis=1)>1e-6)]
    if len(pure):
        used,new_indices=np.unique(pure.ravel(),return_inverse=True);points=list(v[used]);new_indices=list(new_indices)
    else:points=[];new_indices=[]
    for tri in mixed:
        polygon=[]
        for a,b in zip(v[tri],np.roll(v[tri],-1,axis=0)):
            da=(a[0]-SPINE)*side;db=(b[0]-SPINE)*side
            if da>=0:polygon.append(a)
            if (da>=0)!=(db>=0):polygon.append(a+(b-a)*(da/(da-db)))
        for i in range(1,len(polygon)-1):
            offset=len(points);points.extend((polygon[0],polygon[i],polygon[i+1]));new_indices.extend((offset,offset+1,offset+2))
    if not points:return None
    out=np.array(points,np.float32);out[:,3:6]/=np.maximum(np.linalg.norm(out[:,3:6],axis=1,keepdims=True),1e-8)
    return out,np.array(new_indices,np.uint32)

def fold_matrix(side,progress,book_part=False):
    angle=closure(progress)*pi/2
    if progress<.18:compression=1-.98*smooth(progress/.18)
    elif progress>.80:compression=.02+.98*smooth((progress-.80)/.16)
    else:compression=.02
    return T(SPINE+side*.04*closure(progress),0,0)@R(side*angle,'z')@T(-SPINE,0,0)@S(1,1 if book_part else compression,1)

class BookTransition:
    def __init__(self,renderer):
        self.renderer=renderer;self.items=[];self.serial=None;self.scene=None;self.captures=0
        self.start_eye=None;self.start_target=None;self.end_eye=None;self.end_target=None

    def _camera(self,camera,scene):
        transform=ROOM_TRANSFORM if scene!='village' else np.eye(4)
        return tuple((transform@np.r_[p,1])[:3] for p in (camera.eye,camera.target))

    def prepare(self,session,state,objects,camera,size,scene_projection):
        from renderer import Mesh
        if self.serial!=session.serial:
            self.start_eye,self.start_target=self._camera(camera,state.scene);self.serial=session.serial;self.scene=None
        if self.scene!=state.scene:
            self.close();self.scene=state.scene;self.captures+=1
            self.end_eye,self.end_target=self._camera(camera,state.scene)
            transform=ROOM_TRANSFORM if state.scene!='village' else np.eye(4)
            source=list(objects)
            if state.scene!='village':source.extend(o for o in session.village.static if o.get('book_part'))
            for mirror in session.active.mirrors:
                source.append(dict(mesh=self.renderer.mirror_mesh,model=mirror.model,color=(.62,.76,.76),material=4,rough=.22,book_part=False))
            for item in source:
                matrix=item['model'] if item.get('book_part') else transform@item['model']
                for side in (-1,1):
                    data=split_geometry(item['mesh'].vertices,item['mesh'].indices,matrix,side)
                    if data is not None:self.items.append(dict(item,mesh=Mesh(data),side=side,model=np.eye(4,dtype=np.float32)))
        p=session.progress;overview_eye=np.array([53.,40.,42.]);overview_target=np.array([SPINE,8.,0.])
        if p<.20:
            q=smooth(p/.20)
            eye=bezier([self.start_eye,self.start_eye+[0,25,0],overview_eye+[0,8,0],overview_eye],q)
            target=(1-q)*self.start_target+q*overview_target
        elif p>.80:
            q=smooth((p-.80)/.20)
            eye=bezier([overview_eye,[SPINE,40,0],self.end_eye+[0,25,0],self.end_eye],q)
            target=(1-q)*overview_target+q*self.end_target
        else:eye=overview_eye;target=overview_target
        local_eye=(np.linalg.inv(ROOM_TRANSFORM)@np.r_[eye,1])[:3]
        roof_visible=abs(local_eye[0])<7.9 and abs(local_eye[2])<7.9 and local_eye[1]<6.5
        rendered=[]
        for item in self.items:
            if item.get('ceiling') and not roof_visible:continue
            if closure(p)>.98 and not item.get('book_part'):continue
            rendered.append(dict(item,model=fold_matrix(item['side'],p,item.get('book_part',False))))
        scene_state=copy(state);scene_state.scene='village';scene_state.sky=(.73,.81,.78)
        scene_state.ambient=.56;scene_state.sun_power=.85;scene_state.sun_color=(1.,.95,.85)
        scene_state.sun_angle=.8;scene_state.sun_height=1.4;scene_state.point_power=0.;scene_state.lamp_power=0.
        scene_state.wire=False;scene_state.normals=False;scene_state.debug=0;scene_state.lighting=True;scene_state.shadows=not(.12<p<.86)
        near=.1+1.9*smooth(min(p,1-p)/.18)
        projection=perspective(48,size[0]/max(size[1],1),near,180)
        blend=smooth((p-.8)/.2) if p>.8 else 1-smooth(p/.2) if p<.2 else 0.
        projection[:2]=(1-blend)*projection[:2]+blend*scene_projection[:2]
        return rendered,look_at(eye,target),projection,eye,scene_state

    def close(self):
        for item in self.items:item['mesh'].close()
        self.items=[]
