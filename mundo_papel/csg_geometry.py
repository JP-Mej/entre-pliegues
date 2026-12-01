"""Controles CSG, campos de referencia y render de fronteras triangulares.
La geometría visible se calcula en csg_boundary con operaciones entre mallas.
Los campos se conservan para comprobaciones y explicaciones matemáticas.
"""
from dataclasses import dataclass
from math import isfinite,pi
import numpy as np

PRIMITIVES=['Cubo','Esfera','Cilindro']
OPERATIONS=['Unión','Intersección','A − B','B − A']
SOLID_DEFAULTS={'solid_a':0,'solid_b':1,'solid_operation':2,'solid_x':.65,'solid_y':.15,
                'solid_z':.55,'solid_scale':1.,'solid_angle':0.,'solid_quality':52,
                'solid_operands':True,'solid_preview':False,'solid_wire':False,'solid_spin':False}
RANGES={'solid_x':(-1.8,1.8),'solid_y':(-1.2,1.2),'solid_z':(-1.8,1.8),
        'solid_scale':(.45,1.5),'solid_angle':(0.,180.)}
# Los controles anteriores de B se conservan; cada pieza añade su TRS completo.
EDIT_DEFAULTS={**{'solid_a'+a:0. for a in 'xyz'},
               **{'solid_ar'+a:0. for a in 'xyz'},**{'solid_as'+a:1. for a in 'xyz'},
               'solid_ry':0.,'solid_rz':0.,**{'solid_s'+a:1. for a in 'xyz'}}
SOLID_DEFAULTS.update(EDIT_DEFAULTS)
for key in EDIT_DEFAULTS:
    RANGES[key]=(.4,1.8) if key.startswith(('solid_as','solid_s')) else (-180.,180.) if 'r' in key[6:] else (-1.8,1.8)
RANGES['solid_angle']=(-180.,180.)
GEOMETRY_FIELDS=tuple(k for k in SOLID_DEFAULTS if k not in {'solid_operands','solid_preview','solid_wire','solid_spin'})
EXTENTS=np.array([[1.12]*3,[1.14]*3,[.9,1.2,.9]])

def operand_matrix(state,operand):
    from math3d import translate,rotate,scale
    if operand=='a':
        pos=[getattr(state,'solid_a'+a,0.) for a in 'xyz']
        angles=[getattr(state,'solid_ar'+a,0.) for a in 'xyz']
        sizes=[getattr(state,'solid_as'+a,1.) for a in 'xyz']
    else:
        pos=[getattr(state,'solid_'+a) for a in 'xyz']
        angles=[state.solid_angle,getattr(state,'solid_ry',0.),getattr(state,'solid_rz',0.)]
        sizes=[state.solid_scale*getattr(state,'solid_s'+a,1.) for a in 'xyz']
    return translate(*pos)@rotate(angles[2]*pi/180,'z')@rotate(angles[1]*pi/180,'y')@rotate(angles[0]*pi/180,'x')@scale(*sizes)

def workshop_root(state):
    from math3d import translate,scale
    return translate(0,2.35,.2)@scale(.85)

def sample_matrix(state,operand):
    from math3d import translate,scale
    matrix=operand_matrix(state,operand).copy();matrix[:3,3]=0
    ratio=.78 if operand=='a' else .65
    height=float((np.abs(matrix[:3,:3])@EXTENTS[getattr(state,'solid_'+operand)])[1])*ratio
    return translate(-4 if operand=='a' else 4,.96+height,-4.3)@scale(ratio)@matrix
CORNERS=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
TETS=np.array([[0,5,1,6],[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6]])

def solid_reset(state):
    for name,value in SOLID_DEFAULTS.items():setattr(state,name,value)

def solid_parameter(state,field,value):
    if field in ['solid_a','solid_b','solid_operation','solid_quality']:
        choices=[24,36,52] if field=='solid_quality' else list(range(4 if field=='solid_operation' else 3))
        if value not in choices:raise ValueError(value)
        setattr(state,field,int(value));return
    low,high=RANGES[field];value=float(value)
    if not isfinite(value):raise ValueError('El parámetro debe ser finito.')
    setattr(state,field,max(low,min(high,value)))

def rotation(angle):
    a=angle*pi/180;c,s=np.cos(a),np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]],float)

def primitive_field(points,kind):
    p=np.asarray(points,dtype=float)
    if kind==0:return np.max(np.abs(p)-1.12,axis=-1)
    if kind==1:return np.linalg.norm(p,axis=-1)-1.14
    if kind==2:return np.maximum(np.linalg.norm(p[...,[0,2]],axis=-1)-.90,np.abs(p[...,1])-1.20)
    raise ValueError(kind)

def combine(a,b,operation):
    if operation==0:return np.minimum(a,b)
    if operation==1:return np.maximum(a,b)
    if operation==2:return np.maximum(a,-b)
    if operation==3:return np.maximum(b,-a)
    raise ValueError(operation)

@dataclass
class SolidMesh:
    vertices:np.ndarray
    indices_a:np.ndarray
    indices_b:np.ndarray
    volume:float=0.
    closed:bool=True

    @property
    def indices(self):return np.concatenate((self.indices_a,self.indices_b))
    @property
    def triangles(self):return (len(self.indices_a)+len(self.indices_b))//3

def build_solid(kind_a=0,kind_b=1,operation=2,offset=(.65,.15,.55),size=1.,angle=0.,resolution=36,transform_a=None,transform_b=None,refine=True):
    if kind_a not in range(3) or kind_b not in range(3) or operation not in range(4):raise ValueError('Primitiva u operación inválida.')
    if not 8<=resolution<=64 or not .01<size<=3 or not np.isfinite([*offset,size,angle]).all():raise ValueError('Parámetros de malla inválidos.')
    offset=np.asarray(offset,float);rot=rotation(angle)
    def prepare(matrix,kind):
        matrix=np.asarray(matrix,float)
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]):raise ValueError('Transformación inválida.')
        linear=matrix[:3,:3];singular=np.linalg.svd(linear,compute_uv=False)
        if singular.min()<.01:raise ValueError('Escala degenerada.')
        inverse=np.linalg.inv(linear)
        center=matrix[:3,3];extent=np.abs(linear)@EXTENTS[kind]
        return inverse,center,float(singular.min()),extent
    ma=np.eye(4) if transform_a is None else transform_a
    mb=np.eye(4);mb[:3,:3]=rot*size;mb[:3,3]=offset
    if transform_b is not None:mb=transform_b
    inverse_a,ca,sa,ea=prepare(ma,kind_a);inverse_b,cb,sb,eb=prepare(mb,kind_b)
    from csg_boundary import build_boundary
    vertices,faces,owner_b,volume,closed=build_boundary(kind_a,kind_b,operation,ma,mb,resolution)
    if not len(faces):return SolidMesh(np.empty((0,8),np.float32),np.array([],np.uint32),np.array([],np.uint32))
    operands=((kind_a,ca,inverse_a,-1 if operation==3 else 1),(kind_b,cb,inverse_b,-1 if operation==2 else 1))
    data,indices_a,indices_b=render_patches(vertices,faces,owner_b,operands)
    return SolidMesh(data,indices_a,indices_b,volume,closed)


def render_patches(vertices,faces,owner_b,operands):
    """Separar normales de tapas/laterales y de las caras planas de una caja."""
    chunks=[];indices=[[],[]];offset=0
    for operand,(kind,center,inverse,sign) in enumerate(operands):
        selected=faces[owner_b==bool(operand)]
        if not len(selected):continue
        local=(vertices-center)@inverse.T;centers=local[selected].mean(axis=1)
        if kind==0:
            axis=np.argmax(np.abs(centers),axis=1)
            feature=axis*2+(centers[np.arange(len(axis)),axis]>0)
        elif kind==2:
            caps=np.abs(centers[:,1])-1.2>=np.linalg.norm(centers[:,[0,2]],axis=1)-.9
            feature=np.where(caps,np.where(centers[:,1]>0,2,1),0)
        else:feature=np.zeros(len(selected),int)
        for part in np.unique(feature):
            used,remap=np.unique(selected[feature==part],return_inverse=True)
            p=local[used];normals=np.zeros_like(p)
            if kind==0:normals[:,part//2]=1 if part%2 else -1
            elif kind==2 and part:normals[:,1]=1 if part==2 else -1
            else:
                normals=p.copy()
                if kind==2:normals[:,1]=0
            normals=normals@inverse*sign
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            chunks.append(np.column_stack((vertices[used],normals,vertices[used][:,[0,2]]*.35)))
            indices[operand].append(remap.ravel()+offset);offset+=len(used)
    return (np.concatenate(chunks).astype(np.float32),
            *(np.concatenate(i).astype(np.uint32) if i else np.array([],np.uint32) for i in indices))

def primitive_mesh(kind,resolution=24):
    from geometry import cube,sphere
    if kind in (0,1):
        v,i=cube() if kind==0 else sphere(max(48,resolution*2),max(24,resolution))
        v=v.copy();v[:,:3]*=2.24 if kind==0 else 1.14
        return v,i
    if kind!=2:raise ValueError(kind)
    vertices=[];indices=[];segments=max(96,resolution*3)
    for j in range(segments):
        a,b=np.array([j,j+1])*2*pi/segments
        radial=np.array([[np.cos(a),0,np.sin(a)],[np.cos(b),0,np.sin(b)]])
        for top in (False,True):
            y=1.2 if top else -1.2;normal=(0,1 if top else -1,0)
            k=len(vertices);vertices.append((0,y,0,*normal,0,0))
            for r in radial:vertices.append((r[0]*.9,y,r[2]*.9,*normal,r[0]*.35,r[2]*.35))
            indices.extend((k,k+2,k+1) if top else (k,k+1,k+2))
        k=len(vertices)
        for r,y in ((radial[0],-1.2),(radial[0],1.2),(radial[1],1.2),(radial[1],-1.2)):
            vertices.append((r[0]*.9,y,r[2]*.9,*r,r[0]*.35,r[2]*.35))
        indices.extend((k,k+1,k+2,k,k+2,k+3))
    return np.asarray(vertices,np.float32),np.asarray(indices,np.uint32)
