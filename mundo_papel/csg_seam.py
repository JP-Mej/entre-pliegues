"""Divide los triángulos que cruzan la frontera entre materiales A y B.

Los vecinos comparten el nuevo vértice de cada arista: el corte de color no
depende del centro de un triángulo ni abre grietas en la superficie.
"""
import numpy as np


def split_seam(vertices,faces,difference):
    delta=np.asarray(difference,float).copy()
    delta[np.abs(delta)<1e-12]=0.
    values=delta[faces]
    mixed=(values.min(axis=1)<0)&(values.max(axis=1)>0)
    unchanged=faces[~mixed]
    owners=[np.zeros(len(unchanged),bool)]
    owners[0]=values[~mixed].sum(axis=1)<0
    if not np.any(mixed):return vertices,unchanged,owners[0],np.array([],int)
    triangles=faces[mixed]
    edges=np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]])
    edges=np.sort(edges,axis=1)
    edges=np.unique(edges[(delta[edges[:,0]]*delta[edges[:,1]])<0],axis=0)
    u=delta[edges[:,0]]/(delta[edges[:,0]]-delta[edges[:,1]])
    new=vertices[edges[:,0]]+(vertices[edges[:,1]]-vertices[edges[:,0]])*u[:,None]
    seam_indices=np.arange(len(vertices),len(vertices)+len(new))
    lookup={(int(a),int(b)):int(i) for (a,b),i in zip(edges,seam_indices)}
    output=[unchanged]
    for side in (1,-1):
        result=[]
        for triangle in triangles:
            polygon=[]
            for a,b in zip(triangle,np.roll(triangle,-1)):
                if side*delta[a]>=0:polygon.append(int(a))
                if delta[a]*delta[b]<0:polygon.append(lookup[tuple(sorted((int(a),int(b))))])
            # Un vértice exactamente sobre el corte se conserva una sola vez.
            polygon=list(dict.fromkeys(polygon))
            result.extend((polygon[0],polygon[i],polygon[i+1]) for i in range(1,len(polygon)-1))
        output.append(np.asarray(result,int).reshape(-1,3))
        owners.append(np.full(len(result),side==-1,bool))
    return np.vstack((vertices,new)),np.concatenate(output),np.concatenate(owners),seam_indices


def refine_surface(vertices,faces,owner_b,fields,step,frozen=None):
    """Acerca la malla a las superficies analíticas sin separar sus costuras.

    En una costura se resuelven simultáneamente fA=0 y fB=0 mediante un
    paso de mínimos cuadrados. Se descartan pasos que inviertan una cara.
    """
    original=vertices.copy();points=vertices.copy()
    uses_a=np.zeros(len(points),bool);uses_b=uses_a.copy()
    uses_a[faces[~owner_b].ravel()]=True;uses_b[faces[owner_b].ravel()]=True
    seam=uses_a&uses_b;eps=1e-5
    for _ in range(3):
        fa,fb=fields(points)
        gradients=[]
        for axis in range(3):
            offset=np.eye(3)[axis]*eps
            plus=fields(points+offset);minus=fields(points-offset)
            gradients.append([(plus[i]-minus[i])/(2*eps) for i in (0,1)])
        ga,gb=np.asarray(gradients).transpose(1,2,0)
        g=np.where(uses_b[:,None],gb,ga);f=np.where(uses_b,fb,fa)
        move=-g*(f/np.maximum(np.einsum('ij,ij->i',g,g),1e-12))[:,None]
        aa=np.einsum('ij,ij->i',ga,ga);bb=np.einsum('ij,ij->i',gb,gb);ab=np.einsum('ij,ij->i',ga,gb)
        det=aa*bb-ab*ab;solve=seam&(det>1e-8)
        alpha=np.divide(bb*fa-ab*fb,det,out=np.zeros_like(det),where=solve)
        beta=np.divide(aa*fb-ab*fa,det,out=np.zeros_like(det),where=solve)
        move[solve]=(-ga*alpha[:,None]-gb*beta[:,None])[solve]
        distance=np.linalg.norm(move,axis=1)
        move*=np.minimum(1.,step/np.maximum(distance,1e-12))[:,None]
        points+=move
        if frozen is not None:points[frozen]=original[frozen]
    before=np.cross(original[faces[:,1]]-original[faces[:,0]],original[faces[:,2]]-original[faces[:,0]])
    # La corrección es geométrica, no un filtro que altere arbitrariamente la forma.
    # Mantener posiciones originales si una configuración casi tangente colapsa.
    for _ in range(4):
        after=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
        invalid=np.einsum('ij,ij->i',before,after)<=1e-25
        if not np.any(invalid):break
        points[np.unique(faces[invalid])]=original[np.unique(faces[invalid])]
    return points

