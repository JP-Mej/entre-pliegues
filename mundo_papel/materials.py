"""Texturas reproducibles: color, normal y rugosidad generadas en Python."""
from pathlib import Path
import numpy as np
from PIL import Image

NAMES=['Liso','Papel de fibras','Cartón corrugado','Papel encerado','Aluminio arrugado','Tela tejida','Madera','Pintura satinada']
COLORS=[(.8,.8,.8),(.95,.86,.67),(.69,.45,.23),(.89,.88,.77),(.92,.94,.97),(.30,.57,.65),(.67,.35,.16),(.77,.20,.16)]
ROUGHNESS=[.6,.88,.95,.23,.24,.92,.57,.18]

def generate(size=256):
    rng=np.random.default_rng(29)
    y,x=np.mgrid[0:size,0:size]/size
    noise=rng.random((size,size))-.5
    wrinkle=np.zeros_like(x)
    for _ in range(20):
        fx,fy=rng.integers(1,15,2);phase=rng.uniform(0,6.28)
        wrinkle+=np.abs(np.sin((x*fx+y*fy)*np.pi*2+phase))/(fx+fy)**.6
    wrinkle=(wrinkle-wrinkle.mean())/max(wrinkle.std(),.001)
    weave=np.sin(x*2*np.pi*40)*np.sin(y*2*np.pi*40)
    wood=np.sin(x*2*np.pi*9+2*np.sin(y*2*np.pi)+.5*np.sin(y*2*np.pi*5))
    heights=[noise*.005,noise*.045+.015*np.sin(y*2*np.pi*80),.12*np.cos(x*2*np.pi*20)+noise*.025,
             noise*.012,.10*wrinkle,weave*.05+noise*.014,.025*wood+noise*.008,noise*.006]
    tones=[1+noise*.02,1+noise*.20, .88+.10*np.cos(x*2*np.pi*20)+noise*.08,
           .98+noise*.03,.95+.04*wrinkle,.84+.13*weave+noise*.08,.76+.20*wood+noise*.07,.98+noise*.025]
    albedo=[];normals=[];rough=[]
    for i,(height,tone) in enumerate(zip(heights,tones)):
        # Diferencias centrales periódicas. Intensidad ajustada para microrelieve.
        dx=(np.roll(height,-1,1)-np.roll(height,1,1))*10
        dy=(np.roll(height,-1,0)-np.roll(height,1,0))*10
        n=np.dstack((-dx,-dy,np.ones_like(dx)));n/=np.linalg.norm(n,axis=2,keepdims=True)
        albedo.append(np.uint8(np.clip(np.repeat(tone[:,:,None],3,axis=2),0,1)*255))
        normals.append(np.uint8(np.clip(n*.5+.5,0,1)*255))
        r=ROUGHNESS[i]+noise*.045+(np.abs(wrinkle)*.10 if i==4 else 0)
        rough.append(np.uint8(np.repeat(np.clip(r,.05,1)[:,:,None],3,axis=2)*255))
    return np.array(albedo),np.array(normals),np.array(rough)

def export_maps(root=None):
    root=Path(root or Path(__file__).parent/'assets'/'materiales');root.mkdir(parents=True,exist_ok=True)
    arrays=generate()
    for layer in range(len(NAMES)):
        for name,data in zip(['color','normal','rugosidad'],arrays):
            Image.fromarray(data[layer]).save(root/f'{layer}_{name}.png')
    return arrays

def environment(size=128):
    """Cubemap de estudio sintético: cielo, suelo y ventanas luminosas."""
    coords=np.linspace(-1,1,size,dtype=np.float32);u,v=np.meshgrid(coords,coords)
    faces=[]
    for face in range(6):
        if face==0:d=np.dstack((np.ones_like(u),-v,-u))
        elif face==1:d=np.dstack((-np.ones_like(u),-v,u))
        elif face==2:d=np.dstack((u,np.ones_like(u),v))
        elif face==3:d=np.dstack((u,-np.ones_like(u),-v))
        elif face==4:d=np.dstack((u,-v,np.ones_like(u)))
        else:d=np.dstack((-u,-v,-np.ones_like(u)))
        d/=np.linalg.norm(d,axis=2,keepdims=True)
        t=np.clip(d[:,:,1]*.5+.5,0,1)[:,:,None]
        color=np.array([.12,.085,.06])*(1-t)+np.array([.35,.50,.68])*t
        for direction,power,tint in [((-.5,.65,.5),55,(1.,.93,.8)),((.8,.3,-.2),95,(.65,.82,1.)),((0,.2,1),25,(1.,.5,.23))]:
            axis=np.array(direction);axis/=np.linalg.norm(axis)
            beam=np.maximum(np.sum(d*axis,axis=2),0)**power
            color+=beam[:,:,None]*np.array(tint)*2.7
        faces.append(color.astype(np.float32))
    return faces

if __name__=='__main__':export_maps();print('24 mapas exportados en assets/materiales')
