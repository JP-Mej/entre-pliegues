"""Comprobación del mapa construido y aproximaciones al molino con el avatar."""
from collections import deque
import numpy as np
from runtime_paths import output_directory
from scene_catalog import HOUSES

class CollisionQA:
    def __init__(self):self.results={}

    def update(self,frame,world,motion,camera,state,failures):
        if frame==100:
            old=getattr(world,'opening',1);world.opening=1
            obstacles=world.obstacles
            missing=[o.name for o in obstacles if world.walkable(o.x,o.z)]
            cases=[]
            for o in obstacles:
                for axis,sign in [(2,1),(2,-1),(0,1),(0,-1)]:
                    p=np.array([o.x,.13,o.z],np.float32)
                    p[axis]+=sign*((o.hz if axis==2 else o.hx)+.56+.65)
                    if not world.walkable(p[0],p[2]):continue
                    test=type(motion)();test.position=p;safe=True
                    forward=np.zeros(3);forward[axis]=-sign
                    for _ in range(35):
                        test.update(.05,(0,1),forward,world,True)
                        safe&=world.walkable(test.position[0],test.position[2])
                    cases.append({'objeto':o.name,'sin_atravesar':bool(safe)})
                    if not safe:failures.append('collision_'+o.name)
                    break
            step=.25;xs=np.arange(-18.5,34.51,step);zs=np.arange(-7,9.71,step)
            x,z=np.meshgrid(xs,zs,indexing='ij');free=(x>-18.5)&(x<34.5)&(z>-7)&(z<9.7)
            for o in obstacles:
                free&=np.maximum(abs(x-o.x)-o.hx,0)**2+np.maximum(abs(z-o.z)-o.hz,0)**2>=.56**2
            def cell(p):return (round((p[0]-xs[0])/step),round((p[1]-zs[0])/step))
            start=cell((-5,6.5));seen={start};queue=deque([start])
            while queue:
                a,b=queue.popleft()
                for i,j in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                    if 0<=i<len(xs) and 0<=j<len(zs) and free[i,j] and (i,j) not in seen:
                        seen.add((i,j));queue.append((i,j))
            destinations=[(h.scene,(h.door[0],h.door[2])) for h in HOUSES]+[('taller',(26,5.5)),('puente',(0,2.4))]
            reachable={name:cell(p) in seen for name,p in destinations}
            failures.extend('unreachable_'+n for n,ok in reachable.items() if not ok)
            failures.extend('missing_collision_'+n for n in missing)
            self.results={'obstaculos':len(obstacles),'aproximaciones':cases,'destinos_accesibles':reachable,'sin_colision':missing}
            world.opening=old
            motion.position=np.array([4.3,.13,2.],np.float32)
            for _ in range(90):motion.update(1/30,(0,1),(0,0,-1),world,True)
            motion.velocity[:]=0
            camera.mode=1;camera.yaw=.65;camera.pitch=.2;camera.distance=6.
        if frame==165:return output_directory()/'capturas/interaccion_molino.png'
