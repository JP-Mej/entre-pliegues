"""Libro abierto con tapas redondeadas, dos bloques de páginas y canal del lomo."""
from math import pi,cos,sin,exp
import numpy as np
from geometria.geometry import surface
from geometria.paper_geometry import cutout,bake
from geometria.math3d import rotate,translate,scale

SPINE=8.
def rounded_slab(width,depth,height,radius=.45):
    points=[]
    for cx,cy,start in [(width/2-radius,depth/2-radius,0),(-width/2+radius,depth/2-radius,pi/2),(-width/2+radius,-depth/2+radius,pi),(width/2-radius,-depth/2+radius,3*pi/2)]:
        for angle in np.linspace(start,start+pi/2,9):points.append((cx+radius*cos(angle),cy+radius*sin(angle)))
    return bake([(cutout(points,height),rotate(-pi/2,'x'))])

def page_height(x):
    distance=abs(x-SPINE)
    return -.105*exp(-(distance/.4)**2)-.025*(distance/27.5)**8

def page_block(left,right):
    depth=21.8;bottom=-.60
    top=surface(lambda u,v:(left+(right-left)*u,page_height(left+(right-left)*u),(v-.5)*depth),80,2)
    sections=[(top,np.eye(4))]
    # Frentes y cantos siguen la altura de la hoja, sin escalones en el canal.
    for z in (-depth/2,depth/2):
        sections.append((surface(lambda u,v:(left+(right-left)*u,bottom+(page_height(left+(right-left)*u)-bottom)*v,z),80,1),np.eye(4)))
    for x in (left,right):
        sections.append((surface(lambda u,v:(x,bottom+(page_height(x)-bottom)*v,(u-.5)*depth),1,1),np.eye(4)))
    return bake(sections)

def build_book(world):
    """Todo queda bajo Y=0; las piezas del escenario mantienen su apoyo."""
    world._group='libro'
    world._building_book=True
    world.meshes['book_cover']=world.meshes['cube'].__class__(rounded_slab(56.5,23.1,.18,.55))
    for side,(left,right) in enumerate([(-19.5,SPINE-.07),(SPINE+.07,35.5)]):
        name=f'book_pages_{side}';world.meshes[name]=world.meshes['cube'].__class__(page_block(left,right))
        world.add(name,np.eye(4,dtype=np.float32),(.97,.91,.75),material=1,rough=.93)
    world.add('book_cover',translate(SPINE,-.73,0),(.14,.30,.33),material=5,rough=.75)
    # Guardas y cartón de las tapas: un borde visible junto a las hojas.
    world.meshes['book_lining']=world.meshes['cube'].__class__(rounded_slab(55.9,22.5,.07,.38))
    world.add('book_lining',translate(SPINE,-.615,0),(.68,.49,.28),material=2)
    for side in (-1,1):
        # Líneas finas en cada bloque, también en el canto exterior.
        for i in range(9):
            y=-.55+i*.052;cx=SPINE+side*13.78
            world.box((cx,y,10.908),(27.36,.009,.012),(.70+.014*i,.64+.013*i,.49+.012*i),material=1)
            world.box((SPINE+side*27.51,y,0),(.012,.009,21.6),(.76,.69,.54),material=1)
    # Canal encuadernado: suave y centrado respecto al libro, no al río.
    world.box((SPINE,-.175,0),(.12,.06,21.7),(.45,.33,.23),material=2)
    # Cinta de lectura que asoma por el borde delantero.
    world.box((SPINE-1.1,-.63,11.25),(.38,.025,1.12),(.72,.27,.20),material=5)
    world._building_book=False
