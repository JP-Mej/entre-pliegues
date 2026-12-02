import assert from 'node:assert/strict';
import {createPlayer,stepPlayer,chooseInteraction,findWalkPath} from '../src/player.js';
const floor=(x,z)=>({walkable:Math.abs(x)<5&&Math.abs(z)<5&&x<1,height:.13});
const actor=createPlayer([0,.13,0]);
for(let i=0;i<120;i++)stepPlayer(actor,1/60,new Set(['d']),0,floor);
assert(actor.position[0]<.9&&actor.position[0]>.6,'el personaje debe detenerse antes de la pared');
actor.jumpRequested=true;let highest=0;
for(let i=0;i<120;i++){stepPlayer(actor,1/60,new Set(),0,floor);highest=Math.max(highest,actor.position[1]);}
assert(highest>.7);assert(Math.abs(actor.position[1]-.13)<1e-6,'debe volver al suelo tras saltar');
const grid={bounds:[-3,-3,3,3],nx:25,nz:25};
const obstacle=(x,z)=>({walkable:Math.abs(x)<=3&&Math.abs(z)<=3&&!(Math.abs(x)<.5&&z<1),height:0});
const path=findWalkPath([-2,0,-2],[2,0,-2],obstacle,grid,.4);
assert(path.length>10&&path.some(p=>p[2]>=1),'la ruta debe rodear el obstáculo');
const door={scene:'lights',title:'Taller',position:[0,0],door:[0,.13,1]};
assert.equal(chooseInteraction('village',[0,.13,2],[door]).scene,'lights');
assert.equal(chooseInteraction('village',[7,.13,7],[door]),null);
console.log('Movimiento, colisiones, salto, rutas y proximidad verificados.');
