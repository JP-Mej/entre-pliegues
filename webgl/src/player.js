// Movimiento del personaje: aceleración, terreno, colisiones y salto.
export function createPlayer(position=[-8,.13,6.9]){
  return{position:[...position],velocity:[0,0],yaw:0,vertical:0,jump:0,walk:0,moving:false,jumpRequested:false};
}
export function stepPlayer(player,dt,input,cameraYaw,navigation){
  const x=(input.has('d')||input.has('arrowright')?1:0)-(input.has('a')||input.has('arrowleft')?1:0);
  const z=(input.has('w')||input.has('arrowup')?1:0)-(input.has('s')||input.has('arrowdown')?1:0);
  const length=Math.hypot(x,z),speed=input.has('shift')?7:3.8;
  let dx=0,dz=0;
  if(length){dx=(Math.cos(cameraYaw)*x-Math.sin(cameraYaw)*z)/length;dz=(-Math.sin(cameraYaw)*x-Math.cos(cameraYaw)*z)/length;}
  const blend=1-Math.exp(-14*dt);
  player.velocity[0]+=(dx*speed-player.velocity[0])*blend;player.velocity[1]+=(dz*speed-player.velocity[1])*blend;
  const oldX=player.position[0],oldZ=player.position[2];
  const canStand=(px,pz)=>{
    const center=navigation(px,pz);if(!center.walkable)return false;
    if(center.height-player.position[1]+player.jump>.48)return false;
    return [[.13,0],[-.13,0],[0,.13],[0,-.13]].every(([a,b])=>navigation(px+a,pz+b).walkable);
  };
  const count=Math.max(1,Math.ceil(Math.hypot(...player.velocity)*dt/.12));
  for(let i=0;i<count;i++){
    const px=player.position[0]+player.velocity[0]*dt/count;
    if(canStand(px,player.position[2]))player.position[0]=px;
    const pz=player.position[2]+player.velocity[1]*dt/count;
    if(canStand(player.position[0],pz))player.position[2]=pz;
  }
  const distance=Math.hypot(player.position[0]-oldX,player.position[2]-oldZ);
  player.moving=distance>.0001;player.walk+=distance;
  if(player.moving){const desired=Math.atan2(player.position[0]-oldX,player.position[2]-oldZ);let delta=desired-player.yaw;delta=Math.atan2(Math.sin(delta),Math.cos(delta));player.yaw+=delta*(1-Math.exp(-12*dt));}
  if(player.jumpRequested&&player.jump<.001){player.vertical=4.2;player.jumpRequested=false;}
  player.vertical-=12*dt;player.jump=Math.max(0,player.jump+player.vertical*dt);
  if(player.jump===0)player.vertical=0;
  player.position[1]=navigation(player.position[0],player.position[2]).height+player.jump;
}

export function chooseInteraction(scene,position,destinations){
  if(scene!=='village')return Math.hypot(position[0],position[2]-6.4)<2.2?{scene:'village',title:'Volver al pueblo',kind:'exit'}:null;
  let nearest=null,distance=Infinity;
  for(const destination of destinations){const door=destination.door||[destination.position[0],.13,destination.position[1]+1.1];const d=Math.hypot(position[0]-door[0],position[2]-door[2]);if(d<2.25&&d<distance){nearest={...destination,kind:'enter'};distance=d;}}
  return nearest;
}

export function findWalkPath(start,goal,navigation,grid,radius=1.7){
  const [x0,z0,x1,z1]=grid.bounds,dx=(x1-x0)/(grid.nx-1),dz=(z1-z0)/(grid.nz-1),count=grid.nx*grid.nz;
  const coordinate=id=>[x0+(id%grid.nx)*dx,z0+Math.floor(id/grid.nx)*dz];
  const sx=Math.max(0,Math.min(grid.nx-1,Math.round((start[0]-x0)/dx))),sz=Math.max(0,Math.min(grid.nz-1,Math.round((start[2]-z0)/dz))),first=sz*grid.nx+sx;
  const parent=new Int32Array(count).fill(-1),queue=new Int32Array(count),valid=new Uint8Array(count);
  let head=0,tail=1,last=-1;queue[0]=first;parent[first]=first;
  const passable=id=>{if(valid[id])return valid[id]===1;const [x,z]=coordinate(id);const ok=[[0,0],[.14,0],[-.14,0],[0,.14],[0,-.14]].every(([a,b])=>navigation(x+a,z+b).walkable);valid[id]=ok?1:2;return ok;};
  while(head<tail){
    const id=queue[head++],[x,z]=coordinate(id);
    if(Math.hypot(x-goal[0],z-goal[2])<=radius){last=id;break;}
    for(const next of [id-1,id+1,id-grid.nx,id+grid.nx]){
      if(next<0||next>=count||parent[next]!==-1||Math.abs(next%grid.nx-id%grid.nx)>1||!passable(next))continue;
      const [px,pz]=coordinate(next);if(navigation(px,pz).height-navigation(x,z).height>.48)continue;
      parent[next]=id;queue[tail++]=next;
    }
  }
  if(last<0)return[];
  const path=[];for(let id=last;id!==first;id=parent[id]){const [x,z]=coordinate(id);path.push([x,0,z]);}
  return path.reverse();
}
