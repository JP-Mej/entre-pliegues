import './style.css';
import {mat4,quat,vec3} from 'gl-matrix';
import {Renderer} from './renderer.js';
import {curvePoints,casteljauLevels,tube,segment} from './garden.js';
import {createPlayer,stepPlayer,chooseInteraction,findWalkPath} from './player.js';
import {DATA_VERSION} from './data-version.js';

const $=id=>document.getElementById(id);
const canvas=$('world');
const DESCRIPTIONS={
  village:['El pueblo de papel','Recorre las casas y entra en sus talleres. Un mundo de cartón, agua, árboles y estructuras desplegables.'],
  castle:['Castillo de los Pliegues','Arquitectura procedural, jerarquías de transformación, materiales e iluminación.'],
  garden:['Jardín de curvas','Curvas de Bézier, algoritmo de de Casteljau y superficies paramétricas.'],
  lights:['Taller de sólidos','Construye nuevas formas mediante unión, intersección y diferencia de sólidos.'],
  mirrors:['Casa de los espejos','Reflexión planar con cámaras reflejadas, clipping y profundidad.'],
  museum:['Museo de materiales','Compara materiales, rugosidad, normales y cinco modelos de iluminación.'],
};
const options={shading:0,debug:0,flat:false,wire:false,normals:false,lighting:true,textures:true,bump:true,
  environment:true,shadows:true,soft:true,mirrors:true,ao:true,dof:true,ambient:.48,pointPower:.4,lampPower:0,exposure:1.2,roughness:-1};
const camera={view:mat4.create(),projection:mat4.create(),eye:vec3.create(),target:vec3.fromValues(3,0,-1),
  distance:60,yaw:.63,pitch:.55,mode:'orbit',orthographic:false};
let renderer,data,binary,scene,key='village',objects=[],elapsed=0,paused=false,lastTime=0,frames=0,fpsStart=0;
let dragging=null,nearest=null,toastTimer,worker,workerId=0,solidMeshes=[],solidObjects=[],solidTimer;
let gardenMesh=null,gardenObject=null,gardenBase=[],butterflyBase=[],curvePhase=.2,gardenExtras=[];
const keys=new Set(),touches=new Map();
const animationCache=new Map();
let geometryAnimations=[];
const player=createPlayer();
let characterIndices=[],returnPosition=null,transitioning=false,foldTarget=1,opening=1,tour=false;
let navHeights,navWalkable,adaptiveTime=0,adaptiveFrames=0,adaptiveCooldown=0;
let autoPath=[],guideTarget=null,telemetryTime=0;
let sampleObjectIndex=-1,workerBusy=false,pendingSolid=null,solidHistory=[],solidHistoryIndex=-1;
const SOLID_FIELDS=['solidA','solidB','solidOperation','solidAX','solidAY','solidAZ','solidX','solidY','solidZ','solidScale','solidAngle'];
const markerLayer=document.createElement('div');markerLayer.className='door-markers';document.body.append(markerLayer);
const actorRoot=mat4.create(),visited=new Set();
const query=new URLSearchParams(location.search);

function notice(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,3500);}
function failure(error){
  console.error(error);$('loading').hidden=false;$('loading-message').textContent=String(error.message||error);
  $('progress').hidden=true;$('retry').hidden=false;document.body.dataset.error=String(error.message||error);
}
$('retry').onclick=()=>location.reload();

async function load(){
  const manifest=await fetch('/data/mundo.json?v='+DATA_VERSION,{cache:'no-store'});if(!manifest.ok)throw new Error('No se pudo cargar el mapa del mundo.');
  data=await manifest.json();
  for(const [i,material] of (data.materials||[]).entries())$('sample-material').add(new Option(material.name,String(i)));
  try{const saved=JSON.parse(localStorage.getItem('entre-pliegues-solid')||'null');if(saved)for(const field of SOLID_FIELDS)if(Number.isFinite(saved[field]))$(field).value=saved[field];}catch{}
  rememberSolid();
  for(const destination of data.destinations){const button=document.createElement('button');button.className='door-marker';button.dataset.door=destination.scene;button.textContent=destination.title;button.onclick=()=>guideTo(destination);markerLayer.append(button);}
  const response=await fetch('/data/mundo.pack?v='+DATA_VERSION);if(!response.ok)throw new Error('No se pudo cargar la geometría.');
  const reader=response.body.getReader(),chunks=[];let received=0;
  while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);received+=value.length;
    $('progress').value=Math.min(85,received/18_500_000*85);$('loading-message').textContent=`Desplegando el mundo… ${(received/1_000_000).toFixed(1)} MB`;}
  $('loading-message').textContent='Preparando las luces y los materiales…';
  binary=await new Response(new Blob(chunks).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  if(binary.byteLength!==data.binaryBytes)throw new Error('La descarga de geometría está incompleta. Recarga la página.');
  renderer=new Renderer(canvas,data,binary);
  let quality='equilibrada';try{quality=localStorage.getItem('entre-pliegues-quality')||quality;}catch{}
  if(!['alta','equilibrada','ligera'].includes(quality))quality='equilibrada';
  $('quality').value=quality;renderer.setQuality(quality);
  const initial=new URLSearchParams(location.search).get('scene');
  changeScene(Object.hasOwn(DESCRIPTIONS,initial)?initial:'village');
  const model=Number(new URLSearchParams(location.search).get('shading')||0);
  if(Number.isInteger(model)&&model>=0&&model<=4){options.shading=model;$('shading').value=String(model);}
  $('progress').value=100;$('loading').hidden=true;document.body.dataset.ready='true';
  togglePanel(false);
  $('api-name').textContent=`WebGL 2 · MSAA ${renderer.getInfo().msaa}×`;
  requestAnimationFrame(frame);
}

function resetCamera(mode){
  if(typeof mode!=='string')mode=query.get('view')==='overview'?'orbit':key==='village'?'follow':'walk';
  camera.mode=mode;$('camera-mode').value=mode;
  const target=key==='village'?[7,1,0]:key==='castle'?[0,4,-2]:key==='garden'?[0,2.8,-2.4]:key==='museum'?[0,2,-1.5]:[0,2.7,-1.5];
  const eye=key==='village'?[49,52,57]:key==='castle'?[20,19,30]:key==='garden'?[0,3.65,7.25]:[0,3.7,7.3];
  camera.target=vec3.fromValues(...target);
  const offset=vec3.subtract(vec3.create(),eye,target);camera.distance=vec3.length(offset);
  camera.pitch=Math.asin(offset[1]/camera.distance);camera.yaw=Math.atan2(offset[0],offset[2]);
  if(mode!=='orbit'){
    camera.distance=key==='village'?9:4.8;camera.pitch=mode==='walk'?.05:.42;camera.yaw=0;
    camera.target=vec3.fromValues(player.position[0],player.position[1]+1.15,player.position[2]);
  }
}

function setNumber(name,value){options[name]=value;$(name).value=String(value);$(name+'-value').textContent=value.toFixed(2);}

function changeScene(next){
  if(scene&&key==='village'&&next!=='village')returnPosition=[...player.position];
  key=next;scene=data.scenes[key];
  autoPath=[];guideTarget=null;
  foldTarget=opening=1;$('fold').hidden=key!=='village';
  navHeights=new Float32Array(binary,scene.navigation.height.offset,scene.navigation.height.count);
  navWalkable=new Uint8Array(binary,scene.navigation.walkable.offset,scene.navigation.walkable.count);
  const animatedObjects=new Set([...scene.animation,...(scene.geometryAnimation||[])].map(a=>a.object));
  scene.objects.forEach((object,i)=>{
    object.staticBake=!object.character&&!object.dynamic&&!animatedObjects.has(i)
      &&!(key==='garden'&&i>=50&&i<=60)&&!(key==='museum'&&object.lab)&&!(key==='lights'&&object.name==='');
  });
  // Copias independientes: los datos Python exportados se conservan intactos.
  objects=scene.objects.map(o=>({...o,model:new Float32Array(o.model)}));solidObjects=[];
  characterIndices=objects.map((o,i)=>o.character?i:-1).filter(i=>i>=0);
  const spawn=key==='village'?(returnPosition||[-8,.13,6.9]):[0,.13,5.9];
  Object.assign(player,createPlayer(spawn));player.yaw=Math.PI;
  if(!navigation(player.position[0],player.position[2]).walkable){
    outer:for(let radius=.25;radius<8;radius+=.25)for(let a=0;a<16;a++){
      const x=spawn[0]+Math.sin(a*Math.PI/8)*radius,z=spawn[2]+Math.cos(a*Math.PI/8)*radius;
      if(navigation(x,z).walkable){player.position[0]=x;player.position[2]=z;break outer;}
    }
  }
  player.position[1]=navigation(player.position[0],player.position[2]).height;
  animationCache.clear();
  for(const a of scene.animation){
    animationCache.set(a.object,a.matrices.map(m=>({position:mat4.getTranslation(vec3.create(),m),scale:mat4.getScaling(vec3.create(),m),rotation:mat4.getRotation(quat.create(),m)})));
  }
  geometryAnimations=(scene.geometryAnimation||[]).map(a=>{
    const records=a.meshes.map(id=>data.meshes[id]);
    const samples=records.map(r=>new Float32Array(binary,r.vertices.offset,r.vertices.count));
    const vertices=new Float32Array(samples[0]);
    const record=records[0],indices=new Uint32Array(binary,record.indices.offset,record.indices.count);
    const mesh=renderer.registerMesh(vertices,indices);objects[a.object].mesh=mesh;
    return{...a,mesh,samples,vertices};
  });
  $('chapter-label').textContent=DESCRIPTIONS[key][0];$('scene-description').textContent=DESCRIPTIONS[key][1];
  document.querySelectorAll('[data-scene]').forEach(button=>button.classList.toggle('active',button.dataset.scene===key));
  $('garden-tools').hidden=key!=='garden';$('solid-tools').hidden=key!=='lights';
  $('museum-tools').hidden=key!=='museum';sampleObjectIndex=key==='museum'?objects.findIndex(o=>o.lab):-1;
  setNumber('ambient',scene.ambient);setNumber('pointPower',scene.lights.point_power);setNumber('lampPower',scene.lights.spot_power);
  resetCamera();elapsed=0;gardenBase=[];butterflyBase=[];gardenObject=null;
  if(key==='garden')prepareGarden();
  if(key==='lights')scheduleSolid();
  if(key==='museum')updateSample();
  if(key!=='village')visited.add(key);
  $('return-village').hidden=key==='village';
  $('objective').querySelector('strong').textContent=key==='village'?`Explora el pueblo · ${visited.size}/5 salas visitadas`:DESCRIPTIONS[key][0];
  $('objective').querySelector('span').textContent=key==='village'?'Acércate a una puerta y pulsa E para entrar.':'Acércate a la mesa central y pulsa E para abrir sus herramientas.';
  document.body.dataset.scene=key;nearest=null;$('interact').hidden=true;
  const url=new URL(location.href);url.searchParams.set('scene',key);history.replaceState(null,'',url);
}

function goTo(next){
  if(transitioning||next===key)return;
  transitioning=true;keys.clear();$('book-transition').hidden=false;
  $('transition-title').textContent=DESCRIPTIONS[next][0];
  setTimeout(()=>{changeScene(next);},260);
  setTimeout(()=>{$('book-transition').hidden=true;transitioning=false;},720);
}

function updateCamera(dt){
  if(camera.mode==='follow'||camera.mode==='walk'){
    const desired=[player.position[0],player.position[1]+(camera.mode==='walk'?1.65:1.15),player.position[2]];
    vec3.lerp(camera.target,camera.target,desired,1-Math.exp(-12*Math.max(dt,.001)));
  }
  const forward=[-Math.sin(camera.yaw),0,-Math.cos(camera.yaw)],right=[Math.cos(camera.yaw),0,-Math.sin(camera.yaw)];
  let dx=0,dz=0;
  if(keys.has('w')||keys.has('arrowup')){dx+=forward[0];dz+=forward[2];}
  if(keys.has('s')||keys.has('arrowdown')){dx-=forward[0];dz-=forward[2];}
  if(keys.has('a')||keys.has('arrowleft')){dx-=right[0];dz-=right[2];}
  if(keys.has('d')||keys.has('arrowright')){dx+=right[0];dz+=right[2];}
  const length=Math.hypot(dx,dz);
  if(length&&camera.mode==='orbit'&&keys.has('alt')){
    const speed=(keys.has('shift')?9:4)*dt;
    const x=camera.target[0]+dx/length*speed,z=camera.target[2]+dz/length*speed;
    if(camera.mode==='walk'){
      if(navigation(x,camera.target[2]).walkable)camera.target[0]=x;
      if(navigation(camera.target[0],z).walkable)camera.target[2]=z;
      camera.target[1]=navigation(camera.target[0],camera.target[2]).height+1.6;
    }else{camera.target[0]=x;camera.target[2]=z;}
  }
  if(camera.mode==='walk'){
    vec3.copy(camera.eye,camera.target);
    const look=[camera.eye[0]-Math.sin(camera.yaw)*Math.cos(camera.pitch),camera.eye[1]-Math.sin(camera.pitch),camera.eye[2]-Math.cos(camera.yaw)*Math.cos(camera.pitch)];
    mat4.lookAt(camera.view,camera.eye,look,[0,1,0]);
  }else{
    camera.eye[0]=camera.target[0]+Math.sin(camera.yaw)*Math.cos(camera.pitch)*camera.distance;
    camera.eye[1]=camera.target[1]+Math.sin(camera.pitch)*camera.distance;
    camera.eye[2]=camera.target[2]+Math.cos(camera.yaw)*Math.cos(camera.pitch)*camera.distance;
    if(camera.mode==='follow'&&key!=='village'){
      const desired=[...camera.eye],steps=Math.ceil(camera.distance/.25);
      for(let i=2;i<=steps;i++){
        const p=i/steps,x=camera.target[0]+(desired[0]-camera.target[0])*p,z=camera.target[2]+(desired[2]-camera.target[2])*p;
        const limit=key==='castle'?18:7.2;
        if(Math.abs(x)>limit||Math.abs(z)>limit){const safe=Math.max(.2,(i-1)/steps);for(let j=0;j<3;j++)camera.eye[j]=camera.target[j]+(desired[j]-camera.target[j])*safe;break;}
      }
    }
    mat4.lookAt(camera.view,camera.eye,camera.target,[0,1,0]);
  }
  const aspect=canvas.width/canvas.height;
  if(camera.orthographic){const r=camera.distance*.42;mat4.ortho(camera.projection,-r*aspect,r*aspect,-r,r,.1,220);}
  else mat4.perspective(camera.projection,45*Math.PI/180,aspect,.1,220);
}

function navigation(x,z){
  const n=scene.navigation,[x0,z0,x1,z1]=n.bounds;
  if(x<x0||x>x1||z<z0||z>z1)return{walkable:false,height:0};
  const i=Math.round((x-x0)/(x1-x0)*(n.nx-1)),j=Math.round((z-z0)/(z1-z0)*(n.nz-1)),offset=j*n.nx+i;
  return{walkable:!!navWalkable[offset],height:navHeights[offset]};
}

function animate(dt){
  let input=keys;
  if(autoPath.length&&!paused){
    while(autoPath.length&&Math.hypot(player.position[0]-autoPath[0][0],player.position[2]-autoPath[0][2])<.18)autoPath.shift();
    if(autoPath.length){
      input=new Set();const dx=autoPath[0][0]-player.position[0],dz=autoPath[0][2]-player.position[2],norm=Math.hypot(dx,dz)||1;
      const lateral=(dx*Math.cos(camera.yaw)-dz*Math.sin(camera.yaw))/norm,forward=(-dx*Math.sin(camera.yaw)-dz*Math.cos(camera.yaw))/norm;
      if(Math.abs(lateral)>.35)input.add(lateral>0?'d':'a');if(Math.abs(forward)>.35)input.add(forward>0?'w':'s');
    }
  }
  if(!paused&&!transitioning&&opening>.85)stepPlayer(player,dt,input,camera.yaw,navigation);
  if(!paused)elapsed+=dt;
  opening+=(foldTarget-opening)*(1-Math.exp(-5*dt));if(Math.abs(opening-foldTarget)<.001)opening=foldTarget;
  options.opening=Math.max(.015,opening);
  if(tour&&!paused)camera.yaw+=dt*.12;
  const phase=elapsed%4/2,t=(phase<=1?phase:2-phase)*4,index=Math.min(3,Math.floor(t)),alpha=t-index;
  for(const [object,poses] of animationCache){
    const a=poses[index],b=poses[index+1];
    mat4.fromRotationTranslationScale(objects[object].model,
      quat.slerp(quat.create(),a.rotation,b.rotation,alpha),vec3.lerp(vec3.create(),a.position,b.position,alpha),vec3.lerp(vec3.create(),a.scale,b.scale,alpha));
  }
  // El personaje acompaña al visitante al caminar, conservando sus piezas originales.
  const origin=scene.actorOrigin||(key==='village'?[-8,.13,6.9]:[0,.13,4]);
  const baseYaw=Math.atan2((key==='village'?30:13)-origin[0],(key==='village'?40:17)-origin[2]);
  const facingYaw=Math.atan2(camera.eye[0]-player.position[0],camera.eye[2]-player.position[2]);
  mat4.identity(actorRoot);mat4.translate(actorRoot,actorRoot,player.position);mat4.rotateY(actorRoot,actorRoot,facingYaw-baseYaw);mat4.translate(actorRoot,actorRoot,origin.map(v=>-v));
  options.actorRoot=actorRoot;options.walkPhase=player.walk*7;options.walkAmount=player.moving?1:0;options.hideCharacter=camera.mode==='walk';
  for(const i of characterIndices){
    mat4.multiply(objects[i].model,actorRoot,scene.objects[i].model);
    if(player.moving){
      const phase=player.walk*7,side=scene.objects[i].model[12]>origin[0]?1:-1;
      if(/leg|shoe|arm|hand/.test(objects[i].name))objects[i].model[13]+=.07*Math.sin(phase)*side;
      else objects[i].model[13]+=.025*Math.abs(Math.sin(phase));
    }
  }
  if(!paused)for(const animation of geometryAnimations){
    const a=animation.samples[index],b=animation.samples[index+1];
    for(let i=0;i<a.length;i++)animation.vertices[i]=a[i]+(b[i]-a[i])*alpha;
    renderer.updateMesh(animation.mesh,animation.vertices);
  }
  if(key==='garden')updateGarden(paused?0:dt);
  if(sampleObjectIndex>=0&&$('sample-spin').checked){objects[sampleObjectIndex].model.set(scene.objects[sampleObjectIndex].model);mat4.rotateY(objects[sampleObjectIndex].model,objects[sampleObjectIndex].model,elapsed*.35);}
}

function interaction(){
  nearest=opening>.85&&!transitioning?chooseInteraction(key,player.position,data.destinations):null;
  if(!nearest&&key!=='village'&&Math.hypot(player.position[0],player.position[2]-.2)<3.7)nearest={kind:'tool',scene:key,title:'Abrir herramientas'};
  $('interact').hidden=!nearest;if(nearest)$('interact').textContent=(nearest.kind==='tool'?'Abrir herramientas':nearest.scene==='village'?'Volver al pueblo':'Entrar: '+nearest.title)+' · E';
}

function interact(){
  if(!nearest)return;
  if(nearest.kind==='tool'){togglePanel(true);const section=key==='garden'?$('garden-tools'):key==='lights'?$('solid-tools'):key==='museum'?$('museum-tools'):$('shading').closest('section');section.scrollIntoView({block:'start',behavior:'smooth'});}
  else goTo(nearest.scene);
}

function guideTo(destination){
  if(key!=='village')return;
  guideTarget=destination;const door=destination.door||[destination.position[0],.13,destination.position[1]+1.1];
  autoPath=findWalkPath(player.position,door,navigation,scene.navigation);
  if(!autoPath.length){if(chooseInteraction(key,player.position,[destination]))goTo(destination.scene);else notice('No hay un camino libre. Acércate con WASD.');return;}
  resetCamera('follow');togglePanel(false);$('objective').querySelector('span').textContent='Caminando a '+destination.title+'. WASD cancela el recorrido.';
}

function updateMarkers(){
  markerLayer.hidden=key!=='village'||opening<.9||transitioning;
  if(markerLayer.hidden)return;
  const matrix=mat4.multiply(mat4.create(),camera.projection,camera.view),width=canvas.clientWidth,height=canvas.clientHeight;
  for(const destination of data.destinations){
    const button=markerLayer.querySelector(`[data-door="${destination.scene}"]`),p=destination.door||[destination.position[0],.13,destination.position[1]+1.1];
    const x=p[0],y=p[1]+2.2,z=p[2],w=matrix[3]*x+matrix[7]*y+matrix[11]*z+matrix[15];
    const px=(matrix[0]*x+matrix[4]*y+matrix[8]*z+matrix[12])/w,py=(matrix[1]*x+matrix[5]*y+matrix[9]*z+matrix[13])/w;
    const distance=Math.hypot(player.position[0]-x,player.position[2]-z);
    button.hidden=w<=0||Math.abs(px)>1||Math.abs(py)>1;
    button.style.left=((px*.5+.5)*width)+'px';button.style.top=((-py*.5+.5)*height)+'px';
    button.textContent=destination.title+' · '+Math.round(distance)+' m';
  }
}

function frame(time){
  try{
    if(document.hidden){lastTime=time;requestAnimationFrame(frame);return;}
    const rawDt=Math.min(.25,lastTime?(time-lastTime)/1000:0),dt=Math.min(.07,rawDt);lastTime=time;
    animate(dt);updateCamera(dt);interaction();
    let drawObjects=key==='lights'&&solidObjects.length?[...objects.filter(o=>o.name!==''),...solidObjects]:objects;
    if(key==='garden')drawObjects=[...drawObjects.filter((o,i)=>$('curveGuides').checked||i<51||i>57),...gardenExtras];
    if(camera.mode==='walk')drawObjects=drawObjects.filter(o=>!o.character);
    const stats=renderer.render(scene,drawObjects,camera,options);
    telemetryTime+=rawDt;
    if(telemetryTime>.1){
      document.body.dataset.playerX=player.position[0].toFixed(3);document.body.dataset.playerY=player.position[1].toFixed(3);document.body.dataset.playerZ=player.position[2].toFixed(3);
      document.body.dataset.camera=camera.mode;document.body.dataset.opening=opening.toFixed(2);document.body.dataset.path=String(autoPath.length);
      updateMarkers();telemetryTime=0;
    }
    frames++;
    if(time-fpsStart>=800){
      const fps=Math.round(frames*1000/(time-fpsStart));$('fps').textContent=`${fps} FPS · ${Math.round((stats?.triangles||0)/1000)} mil triángulos`;
      document.body.dataset.fps=String(fps);document.body.dataset.draws=String(stats?.draws||0);document.body.dataset.mirrors=String(stats?.mirrors||0);
      frames=0;fpsStart=time;
      document.body.dataset.playerX=player.position[0].toFixed(3);document.body.dataset.playerY=player.position[1].toFixed(3);document.body.dataset.playerZ=player.position[2].toFixed(3);
      document.body.dataset.camera=camera.mode;document.body.dataset.opening=opening.toFixed(2);
      const error=renderer.gl.getError();if(error!==renderer.gl.NO_ERROR)throw new Error('Error WebGL: '+error);
    }
    adaptiveTime+=rawDt;adaptiveFrames++;adaptiveCooldown+=rawDt;
    if(adaptiveTime>1&&adaptiveCooldown>1&&$('adaptive').checked){
      const ms=adaptiveTime/adaptiveFrames*1000,current=renderer.adaptiveScale||1;
      const next=ms>40?Math.max(.5,current*.75):ms>22?Math.max(.5,current-.08):ms<17?Math.min(1,current+.04):current;
      if(Math.abs(next-current)>.01){renderer.adaptiveScale=next;adaptiveCooldown=0;}
      adaptiveTime=0;adaptiveFrames=0;
    }
    requestAnimationFrame(frame);
  }catch(error){failure(error);}
}

function togglePanel(open){$('inspector').classList.toggle('hidden',!open);document.body.classList.toggle('tools-open',open);$('menu-toggle').setAttribute('aria-expanded',String(open));}
$('menu-toggle').onclick=()=>togglePanel($('inspector').classList.contains('hidden'));
$('close-panel').onclick=()=>togglePanel(false);
document.querySelectorAll('[data-scene]').forEach(button=>button.onclick=()=>{if(data)goTo(button.dataset.scene);});
for(const name of ['flat','wire','normals','lighting','textures','bump','environment','shadows','soft','mirrors','ao','dof'])$(name).onchange=event=>{options[name]=event.target.checked;};
for(const name of ['shading','debug'])$(name).onchange=event=>{options[name]=Number(event.target.value);document.body.dataset[name]=event.target.value;};
for(const name of ['ambient','pointPower','lampPower','exposure','roughness'])$(name).oninput=event=>{
  const value=Number(event.target.value);options[name]=name==='roughness'&&value<0?-1:value;
  $(name+'-value').textContent=options[name]<0?'Auto':value.toFixed(2);
};
$('quality').onchange=event=>{renderer?.setQuality(event.target.value);try{localStorage.setItem('entre-pliegues-quality',event.target.value);}catch{}$('api-name').textContent=`WebGL 2 · MSAA ${renderer?.getInfo().msaa}×`;};
$('camera-mode').onchange=event=>{
  resetCamera(event.target.value);
};
$('adaptive').onchange=()=>{renderer.adaptiveScale=1;adaptiveTime=adaptiveFrames=0;};
$('fold').onclick=()=>{if(key!=='village')return;foldTarget=foldTarget?0:1;$('fold').textContent=foldTarget?'Plegar el mundo · U':'Desplegar el mundo · U';};
$('return-village').onclick=()=>goTo('village');
$('projection').onchange=event=>camera.orthographic=event.target.value==='orthographic';
$('reset-camera').onclick=resetCamera;
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'Continuar':'Pausar';$('pause').setAttribute('aria-pressed',String(paused));};
$('capture').onclick=()=>{
  renderer.render(scene,objects,camera,options);
  canvas.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`entre-pliegues-${key}.png`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);notice('Captura guardada.');});
};
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{notice('La pantalla completa no está disponible.');}};
$('interact').onclick=interact;
addEventListener('keydown',event=>{
  if(event.ctrlKey||event.metaKey)return;
  if(['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName))return;
  const key=event.key.toLowerCase();keys.add(key);
  if(['w','a','s','d','arrowup','arrowleft','arrowdown','arrowright'].includes(key))autoPath=[];
  if(key.startsWith('arrow')||key===' ')event.preventDefault();
  if(event.repeat)return;
  if(key==='e')interact();
  if(key==='escape')togglePanel($('inspector').classList.contains('hidden'));
  if(key===' ')player.jumpRequested=true;
  if(key==='u')$('fold').click();
  if(key==='p')$('pause').click();
  if(key==='b'){options.shading=(options.shading+1)%5;$('shading').value=options.shading;notice(['GGX / PBR','Blinn-Phong','Phong','Lambert','Toon'][options.shading]);}
  if(key==='f4'){event.preventDefault();options.debug=(options.debug+1)%7;$('debug').value=options.debug;}
  for(const [shortcut,name] of Object.entries({i:'lighting',k:'shadows',f:'wire',n:'normals',g:'flat',x:'textures',c:'bump',r:'environment'}))if(key===shortcut){$(name).checked=!$(name).checked;$(name).dispatchEvent(new Event('change'));}
  if(key==='tab'){event.preventDefault();const modes=['follow','walk','orbit'];resetCamera(modes[(modes.indexOf(camera.mode)+1)%3]);}
  if(key==='t'){tour=!tour;resetCamera('orbit');notice(tour?'Recorrido automático':'Recorrido detenido');}
  if(key==='h')notice('WASD: caminar · Shift: correr · Espacio: saltar · E: interactuar · U: plegar · B: sombreado · F4: análisis · Tab: cámara');
  if(key==='f12'){event.preventDefault();$('capture').click();}
  if(key==='m'&&sampleObjectIndex>=0){$('sample-material').value=(Number($('sample-material').value)+1)%8;updateSample();}
});
addEventListener('keyup',event=>keys.delete(event.key.toLowerCase()));addEventListener('blur',()=>keys.clear());
canvas.addEventListener('pointerdown',event=>{canvas.focus();canvas.setPointerCapture(event.pointerId);touches.set(event.pointerId,[event.clientX,event.clientY]);dragging={x:event.clientX,y:event.clientY};});
canvas.addEventListener('pointermove',event=>{
  if(!touches.has(event.pointerId)||!dragging)return;
  const previous=touches.get(event.pointerId),dx=event.clientX-previous[0],dy=event.clientY-previous[1];
  if(touches.size===2){
    const other=[...touches.entries()].find(([id])=>id!==event.pointerId)?.[1];
    if(other){const a=Math.hypot(previous[0]-other[0],previous[1]-other[1]),b=Math.hypot(event.clientX-other[0],event.clientY-other[1]);camera.distance=Math.max(3,Math.min(110,camera.distance*a/Math.max(1,b)));}
  }else if(event.shiftKey||event.buttons===2){camera.target[0]-=dx*.02;camera.target[2]-=dy*.02;}
  else{camera.yaw-=dx*.005;camera.pitch=Math.max(-1.2,Math.min(1.4,camera.pitch+dy*.005));}
  touches.set(event.pointerId,[event.clientX,event.clientY]);
});
const release=event=>{touches.delete(event.pointerId);if(!touches.size)dragging=null;};
canvas.addEventListener('pointerup',release);canvas.addEventListener('pointercancel',release);canvas.addEventListener('contextmenu',event=>event.preventDefault());
canvas.addEventListener('wheel',event=>{event.preventDefault();camera.distance=Math.max(3,Math.min(110,camera.distance*Math.exp(event.deltaY*.001)));},{passive:false});
for(const button of document.querySelectorAll('[data-move]')){
  button.addEventListener('pointerdown',event=>{event.preventDefault();button.setPointerCapture(event.pointerId);keys.add(button.dataset.move);});
  for(const type of ['pointerup','pointercancel','lostpointercapture'])button.addEventListener(type,()=>keys.delete(button.dataset.move));
}
$('touch-jump').onclick=()=>player.jumpRequested=true;

// Taller CSG: mismo núcleo Manifold que el proyecto Python, compilado a WASM.
function scheduleSolid(){clearTimeout(solidTimer);solidTimer=setTimeout(updateSolid,100);}
function updateSolid(){
  if(!renderer||key!=='lights')return;
  if(!worker){worker=new Worker(new URL('./csg.worker.js',import.meta.url),{type:'module'});worker.onmessage=event=>{
    workerBusy=false;
    if(pendingSolid){const pending=pendingSolid;pendingSolid=null;workerBusy=true;worker.postMessage(pending);}
    if(event.data.id!==workerId)return;
    if(event.data.error){$('solid-status').textContent=event.data.error;return;}
    solidObjects=[];
    for(let i=0;i<event.data.pieces.length;i++){
      const piece=event.data.pieces[i];solidMeshes[i]=renderer.registerMesh(piece.vertices,piece.indices,solidMeshes[i]??null);
      const matrix=mat4.create();
      if(i===0){mat4.translate(matrix,matrix,[0,2.35,.2]);mat4.scale(matrix,matrix,[.85,.85,.85]);}
      else{mat4.translate(matrix,matrix,[i===1?-4:4,1.85,-4.3]);mat4.scale(matrix,matrix,[.65,.65,.65]);}
      solidObjects.push({mesh:solidMeshes[i],model:matrix,color:i===2?[.3,.64,.72]:[.91,.55,.22],metal:.05,rough:.4,emit:0,material:0,cast:true,lab:true,name:'CSG'});
    }
    $('solid-status').textContent=`${event.data.pieces[0].indices.length/3} triángulos · volumen ${event.data.volume.toFixed(2)}`;
    document.body.dataset.csg='ready';document.body.dataset.csgTriangles=String(event.data.pieces[0].indices.length/3);
  };worker.onerror=event=>{workerBusy=false;pendingSolid=null;$('solid-status').textContent='No se pudo iniciar el taller CSG.';console.error(event);};}
  $('solid-status').textContent='Calculando la frontera del sólido…';
  document.body.dataset.csg='busy';
  const job={id:++workerId,a:Number($('solidA').value),b:Number($('solidB').value),operation:Number($('solidOperation').value),ax:Number($('solidAX').value),ay:Number($('solidAY').value),az:Number($('solidAZ').value),x:Number($('solidX').value),y:Number($('solidY').value),z:Number($('solidZ').value),scale:Number($('solidScale').value),angle:Number($('solidAngle').value)};
  if(workerBusy)pendingSolid=job;else{workerBusy=true;worker.postMessage(job);}
}
for(const name of SOLID_FIELDS){$(name).addEventListener('input',scheduleSolid);$(name).addEventListener('change',rememberSolid);}
function rememberSolid(){
  const snapshot=Object.fromEntries(SOLID_FIELDS.map(field=>[field,Number($(field).value)]));
  if(JSON.stringify(solidHistory[solidHistoryIndex])!==JSON.stringify(snapshot)){solidHistory=solidHistory.slice(0,solidHistoryIndex+1);solidHistory.push(snapshot);if(solidHistory.length>50)solidHistory.shift();solidHistoryIndex=solidHistory.length-1;}
  try{localStorage.setItem('entre-pliegues-solid',JSON.stringify(snapshot));}catch{}
  $('solid-undo').disabled=solidHistoryIndex<=0;$('solid-redo').disabled=solidHistoryIndex>=solidHistory.length-1;
}
function restoreSolid(delta){
  const next=solidHistoryIndex+delta;if(next<0||next>=solidHistory.length)return;
  solidHistoryIndex=next;for(const [field,value] of Object.entries(solidHistory[next]))$(field).value=value;
  try{localStorage.setItem('entre-pliegues-solid',JSON.stringify(solidHistory[next]));}catch{}
  $('solid-undo').disabled=next<=0;$('solid-redo').disabled=next>=solidHistory.length-1;scheduleSolid();
}
$('solid-undo').onclick=()=>restoreSolid(-1);$('solid-redo').onclick=()=>restoreSolid(1);
$('solid-reset').onclick=()=>{for(const [id,value] of Object.entries({solidA:0,solidB:1,solidOperation:2,solidAX:0,solidAY:0,solidAZ:0,solidX:.65,solidY:.15,solidZ:.55,solidScale:1,solidAngle:0}))$(id).value=value;rememberSolid();scheduleSolid();};
function updateSample(){
  if(sampleObjectIndex<0)return;const object=objects[sampleObjectIndex],material=data.materials[Number($('sample-material').value)||0];
  if(material){object.material=Number($('sample-material').value);object.color=material.color;object.rough=material.roughness;}
  object.mesh=data.primitives[$('sample-shape').value]??object.mesh;
  document.body.dataset.sampleMaterial=String(object.material);document.body.dataset.sampleShape=$('sample-shape').value;
}
$('sample-material').onchange=updateSample;$('sample-shape').onchange=updateSample;

function prepareGarden(){
  gardenBase=objects.map(o=>new Float32Array(o.model));
  butterflyBase=objects.map((o,i)=>o.name==='wing'||(o.name==='circle'&&Math.abs(o.model[14]+3)<.5)?i:-1).filter(i=>i>=0);
  updateCurveGeometry();
}
function updateCurveGeometry(){
  if(!renderer||key!=='garden')return;
  const points=curvePoints(Number($('curveLift').value),Number($('curveSpread').value)),geometry=tube(points);
  gardenMesh=renderer.registerMesh(geometry.vertices,geometry.indices,gardenMesh);
  const old=objects.find(o=>o.name===''&&Math.abs(o.model[13])<.1);
  if(old){gardenObject=old;gardenObject.mesh=gardenMesh;gardenObject.color=[.83,.43,.24];}
}
for(const name of ['curveLift','curveSpread'])$(name).oninput=updateCurveGeometry;
$('curveT').oninput=()=>{$('curveAuto').checked=false;$('curveT-value').textContent=Number($('curveT').value).toFixed(2);};
function updateGarden(dt){
  if($('curveAuto').checked){curvePhase=(curvePhase+dt*.08)%1;$('curveT').value=.5-.5*Math.cos(curvePhase*Math.PI*2);}
  const t=Number($('curveT').value);$('curveT-value').textContent=t.toFixed(2);
  const points=curvePoints(Number($('curveLift').value),Number($('curveSpread').value)),levels=casteljauLevels(points,t),position=levels.at(-1)[0];
  for(const i of butterflyBase){objects[i].model.set(gardenBase[i]);for(let j=0;j<3;j++)objects[i].model[12+j]+=position[j]-[-2.18,3.41,-3][j];}
  // Actualizar los cuatro puntos de control y su polígono (originales Python).
  const controlIndices=objects.map((o,i)=>o.name==='sphere'&&i>30&&i<60?i:-1).filter(i=>i>=0).slice(-4);
  controlIndices.forEach((index,i)=>{if(points[i])for(let j=0;j<3;j++)objects[index].model[12+j]=points[i][j];});
  const controlLines=objects.map((o,i)=>o.name==='cube'&&i>=55&&i<=57?i:-1).filter(i=>i>=0);
  controlLines.forEach((index,i)=>objects[index].model.set(segment(points[i],points[i+1])));
  gardenExtras=[];
  if($('curveGuides').checked&&controlLines.length&&controlIndices.length){
    for(let level=1;level<levels.length;level++){
      const color=level===1?[.16,.62,.67]:level===2?[.87,.59,.2]:[.86,.3,.18];
      for(const p of levels[level]){const model=mat4.create();mat4.translate(model,model,p);mat4.scale(model,model,[.09,.09,.09]);gardenExtras.push({...objects[controlIndices[0]],model,color});}
      for(let i=0;i<levels[level].length-1;i++)gardenExtras.push({...objects[controlLines[0]],model:segment(levels[level][i],levels[level][i+1]),color});
    }
  }
  document.body.dataset.curveT=t.toFixed(2);
}

load().catch(failure);
