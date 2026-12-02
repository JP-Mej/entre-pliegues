import './style.css';
import {mat4,quat,vec3} from 'gl-matrix';
import {Renderer} from './renderer.js';
import {curvePoints,casteljauLevels,tube,segment} from './garden.js';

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

function notice(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,3500);}
function failure(error){
  console.error(error);$('loading').hidden=false;$('loading-message').textContent=String(error.message||error);
  $('progress').hidden=true;$('retry').hidden=false;document.body.dataset.error=String(error.message||error);
}
$('retry').onclick=()=>location.reload();

async function load(){
  const manifest=await fetch('/data/mundo.json');if(!manifest.ok)throw new Error('No se pudo cargar el mapa del mundo.');
  data=await manifest.json();
  const response=await fetch('/data/mundo.pack');if(!response.ok)throw new Error('No se pudo cargar la geometría.');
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
  if(innerWidth<850){$('inspector').classList.add('hidden');$('menu-toggle').setAttribute('aria-expanded','false');}
  $('api-name').textContent=`WebGL 2 · MSAA ${renderer.getInfo().msaa}×`;
  requestAnimationFrame(frame);
}

function resetCamera(){
  camera.mode='orbit';$('camera-mode').value='orbit';
  const target=key==='village'?[7,1,0]:key==='castle'?[0,4,-2]:key==='garden'?[0,2.8,-2.4]:key==='museum'?[0,2,-1.5]:[0,2.7,-1.5];
  const eye=key==='village'?[49,52,57]:key==='castle'?[20,19,30]:key==='garden'?[0,3.65,7.25]:[0,3.7,7.3];
  camera.target=vec3.fromValues(...target);
  const offset=vec3.subtract(vec3.create(),eye,target);camera.distance=vec3.length(offset);
  camera.pitch=Math.asin(offset[1]/camera.distance);camera.yaw=Math.atan2(offset[0],offset[2]);
}

function setNumber(name,value){options[name]=value;$(name).value=String(value);$(name+'-value').textContent=value.toFixed(2);}

function changeScene(next){
  key=next;scene=data.scenes[key];
  // Copias independientes: los datos Python exportados se conservan intactos.
  objects=scene.objects.map(o=>({...o,model:new Float32Array(o.model)}));solidObjects=[];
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
  setNumber('ambient',scene.ambient);setNumber('pointPower',scene.lights.point_power);setNumber('lampPower',scene.lights.spot_power);
  resetCamera();elapsed=0;gardenBase=[];butterflyBase=[];gardenObject=null;
  if(key==='garden')prepareGarden();
  if(key==='lights')scheduleSolid();
  document.body.dataset.scene=key;nearest=null;$('interact').hidden=true;
  const url=new URL(location.href);url.searchParams.set('scene',key);history.replaceState(null,'',url);
}

function updateCamera(dt){
  const forward=[-Math.sin(camera.yaw),0,-Math.cos(camera.yaw)],right=[Math.cos(camera.yaw),0,-Math.sin(camera.yaw)];
  let dx=0,dz=0;
  if(keys.has('w')||keys.has('arrowup')){dx+=forward[0];dz+=forward[2];}
  if(keys.has('s')||keys.has('arrowdown')){dx-=forward[0];dz-=forward[2];}
  if(keys.has('a')||keys.has('arrowleft')){dx-=right[0];dz-=right[2];}
  if(keys.has('d')||keys.has('arrowright')){dx+=right[0];dz+=right[2];}
  const length=Math.hypot(dx,dz);
  if(length){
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
  return{walkable:!!new Uint8Array(binary,n.walkable.offset,n.walkable.count)[offset],height:new Float32Array(binary,n.height.offset,n.height.count)[offset]};
}

function animate(dt){
  if(!paused)elapsed+=dt;
  const phase=elapsed%4/2,t=(phase<=1?phase:2-phase)*4,index=Math.min(3,Math.floor(t)),alpha=t-index;
  for(const [object,poses] of animationCache){
    const a=poses[index],b=poses[index+1];
    mat4.fromRotationTranslationScale(objects[object].model,
      quat.slerp(quat.create(),a.rotation,b.rotation,alpha),vec3.lerp(vec3.create(),a.position,b.position,alpha),vec3.lerp(vec3.create(),a.scale,b.scale,alpha));
  }
  // El personaje acompaña al visitante al caminar, conservando sus piezas originales.
  if(camera.mode==='walk')for(let i=0;i<objects.length;i++){
    if(objects[i].character){const original=scene.objects[i];objects[i].model[12]=original.model[12]+camera.target[0];objects[i].model[14]=original.model[14]+camera.target[2]-4;}
  }
  if(!paused)for(const animation of geometryAnimations){
    const a=animation.samples[index],b=animation.samples[index+1];
    for(let i=0;i<a.length;i++)animation.vertices[i]=a[i]+(b[i]-a[i])*alpha;
    renderer.updateMesh(animation.mesh,animation.vertices);
  }
  if(key==='garden')updateGarden(paused?0:dt);
}

function interaction(){
  if(camera.mode!=='walk'){$('interact').hidden=true;return;}
  nearest=null;
  if(key==='village'){
    for(const destination of data.destinations)if(Math.hypot(camera.target[0]-destination.position[0],camera.target[2]-destination.position[1])<3){nearest=destination;break;}
  }else if(Math.hypot(camera.target[0],camera.target[2]-6)<3)nearest={scene:'village',title:'Volver al pueblo'};
  $('interact').hidden=!nearest;if(nearest)$('interact').textContent=(nearest.scene==='village'?'Volver al pueblo':'Entrar: '+nearest.title)+' · E';
}

function frame(time){
  try{
    if(document.hidden){lastTime=time;requestAnimationFrame(frame);return;}
    const dt=Math.min(.05,lastTime?(time-lastTime)/1000:0);lastTime=time;
    animate(dt);updateCamera(dt);interaction();
    let drawObjects=key==='lights'&&solidObjects.length?[...objects.filter(o=>o.name!==''),...solidObjects]:objects;
    if(key==='garden')drawObjects=[...drawObjects.filter((o,i)=>$('curveGuides').checked||i<51||i>57),...gardenExtras];
    const stats=renderer.render(scene,drawObjects,camera,options);
    frames++;
    if(time-fpsStart>=800){
      const fps=Math.round(frames*1000/(time-fpsStart));$('fps').textContent=`${fps} FPS · ${Math.round((stats?.triangles||0)/1000)} mil triángulos`;
      document.body.dataset.fps=String(fps);document.body.dataset.draws=String(stats?.draws||0);document.body.dataset.mirrors=String(stats?.mirrors||0);
      frames=0;fpsStart=time;
      const error=renderer.gl.getError();if(error!==renderer.gl.NO_ERROR)throw new Error('Error WebGL: '+error);
    }
    requestAnimationFrame(frame);
  }catch(error){failure(error);}
}

function togglePanel(open){$('inspector').classList.toggle('hidden',!open);$('menu-toggle').setAttribute('aria-expanded',String(open));}
$('menu-toggle').onclick=()=>togglePanel($('inspector').classList.contains('hidden'));
$('close-panel').onclick=()=>togglePanel(false);
document.querySelectorAll('[data-scene]').forEach(button=>button.onclick=()=>{if(data)changeScene(button.dataset.scene);});
for(const name of ['flat','wire','normals','lighting','textures','bump','environment','shadows','soft','mirrors','ao','dof'])$(name).onchange=event=>{options[name]=event.target.checked;};
for(const name of ['shading','debug'])$(name).onchange=event=>{options[name]=Number(event.target.value);document.body.dataset[name]=event.target.value;};
for(const name of ['ambient','pointPower','lampPower','exposure','roughness'])$(name).oninput=event=>{
  const value=Number(event.target.value);options[name]=name==='roughness'&&value<0?-1:value;
  $(name+'-value').textContent=options[name]<0?'Auto':value.toFixed(2);
};
$('quality').onchange=event=>{renderer?.setQuality(event.target.value);try{localStorage.setItem('entre-pliegues-quality',event.target.value);}catch{}$('api-name').textContent=`WebGL 2 · MSAA ${renderer?.getInfo().msaa}×`;};
$('camera-mode').onchange=event=>{
  camera.mode=event.target.value;
  if(camera.mode==='walk'){camera.target=vec3.fromValues(...(key==='village'?[-8,1.73,6.9]:[0,1.73,4]));camera.yaw=0;camera.pitch=0;}
};
$('projection').onchange=event=>camera.orthographic=event.target.value==='orthographic';
$('reset-camera').onclick=resetCamera;
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'Continuar':'Pausar';$('pause').setAttribute('aria-pressed',String(paused));};
$('capture').onclick=()=>{
  renderer.render(scene,objects,camera,options);
  canvas.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`entre-pliegues-${key}.png`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);notice('Captura guardada.');});
};
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{notice('La pantalla completa no está disponible.');}};
$('interact').onclick=()=>{if(nearest)changeScene(nearest.scene);};
addEventListener('keydown',event=>{
  if(['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName))return;
  const key=event.key.toLowerCase();keys.add(key);
  if(key.startsWith('arrow')||key===' ')event.preventDefault();
  if(key==='e'&&nearest)changeScene(nearest.scene);
  if(key==='escape')togglePanel(false);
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

// Taller CSG: mismo núcleo Manifold que el proyecto Python, compilado a WASM.
function scheduleSolid(){clearTimeout(solidTimer);solidTimer=setTimeout(updateSolid,100);}
function updateSolid(){
  if(!renderer||key!=='lights')return;
  if(!worker){worker=new Worker(new URL('./csg.worker.js',import.meta.url),{type:'module'});worker.onmessage=event=>{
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
  };worker.onerror=event=>{$('solid-status').textContent='No se pudo iniciar el taller CSG.';console.error(event);};}
  $('solid-status').textContent='Calculando la frontera del sólido…';
  worker.postMessage({id:++workerId,a:Number($('solidA').value),b:Number($('solidB').value),operation:Number($('solidOperation').value),x:Number($('solidX').value),y:Number($('solidY').value),z:Number($('solidZ').value),scale:Number($('solidScale').value),angle:Number($('solidAngle').value)});
}
for(const name of ['solidA','solidB','solidOperation','solidX','solidY','solidZ','solidScale','solidAngle'])$(name).addEventListener('input',scheduleSolid);
$('solid-reset').onclick=()=>{for(const [id,value] of Object.entries({solidA:0,solidB:1,solidOperation:2,solidX:.65,solidY:.15,solidZ:.55,solidScale:1,solidAngle:0}))$(id).value=value;scheduleSolid();};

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
