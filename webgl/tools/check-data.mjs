import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
const root=new URL('../public/data/',import.meta.url);
const data=JSON.parse(await readFile(new URL('mundo.json',root),'utf8'));
const bytes=gunzipSync(await readFile(new URL('mundo.pack',root)));
assert.equal(bytes.length,data.binaryBytes);
const buffer=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
for(const [id,mesh] of data.meshes.entries()){
  const vertices=new Float32Array(buffer,mesh.vertices.offset,mesh.vertices.count);
  const indices=new Uint32Array(buffer,mesh.indices.offset,mesh.indices.count);
  assert(vertices.every(Number.isFinite),'vertices no finitos en '+id);
  assert(indices.every(i=>i<vertices.length/8),'indice invalido en '+id);
}
for(const name of ['village','castle','garden','lights','mirrors','museum']){
  const scene=data.scenes[name];assert(scene.objects.length>0);
  for(const object of scene.objects){assert(data.meshes[object.mesh]);assert.equal(object.model.length,16);}
  console.log(name,scene.objects.length,'objetos',scene.geometryAnimation?.length||0,'animaciones de geometria');
}
assert.equal(data.scenes.mirrors.mirrors.length,3);
console.log('Geometria y recursos validados:',data.meshes.length,'mallas.');
