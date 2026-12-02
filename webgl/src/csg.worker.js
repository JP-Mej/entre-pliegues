import Module from 'manifold-3d';
import wasmUrl from 'manifold-3d/manifold.wasm?url';

const ready=Module({locateFile:path=>path.endsWith('.wasm')?wasmUrl:path}).then(module=>{module.setup();return module;});

function surface(solid){
  const mesh=solid.getMesh(),positions=mesh.vertProperties,triangles=mesh.triVerts,n=mesh.numProp;
  const vertices=new Float32Array(triangles.length*8),indices=new Uint32Array(triangles.length);
  for(let i=0;i<triangles.length;i+=3){
    const a=triangles[i]*n,b=triangles[i+1]*n,c=triangles[i+2]*n;
    const u=[positions[b]-positions[a],positions[b+1]-positions[a+1],positions[b+2]-positions[a+2]];
    const v=[positions[c]-positions[a],positions[c+1]-positions[a+1],positions[c+2]-positions[a+2]];
    let normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]],length=Math.hypot(...normal)||1;
    normal=normal.map(x=>x/length);
    for(let j=0;j<3;j++){
      const k=triangles[i+j]*n;
      vertices.set([positions[k],positions[k+1],positions[k+2],...normal,positions[k]*.5,positions[k+2]*.5],(i+j)*8);indices[i+j]=i+j;
    }
  }
  return{vertices,indices};
}

self.onmessage=async event=>{
  const {id,...options}=event.data;
  const allocated=new Set(),keep=solid=>{allocated.add(solid);return solid;};
  try{
    const {Manifold}=await ready;
    const primitive=kind=>kind===0?keep(Manifold.cube([2.24,2.24,2.24],true)):kind===1?keep(Manifold.sphere(1.14,40)):keep(keep(Manifold.cylinder(2.4,.9,.9,40,true)).rotate([90,0,0]));
    const a=keep(primitive(options.a).translate([options.ax||0,options.ay||0,options.az||0])),base=primitive(options.b);
    const scaled=keep(base.scale([options.scale,options.scale,options.scale]));
    const rotated=keep(scaled.rotate([options.angle,0,0]));
    const b=keep(rotated.translate([options.x,options.y,options.z]));
    const result=keep(options.operation===0?a.add(b):options.operation===1?a.intersect(b):options.operation===2?a.subtract(b):b.subtract(a));
    const pieces=[surface(result),surface(a),surface(b)],volume=result.volume();
    self.postMessage({id,pieces,volume},pieces.flatMap(p=>[p.vertices.buffer,p.indices.buffer]));
  }catch(error){self.postMessage({id,error:String(error.message||error)});}
  finally{for(const solid of allocated)solid.delete();}
};
