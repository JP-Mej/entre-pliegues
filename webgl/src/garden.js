import {mat4,quat,vec3} from 'gl-matrix';

// Traducción directa de garden_math.py: curva cúbica y niveles de de Casteljau.
export function curvePoints(lift=4.3,spread=5){return[[-5,1.5,-2.8],[-spread,lift,-5.3],[spread,lift,1],[5,1.5,-2.8]];}
export function casteljauLevels(points,t){
  const levels=[points.map(p=>[...p])];
  while(levels.at(-1).length>1){const previous=levels.at(-1);levels.push(previous.slice(1).map((p,i)=>p.map((x,k)=>(1-t)*previous[i][k]+t*x)));}
  return levels;
}
export function tube(points){
  const vertices=[],indices=[],rings=96,sides=6;
  for(let i=0;i<=rings;i++){
    const t=i/rings,p=casteljauLevels(points,t).at(-1)[0];
    const q=casteljauLevels(points,Math.min(1,t+.001)).at(-1)[0];
    const before=casteljauLevels(points,Math.max(0,t-.001)).at(-1)[0];
    const tangent=vec3.normalize(vec3.create(),vec3.subtract(vec3.create(),q,before));
    const right=vec3.normalize(vec3.create(),vec3.cross(vec3.create(),tangent,[0,1,0]));
    const up=vec3.cross(vec3.create(),right,tangent);
    for(let j=0;j<sides;j++){
      const a=j/sides*Math.PI*2,n=right.map((v,k)=>v*Math.cos(a)+up[k]*Math.sin(a));
      vertices.push(p[0]+n[0]*.025,p[1]+n[1]*.025,p[2]+n[2]*.025,...n,t,j/sides);
      if(i<rings){const v=i*sides+j,w=i*sides+(j+1)%sides;indices.push(v,w,v+sides,w,w+sides,v+sides);}
    }
  }
  return{vertices:new Float32Array(vertices),indices:new Uint32Array(indices)};
}
export function segment(a,b,width=.035){
  const direction=vec3.subtract(vec3.create(),b,a),length=vec3.length(direction);
  const rotation=quat.rotationTo(quat.create(),[0,1,0],vec3.normalize(direction,direction));
  return mat4.fromRotationTranslationScale(mat4.create(),rotation,vec3.scale(vec3.create(),vec3.add(vec3.create(),a,b),.5),[width,length,width]);
}
