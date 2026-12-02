import {mat4,mat3,vec3} from 'gl-matrix';
import vertexSource from './shaders/material.vert?raw';
import fragmentSource from './shaders/material.frag?raw';
import softSource from './shaders/soft.glsl?raw';
import postSource from './shaders/post.frag?raw';
import effectsSource from './shaders/effects.frag?raw';

const IDENTITY = mat4.create();
const FULL_VERTEX = `#version 300 es
precision highp float;
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`;
const DEPTH_VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=3) in vec4 row0;layout(location=4) in vec4 row1;
layout(location=5) in vec4 row2;layout(location=6) in vec4 row3;
layout(location=9) in vec2 skin;
uniform mat4 lightVP,view,projection,model;uniform int baked,cameraDepth;uniform float worldOpening,walkPhase,walkAmount;
invariant gl_Position;
void main(){vec4 p=baked>0?model*vec4(position,1):transpose(mat4(row0,row1,row2,row3))*vec4(position,1);if(baked==2)p.y+=walkAmount*(skin.y<.5?.025*abs(sin(walkPhase)):.07*sin(walkPhase)*skin.x);p.y*=worldOpening;gl_Position=cameraDepth==1?projection*view*p:lightVP*p;}`;
const DEPTH_FRAGMENT = `#version 300 es
precision highp float;
void main(){}`;
const MIRROR_VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
uniform mat4 model,view,projection,reflectionVP;
out vec4 reflected;out vec3 world;
void main(){vec4 p=model*vec4(position,1);world=p.xyz;reflected=reflectionVP*p;gl_Position=projection*view*p;}`;
const MIRROR_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D reflectionMap;
uniform vec3 eye,normal;
in vec4 reflected;in vec3 world;out vec4 frag;
void main(){vec2 uv=reflected.xy/reflected.w*.5+.5;float f=pow(1.-abs(dot(normalize(eye-world),normal)),5.);frag=vec4(mix(texture(reflectionMap,uv).rgb,vec3(.8,.88,.95),.08*f),1);}`;
const LINE_VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=3) in vec4 row0;layout(location=4) in vec4 row1;layout(location=5) in vec4 row2;layout(location=6) in vec4 row3;
uniform mat4 view,projection;
void main(){gl_Position=projection*view*transpose(mat4(row0,row1,row2,row3))*vec4(position,1);}`;
const LINE_FRAGMENT = `#version 300 es
precision highp float;out vec4 frag;void main(){frag=vec4(.1,.8,.45,1);}`;

export const PROFILES = {
  alta: {shadow:2048, spot:1024, ratio:1.5, reflection:.75, quality:2, samples:4},
  equilibrada: {shadow:1536, spot:768, ratio:1, reflection:.5, quality:1, samples:2},
  ligera: {shadow:1024, spot:512, ratio:.75, reflection:.375, quality:0, samples:2},
};

export class Renderer {
  constructor(canvas, data, binary) {
    this.canvas=canvas;
    this.gl=canvas.getContext('webgl2',{alpha:false,antialias:false,powerPreference:'high-performance'});
    if(!this.gl)throw new Error('Este navegador no dispone de WebGL 2. Activa la aceleración gráfica o prueba otro navegador.');
    this.data=data;this.binary=binary;this.meshes=new Map();this.targets=[];this.mirrorTargets=[];
    this.profile=PROFILES.equilibrada;this.programs=[];this.draws=0;this.triangles=0;
    const gl=this.gl;
    this.floatColor=!!gl.getExtension('EXT_color_buffer_float');
    const bakedVertex=vertexSource.replace('void main(){','invariant gl_Position;\nvoid main(){').replace('uniform int instanced;', 'uniform int instanced;uniform int baked;uniform float worldOpening,walkPhase,walkAmount;layout(location=9) in vec2 skin;')
      .replace('color=instanced==1?', 'color=(baked>0||instanced==1)?')
      .replace('surface=instanced==1?', 'surface=(baked>0||instanced==1)?')
      .replace('N=mat3(transpose(inverse(M)))*normal;', 'N=baked>0?mat3(model)*normal:mat3(transpose(inverse(M)))*normal;N.y/=max(worldOpening,.015);')
      .replace('vec4 p=M*vec4(position,1);', 'vec4 p=M*vec4(position,1);if(baked==2)p.y+=walkAmount*(skin.y<.5?.025*abs(sin(walkPhase)):.07*sin(walkPhase)*skin.x);p.y*=worldOpening;');
    this.material=this.program(bakedVertex,fragmentSource.replace('// paso2-sombras: aquí soft_shadows.inject() inserta las sombras suaves (PCSS)',softSource));
    this.depth=this.program(DEPTH_VERTEX,DEPTH_FRAGMENT);
    this.post=this.program(FULL_VERTEX,postSource);
    this.effects=this.program(FULL_VERTEX,effectsSource);
    this.mirror=this.program(MIRROR_VERTEX,MIRROR_FRAGMENT);
    this.lines=this.program(LINE_VERTEX,LINE_FRAGMENT);
    this.emptyVao=gl.createVertexArray();
    this.textures=data.textures.map(t=>this.textureArray(t));
    this.environment=this.createEnvironment();
    this.quad=this.createQuad();
    gl.enable(gl.DEPTH_TEST);
    canvas.addEventListener('webglcontextlost',event=>{event.preventDefault();this.lost=true;});
    canvas.addEventListener('webglcontextrestored',()=>location.reload());
  }

  program(vs,fs){
    const gl=this.gl;
    const compile=(type,source)=>{
      const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)){const message=gl.getShaderInfoLog(shader);gl.deleteShader(shader);throw new Error(message);}
      return shader;
    };
    const vertex=compile(gl.VERTEX_SHADER,vs),fragment=compile(gl.FRAGMENT_SHADER,fs);
    const p=gl.createProgram();gl.attachShader(p,vertex);gl.attachShader(p,fragment);gl.linkProgram(p);
    gl.deleteShader(vertex);gl.deleteShader(fragment);
    if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));
    const uniforms=new Map();
    for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){
      const u=gl.getActiveUniform(p,i);uniforms.set(u.name,{location:gl.getUniformLocation(p,u.name),type:u.type});
    }
    const program={p,uniforms};this.programs.push(program);return program;
  }

  uniform(program,name,value){
    const gl=this.gl,u=program.uniforms.get(name);if(!u)return;
    switch(u.type){
      case gl.FLOAT:gl.uniform1f(u.location,value);break;
      case gl.FLOAT_VEC2:gl.uniform2fv(u.location,value);break;
      case gl.FLOAT_VEC3:gl.uniform3fv(u.location,value);break;
      case gl.FLOAT_VEC4:gl.uniform4fv(u.location,value);break;
      case gl.FLOAT_MAT4:gl.uniformMatrix4fv(u.location,false,value);break;
      default:gl.uniform1i(u.location,Number(value));
    }
  }

  textureArray(record){
    const gl=this.gl,t=gl.createTexture(),[layers,h,w]=record.shape;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY,t);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY,0,gl.RGB8,w,h,layers,0,gl.RGB,gl.UNSIGNED_BYTE,new Uint8Array(this.binary,record.offset,record.count));
    gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_WRAP_S,gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_WRAP_T,gl.REPEAT);
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);return t;
  }

  createEnvironment(){
    const gl=this.gl,t=gl.createTexture();gl.bindTexture(gl.TEXTURE_CUBE_MAP,t);
    for(let f=0;f<6;f++){
      const pixels=new Uint8Array(32*32*3);
      for(let y=0;y<32;y++)for(let x=0;x<32;x++){
        const c=f===2?[204,224,240]:f===3?[120,112,91]:[163+y,187+y/2,203];
        pixels.set(c,(y*32+x)*3);
      }
      gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X+f,0,gl.RGB8,32,32,0,gl.RGB,gl.UNSIGNED_BYTE,pixels);
    }
    gl.generateMipmap(gl.TEXTURE_CUBE_MAP);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_CUBE_MAP,gl.TEXTURE_MAG_FILTER,gl.LINEAR);return t;
  }

  mesh(index){
    if(this.meshes.has(index))return this.meshes.get(index);
    const gl=this.gl,record=this.data.meshes[index];
    const vao=gl.createVertexArray();gl.bindVertexArray(vao);
    const vbo=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
    gl.bufferData(gl.ARRAY_BUFFER,record.vertexData||new Float32Array(this.binary,record.vertices.offset,record.vertices.count),gl.STATIC_DRAW);
    for(const [location,n,offset] of [[0,3,0],[1,3,12],[2,2,24]]){
      gl.enableVertexAttribArray(location);gl.vertexAttribPointer(location,n,gl.FLOAT,false,32,offset);
    }
    const ebo=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,record.indexData||new Uint32Array(this.binary,record.indices.offset,record.indices.count),gl.STATIC_DRAW);
    const instance=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,instance);
    for(let i=0;i<6;i++){
      gl.enableVertexAttribArray(i+3);gl.vertexAttribPointer(i+3,4,gl.FLOAT,false,96,i*16);gl.vertexAttribDivisor(i+3,1);
    }
    const mesh={vao,vbo,ebo,instance,count:record.indices.count,record};this.meshes.set(index,mesh);return mesh;
  }

  createQuad(){
    const gl=this.gl,vao=gl.createVertexArray();gl.bindVertexArray(vao);
    const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-.5,-.5,0,.5,-.5,0,-.5,.5,0,.5,.5,0]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);return{vao,buffer};
  }

  target(width,height,depthOnly=false){
    const gl=this.gl,fbo=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);
    const depth=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,depth);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.DEPTH_COMPONENT24,width,height,0,gl.DEPTH_COMPONENT,gl.UNSIGNED_INT,null);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,depth,0);
    let color=null;
    if(depthOnly){gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);}
    else{
      color=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,color);
      gl.texImage2D(gl.TEXTURE_2D,0,this.floatColor?gl.RGBA16F:gl.RGBA8,width,height,0,gl.RGBA,this.floatColor?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,color,0);
    }
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error('No se pudo crear el framebuffer de renderizado.');
    return{fbo,color,depth,width,height};
  }

  freeTarget(target){
    if(!target)return;const gl=this.gl;gl.deleteFramebuffer(target.fbo);gl.deleteTexture(target.depth);if(target.color)gl.deleteTexture(target.color);
    if(target.colorBuffer)gl.deleteRenderbuffer(target.colorBuffer);if(target.depthBuffer)gl.deleteRenderbuffer(target.depthBuffer);
    if(target.cachedStatic)this.freeTarget(target.cachedStatic);
  }

  multisample(width,height){
    const gl=this.gl,target={fbo:gl.createFramebuffer()};gl.bindFramebuffer(gl.FRAMEBUFFER,target.fbo);
    const internal=this.floatColor?gl.RGBA16F:gl.RGBA8;
    const available=gl.getInternalformatParameter(gl.RENDERBUFFER,internal,gl.SAMPLES);
    const samples=Math.max(...[...available].filter(x=>x>0&&x<=this.profile.samples));
    target.samples=Number.isFinite(samples)?samples:1;
    for(const [key,format,attachment] of [['colorBuffer',internal,gl.COLOR_ATTACHMENT0],['depthBuffer',gl.DEPTH_COMPONENT24,gl.DEPTH_ATTACHMENT]]){
      target[key]=gl.createRenderbuffer();gl.bindRenderbuffer(gl.RENDERBUFFER,target[key]);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER,target.samples,format,width,height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER,attachment,gl.RENDERBUFFER,target[key]);
    }
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw new Error('MSAA no disponible con esta configuración.');
    return target;
  }

  setQuality(name){
    this.profile=PROFILES[name];
    this.freeTarget(this.sun);this.freeTarget(this.spot);this.sun=this.spot=null;
    this.resize(true);
  }

  resize(force=false){
    const ratio=Math.min(devicePixelRatio||1,this.profile.ratio)*(this.adaptiveScale||1);
    const w=Math.max(1,Math.round(this.canvas.clientWidth*ratio)),h=Math.max(1,Math.round(this.canvas.clientHeight*ratio));
    if(!force&&w===this.canvas.width&&h===this.canvas.height)return;
    this.canvas.width=w;this.canvas.height=h;
    this.freeTarget(this.sceneTarget);this.freeTarget(this.msaa);
    this.sceneTarget=this.target(w,h);this.msaa=this.multisample(w,h);
    this.freeTarget(this.effectTarget);this.effectTarget=this.target(Math.max(1,Math.ceil(w/2)),Math.max(1,Math.ceil(h/2)));
    for(const target of this.mirrorTargets)this.freeTarget(target);this.mirrorTargets=[];
  }

  texture(unit,target,texture){const gl=this.gl;gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(target,texture);}

  groups(objects,casts=false){
    const grouped=new Map();
    for(const object of objects){
      if(casts&&!object.cast)continue;
      let list=grouped.get(object.mesh);if(!list){list=[];grouped.set(object.mesh,list);}list.push(object);
    }
    return grouped;
  }

  drawGroups(groups,mode='color',wire=false){
    const gl=this.gl;
    for(const [index,objects] of groups){
      const mesh=this.mesh(index),array=new Float32Array(objects.length*24);
      for(let i=0;i<objects.length;i++){
        const object=objects[i],base=i*24,m=object.model;
        for(let row=0;row<4;row++)for(let col=0;col<4;col++)array[base+row*4+col]=m[col*4+row];
        array.set([...object.color,0,object.metal,object.rough,object.emit,object.material+(object.edge||0)+(object.lab?64:0)],base+16);
      }
      gl.bindVertexArray(mesh.vao);gl.bindBuffer(gl.ARRAY_BUFFER,mesh.instance);gl.bufferData(gl.ARRAY_BUFFER,array,gl.STREAM_DRAW);
      if(wire){
        if(!mesh.wire){
          const indices=mesh.record.indexData||new Uint32Array(this.binary,mesh.record.indices.offset,mesh.count),lines=new Uint32Array(mesh.count*2);
          for(let i=0;i<indices.length;i+=3)lines.set([indices[i],indices[i+1],indices[i+1],indices[i+2],indices[i+2],indices[i]],i*2);
          mesh.wire=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.wire);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,lines,gl.STATIC_DRAW);
        }else gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.wire);
        gl.drawElementsInstanced(gl.LINES,mesh.count*2,gl.UNSIGNED_INT,0,objects.length);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.ebo);
      }else gl.drawElementsInstanced(gl.TRIANGLES,mesh.count,gl.UNSIGNED_INT,0,objects.length);
      this.draws++;if(mode==='color')this.triangles+=mesh.count/3*objects.length;
    }
  }

  prepareStatic(scene){
    if(this.staticScene===scene)return;
    const gl=this.gl;
    if(this.bakedMesh){for(const key of ['vbo','ebo','castBuffer','wire'])if(this.bakedMesh[key])gl.deleteBuffer(this.bakedMesh[key]);gl.deleteVertexArray(this.bakedMesh.vao);}
    this.staticScene=scene;this.staticObjects=new Set(scene.objects.filter(o=>o.staticBake));
    let vertexCount=0,indexCount=0,castCount=0;
    for(const object of this.staticObjects){const record=this.data.meshes[object.mesh];vertexCount+=record.vertices.count/8;indexCount+=record.indices.count;if(object.cast)castCount+=record.indices.count;}
    const vertices=new Float32Array(vertexCount*16),indices=new Uint32Array(indexCount),casts=new Uint32Array(castCount);
    let vertexOffset=0,indexOffset=0,castOffset=0;
    const position=vec3.create(),normal=vec3.create();
    for(const object of this.staticObjects){
      const record=this.data.meshes[object.mesh],source=new Float32Array(this.binary,record.vertices.offset,record.vertices.count),ix=new Uint32Array(this.binary,record.indices.offset,record.indices.count);
      const normalMatrix=mat3.normalFromMat4(mat3.create(),object.model);
      for(let i=0;i<source.length/8;i++){
        vec3.transformMat4(position,source.subarray(i*8,i*8+3),object.model);
        vec3.transformMat3(normal,source.subarray(i*8+3,i*8+6),normalMatrix);vec3.normalize(normal,normal);
        vertices.set([...position,...normal,source[i*8+6],source[i*8+7],...object.color,0,object.metal,object.rough,object.emit,object.material+(object.edge||0)+(object.lab?64:0)],(vertexOffset+i)*16);
      }
      for(let i=0;i<ix.length;i++)indices[indexOffset+i]=ix[i]+vertexOffset;
      if(object.cast){for(let i=0;i<ix.length;i++)casts[castOffset+i]=ix[i]+vertexOffset;castOffset+=ix.length;}
      vertexOffset+=source.length/8;indexOffset+=ix.length;
    }
    const vao=gl.createVertexArray();gl.bindVertexArray(vao);
    const vbo=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,vbo);gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
    for(const [location,size,offset] of [[0,3,0],[1,3,12],[2,2,24],[7,4,32],[8,4,48]]){gl.enableVertexAttribArray(location);gl.vertexAttribPointer(location,size,gl.FLOAT,false,64,offset);}
    const ebo=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ebo);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
    const castBuffer=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,castBuffer);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,casts,gl.STATIC_DRAW);
    this.bakedMesh={vao,vbo,ebo,castBuffer,count:indexCount,castCount,indices};
  }

  drawStatic(program,shadow=false,wire=false,allDepth=false){
    const gl=this.gl,mesh=this.bakedMesh;if(!mesh?.count)return;
    this.uniform(program,'baked',1);this.uniform(program,'instanced',0);this.uniform(program,'model',IDENTITY);
    gl.bindVertexArray(mesh.vao);
    let count=shadow&&!allDepth?mesh.castCount:mesh.count,mode=gl.TRIANGLES;
    if(wire&&!shadow){
      if(!mesh.wire){const lines=new Uint32Array(mesh.count*2);for(let i=0;i<mesh.count;i+=3)lines.set([mesh.indices[i],mesh.indices[i+1],mesh.indices[i+1],mesh.indices[i+2],mesh.indices[i+2],mesh.indices[i]],i*2);mesh.wire=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.wire);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,lines,gl.STATIC_DRAW);}
      else gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.wire);
      count*=2;mode=gl.LINES;
    }else gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,shadow&&!allDepth?mesh.castBuffer:mesh.ebo);
    gl.drawElements(mode,count,gl.UNSIGNED_INT,0);this.draws++;if(!shadow)this.triangles+=mesh.count/3;
    this.uniform(program,'baked',0);this.uniform(program,'instanced',1);
  }

  prepareCharacter(scene){
    if(this.characterScene===scene)return;
    const gl=this.gl;
    if(this.characterMesh){gl.deleteVertexArray(this.characterMesh.vao);for(const key of ['vbo','ebo','wire'])if(this.characterMesh[key])gl.deleteBuffer(this.characterMesh[key]);}
    this.characterScene=scene;
    const parts=scene.objects.filter(o=>o.character);let nv=0,ni=0;
    for(const part of parts){const r=this.data.meshes[part.mesh];nv+=r.vertices.count/8;ni+=r.indices.count;}
    const vertices=new Float32Array(nv*18),indices=new Uint32Array(ni),p=vec3.create(),n=vec3.create();
    let vo=0,io=0;
    for(const part of parts){
      const r=this.data.meshes[part.mesh],source=new Float32Array(this.binary,r.vertices.offset,r.vertices.count),ix=new Uint32Array(this.binary,r.indices.offset,r.indices.count),normalMatrix=mat3.normalFromMat4(mat3.create(),part.model);
      const side=part.model[12]>(scene.actorOrigin?.[0]||0)?1:-1,limb=/leg|shoe|arm|hand/.test(part.name)?1:0;
      for(let i=0;i<source.length/8;i++){
        vec3.transformMat4(p,source.subarray(i*8,i*8+3),part.model);vec3.transformMat3(n,source.subarray(i*8+3,i*8+6),normalMatrix);vec3.normalize(n,n);
        vertices.set([...p,...n,source[i*8+6],source[i*8+7],...part.color,0,part.metal,part.rough,part.emit,part.material+(part.edge||0)+(part.lab?64:0),side,limb],(vo+i)*18);
      }
      for(let i=0;i<ix.length;i++)indices[io+i]=ix[i]+vo;vo+=source.length/8;io+=ix.length;
    }
    const vao=gl.createVertexArray();gl.bindVertexArray(vao);const vbo=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,vbo);gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
    for(const [location,size,offset] of [[0,3,0],[1,3,12],[2,2,24],[7,4,32],[8,4,48],[9,2,64]]){gl.enableVertexAttribArray(location);gl.vertexAttribPointer(location,size,gl.FLOAT,false,72,offset);}
    const ebo=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ebo);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
    this.characterMesh={vao,vbo,ebo,count:ni,indices};
  }

  drawCharacter(program,shadow=false,wire=false){
    const gl=this.gl,mesh=this.characterMesh;if(!mesh?.count||this.hideCharacter)return;
    this.uniform(program,'baked',2);this.uniform(program,'instanced',0);this.uniform(program,'model',this.actorRoot||IDENTITY);
    this.uniform(program,'walkPhase',this.walkPhase||0);this.uniform(program,'walkAmount',this.walkAmount||0);
    gl.bindVertexArray(mesh.vao);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.ebo);
    let count=mesh.count;
    if(wire&&!shadow){
      if(!mesh.wire){const lines=new Uint32Array(count*2);for(let i=0;i<count;i+=3)lines.set([mesh.indices[i],mesh.indices[i+1],mesh.indices[i+1],mesh.indices[i+2],mesh.indices[i+2],mesh.indices[i]],i*2);mesh.wire=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.wire);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,lines,gl.STATIC_DRAW);}else gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.wire);
      count*=2;
    }
    gl.drawElements(wire&&!shadow?gl.LINES:gl.TRIANGLES,count,gl.UNSIGNED_INT,0);this.draws++;if(!shadow)this.triangles+=mesh.count/3;
    this.uniform(program,'baked',0);this.uniform(program,'instanced',1);this.uniform(program,'model',IDENTITY);
  }

  shadowPass(target,matrix,objects){
    const gl=this.gl;gl.viewport(0,0,target.width,target.height);
    gl.useProgram(this.depth.p);this.uniform(this.depth,'cameraDepth',0);this.uniform(this.depth,'lightVP',matrix);this.uniform(this.depth,'worldOpening',this.opening??1);
    gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(2,4);
    if(target.staticScene!==this.staticScene||target.fold!==(this.opening??1)){
      if(!target.cachedStatic)target.cachedStatic=this.target(target.width,target.height,true);
      gl.bindFramebuffer(gl.FRAMEBUFFER,target.cachedStatic.fbo);gl.clear(gl.DEPTH_BUFFER_BIT);this.drawStatic(this.depth,true);
      target.staticScene=this.staticScene;target.fold=this.opening??1;
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER,target.cachedStatic.fbo);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,target.fbo);
    gl.blitFramebuffer(0,0,target.width,target.height,0,0,target.width,target.height,gl.DEPTH_BUFFER_BIT,gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER,target.fbo);
    this.drawCharacter(this.depth,true);this.drawGroups(this.groups(objects.filter(o=>!o.character&&!o.staticBake),true),'shadow');gl.disable(gl.POLYGON_OFFSET_FILL);
  }

  colorPass(scene,objects,view,projection,eye,target,options,clip=null){
    const gl=this.gl,p=this.material,l=scene.lights;
    gl.bindFramebuffer(gl.FRAMEBUFFER,target.fbo);gl.viewport(0,0,target.width,target.height);
    gl.clearColor(...scene.sky,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    // Resolver visibilidad antes de ejecutar el material costoso. La malla,
    // las luces y los cinco modelos conservan exactamente el mismo cálculo.
    if(!clip&&!options.wire){
      gl.useProgram(this.depth.p);this.uniform(this.depth,'cameraDepth',1);
      this.uniform(this.depth,'view',view);this.uniform(this.depth,'projection',projection);this.uniform(this.depth,'worldOpening',this.opening??1);
      gl.colorMask(false,false,false,false);this.drawStatic(this.depth,true,false,true);this.drawCharacter(this.depth,true);
      this.drawGroups(this.groups(objects.filter(o=>!o.character&&!o.staticBake)),'depth');
      gl.colorMask(true,true,true,true);
      gl.depthFunc(gl.LEQUAL);
    }
    gl.useProgram(p.p);
    const uniforms={view,projection,eye,model:IDENTITY,lightVP:l.light_vp,spotVP:l.spot_vp,
      lightDir:l.direction,sunColor:scene.sunColor,sunPower:scene.sunPower,ambient:options.ambient,
      point0:l.points[0],point1:l.points[1],point2:l.points[2],pointPower:options.pointPower,
      spotPosition:l.spot,spotTarget:l.spot_target,spotColor:[1,.83,.6],spotPower:options.lampPower,
      exposure:options.exposure,roughOverride:options.roughness,extraRange:l.extra_range,
      lighting:options.lighting?1:0,shadows:options.shadows?1:0,softShadows:options.soft?1:0,
      flatMode:options.flat?1:0,modelMode:options.shading,debugMode:options.debug,
      useTextures:options.textures?1:0,useNormals:options.bump?1:0,useEnvironment:options.environment?1:0,
      hdrOutput:1,specularAA:1,paperEdges:1,instanced:1,worldOpening:this.opening??1,clipEnabled:clip?1:0,
      clipPlane:clip||[0,0,0,1],shadowQuality:this.profile.quality,
      shadowMap:0,spotShadow:1,colorMaps:2,normalMaps:3,roughMaps:4,environmentMap:5};
    for(let i=0;i<4;i++)uniforms['extraLight'+i]=l.extra[i];
    for(const [name,value] of Object.entries(uniforms))this.uniform(p,name,value);
    this.texture(0,gl.TEXTURE_2D,this.sun.depth);this.texture(1,gl.TEXTURE_2D,this.spot.depth);
    for(let i=0;i<3;i++)this.texture(i+2,gl.TEXTURE_2D_ARRAY,this.textures[i]);
    this.texture(5,gl.TEXTURE_CUBE_MAP,this.environment);
    this.drawStatic(p,false,options.wire);this.drawCharacter(p,false,options.wire);this.drawGroups(this.groups(objects.filter(o=>!o.character&&!o.staticBake)),'color',options.wire);
    gl.depthFunc(gl.LESS);
  }

  reflectionMatrix(center,normal){
    const [x,y,z]=normal,d=-vec3.dot(center,normal);
    return new Float32Array([1-2*x*x,-2*y*x,-2*z*x,0,-2*x*y,1-2*y*y,-2*z*y,0,-2*x*z,-2*y*z,1-2*z*z,0,-2*x*d,-2*y*d,-2*z*d,1]);
  }

  render(scene,objects,camera,options){
    if(this.lost)return;
    const gl=this.gl;this.opening=options.opening??1;this.actorRoot=options.actorRoot;this.walkPhase=options.walkPhase;this.walkAmount=options.walkAmount;this.hideCharacter=options.hideCharacter;
    this.resize();this.prepareStatic(scene);this.prepareCharacter(scene);this.draws=0;this.triangles=0;
    if(!this.sun)this.sun=this.target(this.profile.shadow,this.profile.shadow,true);
    if(!this.spot)this.spot=this.target(this.profile.spot,this.profile.spot,true);
    gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);
    if(options.shadows){
      // Una cámara que se mueve no cambia la profundidad vista por las luces.
      // Invalidar al cambiar geometría, transformaciones, escena o resolución.
      const signature=objects.filter(o=>o.cast&&!o.staticBake&&!o.character).map(o=>o.mesh+':'+Array.from(o.model).join(',')).join('|')+':'+(options.lampPower>0)+':'+(this.geometryRevision||0)+':'+this.opening+':'+(this.actorRoot?Array.from(this.actorRoot).join(','):'')+':'+(this.walkAmount?this.walkPhase:0);
      if(this.shadowScene!==scene||this.shadowSignature!==signature||this.shadowTexture!==this.sun){
        if(scene.sunPower>0)this.shadowPass(this.sun,scene.lights.light_vp,objects);
        if(options.lampPower>0)this.shadowPass(this.spot,scene.lights.spot_vp,objects);
        this.shadowScene=scene;this.shadowSignature=signature;this.shadowTexture=this.sun;
      }
    }
    const projections=[];
    if(options.mirrors){
      for(let i=0;i<scene.mirrors.length;i++){
        const mirror=scene.mirrors[i],r=this.reflectionMatrix(mirror.center,mirror.normal);
        const view=mat4.multiply(mat4.create(),camera.view,r),eye=vec3.transformMat4(vec3.create(),camera.eye,r);
        const target=this.mirrorTargets[i]||(this.mirrorTargets[i]=this.target(Math.max(128,Math.round(this.canvas.width*this.profile.reflection)),Math.max(128,Math.round(this.canvas.height*this.profile.reflection))));
        const clip=[...mirror.normal,-vec3.dot(mirror.center,mirror.normal)+.01];
        this.colorPass(scene,objects,view,camera.projection,eye,target,options,clip);
        projections.push(mat4.multiply(mat4.create(),camera.projection,view));
      }
    }
    this.colorPass(scene,objects,camera.view,camera.projection,camera.eye,
      {fbo:this.msaa.fbo,width:this.canvas.width,height:this.canvas.height},options);
    if(options.mirrors){
      gl.useProgram(this.mirror.p);
      for(let i=0;i<scene.mirrors.length;i++){
        const mirror=scene.mirrors[i],m=mat4.create();mat4.translate(m,m,mirror.center);
        if(Math.abs(mirror.normal[0])>.5)mat4.rotateY(m,m,Math.sign(mirror.normal[0])*Math.PI/2);
        mat4.scale(m,m,[...mirror.size,1]);
        for(const [name,value] of Object.entries({model:m,view:camera.view,projection:camera.projection,reflectionVP:projections[i],eye:camera.eye,normal:mirror.normal,reflectionMap:0}))this.uniform(this.mirror,name,value);
        this.texture(0,gl.TEXTURE_2D,this.mirrorTargets[i].color);gl.bindVertexArray(this.quad.vao);
        gl.disable(gl.CULL_FACE);gl.depthFunc(gl.LEQUAL);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);gl.depthFunc(gl.LESS);
      }
    }
    if(options.normals)this.drawNormals(objects,camera);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER,this.msaa.fbo);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,this.sceneTarget.fbo);
    gl.blitFramebuffer(0,0,this.canvas.width,this.canvas.height,0,0,this.canvas.width,this.canvas.height,gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT,gl.NEAREST);
    if(options.debug===0&&(options.ao||options.dof)){
      gl.bindFramebuffer(gl.FRAMEBUFFER,this.effectTarget.fbo);gl.viewport(0,0,this.effectTarget.width,this.effectTarget.height);gl.disable(gl.DEPTH_TEST);
      gl.useProgram(this.effects.p);
      for(const [name,value] of Object.entries({sceneColor:0,sceneDepth:1,screenSize:[this.canvas.width,this.canvas.height],effectSize:[this.effectTarget.width,this.effectTarget.height],nearPlane:.1,farPlane:220,focusDistance:camera.distance,aoEnabled:options.ao?1:0,dofEnabled:options.dof?1:0,quality:this.profile.quality}))this.uniform(this.effects,name,value);
      this.texture(0,gl.TEXTURE_2D,this.sceneTarget.color);this.texture(1,gl.TEXTURE_2D,this.sceneTarget.depth);
      gl.bindVertexArray(this.emptyVao);gl.drawArrays(gl.TRIANGLES,0,3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,this.canvas.width,this.canvas.height);gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.post.p);
    for(const [name,value] of Object.entries({sceneColor:0,sceneDepth:1,effectsMap:2,screenSize:[this.canvas.width,this.canvas.height],nearPlane:.1,farPlane:220,focusDistance:camera.distance,aoEnabled:options.ao?1:0,dofEnabled:options.dof?1:0,postEnabled:options.debug===0?1:0,quality:this.profile.quality}))this.uniform(this.post,name,value);
    this.texture(0,gl.TEXTURE_2D,this.sceneTarget.color);this.texture(1,gl.TEXTURE_2D,this.sceneTarget.depth);
    this.texture(2,gl.TEXTURE_2D,this.effectTarget.color);
    gl.bindVertexArray(this.emptyVao);gl.drawArrays(gl.TRIANGLES,0,3);
    return {draws:this.draws,triangles:this.triangles,mirrors:projections.length};
  }

  drawNormals(objects,camera){
    const gl=this.gl;gl.useProgram(this.lines.p);this.uniform(this.lines,'view',camera.view);this.uniform(this.lines,'projection',camera.projection);
    for(const [index,list] of this.groups(objects)){
      const mesh=this.mesh(index);
      const instances=new Float32Array(list.length*24);
      list.forEach((object,i)=>{for(let row=0;row<4;row++)for(let col=0;col<4;col++)instances[i*24+row*4+col]=object.model[col*4+row];});
      gl.bindBuffer(gl.ARRAY_BUFFER,mesh.instance);gl.bufferData(gl.ARRAY_BUFFER,instances,gl.STREAM_DRAW);
      if(!mesh.normalVao){
        const data=mesh.record.vertexData||new Float32Array(this.binary,mesh.record.vertices.offset,mesh.record.vertices.count),points=[];
        const step=Math.max(1,Math.floor(data.length/8/120));
        for(let i=0;i<data.length;i+=step*8)points.push(data[i],data[i+1],data[i+2],data[i]+data[i+3]*.18,data[i+1]+data[i+4]*.18,data[i+2]+data[i+5]*.18);
        mesh.normalCount=points.length/3;mesh.normalVao=gl.createVertexArray();gl.bindVertexArray(mesh.normalVao);
        mesh.normalBuffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,mesh.normalBuffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(points),gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);
        gl.bindBuffer(gl.ARRAY_BUFFER,mesh.instance);
        for(let i=0;i<4;i++){gl.enableVertexAttribArray(i+3);gl.vertexAttribPointer(i+3,4,gl.FLOAT,false,96,i*16);gl.vertexAttribDivisor(i+3,1);}
      }
      gl.bindVertexArray(mesh.normalVao);gl.drawArraysInstanced(gl.LINES,0,mesh.normalCount,list.length);
    }
  }

  getInfo(){
    const gl=this.gl,debug=gl.getExtension('WEBGL_debug_renderer_info');
    return {api:'WebGL 2',gpu:debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),hdr:this.floatColor,msaa:this.msaa?.samples};
  }

  registerMesh(vertices,indices,existing=null){
    const index=existing??this.data.meshes.length;
    if(existing!==null){
      const old=this.meshes.get(index),gl=this.gl;
      if(old){for(const key of ['vbo','ebo','instance','wire','normalBuffer'])if(old[key])gl.deleteBuffer(old[key]);gl.deleteVertexArray(old.vao);if(old.normalVao)gl.deleteVertexArray(old.normalVao);this.meshes.delete(index);}
    }
    this.data.meshes[index]={vertexData:vertices,indexData:indices,indices:{count:indices.length},center:[0,0,0],radius:20};
    return index;
  }

  updateMesh(index,vertices){
    const mesh=this.mesh(index),gl=this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER,mesh.vbo);gl.bufferSubData(gl.ARRAY_BUFFER,0,vertices);this.geometryRevision=(this.geometryRevision||0)+1;
  }
}
