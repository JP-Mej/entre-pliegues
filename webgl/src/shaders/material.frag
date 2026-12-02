#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
in vec3 worldPos; in vec3 N; in vec2 UV; in vec4 lightPos;
out vec4 frag;
uniform vec3 eye,lightDir,sunColor,point0,point1,point2,spotPosition,spotColor;
uniform float ambient,sunPower,pointPower,spotPower,roughOverride,exposure;
uniform vec4 extraLight0,extraLight1,extraLight2,extraLight3;
uniform float extraRange;
uniform int lighting,shadows,flatMode,modelMode,debugMode,useTextures,useNormals,useEnvironment,hdrOutput;
// Por objeto: metálico, rugosidad, emisión y capa de material (+64 si es objeto del laboratorio).
flat in vec3 color;flat in vec4 surface;  // por objeto: llegan como atributos de instancia (ver renderer.VERT)
uniform sampler2D shadowMap,spotShadow;
uniform sampler2DArray colorMaps,normalMaps,roughMaps;
uniform samplerCube environmentMap;
uniform mat4 spotVP;
uniform vec3 spotTarget;
uniform int specularAA; // paso2-texturas
const float PI=3.14159265;
// paso2-texturas: antialias especular. Lo que el píxel promedia (relieve del mipmap y curvatura de la
// malla en pantalla) pasa a la rugosidad GGX (alfa=rugosidad^2) como varianza de normales.
float roughWithVariance(float rough,float variance){
 float a=rough*rough;return sqrt(sqrt(clamp(a*a+variance,0.,1.)));
}
// Curvatura de la malla (Tokuyoshi y Kaplanyan 2019, como en Filament): núcleo del píxel 1/2pi, tope .18.
float geometricVariance(vec3 n){
 vec3 du=dFdx(n),dv=dFdy(n);
 return min(2.*.15915494*(dot(du,du)+dot(dv,dv)),.18);
}
// Toksvig: el mipmap promedia normales unitarias y el vector resultante se acorta. 0.01 descuenta el
// error de cuantizar a 8 bits; el relieve escala las pendientes, y la varianza, con su cuadrado.
float toksvigVariance(vec3 mapped,float relief){
 float len=max(length(mapped),.05);
 return max((1.-len)/len-.01,0.)*relief*relief;
}

float visibility(sampler2D map,vec4 clip,vec3 n,vec3 l){
 vec3 p=clip.xyz/clip.w*.5+.5;
 if(clip.w<=0.||p.z>1.||p.z<0.||any(lessThan(p.xy,vec2(0)))||any(greaterThan(p.xy,vec2(1))))return 1.;
 float bias=max(.0012*(1.-abs(dot(n,l))),.0003),s=0.;
 vec2 texel=1./vec2(textureSize(map,0));
 for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)
 s+=p.z-bias>texture(map,p.xy+vec2(x,y)*texel).r?0.:1.;
 return s/9.;
}
// paso2-sombras: aquí soft_shadows.inject() inserta las sombras suaves (PCSS)
vec3 fresnel(float cosine,vec3 f0){return f0+(1.-f0)*pow(1.-cosine,5.);}
vec3 response(vec3 n,vec3 v,vec3 l,vec3 base,float metal,float rough,out vec3 dif,out vec3 spec){
 float nl=max(dot(n,l),0.),nv=max(dot(n,v),.001);
 dif=base*(1.-metal)/PI;spec=vec3(0);
 // Lambert y toon no necesitan el vector medio ni la respuesta especular.
 if(modelMode==3){dif*=nl;return dif;}
 if(modelMode==4){dif*=floor(nl*3.+.5)/3.;return dif;}
 vec3 h=normalize(l+v);float nh=max(dot(n,h),0.);
 if(modelMode==0){
  float a=rough*rough,a2=a*a,den=nh*nh*(a2-1.)+1.;
  float distribution=a2/max(PI*den*den,.00001);
  float k=(rough+1.)*(rough+1.)/8.;
  float geometry=(nl/(nl*(1.-k)+k))*(nv/(nv*(1.-k)+k));
  vec3 F=fresnel(max(dot(h,v),0.),mix(vec3(.04),base,metal));
  spec=distribution*geometry*F/max(4.*nv*nl,.001);dif*=1.-F;
 }else if(modelMode==1){spec=mix(vec3(.12),base,metal)*pow(nh,mix(220.,5.,rough));}
 else if(modelMode==2){spec=mix(vec3(.12),base,metal)*pow(max(dot(reflect(-l,n),v),0.),mix(140.,3.,rough));}
 else if(modelMode==4){nl=floor(nl*3.+.5)/3.;}
 // Lambert y toon permiten estudiar sólo la componente difusa.
 dif*=nl;spec*=nl;return dif+spec;
}
// ---- paso2-cantos: cantos de papel (ver paper_edges.py) ----
uniform int paperEdges;
const vec3 PAPER_CORE[8]=vec3[8](vec3(0.950,0.930,0.880),vec3(0.970,0.930,0.830),vec3(0.860,0.730,0.540),vec3(0.950,0.930,0.860),vec3(1.000,1.000,1.000),vec3(0.930,0.890,0.800),vec3(0.880,0.740,0.550),vec3(0.970,0.940,0.860));
const float PAPER_CORE_STRENGTH[8]=float[8](0.620,0.700,0.500,0.550,0.000,0.180,0.350,0.680);

// Peso 0..1 de "este fragmento es el canto de una cartulina". slab: grosor de la losa (0 si no es losa).
float paperEdgeWeight(vec3 normal,vec2 uv,float slab){
 vec3 dp1=dFdx(worldPos),dp2=dFdy(worldPos);
 vec2 duv1=dFdx(uv),duv2=dFdy(uv);
 vec3 dn1=dFdx(normal),dn2=dFdy(normal);
 vec3 face=cross(dp1,dp2);float area=length(face);
 if(area<1e-14)return 0.;
 face/=area;
 // Marco cotangente: gradiente de u y de v sobre el plano del triángulo, en unidades del mundo.
 vec3 r1=cross(dp2,face),r2=cross(face,dp1);
 vec3 gu=(r1*duv1.x+r2*duv2.x)/area,gv=(r1*duv1.y+r2*duv2.y)/area;
 float lu=length(gu),lv=length(gv);
 // Superficie curva (esferas, tornos, colinas): no es un recorte plano.
 float curvature=max(length(dn1)/max(length(dp1),1e-9),length(dn2)/max(length(dp2),1e-9));
 float planar=1.-smoothstep(0.250,0.600,curvature);
 // Seno del ángulo entre los gradientes: 0 si la UV no cambia en una dirección (cara lateral de un recorte).
 // Una coordenada constante no da derivada cero exacta sino ruido de redondeo (~1e-7 por píxel) con
 // dirección al azar; se suma ese piso de ruido, llevado a unidades del mundo, para que no salpique.
 float noise=4e-6*(length(dp1)+length(dp2))/area;
 float s=length(cross(gu,gv))/((lu+noise)*(lv+noise));
 float side=1.-smoothstep(.15,.35,s);
 // Losa: la cara cuyo lado corto mide el grosor es el canto; las caras grandes miden al menos
 // 3.5 grosores en ambos lados.
 float thin=1./max(max(lu,lv),1e-9);
 float edge=slab>0.?(1.-smoothstep(slab*1.4,slab*2.2,thin))*smoothstep(.7,.9,s):0.;
 return max(side,edge)*planar;
}
// Acerca el albedo del canto al tono del alma del papel, conservando la textura de la fibra.
vec3 paperEdge(vec3 base,vec3 albedo,vec2 uv,vec3 normal,int layer,int lab){
 float tag=fract(surface.w);
 float w=paperEdgeWeight(normal,uv,tag>0.075?tag-0.100:0.);
 if(paperEdges==0||lab==1||(tag>0.025&&tag<0.075))return base;
 vec3 core=max(pow(PAPER_CORE[layer]*albedo,vec3(2.2)),base);
 return mix(base,core,w*PAPER_CORE_STRENGTH[layer]);
}
// ---- fin paso2-cantos ----

uniform vec4 clipPlane;
uniform int clipEnabled;
void main(){
 if(clipEnabled==1 && dot(vec4(worldPos,1),clipPlane)<0.)discard;
 float metallic=surface.x,roughness=surface.y,emission=surface.z;
 int labObject=surface.w>63.5?1:0;
 int material=int(surface.w-(labObject==1?64.:0.)+.5);
 vec3 n=normalize(N);
 if(flatMode==1){vec3 face=normalize(cross(dFdx(worldPos),dFdy(worldPos)));n=dot(face,n)<0.?-face:face;}
 if(!gl_FrontFacing)n=-n;
 int layer=clamp(material,0,7);vec2 uv=UV;
 vec3 albedo=useTextures==1?texture(colorMaps,vec3(uv,layer)).rgb:vec3(1);
 vec3 base=pow(color*albedo,vec3(2.2));
 base=paperEdge(base,albedo,uv,normalize(N),layer,labObject); // paso2-cantos
 float rough=useTextures==1?texture(roughMaps,vec3(uv,layer)).r:roughness;
 if(labObject==1&&roughOverride>=0.)rough=roughOverride;
 rough=clamp(rough,.07,.98);
 float metal=layer==4?1.:metallic;
 if(specularAA==1)rough=roughWithVariance(rough,geometricVariance(n)); // paso2-texturas
 if(useNormals==1&&useTextures==1){
  vec3 dp1=dFdx(worldPos),dp2=dFdy(worldPos);vec2 duv1=dFdx(uv),duv2=dFdy(uv);
  vec3 t=dp1*duv2.y-dp2*duv1.y,b=-dp1*duv2.x+dp2*duv1.x;
  float det=duv1.x*duv2.y-duv1.y*duv2.x;
  t=t-n*dot(n,t);b=b-n*dot(n,b);
  if(dot(t,t)>1e-20&&dot(b,b)>1e-20&&abs(det)>1e-12){
   t=normalize(t)*sign(det);b=normalize(b)*sign(det);
   vec3 mapped=texture(normalMaps,vec3(uv,layer)).xyz*2.-1.;
   float relief=layer==4?1.:layer==2?.7:layer==5?.55:layer==6?.35:layer==3?.2:layer==0?0.:.12;
   if(specularAA==1)rough=roughWithVariance(rough,toksvigVariance(mapped,relief)); // paso2-texturas
   mapped.xy*=relief;mapped=normalize(mapped);
   n=normalize(mat3(t,b,n)*mapped);
  }
 }
 vec3 v=normalize(eye-worldPos),l=normalize(lightDir),dif,spec;
 vec3 diffuseSum=base*ambient*vec3(.74,.85,1.);
 vec3 specSum=vec3(0);
 if(sunPower!=0.){
 float vis=shadows==1?(softShadows==1?(sunPower>0.?softSunVisibility(gl_FrontFacing?normalize(N):-normalize(N),l):1.):visibility(shadowMap,lightPos,n,l)):1.; // paso2-sombras
 response(n,v,l,base,metal,rough,dif,spec);
 diffuseSum+=dif*sunColor*sunPower*3.*vis;specSum+=spec*sunColor*sunPower*3.*vis;
 if(layer==1||layer==3)diffuseSum+=base*sunColor*sunPower*.07*max(dot(-n,l),0.)*vis;
 }
 vec3 points[3]=vec3[3](point0,point1,point2);
 vec3 colors[3]=vec3[3](vec3(1.,.52,.17),vec3(1.,.72,.30),vec3(.38,.65,1.));
 if(pointPower!=0.)for(int i=0;i<3;i++){
  vec3 d=points[i]-worldPos;float dist=length(d);vec3 ld=d/max(dist,.001);
  response(n,v,ld,base,metal,rough,dif,spec);
  float att=pointPower/(1.+.18*dist+.17*dist*dist);
  diffuseSum+=dif*colors[i]*att*3.;specSum+=spec*colors[i]*att*3.;
 }
 // Luces locales de las cuatro dependencias del castillo.
 vec4 extra[4]=vec4[4](extraLight0,extraLight1,extraLight2,extraLight3);
 for(int i=0;i<4;i++){
  if(extra[i].w<=0.)continue;
  vec3 delta=extra[i].xyz-worldPos;float distance=length(delta);
  if(distance>=extraRange)continue;
  response(n,v,delta/max(distance,.001),base,metal,rough,dif,spec);
  float fade=1.-smoothstep(extraRange*.70,extraRange,distance);
  float energy=extra[i].w*fade/(1.+.18*distance+.17*distance*distance);
  vec3 tint=i==0?vec3(1.,.78,.50):i==1?vec3(1.,.72,.35):i==2?vec3(1.,.85,.55):vec3(1.,.80,.52);   // mapas: cálida como sus velas (paso3-castillo-este); armería: cálida por la forja (paso3-castillo-oeste)
  diffuseSum+=dif*tint*energy*3.;specSum+=spec*tint*energy*3.;
 }
 if(spotPower!=0.){
 vec3 d=spotPosition-worldPos;float dist=length(d);l=d/max(dist,.001);
 vec3 spotDir=normalize(spotTarget-spotPosition);
 float cone=smoothstep(.72,.90,dot(-l,spotDir));
 float spotVis=shadows==1?(softShadows==1?(cone>0.&&spotPower>0.?softSpotVisibility(gl_FrontFacing?normalize(N):-normalize(N),l):1.):visibility(spotShadow,spotVP*vec4(worldPos,1),n,l)):1.; // paso2-sombras
 response(n,v,l,base,metal,rough,dif,spec);
 float att=spotPower*cone*spotVis/(1.+.06*dist+.035*dist*dist);
 diffuseSum+=dif*spotColor*att;specSum+=spec*spotColor*att;
 }
 if(useEnvironment==1 && (modelMode<=2)){
  vec3 env=textureLod(environmentMap,reflect(-v,n),rough*6.).rgb;
  specSum+=env*fresnel(max(dot(n,v),0.),mix(vec3(.04),base,metal))*(.10+sunPower*.35+pointPower*.05)*(1.-rough*.55);
 }
 vec3 lit=lighting==1?diffuseSum+specSum:base;
 lit+=base*emission;
 // Salida HDR: el tono y la gamma los aplica la pasada final (mismo resultado).
 if(hdrOutput==1&&debugMode==0){frag=vec4(max(lit*exposure,vec3(0)),1.);return;}
 lit=vec3(1.)-exp(-lit*exposure);
 if(debugMode==1)lit=base;
 if(debugMode==2)lit=n*.5+.5;
 if(debugMode==3)lit=vec3(fract(uv),0.);
 if(debugMode==4)lit=vec3(rough);
 if(debugMode==5)lit=vec3(1.)-exp(-specSum*exposure);
 if(debugMode==6)lit=vec3(1.)-exp(-diffuseSum*exposure);
 frag=vec4(debugMode==2||debugMode==3||debugMode==4?lit:pow(max(lit,vec3(0)),vec3(1./2.2)),1.);
}
