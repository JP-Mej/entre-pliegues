// PCSS para WebGL 2: búsqueda de bloqueadores y filtro de penumbra.
uniform int softShadows, shadowQuality;
float paperShadow(sampler2D map,vec4 clip,vec3 n,vec3 l){
 vec3 p=clip.xyz/clip.w*.5+.5;
 if(clip.w<=0.||p.z<=0.||p.z>=1.||any(lessThan(p.xy,vec2(0)))||any(greaterThan(p.xy,vec2(1))))return 1.;
 float bias=max(.0012*(1.-abs(dot(n,l))),.0003);
 vec2 pixel=1./vec2(textureSize(map,0));
 float blocker=0.,count=0.;
 int searchCount=shadowQuality==2?16:8;
 for(int i=0;i<16;i++){
  if(i>=searchCount)break;
  float a=float(i)*2.39996323;
  vec2 d=vec2(cos(a),sin(a))*sqrt((float(i)+.5)/float(searchCount));
  float z=texture(map,p.xy+d*pixel*12.).r;
  if(z<p.z-bias){blocker+=z;count+=1.;}
 }
 if(count==0.)return 1.;
 float radius=clamp((p.z-blocker/count)/max(blocker/count,.01)*100.,1.,12.);
 float sum=0.;int taps=shadowQuality==2?24:shadowQuality==1?12:8;
 for(int i=0;i<24;i++){
  if(i>=taps)break;
  float a=float(i)*2.39996323;
  vec2 d=vec2(cos(a),sin(a))*sqrt((float(i)+.5)/float(taps));
  sum+=p.z-bias<=texture(map,p.xy+d*pixel*radius).r?1.:0.;
 }
 return sum/float(taps);
}
float softSunVisibility(vec3 n,vec3 l){return paperShadow(shadowMap,lightPos,n,l);}
float softSpotVisibility(vec3 n,vec3 l){return paperShadow(spotShadow,spotVP*vec4(worldPos,1),n,l);}
