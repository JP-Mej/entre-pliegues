#version 300 es
precision highp float;
uniform sampler2D sceneColor,sceneDepth;
uniform vec2 screenSize,effectSize;
uniform float nearPlane,farPlane,focusDistance;
uniform int aoEnabled,dofEnabled,quality;
out vec4 frag;
const vec2 DISK[16]=vec2[16](vec2(.177,0),vec2(-.226,.207),vec2(.035,-.394),vec2(.285,.371),vec2(-.522,-.092),vec2(.495,-.315),vec2(-.165,.614),vec2(-.316,-.608),vec2(.685,.250),vec2(-.712,.294),vec2(.342,-.732),vec2(.254,.813),vec2(-.765,-.443),vec2(.897,-.197),vec2(-.548,.780),vec2(-.127,-.976));
const vec2 AO[8]=vec2[8](vec2(1,0),vec2(-1,0),vec2(0,1),vec2(0,-1),vec2(.707,.707),vec2(-.707,.707),vec2(.707,-.707),vec2(-.707,-.707));
float depthAt(vec2 uv){float d=texture(sceneDepth,uv).r;return 2.*nearPlane*farPlane/(farPlane+nearPlane-(d*2.-1.)*(farPlane-nearPlane));}
void main(){
 vec2 uv=gl_FragCoord.xy/effectSize,pixel=1./screenSize;
 float raw=texture(sceneDepth,uv).r,z=depthAt(uv),occlusion=1.;
 if(aoEnabled==1&&raw<.99999){
  float sum=0.;
  for(int i=0;i<8;i++){float dz=z-depthAt(uv+AO[i]*pixel*(5.+float(i)*2.));sum+=step(.12,dz)*(1.-smoothstep(.12,2.8,dz));}
  occlusion=1.-min(.30,sum/8.*.7);
 }
 vec3 color=texture(sceneColor,uv).rgb;
 if(dofEnabled==1){
  float coc=clamp(abs(1.-focusDistance/max(z,.1))*.65,0.,1.);
  float radius=min(screenSize.y*.008,8.)*coc;
  if(radius>.65){
   vec3 sum=color;float total=1.;int taps=quality==2?16:quality==1?12:8;
   for(int i=0;i<16;i++){
    if(i>=taps)break;
    vec2 q=uv+DISK[i]*pixel*radius;
    float w=1.-smoothstep(.1,3.,max(z-depthAt(q),0.));sum+=texture(sceneColor,q).rgb*w;total+=w;
   }
   color=sum/total;
  }
 }
 frag=vec4(color,occlusion);
}
