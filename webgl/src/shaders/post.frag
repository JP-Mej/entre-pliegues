#version 300 es
precision highp float;
uniform sampler2D sceneColor,sceneDepth,effectsMap;
uniform vec2 screenSize;
uniform float nearPlane,farPlane,focusDistance;
uniform int aoEnabled,dofEnabled,postEnabled,quality;
out vec4 frag;
float depthAt(vec2 uv){float d=texture(sceneDepth,uv).r;return 2.*nearPlane*farPlane/(farPlane+nearPlane-(d*2.-1.)*(farPlane-nearPlane));}
void main(){
 vec2 uv=gl_FragCoord.xy/screenSize;vec3 color=texture(sceneColor,uv).rgb;
 float z=depthAt(uv);vec2 pixel=1./screenSize;
 if(postEnabled==1){
  if(texture(sceneDepth,uv).r>=.99999){
   vec3 backdrop=mix(vec3(.96,.95,.88),vec3(.73,.84,.78),uv.y);
   color=-log(max(1.-pow(backdrop,vec3(2.2)),vec3(.0001)));
  }
  vec4 effects=texture(effectsMap,uv);
  if(dofEnabled==1&&texture(sceneDepth,uv).r<.99999){float coc=clamp(abs(1.-focusDistance/max(z,.1))*.65,0.,1.);color=mix(color,effects.rgb,smoothstep(.01,.10,coc));}
  if(aoEnabled==1)color*=effects.a;
  // Gradación cálida y viñeta del mundo de papel.
  color=pow(1.-exp(-max(color,vec3(0))),vec3(1./2.2));
  color*=vec3(1.0175,1.,.9775);
  color*=1.-.16*smoothstep(.25,.8,length(uv-.5));
 }
 frag=vec4(color,1.);
}
