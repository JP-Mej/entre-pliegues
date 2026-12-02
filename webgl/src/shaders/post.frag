#version 300 es
precision highp float;
uniform sampler2D sceneColor,sceneDepth;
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
  if(aoEnabled==1&&texture(sceneDepth,uv).r<.99999){
   float occ=0.;
   for(int i=0;i<12;i++){
    float a=float(i)*2.39996323;vec2 delta=vec2(cos(a),sin(a))*pixel*(3.+float(i)*2.);
    float dz=z-depthAt(uv+delta);
    occ+=step(.12,dz)*(1.-smoothstep(.12,2.8,dz));
   }
   color*=1.-min(.30,occ/12.*.7);
  }
  if(dofEnabled==1){
   float coc=clamp(abs(1.-focusDistance/max(z,.1))*.65,0.,1.);
   float radius=min(screenSize.y*.008,8.)*coc;
   vec3 sum=color;float weight=1.;int samples=quality==2?32:quality==1?16:8;
   for(int i=0;i<32;i++){
    if(i>=samples)break;
    float a=float(i)*2.39996323;vec2 q=uv+vec2(cos(a),sin(a))*sqrt((float(i)+.5)/float(samples))*pixel*radius;
    float zz=depthAt(q);float w=1.-smoothstep(.1,3.,max(z-zz,0.));
    sum+=texture(sceneColor,q).rgb*w;weight+=w;
   }
   color=sum/weight;
  }
  // Gradación cálida y viñeta del mundo de papel.
  color=pow(1.-exp(-max(color,vec3(0))),vec3(1./2.2));
  color*=vec3(1.0175,1.,.9775);
  color*=1.-.16*smoothstep(.25,.8,length(uv-.5));
 }
 frag=vec4(color,1.);
}
