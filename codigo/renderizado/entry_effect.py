'Estela amarilla semitransparente para los accesos del pueblo.'

# Shader del efecto visual de los accesos.
FRAGMENT = """#version 330 core
in vec2 UV;
in vec3 N,worldPos;
uniform vec3 eye;
uniform float phase,proximity;
uniform int rising,hdrOutput;
out vec4 frag;
void main(){
 float breath=.94+.06*sin(phase*1.8);
 float strength=breath*(.86+.14*proximity);
 float alpha;
 if(rising==1){
  // Banda continua: misma intensidad alrededor, con fundido vertical suave.
  float y=UV.y;
  float base=smoothstep(0.,.10,y);
  float fade=1.-smoothstep(.12,.88,y);
  float facing=abs(dot(normalize(N),normalize(eye-worldPos)));
  alpha=.36*base*fade*strength*smoothstep(0.,.50,facing);
 }else{
  // Halo ovalado difuso sobre el suelo, sin rectangulo ni borde duro.
  vec2 p=(UV-.5)*2.;
  float angle=atan(p.y,p.x);
  float radius=length(p);
  float wave=.025*sin(angle*7.+phase*.55)+.018*sin(angle*11.-phase*.4);
  float rim=exp(-pow((radius-.70-wave)/.15,2.));
  float haze=exp(-radius*radius*3.8);
  float fade=1.-smoothstep(.80,.98,radius);
  alpha=(rim*.40+haze*.16)*fade*strength;
 }
 if(alpha<.006)discard;
 vec3 pale=rising==1?vec3(1.,.91,.30):vec3(1.,.88,.20);
 // En los reflejos (búfer HDR) el color se lleva al mismo espacio que el resto de la escena.
 if(hdrOutput==1)pale=-log(1.-pow(min(pale,vec3(.985)),vec3(2.2)));
 frag=vec4(pale,alpha);
}
"""
