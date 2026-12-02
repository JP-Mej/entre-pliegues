#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
// Por instancia (dibujo agrupado por malla): filas de la matriz del modelo, color y superficie del objeto.
layout(location=3) in vec4 row0;layout(location=4) in vec4 row1;layout(location=5) in vec4 row2;layout(location=6) in vec4 row3;
layout(location=7) in vec4 instanceColor;layout(location=8) in vec4 instanceSurface;
uniform mat4 model,view,projection,lightVP;
uniform vec3 objectColor;uniform vec4 objectSurface;uniform int instanced;
uniform vec4 clipPlane;uniform int clipEnabled;
out vec3 worldPos; out vec3 N; out vec2 UV; out vec4 lightPos;
flat out vec3 color; flat out vec4 surface;
void main(){mat4 M=instanced==1?transpose(mat4(row0,row1,row2,row3)):model;
color=instanced==1?instanceColor.rgb:objectColor;surface=instanced==1?instanceSurface:objectSurface;
vec4 p=M*vec4(position,1); worldPos=p.xyz;
N=mat3(transpose(inverse(M)))*normal; UV=uv; lightPos=lightVP*p;

gl_Position=projection*view*p;}
