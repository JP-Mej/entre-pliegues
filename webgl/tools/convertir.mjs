import {spawnSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const root=fileURLToPath(new URL('..',import.meta.url));
const windows=process.platform==='win32';
const executable=windows?'Scripts/python.exe':'bin/python';
const candidates=[path.join(root,'.python-env',executable),path.join(root,'..','.venv',executable),
  ...(process.env.LOCALAPPDATA?[path.join(process.env.LOCALAPPDATA,'Programs/Python/Python311/python.exe')]:[]),
  'python3.11','python','python3'];
const inspect=(command,args)=>spawnSync(command,args,{cwd:root,stdio:'ignore'}).status===0;
function run(command,args){
  const result=spawnSync(command,args,{cwd:root,stdio:'inherit',shell:windows&&command.endsWith('.cmd')});
  if(result.status!==0)throw new Error('No se pudo completar: '+command+' '+args.join(' '));
}
try{
  let python=candidates.find(command=>inspect(command,['-c','import sys;sys.exit(0 if sys.version_info[:2]==(3,11) else 1)']));
  if(!python)throw new Error('Se necesita Python 3.11 para leer los módulos .pyc recuperados. Instálalo y vuelve a ejecutar el conversor.');
  if(!inspect(python,['-c','import numpy,pygame,OpenGL,PIL,manifold3d'])){
    run(python,['-m','venv',path.join(root,'.python-env')]);python=path.join(root,'.python-env',executable);
    run(python,['-m','pip','install','-r','python/original/requirements.txt']);
  }
  run(python,['python/exportar.py']);
  if(!process.argv.includes('--export-only')){
    const npm=windows?'npm.cmd':'npm';
    if(!existsSync(path.join(root,'node_modules')))run(npm,['ci']);
    run(npm,['run','build']);
    console.log('Web regenerada. Los archivos para desplegar están en dist.');
  }
}catch(error){console.error(error.message);process.exitCode=1;}
