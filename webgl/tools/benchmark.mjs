import {chromium} from '@playwright/test';
import {writeFile,mkdir} from 'node:fs/promises';
const browser=await chromium.launch({executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',headless:true,args:['--enable-webgl','--use-angle=d3d11']});
const page=await browser.newPage({viewport:{width:1280,height:720}});
const results=[];
try{
 await page.goto('http://127.0.0.1:5173/?view='+(process.argv.includes('--play')?'follow':'overview'));
 await page.waitForFunction(()=>document.body.dataset.ready||document.body.dataset.error,{},{timeout:60000});
 if(await page.getAttribute('body','data-error'))throw new Error(await page.getAttribute('body','data-error'));
 if(!await page.locator('#inspector').isVisible())await page.locator('#menu-toggle').click();
 if(await page.locator('#adaptive').count())await page.locator('#adaptive').uncheck();
 async function sample(label){
  await page.waitForTimeout(1200);
  const values=await page.evaluate(()=>new Promise(resolve=>{const times=[];let previous;function frame(t){if(previous)times.push(t-previous);previous=t;if(times.length>=150)resolve(times);else requestAnimationFrame(frame);}requestAnimationFrame(frame);}));
  values.sort((a,b)=>a-b);const mean=values.reduce((a,b)=>a+b)/values.length;
  const result={label,fps:Math.round(10000/mean)/10,medianMs:values[Math.floor(values.length*.5)],p95Ms:values[Math.floor(values.length*.95)],draws:await page.getAttribute('body','data-draws'),size:await page.locator('#world').evaluate(c=>[c.width,c.height])};
  results.push(result);console.log(JSON.stringify(result));
 }
 await sample('todos_los_efectos');
 await page.locator('#ao').uncheck();await page.locator('#dof').uncheck();await sample('diagnostico_sin_post');
 await page.locator('#ao').check();await page.locator('#dof').check();
 await page.locator('#quality').selectOption('ligera');await sample('perfil_ligero');
 await mkdir('qa',{recursive:true});await writeFile(process.argv[2]||'qa/benchmark.json',JSON.stringify(results,null,2));
}finally{await browser.close();}
