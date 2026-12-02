import {chromium} from '@playwright/test';
import {mkdir,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';

const target=process.env.TEST_URL||'http://127.0.0.1:5173/';
await mkdir('qa',{recursive:true});
const browser=await chromium.launch({executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',headless:true,args:['--enable-webgl','--use-angle=d3d11']});
const page=await browser.newPage({viewport:{width:1440,height:900}});
const errors=[];page.on('pageerror',error=>errors.push(error.message));
page.on('requestfailed',request=>console.log('Request failed:',request.url(),request.failure()));
page.on('response',response=>{if(response.url().includes('/data/'))console.log(response.status(),response.url(),response.headers()['content-encoding']);});
page.on('console',async message=>{if(message.type()==='error')for(const arg of message.args())console.log(await arg.evaluate(value=>value?.stack||String(value)));});
page.on('console',message=>{if(message.type()==='error')errors.push(message.text());});
try{
  await page.goto(target);
  await page.waitForFunction(()=>document.body.dataset.ready||document.body.dataset.error,{},{timeout:60000});
  assert.equal(await page.getAttribute('body','data-error'),null);
  await page.waitForTimeout(1800);
  if(!await page.locator('#inspector').isVisible())await page.locator('#menu-toggle').click();
  await page.screenshot({path:'qa/pueblo.png'});
  assert.equal(await page.getAttribute('body','data-error'),null);
  console.log('Pueblo listo',await page.locator('#fps').textContent());
  const results=[];
  for(const scene of ['castle','garden','lights','mirrors','museum','village']){
    await page.locator(`[data-scene="${scene}"]`).click();
    await page.waitForTimeout(1200);
    assert.equal(await page.getAttribute('body','data-scene'),scene);
    assert.equal(await page.getAttribute('body','data-error'),null);
    if(scene==='lights'){
      await page.waitForFunction(()=>document.body.dataset.csg==='ready',{},{timeout:30000});
      const before=await page.getAttribute('body','data-csg-triangles');
      await page.locator('#solidOperation').selectOption('1');await page.waitForTimeout(800);
      const after=await page.getAttribute('body','data-csg-triangles');assert.notEqual(before,after);
    }
    await page.screenshot({path:`qa/${scene}.png`});
    results.push({scene,fps:await page.locator('#fps').textContent(),mirrors:await page.getAttribute('body','data-mirrors')});
    console.log(scene,'correcto');
  }
  for(const model of ['0','1','2','3','4']){
    await page.locator('#shading').selectOption(model);await page.waitForTimeout(500);
    assert.equal(await page.getAttribute('body','data-error'),null);
  }
  for(const toggle of ['wire','normals','flat']){
    await page.locator('#'+toggle).check();await page.waitForTimeout(1300);
    assert.equal(await page.getAttribute('body','data-error'),null);
    await page.locator('#'+toggle).uncheck();
  }
  await page.locator('#quality').selectOption('ligera');await page.waitForTimeout(600);
  assert.equal(await page.getAttribute('body','data-error'),null);
  await page.locator('#camera-mode').selectOption('walk');await page.keyboard.press('Escape');
  await page.locator('#world').focus();await page.keyboard.down('w');await page.waitForTimeout(250);await page.keyboard.up('w');
  await page.screenshot({path:'qa/caminar.png'});
  await page.setViewportSize({width:390,height:844});await page.reload();
  await page.waitForFunction(()=>document.body.dataset.ready||document.body.dataset.error,{},{timeout:60000});
  await page.waitForTimeout(1000);assert.equal(await page.getAttribute('body','data-error'),null);
  assert.equal(await page.locator('#inspector').isVisible(),false);
  await page.locator('#menu-toggle').click();assert.equal(await page.locator('#inspector').isVisible(),true);
  await page.locator('#close-panel').click();await page.screenshot({path:'qa/movil.png'});
  await writeFile('qa/resultados.json',JSON.stringify({target,results,errors},null,2));
  assert.deepEqual(errors.filter(e=>!e.includes('favicon')&&!e.includes('fonts.googleapis')),[]);
  console.log('Todos los controles verificados.');
}catch(error){
  await page.screenshot({path:'qa/fallo.png'});
  console.log('DOM error:',await page.getAttribute('body','data-error'));
  console.log('Console:',errors);throw error;
}finally{await browser.close();}
