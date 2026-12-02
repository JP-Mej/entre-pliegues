import {chromium} from '@playwright/test';
import assert from 'node:assert/strict';
import {writeFile,mkdir} from 'node:fs/promises';
const browser=await chromium.launch({executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',headless:true,args:['--enable-webgl','--use-angle=d3d11']});
const page=await browser.newPage({viewport:{width:1280,height:720}}),errors=[];
page.on('pageerror',e=>errors.push(e.message));
await mkdir('qa',{recursive:true});
try{
 await page.goto('http://127.0.0.1:5173/');
 await page.waitForFunction(()=>document.body.dataset.ready||document.body.dataset.error,{},{timeout:60000});
 assert.equal(await page.getAttribute('body','data-error'),null);
 await page.waitForFunction(()=>document.body.dataset.camera==='follow');
 const initial=Number(await page.getAttribute('body','data-player-x'));
 await page.locator('#world').focus();await page.keyboard.down('d');await page.waitForTimeout(850);await page.keyboard.up('d');await page.waitForTimeout(250);
 assert(Math.abs(Number(await page.getAttribute('body','data-player-x'))-initial)>.3,'WASD debe mover al personaje');
 const floor=Number(await page.getAttribute('body','data-player-y'));await page.keyboard.press('Space');
 await page.waitForFunction(y=>Number(document.body.dataset.playerY)>y+.2,floor,{timeout:3000});
 await page.waitForTimeout(900);await page.screenshot({path:'qa/juego_personaje.png'});
 await page.reload();await page.waitForFunction(()=>document.body.dataset.camera==='follow',{},{timeout:60000});
 await page.locator('[data-door="lights"]').click();
 await page.waitForFunction(()=>document.getElementById('interact').textContent.includes('Taller')&&!document.getElementById('interact').hidden,{},{timeout:30000});
 await page.keyboard.press('e');await page.waitForFunction(()=>document.body.dataset.scene==='lights');await page.waitForTimeout(1000);
 await page.waitForFunction(()=>document.body.dataset.csg==='ready',{},{timeout:30000});
 await page.locator('#return-village').click();await page.waitForFunction(()=>document.body.dataset.scene==='village');await page.waitForTimeout(900);
 assert(Math.abs(Number(await page.getAttribute('body','data-player-z'))-6.9)>1,'debe regresar junto a la casa, no al inicio');
 await page.locator('#world').focus();await page.keyboard.press('u');await page.waitForFunction(()=>Number(document.body.dataset.opening)<.15,{},{timeout:4000});
 await page.keyboard.press('u');await page.waitForFunction(()=>Number(document.body.dataset.opening)>.95,{},{timeout:4000});
 await page.locator('#menu-toggle').click();
 await page.locator('[data-scene="museum"]').click();await page.waitForFunction(()=>document.body.dataset.scene==='museum');await page.waitForTimeout(800);
 await page.locator('#sample-material').selectOption('4');await page.locator('#sample-shape').selectOption('torus');
 assert.equal(await page.getAttribute('body','data-sample-material'),'4');assert.equal(await page.getAttribute('body','data-sample-shape'),'torus');
 await page.locator('[data-scene="lights"]').click();await page.waitForFunction(()=>document.body.dataset.scene==='lights');await page.waitForTimeout(800);
 await page.locator('#solidOperation').selectOption('1');await page.locator('#solid-undo').click();assert.equal(await page.locator('#solidOperation').inputValue(),'2');
 await page.locator('#solid-redo').click();assert.equal(await page.locator('#solidOperation').inputValue(),'1');
 assert.equal(await page.getAttribute('body','data-error'),null);assert.deepEqual(errors,[]);
 await writeFile('qa/jugabilidad.json',JSON.stringify({movement:true,jump:true,doorEntry:true,returnAtDoor:true,fold:true,museum:true,undoRedo:true,errors},null,2));
 console.log('Recorrido real con personaje, entrada con E, regreso, plegado, museo y CSG verificados.');
}catch(error){await page.screenshot({path:'qa/fallo_jugabilidad.png'});console.log('Error de app:',await page.getAttribute('body','data-error'),'Path:',await page.getAttribute('body','data-path'),'Player:',await page.getAttribute('body','data-player-x'),await page.getAttribute('body','data-player-z'));throw error;}
finally{await browser.close();}
