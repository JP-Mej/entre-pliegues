import {chromium} from '@playwright/test';
import assert from 'node:assert/strict';
const browser=await chromium.launch({executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',headless:true,args:['--enable-webgl','--use-angle=d3d11']});
const page=await browser.newPage({viewport:{width:1280,height:720}}),resources=[];
page.on('request',r=>{if(r.url().includes('/data/mundo.'))resources.push(new URL(r.url()));});
try{
 await page.goto('http://127.0.0.1:5173/');await page.waitForFunction(()=>document.body.dataset.ready||document.body.dataset.error,{},{timeout:60000});
 assert.equal(await page.getAttribute('body','data-error'),null);
 assert.equal(resources.length,2);assert(resources.every(url=>/^[a-f0-9]{16}$/.test(url.searchParams.get('v'))));
 await page.waitForTimeout(1200);assert.equal(await page.getAttribute('body','data-error'),null);
 console.log('Manifest y geometria versionados correctamente; inicio verificado.');
}finally{await browser.close();}
