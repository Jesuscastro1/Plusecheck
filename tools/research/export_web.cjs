// Before launching, read the loud VM reminder in phase-2-export.md.
const {chromium} = require('../../.cache/exports/node_modules/playwright-core');
const fs = require('node:fs');
const http = require('node:http');
const cache = '.cache/exports/';
const site = 'ml/artifacts/full-source/listening/';
const dist = cache + 'node_modules/onnxruntime-web/dist/';
const mime = {js:'text/javascript',mjs:'text/javascript',html:'text/html',png:'image/png',wav:'audio/wav',wasm:'application/wasm'};
const server = http.createServer((req,res)=>{
  const name=req.url.slice(1);
  if(req.headers.host!==address || !/^[a-zA-Z0-9_.-]*$/.test(name) || name.includes('..')){
    res.writeHead(403).end();return;
  }
  if(!name){
    res.writeHead(200,{'Content-Type':'text/html'});
    res.end('<script src="ort.all.min.js"></script>');return;
  }
  const ext=name.split('.').at(-1);
  const dir=name.startsWith('ort') ? dist :
    ['onnx','input','output'].includes(ext) ? cache+'models/' : site;
  if(!fs.statSync(dir+name,{throwIfNoEntry:false})?.isFile()){res.writeHead(404).end();return;}
  const bytes=fs.readFileSync(dir+name);
  res.writeHead(200,{'Content-Type':mime[ext]||'application/octet-stream','Content-Length':bytes.length});
  res.end(bytes);
});
let address;
async function probe(){
  const result=[];
  ort.env.wasm.numThreads=1;
  const adapter=await navigator.gpu?.requestAdapter();
  for(const provider of ['wasm','webgpu']){
    if(provider==='webgpu'&&!adapter){result.push({provider,error:'No WebGPU adapter'});continue;}
    for(const model of ['V2','V3.1'])for(const machine of ['fan','pump']){
      const prefix=model+'-'+machine+'-fp32.';
      const row={model,machine,provider};
      try{
        const session=await ort.InferenceSession.create(prefix+'onnx',{executionProviders:[provider]});
        const data=async ext=>new Float32Array(await (await fetch(prefix+ext)).arrayBuffer());
        const x=new ort.Tensor('float32',await data('input'),[19,1,model==='V2'?64:128,32]);
        const y=await data('output');
        const times=[];
        for(let i=0;i<13;i++){
          const start=performance.now();
          const z=(await session.run({mel:x})).reconstruction.data;
          if(i>=3)times.push(performance.now()-start);
          if(i===0){
            if(y.length!==z.length)throw Error('Shape mismatch');
            let max=0,sum=0;
            for(let j=0;j<z.length;j++){
              const e=Math.abs(y[j]-z[j]);max=Math.max(e,max);sum+=e;
            }
            if(!Number.isFinite(sum))throw Error('Nonfinite output');
            row.peak_abs=max;row.mae=sum/y.length;
          }
        }
        times.sort((a,b)=>a-b);
        row.median_ms=(times[4]+times[5])/2;
        row.max_ms=times.at(-1);
        await session.release();
      }catch(error){row.error=String(error).slice(0,300);}
      result.push(row);
    }
  }
  return {webgpuFallback:adapter?.info?.isFallbackAdapter,result};
}
server.listen(0,'127.0.0.1',async()=>{
  address='127.0.0.1:'+server.address().port;
  const host='http://'+address;
  let browser;
  try{
    browser=await chromium.launch({channel:'chrome',headless:true,args:['--mute-audio']});
    const page=await browser.newPage();
    await page.route('**/*',r=>r.request().url().startsWith(host+'/')?r.continue():r.abort());
    await page.goto(host+'/');
    const report={browser:browser.version()};
    try{Object.assign(report,await page.evaluate(probe));}catch(e){report.error=String(e).slice(0,300);}
    try{
      await page.goto(host+'/index.html');
      await page.click('#play',{timeout:5000});
      report.dashboard=[];
      for(const index of [0,1,2]){
        if(index)await page.selectOption('#source',{index});
        await page.waitForFunction(()=>!audio.paused&&audio.readyState>=2&&audio.currentTime>0.05,null,{timeout:5000});
        const before=await page.evaluate(()=>audio.currentTime);
        await page.waitForFunction(t=>audio.currentTime>t+.15,before,{timeout:5000});
        report.dashboard.push(await page.evaluate(()=>({file:audio.src.split('/').at(-1),duration:audio.duration})));
      }
    }catch(e){report.dashboardError=String(e).slice(0,200);}
    console.log(report);
    fs.writeFileSync('experiments/phase-2/export-web.json',JSON.stringify(report,null,2)+'\n');
  }finally{
    await browser?.close();
    server.close();
  }
});
