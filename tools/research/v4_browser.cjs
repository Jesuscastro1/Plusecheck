// Offline benchmark. All requests are fulfilled from local files or aborted.
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {chromium} = require("../../.cache/exports/node_modules/playwright-core");
const root = ".cache/exports/";
const dist = root+"node_modules/onnxruntime-web/dist/";
const models = root+"models/";
const host = "https://offline.invalid/";

async function probe() {
  const start = performance.now();
  await new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.onload = () => resolve();
    script.onerror = reject;
    script.src = "ort.all.min.js";
    document.head.append(script);
  });
  const script_ms = performance.now()-start;
  ort.env.wasm.numThreads=1;
  const adapter = await navigator.gpu?.requestAdapter();
  const rows=[];
  const read = async f => (await fetch(f)).arrayBuffer();
  for(const provider of ["wasm","webgpu"]) {
    if(provider==="webgpu" && !adapter) continue;
    for(const model of ["V2","V3.1"]) for(const machine of ["fan","pump"]) {
      const prefix=model+"-"+machine+"-";
      const input=new Float32Array(await read(prefix+"fp32.input"));
      const reference=new Float32Array(await read(prefix+"fp32.output"));
      for (const precision of ["fp32","fp16"]) {
        const row={model,machine,provider,precision};
        rows.push(row);
        let session;
        try {
          const bytes=await read(prefix+precision+".onnx");
          row.bytes=bytes.byteLength;
          const t=performance.now();
          session=await ort.InferenceSession.create(bytes,{executionProviders:[provider]});
          row.init_ms=performance.now()-t;
          const half=precision==="fp16";
          const tensor=new ort.Tensor(half?"float16":"float32",
            half?new Uint16Array(new Float16Array(input).buffer):input,
            [19,1,model==="V2"?64:128,32]);
          const samples=[];
          for(let i=0;i<13;i++){
            const t0=performance.now();
            const data=(await session.run({mel:tensor})).reconstruction.data;
            const ms=performance.now()-t0;
            if(i>=3) samples.push(ms);
            if(i===0){
              row.cold_ms=ms;
              const out=half?new Float16Array(data.buffer,data.byteOffset,data.length):data;
              if(out.length!==reference.length) throw Error("shape mismatch");
              let sum=0,peak=0;
              for(let j=0;j<out.length;j++){
                const err=Math.abs(out[j]-reference[j]);
                sum+=err;peak=Math.max(peak,err);
              }
              if(!Number.isFinite(sum)) throw Error("nonfinite output");
              row.mae=sum/out.length;row.max_error=peak;
            }
          }
          samples.sort((a,b)=>a-b);
          row.warm_median_ms=(samples[4]+samples[5])/2;
          row.warm_max_ms=samples.at(-1);
        } catch(e) { row.error=String(e).slice(0,300); }
        finally {if(session) await session.release();}
      }
    }
  }
  const frames=1+Math.floor((15*16000-1024)/512);
  const current=new Float32Array(64*frames).map((_,i)=>Math.sin(i)*25);
  const profile=Float32Array.from({length:64},(_,i)=>i-32);
  const mad=Float32Array.from(profile,v=>Math.abs(v/8));
  const map=new Float32Array(current.length);
  const t=performance.now();
  for(let k=0;k<200;k++) for(let b=0;b<64;b++){
    const scale=Math.max(2,1.4826*mad[b]);
    for(let f=0;f<frames;f++){
      const i=b*frames+f;
      map[i]=Math.abs(current[i]-profile[b])/scale;
    }
  }
  return {script_ms,adapter:adapter?.info?.description??null,
    webgpu_available:!!adapter,rows,frames,map_mean_ms:(performance.now()-t)/200,
    map_bytes:map.byteLength,checksum:map.reduce((a,b)=>a+b,0)};
}

async function main(){
  const start=Date.now();
  const browser=await chromium.launch({channel:"chrome",headless:true,args:["--mute-audio"]});
  try {
    const page=await browser.newPage({serviceWorkers:"block"});
    await page.route("**/*",route=>{
      const url=route.request().url();
      if(url===host)return route.fulfill({contentType:"text/html",body:"<!doctype html>"});
      const name=url.slice(host.length);
      if(!url.startsWith(host)||!/^[a-zA-Z0-9.-]+$/.test(name))return route.abort();
      const ext=path.extname(name);
      const file=(name.startsWith("ort")?dist:models)+name;
      if(!fs.existsSync(file)||!fs.statSync(file).isFile())return route.abort();
      return route.fulfill({path:file,contentType:({".wasm":"application/wasm",
        ".mjs":"text/javascript",".js":"text/javascript"})[ext]||"application/octet-stream"});
    });
    await page.goto(host);
    const metrics=await page.evaluate(probe);
    const report={experiment_id:"v4-offline-browser",agent:10,
      git_commit:"b7236529186af4969694fa58a2d613bc6977c717",
      hypothesis:"Measure warm and cold latency and FP16 drift versus FP32",
      dataset:"Archived developer ONNX fixtures",split:"screen development",
      training:"archived",seed:42,enrollment:null,preprocessing:"standardized Mel patches",
      architecture:"V2, V3.1",metrics:"latency, model bytes, error vs Python FP32",
      memory_peak:null,hardware:{cpu:os.cpus()[0].model,logical:os.cpus().length,
        ram_bytes:os.totalmem(),platform:os.platform(),release:os.release()},
      chrome:browser.version(),node:process.version,wasm_threads:1,
      ort:require("../../.cache/exports/node_modules/onnxruntime-web/package.json").version,
      results:metrics,runtime_ms:Date.now()-start,reproduce:"node tools/research/v4_browser.cjs",
      limitations:"Desktop VM only. No audio capture, application or phone measurements.",
      recommendation:"Retain CPU fallback. Benchmark real devices before shipping."};
    fs.writeFileSync("experiments/v4/browser.json",JSON.stringify(report,null,2)+"\n");
    console.log(report.chrome,metrics.script_ms,metrics.map_mean_ms,metrics.webgpu_available);
    for (const r of metrics.rows) console.log(r.provider,r.model,r.machine,r.precision,
      r.error??[r.init_ms,r.cold_ms,r.warm_median_ms,r.max_error].map(x=>x.toPrecision(4)));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
