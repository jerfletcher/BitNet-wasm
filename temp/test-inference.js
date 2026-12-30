const Module = require('../bitnet.js');
const fs = require('fs');
async function main(){
  const m = await Module();
  console.log('module loaded');
  const init = m.ccall('bitnet_init','number',[],[]);
  console.log('init:', init);
  const buf = fs.readFileSync('temp/models/ggml-model-i2_s.gguf');
  console.log('model bytes:', buf.length);
  const ptr = m._malloc(buf.length);
  if(!ptr) throw new Error('malloc failed');
  // chunked copy
  for(let off=0; off<buf.length; off+=0x100000){
    m.HEAPU8.set(buf.subarray(off, Math.min(off+0x100000, buf.length)), ptr+off);
  }
  console.log('copied to wasm');
  const load = m.ccall('bitnet_load_model_from_memory','number',['number','number'],[ptr, buf.length]);
  console.log('load:', load);
  m._free(ptr);
  if(load !== 1){ console.log('LOAD FAILED'); process.exit(2); }
  const outLen = 4096;
  const outPtr = m._malloc(outLen);
  if(!outPtr) throw new Error('malloc out failed');
  const r = m.ccall('bitnet_inference_run','number',['string','number','number'],['The capital of France is', outPtr, outLen]);
  console.log('inference return:', r);
  let out='';
  try { out = m.UTF8ToString(outPtr, outLen); } catch(e){ out='(decode failed: '+e.message+')'; }
  console.log('OUTPUT:', out);
  m._free(outPtr);
  process.exit(0);
}
main().catch(e=>{ console.error('FATAL', e); process.exit(1); });
