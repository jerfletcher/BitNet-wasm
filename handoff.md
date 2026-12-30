## Summary
Fixed heap-resize abort: build.sh INITIAL_MEMORY 4096MB -> 512MB (MAXIMUM_MEMORY=4GB, ALLOW_MEMORY_GROWTH=1, STACK_SIZE=32MB, emmalloc, no GGML_USE_BITNET / ggml-bitnet-lut / mad all retained as prior patches). Rebuilt with emsdk via local `emsdk` symlink to /tmp/opencode/emsdk. Heap abort at _emscripten_resize_heap / initRuntime is gone; model metadata loads. Inference still fails later: `memory access out of bounds` during tensor load after MEMFS model write. Harness already frees the 1.18GB _malloc buffer immediately after the load call returns (temp/test-inference.js:19) — that is too late: during load, input buffer (1.18GB) + MEMFS copy (1.18GB) + model tensors coexist in the 4GB wasm32 heap.

## Decisions Made
- Only build.sh memory cap changed in this milestone; no source/harness change attempted for the remaining failure.
- Test harness retained as-is (single official BitNet b1.58 i2_s GGUF, temp/models/ggml-model-i2_s.gguf only).
- Committing pre-existing uncommitted prior patches (src/bitnet_wasm.cpp MEMFS-remove / n_ctx=256, scripts/patch-common-utf8.py, temp/test-inference.js) alongside regenerated bitnet.js/bitnet.wasm so the branch is self-consistent.

## Verification Evidence
- Build: `bash build.sh` -> exit 0, "Build successful!" (em++ exit code 0; warnings only, incl. undefined ggml_gemm_q4_0_* / ggml_vec_dot_i2_i8_s symbols).
- Inference: `node temp/test-inference.js` -> exit 1. Log temp/scratch-inference4.log: init succeeded, model metadata parsed (bitnet-b1.58, 332 tensors, I2_S), then `FATAL RuntimeError: memory access out of bounds` at wasm-function[300] via bitnet_load_model_from_memory (temp/test-inference.js:17). No coherent generation.

## Next Steps
1. Eliminate the duplicate copy: add a path-based loader export (bitnet_load_model_path) that skips the MEMFS write when the file is already present, and change the harness to write the GGUF directly into MEMFS via Module.FS in chunks (no _malloc 1.18GB buffer). This removes one full copy during load.
2. Rebuild and rerun `node temp/test-inference.js`; expect load to succeed within 4GB (single MEMFS copy + tensors). If still OOB, reduce params further (n_ctx already 256, n_batch 16) or investigate ggml tensor allocation failure.
3. Only then verify coherent generation for "The capital of France is".

## Cited Artifacts
- path: build.sh
- path: bitnet.js
- path: bitnet.wasm
- path: src/bitnet_wasm.cpp
- path: temp/test-inference.js
- path: temp/scratch-inference4.log
- path: temp/scratch-inference3.log
- key: m0_9d8_vPd7
