#!/bin/bash

# Navigate to the script's directory to ensure relative paths work
cd "$(dirname "$0")"

echo "Building BitNet-WASM..."

# Activate Emscripten SDK environment
echo "Activating Emscripten SDK..."
source emsdk/emsdk_env.sh

# Define source files and include directories with BitNet + WASM safety
C_SOURCES="3rdparty/BitNet/3rdparty/llama.cpp/ggml/src/ggml.c 3rdparty/BitNet/3rdparty/llama.cpp/ggml/src/ggml-quants.c 3rdparty/BitNet/3rdparty/llama.cpp/ggml/src/ggml-alloc.c"
BITNET_SOURCES="src/bitnet_wasm.cpp src/build-info.cpp 3rdparty/BitNet/3rdparty/llama.cpp/ggml/src/ggml-backend.cpp 3rdparty/BitNet/3rdparty/llama.cpp/src/llama.cpp 3rdparty/BitNet/3rdparty/llama.cpp/src/llama-vocab.cpp 3rdparty/BitNet/3rdparty/llama.cpp/src/llama-sampling.cpp 3rdparty/BitNet/3rdparty/llama.cpp/src/llama-grammar.cpp 3rdparty/BitNet/3rdparty/llama.cpp/src/unicode.cpp 3rdparty/BitNet/3rdparty/llama.cpp/src/unicode-data.cpp 3rdparty/BitNet/3rdparty/llama.cpp/common/common.cpp 3rdparty/BitNet/3rdparty/llama.cpp/common/sampling.cpp 3rdparty/BitNet/3rdparty/llama.cpp/common/arg.cpp 3rdparty/BitNet/3rdparty/llama.cpp/common/log.cpp"
INCLUDE_DIRS="-Iinclude -I3rdparty/BitNet/include -I3rdparty/BitNet/3rdparty/llama.cpp/ggml/include -I3rdparty/BitNet/3rdparty/llama.cpp/include -I3rdparty/BitNet/3rdparty/llama.cpp/ggml/src -I3rdparty/BitNet/3rdparty/llama.cpp/common"

# Define compilation flags for BitNet with WASM memory safety
COMPILATION_DEFINES="-DNDEBUG=1 -DGGML_NO_ACCELERATE=1 -DGGML_NO_OPENMP=1 -DGGML_WASM_SINGLE_THREAD=1"

# Add warning suppressions for deprecated C++17 features in upstream code
WARNING_FLAGS="-Wno-deprecated-declarations -Wno-incompatible-pointer-types -Wno-incompatible-pointer-types-discards-qualifiers"

# Output WASM file name
OUTPUT_FILE="bitnet.wasm"
OUTPUT_JS_FILE="bitnet.js" # Emscripten generates a JS loader

# Emscripten compiler flags - Conservative settings for BitNet debugging
EMCC_FLAGS="-O1 -s BUILD_AS_WORKER=0 -s WASM=1 -s MODULARIZE=1 -s EXPORT_ES6=0 -s EXPORTED_RUNTIME_METHODS=['ccall','cwrap','HEAPU8','HEAPU32','HEAPF32','HEAP8','HEAP32','lengthBytesUTF8','stringToUTF8','UTF8ToString'] -s EXPORTED_FUNCTIONS=['_malloc','_free','_bitnet_init','_bitnet_load_model','_bitnet_inference_run','_bitnet_load_model_from_memory','_bitnet_run_inference_simple','_bitnet_is_model_loaded','_bitnet_get_vocab_size','_bitnet_get_embedding_dim','_bitnet_get_num_layers','_bitnet_free_model','_bitnet_cleanup'] -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=512MB -s MAXIMUM_MEMORY=4GB -s FORCE_FILESYSTEM=1 -s STACK_SIZE=32MB -s DISABLE_EXCEPTION_CATCHING=0 -s ASSERTIONS=1 -s USE_PTHREADS=0 -s PTHREAD_POOL_SIZE=0 --bind -s ERROR_ON_UNDEFINED_SYMBOLS=0 -s MALLOC=emmalloc -s NO_EXIT_RUNTIME=1 -s WASM_BIGINT=1"

echo "Using real GGML and BitNet sources from 3rdparty folders..."

python3 scripts/patch-common-utf8.py || exit 1

echo "Compiling C sources with emcc..."
mkdir -p temp/build
for f in $C_SOURCES; do
  out="temp/build/$(basename "$f" .c).o"
  emcc -O1 $WARNING_FLAGS $COMPILATION_DEFINES $INCLUDE_DIRS -c "$f" -o "$out" > emcc_stdout.log 2> emcc_stderr.log || { echo "C compile failed: $f"; cat emcc_stderr.log; exit 1; }
done
echo "Compiling/linking with em++..."
em++ $EMCC_FLAGS $WARNING_FLAGS $COMPILATION_DEFINES $INCLUDE_DIRS $BITNET_SOURCES temp/build/ggml.o temp/build/ggml-quants.o temp/build/ggml-alloc.o -o $OUTPUT_JS_FILE > emcc_stdout.log 2> emcc_stderr.log
EMCC_EXIT_CODE=$?
echo "em++ exit code: $EMCC_EXIT_CODE"
echo "--- emcc stderr ---"
cat emcc_stderr.log
echo "--- end emcc stderr ---"
echo "--- emcc stdout ---"
cat emcc_stdout.log
echo "--- end emcc stdout ---"

if [ $EMCC_EXIT_CODE -eq 0 ] && [ -f "$OUTPUT_FILE" ] && [ -f "$OUTPUT_JS_FILE" ]; then
    echo "Build successful!"
    echo "Output files: $OUTPUT_JS_FILE, $OUTPUT_FILE"
else
    echo "Build failed. Please check the output from emcc."
    exit 1
fi

echo "Build script finished."
