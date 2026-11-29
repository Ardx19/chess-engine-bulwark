#!/usr/bin/env bash
# Build the browser engine (WebAssembly) into web/public/engine/: bulwark.js + bulwark.wasm + bulwark.data (the net).
# Needs the Emscripten SDK: git clone https://github.com/emscripten-core/emsdk ~/tools/emsdk && ~/tools/emsdk/emsdk install latest
set -euo pipefail
cd "$(dirname "$0")/.."
source "${EMSDK:-$HOME/tools/emsdk}/emsdk_env.sh" > /dev/null 2>&1
NET=${NET:-nets/n4x/net-d4c4338d.nnue}
OUT=web/public/engine
B=build-wasm
mkdir -p "$OUT" "$B"
emcc -O2 -w -msimd128 -D__ENDIAN_DEFINED=1 -D_LITTLE_ENDIAN=1234 -D_BIG_ENDIAN=4321 -D_BYTE_ORDER=1234 -c third_party/pyrrhic/tbprobe.c -Ithird_party/pyrrhic -o "$B/tbprobe.o"
em++ -O3 -DNDEBUG -std=c++20 -msimd128 -Isrc -Ithird_party/pyrrhic \
  src/main.cpp src/bitboard.cpp src/position.cpp src/movegen.cpp src/perft.cpp src/tt.cpp src/eval.cpp \
  src/search.cpp src/bench.cpp src/tablebase.cpp src/nnue.cpp "$B/tbprobe.o" \
  -sENVIRONMENT=worker -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB -sSTACK_SIZE=8MB \
  -sEXPORTED_FUNCTIONS=_main,_uci -sEXPORTED_RUNTIME_METHODS=ccall \
  --preload-file "$NET@/net.nnue" -o "$OUT/bulwark.js"
ls -la "$OUT"
