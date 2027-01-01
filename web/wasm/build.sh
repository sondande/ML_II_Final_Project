#!/bin/sh
# Builds web/vendor/face.mjs and face.wasm. Needs Emscripten (built with 3.1.6) and dlib's source.
#   web/wasm/build.sh path/to/dlib-20.0.1
set -eu
dlib="$1"
out="$(dirname "$0")/../vendor"
emcc -O3 -std=c++17 -msimd128 -msse4.1 -fexceptions \
  -DDLIB_NO_GUI_SUPPORT -DNDEBUG \
  -I "$dlib" "$dlib/dlib/all/source.cpp" "$(dirname "$0")/face.cpp" \
  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH -sFILESYSTEM=0 \
  -sEXPORTED_FUNCTIONS=_load,_detect,_landmarks,_chip,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 \
  -o "$out/face.mjs"
