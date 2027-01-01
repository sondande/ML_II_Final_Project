# Code from others

| Files | From | Licence |
|---|---|---|
| `face.mjs`, `face.wasm` | dlib 20.0.1, built with `web/wasm/build.sh` and Emscripten 3.1.6 | Boost Software License 1.0 |
| `ort*` (but not the `.d.mts`) | onnxruntime-web 1.31.1, copied by `npm run vendor` | MIT |

The model files have terms of their own, which the code licences do not cover. As far as we know, the dlib 68-point landmark model's training data excludes commercial use. Check each model's terms before using this for anything but study.
