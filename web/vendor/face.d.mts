// The compiled web/wasm/face.cpp: Emscripten's module, used only through web/js/dlib.js.
declare const createFaceModule: (options?: { wasmBinary?: Uint8Array }) => Promise<any>;
export default createFaceModule;
