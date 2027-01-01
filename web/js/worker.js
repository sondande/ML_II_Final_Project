// Runs the models away from the page, so the screen stays responsive while they work.

import * as ort from "../vendor/ort.wasm.min.mjs";
import createFaceModule from "../vendor/face.mjs";
import { verified } from "./assets.js";
import { createPredictor } from "./pipeline.js";

// Static hosting sends no cross-origin isolation headers, so there is one thread.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;

const say = (/** @type {object} */ message) => self.postMessage(message);
/** @type {Promise<any> | null} */
let ready = null;

async function start() {
  const manifest = await (await fetch(new URL("../assets.json", import.meta.url))).json();
  let done = 0;
  const load = async (/** @type {string} */ name) => {
    const bytes = await verified(manifest[name], new URL("../", import.meta.url));
    say({ kind: "loading", done: ++done, of: Object.keys(manifest).length });
    return bytes;
  };
  return createPredictor({ ort, wasm: await createFaceModule(), load });
}

async function handle(/** @type {any} */ data) {
  try {
    ready ??= start().catch((error) => {
      ready = null; // so that the next photo tries the download again
      throw error;
    });
    const predict = await ready;
    if (data.photo) say({ kind: "answer", id: data.id, found: await predict(data.photo) });
    else say({ kind: "ready" });
  } catch (error) {
    say({ kind: "failed", id: data.id, message: String(error) });
  }
}

// One at a time: a model cannot run twice at once.
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(() => handle(data));
};
