// Runs the browser pipeline in Node on raw pixel files, for comparison with the Python one.
//   node web/test/run.mjs list.json [web-folder]   where list.json is [{file, width, height}]

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

import * as ort from "onnxruntime-web";

import { createPredictor } from "../js/pipeline.js";
import createFaceModule from "../vendor/face.mjs";

export async function nodePredictor(web = new URL("../", import.meta.url)) {
  const manifest = JSON.parse(await readFile(new URL("assets.json", web), "utf8"));
  const load = async (/** @type {string} */ name) => {
    const bytes = new Uint8Array(await readFile(new URL(manifest[name].path, web)));
    const found = createHash("sha256").update(bytes).digest("hex");
    if (found !== manifest[name].sha256) throw new Error(`${name} has changed`);
    return bytes;
  };
  // Emscripten 3.1.6 reaches for these CommonJS names when it finds itself in Node.
  Object.assign(globalThis, {
    require: createRequire(import.meta.url),
    __dirname: new URL("../vendor", import.meta.url).pathname,
  });
  const wasmBinary = await readFile(new URL("../vendor/face.wasm", import.meta.url));
  return createPredictor({ ort, wasm: await createFaceModule({ wasmBinary }), load });
}

if (import.meta.url === pathToFileURL(resolve(process.argv[1] ?? "")).href) {
  const [list, web] = process.argv.slice(2);
  const predict = await nodePredictor(web ? pathToFileURL(`${resolve(web)}/`) : undefined);
  const answers = [];
  for (const { file, width, height } of JSON.parse(await readFile(list, "utf8"))) {
    const data = new Uint8Array(await readFile(file));
    const found = await predict({ data, width, height });
    answers.push(found && { bmi: found.bmi, box: found.box, ...found.demographics, points: found.points });
  }
  process.stdout.write(JSON.stringify(answers));
}
