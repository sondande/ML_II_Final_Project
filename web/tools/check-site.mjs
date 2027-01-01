// The build step: nothing is compiled when the site is served, so check that what is served is whole.

import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

const web = new URL("../", import.meta.url);
const read = (/** @type {string} */ path) => readFile(new URL(path, web));
const digest = (/** @type {Buffer} */ bytes) => createHash("sha256").update(bytes).digest("hex");
const problems = [];

const manifest = JSON.parse(String(await read("assets.json")));
for (const { path, sha256 } of Object.values(manifest)) {
  if (digest(await read(path)) !== sha256) problems.push(`${path} is not the file in assets.json`);
}

// The runtime in vendor/ is a copy of the version in package-lock.json. `npm run vendor` renews it.
for (const name of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  const installed = await read(`../node_modules/onnxruntime-web/dist/${name}`);
  if (digest(await read(`vendor/${name}`)) !== digest(installed)) problems.push(`vendor/${name} is stale`);
}

// Everything the page and its manifest name must exist.
const named = [
  ...String(await read("index.html")).matchAll(/(?:href|src)="([^"]+)"/g),
  ...String(await read("manifest.webmanifest")).matchAll(/"src": "([^"]+)"/g),
];
for (const [, path] of named) await read(path).catch(() => problems.push(`${path} is missing`));

for (const problem of problems) process.stderr.write(`${problem}\n`);
process.exitCode = problems.length ? 1 : 0;
