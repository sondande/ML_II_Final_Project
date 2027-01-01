// For tests/integration/test_web.py: run one browser function on inputs that Python made.
//   node web/test/kit.mjs JOB.json

import { readFile } from "node:fs/promises";

import * as features from "../js/features.js";
import { area, planes, resize, thumbnail } from "../js/image.js";
import { regressor } from "../js/xgboost.js";

const job = JSON.parse(await readFile(process.argv[2], "utf8"));
const bytes = async () => new Uint8Array(await readFile(job.file));
const image = async () => ({ data: await bytes(), width: job.width, height: job.height });
const out = (/** @type {ArrayLike<number>} */ values) => Array.from(values);

const jobs = {
  thumbnail: async () => thumbnail(await image(), job.side),
  resize: async () => resize(await image(), job.to[0], job.to[1], job.kind),
  area: async () => {
    const input = planes(await image(), [0, 0, 0], [1, 1, 1]);
    return { data: area(input, job.width, job.height, job.to[0], job.to[1]) };
  },
  regress: async () => {
    const score = regressor(JSON.parse(await readFile(job.model, "utf8")));
    return { data: job.rows.map((/** @type {number[]} */ row) => score(Float32Array.from(row))) };
  },
  constants: async () => ({ ...features }),
};
const result = await jobs[/** @type {keyof typeof jobs} */ (job.name)]();
process.stdout.write(JSON.stringify("data" in result ? { ...result, data: out(result.data) } : result));
