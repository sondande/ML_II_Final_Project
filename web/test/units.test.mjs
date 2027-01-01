import assert from "node:assert/strict";
import { test } from "node:test";

import { verified } from "../js/assets.js";
import { assemble, demographics, landmarkFeatures } from "../js/features.js";
import { crop, thumbnail } from "../js/image.js";
import { nms } from "../js/mtcnn.js";
import { regressor } from "../js/xgboost.js";

const blank = (/** @type {number} */ width, /** @type {number} */ height) => ({
  data: new Uint8Array(width * height * 3),
  width,
  height,
});

test("the inputs come in the order the model was trained on", () => {
  const who = { race: "White", gender: "Male", age: "30-39" };
  const row = assemble(new Float32Array(512).fill(2), new Array(11).fill(3), who);
  assert.equal(row.length, 535);
  assert.deepEqual(Array.from(row.slice(523, 529)), [0, 0, 0, 1, 0, 1]);
  assert.equal(row.slice(529).indexOf(1), 3);
});

test("a category the model never saw sets no column", () => {
  const who = { race: "Indian", gender: "Male", age: "70+" };
  const row = assemble(new Float32Array(512), new Array(11).fill(0), who);
  assert.deepEqual(Array.from(row.slice(523, 527)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(row.slice(529)), [0, 0, 0, 0, 0, 0]);
});

test("the strongest value in each FairFace group wins", () => {
  const logits = new Float32Array(18);
  logits[3] = logits[8] = logits[12] = 1;
  assert.deepEqual(demographics(logits), { race: "East Asian", gender: "Female", age: "20-29" });
  assert.throws(() => demographics(new Float32Array(7)), /18 values/);
});

test("landmark distances and ratios", () => {
  const points = new Array(136).fill(0);
  points[32] = 60; // point 16, x: the jaw is 60 wide
  points[55] = 30; // point 27, y: the face is 30 high
  const found = landmarkFeatures(points);
  assert.equal(found[0], 60);
  assert.equal(found[9], 2);
  assert.equal(found[10], 0); // no nose, so no ratio, and no division by zero
  assert.throws(() => landmarkFeatures([1, 2]), /68 landmarks/);
});

test("among equal scores the final suppression keeps the last, as NumPy's does", () => {
  const first = { box: [0, 0, 10, 10], score: 1, offset: [] };
  const last = { box: [1, 1, 11, 11], score: 1, offset: [] };
  assert.equal(nms([first, last], 0.5, true)[0], last);
  assert.equal(nms([first, last], 0.5)[0], first);
});

test("a tree sum starts from the base score", () => {
  const leaf = (/** @type {number} */ value) => ({
    left_children: [-1],
    right_children: [-1],
    split_indices: [0],
    split_conditions: [value],
  });
  const model = {
    learner: {
      learner_model_param: { base_score: "[2.5E0]" },
      gradient_booster: { model: { trees: [leaf(1), leaf(0.25)] } },
    },
  };
  assert.equal(regressor(model)(new Float32Array(1)), 3.75);
});

test("a thumbnail keeps the shape and never enlarges", () => {
  const small = blank(20, 10);
  assert.equal(thumbnail(small, 800), small);
  const { width, height } = thumbnail(blank(4000, 3000), 800);
  assert.deepEqual([width, height], [800, 600]);
  assert.deepEqual([crop(small, [2, 3, 7, 9]).width, crop(small, [2, 3, 7, 9]).height], [5, 6]);
});

test("a model file that does not match its hash is refused", async (context) => {
  context.mock.method(globalThis, "fetch", async () => new Response("not a model"));
  const asset = { path: "model.onnx", sha256: "0".repeat(64) };
  await assert.rejects(verified(asset, new URL("http://site.invalid/")), /not the file/);
});
