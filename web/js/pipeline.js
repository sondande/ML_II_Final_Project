// From a photo to a BMI estimate, step for step as src/bmi/pipeline.py does it.

import { dlibFaces } from "./dlib.js";
import { assemble, demographics, landmarkFeatures } from "./features.js";
import { planes, resize, thumbnail } from "./image.js";
import { alignedFace, findFace } from "./mtcnn.js";
import { regressor } from "./xgboost.js";

/** @typedef {import("./image.js").Rgb} Rgb */

const MAX_SIDE = 800;
const ALIGN_SIDE = 1600;
const IMAGENET_MEAN = [0.485, 0.456, 0.406].map((v) => v * 255);
const IMAGENET_SPREAD = [0.229, 0.224, 0.225].map((v) => v * 255);

/**
 * @param {object} parts
 * @param {any} parts.ort onnxruntime-web
 * @param {any} parts.wasm the compiled web/wasm/face.cpp
 * @param {(name: string) => Promise<Uint8Array>} parts.load returns a verified model file by name
 */
export async function createPredictor({ ort, wasm, load }) {
  /** @type {Record<string, any>} */
  const sessions = {};
  for (const name of ["pnet", "rnet", "onet", "embedding", "fairface"]) {
    // Optimizing would expand the 16-bit weights when the model loads and hold them that way, which
    // took 280 MB more in Node. Unoptimized, they are expanded only while a layer runs.
    sessions[name] = await ort.InferenceSession.create(await load(name), {
      graphOptimizationLevel: "disabled",
    });
  }
  const faces = dlibFaces(wasm, await load("landmarks"));
  const score = regressor(JSON.parse(new TextDecoder().decode(await load("regressor"))));
  const run = async (
    /** @type {string} */ name,
    /** @type {Float32Array} */ data,
    /** @type {number[]} */ dims,
  ) => sessions[name].run({ input: new ort.Tensor("float32", data, dims) });

  return async function predict(/** @type {Rgb} */ photo) {
    const small = thumbnail(photo, MAX_SIDE);
    const face = faces.detect(small);
    const large = thumbnail(photo, ALIGN_SIDE);
    const aligned = face && (await findFace(large, run));
    if (!face || !aligned) return null;
    const chip = faces.chip(small, face);
    const onChip = faces.detect(chip);
    if (!onChip) return null;
    const points = faces.landmarks(chip, onChip);
    const forFairface = planes(resize(chip, 224, 224), IMAGENET_MEAN, IMAGENET_SPREAD);
    const { logits } = await run("fairface", forFairface, [1, 3, 224, 224]);
    const { embedding } = await run("embedding", alignedFace(large, aligned), [1, 3, 160, 160]);
    const who = demographics(logits.data);
    const row = assemble(embedding.data, landmarkFeatures(points), who);
    const scale = photo.width / small.width;
    const box = [
      Math.max(0, Math.round(face[0] * scale)),
      Math.max(0, Math.round(face[1] * scale)),
      Math.min(photo.width, Math.round(face[2] * scale)),
      Math.min(photo.height, Math.round(face[3] * scale)),
    ];
    return { bmi: score(row), box, chip, points, demographics: who };
  };
}
