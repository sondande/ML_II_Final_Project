// The face finder that aligned the training faces: a port of facenet-pytorch 2.6.0 `detect_face`,
// `extract_face` and `fixed_image_standardization` for one image, keeping only the largest face.

import { area, crop, planes, resize } from "./image.js";

/** @typedef {import("./image.js").Rgb} Rgb */
/** @typedef {{box: number[], score: number, offset: number[]}} Candidate */
/** @typedef {(name: string, data: Float32Array, dims: number[]) => Promise<Record<string, {data: Float32Array, dims: readonly number[]}>>} Run */

const MIN_FACE = 20;
const FACTOR = 0.709;
const THRESHOLDS = [0.6, 0.7, 0.7];
const SIZE = 160;
const MARGIN = 20;

// PyTorch does the box arithmetic in 32 bits. Rounding the same way keeps crops on the same pixels.
const f = Math.fround;

/** Greedy non-maximum suppression. `smaller` divides by the smaller area and counts edge pixels. */
export function nms(
  /** @type {Candidate[]} */ candidates,
  /** @type {number} */ limit,
  smaller = false,
) {
  const one = smaller ? 1 : 0;
  const size = (/** @type {number[]} */ b) => (b[2] - b[0] + one) * (b[3] - b[1] + one);
  const kept = [];
  // Among equal scores, NumPy's suppression keeps the last one and torchvision's the first.
  const ordered = smaller ? [...candidates].reverse() : [...candidates];
  let left = ordered.sort((a, b) => b.score - a.score);
  while (left.length) {
    const [best, ...rest] = left;
    kept.push(best);
    left = rest.filter(({ box }) => {
      const width = Math.max(0, Math.min(box[2], best.box[2]) - Math.max(box[0], best.box[0]) + one);
      const height = Math.max(0, Math.min(box[3], best.box[3]) - Math.max(box[1], best.box[1]) + one);
      const shared = width * height;
      const whole = smaller
        ? Math.min(size(best.box), size(box))
        : size(best.box) + size(box) - shared;
      return shared / whole <= limit;
    });
  }
  return kept;
}

/** Make each box square around its middle. */
function square(/** @type {Candidate} */ { box: [x1, y1, x2, y2], score, offset }) {
  const width = f(x2 - x1);
  const height = f(y2 - y1);
  const side = Math.max(width, height);
  const left = f(f(x1 + f(width * 0.5)) - f(side * 0.5));
  const top = f(f(y1 + f(height * 0.5)) - f(side * 0.5));
  return { box: [left, top, f(left + side), f(top + side)], score, offset };
}

function refine(/** @type {Candidate} */ { box: [x1, y1, x2, y2], score, offset }) {
  const width = f(f(x2 - x1) + 1);
  const height = f(f(y2 - y1) + 1);
  const box = [
    f(x1 + f(offset[0] * width)),
    f(y1 + f(offset[1] * height)),
    f(x2 + f(offset[2] * width)),
    f(y2 + f(offset[3] * height)),
  ];
  return { box, score, offset };
}

/** The first network slides over the picture at several sizes and proposes boxes. */
async function propose(
  /** @type {Float32Array} */ picture,
  /** @type {Rgb} */ image,
  /** @type {Run} */ run,
) {
  const { width, height } = image;
  const found = [];
  let scale = 12 / MIN_FACE;
  for (let side = Math.min(width, height) * scale; side >= 12; side *= FACTOR, scale *= FACTOR) {
    const w = Math.floor(width * scale + 1);
    const h = Math.floor(height * scale + 1);
    const small = area(picture, width, height, w, h).map((v) => (v - 127.5) * 0.0078125);
    const { offsets, scores } = await run("pnet", small, [1, 3, h, w]);
    const [, , rows, cols] = scores.dims;
    const cells = rows * cols;
    const here = [];
    for (let i = 0; i < cells; i++) {
      const score = scores.data[cells + i];
      if (score < THRESHOLDS[0]) continue;
      const x = i % cols;
      const y = Math.floor(i / cols);
      here.push({
        box: [
          Math.floor(f((2 * x + 1) / f(scale))),
          Math.floor(f((2 * y + 1) / f(scale))),
          Math.floor(f((2 * x + 12) / f(scale))),
          Math.floor(f((2 * y + 12) / f(scale))),
        ],
        score,
        offset: [0, 1, 2, 3].map((k) => offsets.data[k * cells + i]),
      });
    }
    found.push(...nms(here, 0.5));
  }
  return nms(found, 0.7).map(({ box: [x1, y1, x2, y2], score, offset }) => {
    const w = f(x2 - x1);
    const h = f(y2 - y1);
    const moved = [
      f(x1 + f(offset[0] * w)),
      f(y1 + f(offset[1] * h)),
      f(x2 + f(offset[2] * w)),
      f(y2 + f(offset[3] * h)),
    ];
    return square({ box: moved, score, offset });
  });
}

/** The second and third networks look at each box again and keep the faces. */
async function check(
  /** @type {Candidate[]} */ candidates,
  /** @type {Float32Array} */ picture,
  /** @type {Rgb} */ { width, height },
  /** @type {Run} */ run,
  /** @type {"rnet"|"onet"} */ name,
) {
  const side = name === "rnet" ? 24 : 48;
  const threshold = THRESHOLDS[name === "rnet" ? 1 : 2];
  const kept = [];
  for (const { box } of candidates) {
    const [x1, y1] = [box[0], box[1]].map((v) => Math.max(1, Math.trunc(v)));
    const x2 = Math.min(width, Math.trunc(box[2]));
    const y2 = Math.min(height, Math.trunc(box[3]));
    if (!(y2 > y1 - 1 && x2 > x1 - 1)) continue;
    const w = x2 - x1 + 1;
    const h = y2 - y1 + 1;
    const piece = new Float32Array(3 * w * h);
    for (let c = 0; c < 3; c++) {
      for (let y = 0; y < h; y++) {
        const start = (c * height + y1 - 1 + y) * width + x1 - 1;
        piece.set(picture.subarray(start, start + w), (c * h + y) * w);
      }
    }
    const input = area(piece, w, h, side, side).map((v) => (v - 127.5) * 0.0078125);
    const { offsets, scores } = await run(name, input, [1, 3, side, side]);
    const score = scores.data[1];
    if (score > threshold) kept.push({ box, score, offset: Array.from(offsets.data) });
  }
  return kept;
}

/** Return the largest face's box in the image's pixels, or null. */
export async function findFace(/** @type {Rgb} */ image, /** @type {Run} */ run) {
  const picture = planes(image, [0, 0, 0], [1, 1, 1]);
  const proposed = await propose(picture, image, run);
  const second = nms(await check(proposed, picture, image, run, "rnet"), 0.7);
  const squared = second.map((c) => square(refine(c)));
  const third = (await check(squared, picture, image, run, "onet")).map(refine);
  const faces = nms(third, 0.7, true);
  const size = (/** @type {number[]} */ b) => (b[2] - b[0]) * (b[3] - b[1]);
  return faces.map((f) => f.box).sort((a, b) => size(b) - size(a))[0] ?? null;
}

/** Cut the face with its margin, resize to 160 pixels and scale it for the embedding network. */
export function alignedFace(/** @type {Rgb} */ image, /** @type {number[]} */ box) {
  const dx = (MARGIN * (box[2] - box[0])) / (SIZE - MARGIN);
  const dy = (MARGIN * (box[3] - box[1])) / (SIZE - MARGIN);
  const cut = [
    Math.trunc(Math.max(box[0] - dx / 2, 0)),
    Math.trunc(Math.max(box[1] - dy / 2, 0)),
    Math.trunc(Math.min(box[2] + dx / 2, image.width)),
    Math.trunc(Math.min(box[3] + dy / 2, image.height)),
  ];
  const face = resize(crop(image, cut), SIZE, SIZE, "bilinear");
  return planes(face, [127.5, 127.5, 127.5], [128, 128, 128]);
}
