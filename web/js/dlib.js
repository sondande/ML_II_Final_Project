// Calls into web/wasm/face.cpp, copying images in and results out.

/** @typedef {import("./image.js").Rgb} Rgb */

export const CHIP = 300;
const PADDING = 0.25;

export function dlibFaces(/** @type {any} */ wasm, /** @type {Uint8Array} */ model) {
  const give = (/** @type {number} */ bytes, /** @type {(at: number) => any} */ use) => {
    const at = wasm._malloc(bytes);
    try {
      return use(at);
    } finally {
      wasm._free(at);
    }
  };
  give(model.length, (at) => {
    wasm.HEAPU8.set(model, at);
    wasm._load(at, model.length);
  });
  const withImage = (/** @type {Rgb} */ image, /** @type {(at: number) => any} */ use) =>
    give(image.data.length, (at) => {
      wasm.HEAPU8.set(image.data, at);
      return use(at);
    });
  const ints = (/** @type {number} */ at, /** @type {number} */ count) =>
    Array.from(wasm.HEAP32.subarray(at / 4, at / 4 + count));

  return {
    /** The largest face as [left, top, right, bottom], or null. */
    detect: (/** @type {Rgb} */ image) =>
      withImage(image, (pixels) =>
        give(16, (out) =>
          wasm._detect(pixels, image.width, image.height, out) ? ints(out, 4) : null,
        ),
      ),
    landmarks: (/** @type {Rgb} */ image, /** @type {number[]} */ rect) =>
      withImage(image, (pixels) =>
        give(16, (box) => {
          wasm.HEAP32.set(rect, box / 4);
          return give(136 * 4, (out) => {
            wasm._landmarks(pixels, image.width, image.height, box, out);
            return ints(out, 136);
          });
        }),
      ),
    chip: (/** @type {Rgb} */ image, /** @type {number[]} */ rect) =>
      withImage(image, (pixels) =>
        give(16, (box) => {
          wasm.HEAP32.set(rect, box / 4);
          return give(CHIP * CHIP * 3, (out) => {
            wasm._chip(pixels, image.width, image.height, box, CHIP, PADDING, out);
            return { data: wasm.HEAPU8.slice(out, out + CHIP * CHIP * 3), width: CHIP, height: CHIP };
          });
        }),
      ),
  };
}
