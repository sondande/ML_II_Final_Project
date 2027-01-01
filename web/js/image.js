// Image operations that give the same pixels as Pillow and PyTorch, which the models were fed with.

/** @typedef {{data: Uint8Array, width: number, height: number}} Rgb */

const FILTERS = {
  bilinear: { support: 1, weight: (/** @type {number} */ x) => Math.max(0, 1 - Math.abs(x)) },
  bicubic: {
    support: 2,
    weight: (/** @type {number} */ x) => {
      const a = -0.5;
      const d = Math.abs(x);
      if (d < 1) return ((a + 2) * d - (a + 3)) * d * d + 1;
      return d < 2 ? (((d - 5) * d + 8) * d - 4) * a : 0;
    },
  },
};

/** The source pixels and weights that make each output pixel along one side, as Pillow picks them. */
function weights(/** @type {number} */ from, /** @type {number} */ to, /** @type {"bilinear"|"bicubic"} */ kind) {
  const { support, weight } = FILTERS[kind];
  const scale = from / to;
  const stretch = Math.max(scale, 1);
  return Array.from({ length: to }, (_, i) => {
    const center = (i + 0.5) * scale;
    const first = Math.max(0, Math.floor(center - support * stretch + 0.5));
    const last = Math.min(from, Math.floor(center + support * stretch + 0.5));
    const values = [];
    for (let p = first; p < last; p++) values.push(weight((p - center + 0.5) / stretch));
    const total = values.reduce((a, b) => a + b, 0);
    return { first, values: values.map((v) => v / total) };
  });
}

/** Resize with antialiasing, across and then down, rounding to bytes after each pass. */
export function resize(
  /** @type {Rgb} */ image,
  /** @type {number} */ width,
  /** @type {number} */ height,
  /** @type {"bilinear"|"bicubic"} */ kind = "bilinear",
) {
  const across = new Uint8ClampedArray(width * image.height * 3);
  weights(image.width, width, kind).forEach(({ first, values }, x) => {
    for (let y = 0; y < image.height; y++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < values.length; k++) {
          sum += values[k] * image.data[(y * image.width + first + k) * 3 + c];
        }
        across[(y * width + x) * 3 + c] = sum;
      }
    }
  });
  const out = new Uint8ClampedArray(width * height * 3);
  weights(image.height, height, kind).forEach(({ first, values }, y) => {
    for (let x = 0; x < width * 3; x++) {
      let sum = 0;
      for (let k = 0; k < values.length; k++) sum += values[k] * across[(first + k) * width * 3 + x];
      out[y * width * 3 + x] = sum;
    }
  });
  return { data: new Uint8Array(out.buffer), width, height };
}

/** Average whole blocks of pixels, which Pillow does first when shrinking a very large photo. */
function reduce(/** @type {Rgb} */ image, /** @type {number} */ factor) {
  const width = Math.ceil(image.width / factor);
  const height = Math.ceil(image.height / factor);
  const data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        let count = 0;
        for (let j = y * factor; j < Math.min(image.height, (y + 1) * factor); j++) {
          for (let i = x * factor; i < Math.min(image.width, (x + 1) * factor); i++) {
            sum += image.data[(j * image.width + i) * 3 + c];
            count++;
          }
        }
        data[(y * width + x) * 3 + c] = Math.round(sum / count);
      }
    }
  }
  return { data, width, height };
}

/** Pillow's `thumbnail`: fit inside a square of `side`, keeping the shape, never enlarging. */
export function thumbnail(/** @type {Rgb} */ image, /** @type {number} */ side) {
  if (image.width <= side && image.height <= side) return image;
  const aspect = image.width / image.height;
  const nearest = (/** @type {number} */ n, /** @type {(v: number) => number} */ error) =>
    Math.max(1, error(Math.floor(n)) <= error(Math.ceil(n)) ? Math.floor(n) : Math.ceil(n));
  let width = side;
  let height = side;
  if (aspect <= 1) width = nearest(side * aspect, (n) => Math.abs(aspect - n / side));
  else height = nearest(side / aspect, (n) => (n === 0 ? 0 : Math.abs(aspect - side / n)));
  const factor = Math.max(1, Math.floor(Math.min(image.width / width, image.height / height) / 2));
  return resize(factor > 1 ? reduce(image, factor) : image, width, height, "bicubic");
}

export function crop(
  /** @type {Rgb} */ image,
  /** @type {number[]} */ [left, top, right, bottom],
) {
  const width = right - left;
  const height = bottom - top;
  const data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    const start = ((top + y) * image.width + left) * 3;
    data.set(image.data.subarray(start, start + width * 3), y * width * 3);
  }
  return { data, width, height };
}

/** Channel planes of floats, each channel scaled as `(value - mean) / spread`. */
export function planes(
  /** @type {Rgb} */ image,
  /** @type {number[]} */ mean,
  /** @type {number[]} */ spread,
) {
  const size = image.width * image.height;
  const out = new Float32Array(size * 3);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < size; i++) out[c * size + i] = (image.data[i * 3 + c] - mean[c]) / spread[c];
  }
  return out;
}

/** PyTorch's `interpolate(mode="area")` on channel planes. */
export function area(
  /** @type {Float32Array} */ source,
  /** @type {number} */ width,
  /** @type {number} */ height,
  /** @type {number} */ toWidth,
  /** @type {number} */ toHeight,
) {
  const out = new Float32Array(3 * toWidth * toHeight);
  const span = (/** @type {number} */ i, /** @type {number} */ from, /** @type {number} */ to) => [
    Math.floor((i * from) / to),
    Math.ceil(((i + 1) * from) / to),
  ];
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < toHeight; y++) {
      const [top, bottom] = span(y, height, toHeight);
      for (let x = 0; x < toWidth; x++) {
        const [left, right] = span(x, width, toWidth);
        let sum = 0;
        for (let j = top; j < bottom; j++) {
          for (let i = left; i < right; i++) sum += source[(c * height + j) * width + i];
        }
        out[(c * toHeight + y) * toWidth + x] = sum / ((bottom - top) * (right - left));
      }
    }
  }
  return out;
}
