// The regressor's 535 inputs, in training order. src/bmi/features.py is the source of this order.

export const DISTANCES = [
  [0, 16], [8, 27], [1, 15], [31, 35], [48, 54], [51, 57], [39, 42], [36, 39], [42, 45],
];
// Face width to height, then mouth to nose, as indexes into DISTANCES.
export const RATIOS = [[0, 1], [4, 3]];
export const FAIRFACE_RACES = [
  "White", "Black", "Latino_Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern",
];
export const FAIRFACE_GENDERS = ["Male", "Female"];
export const FAIRFACE_AGES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"];
export const TRAINED_RACES = ["Black", "East Asian", "Latino_Hispanic", "White"];
export const TRAINED_GENDERS = ["Female", "Male"];
export const TRAINED_AGES = ["10-19", "20-29", "3-9", "30-39", "40-49", "50-59"];

const best = (/** @type {ArrayLike<number>} */ values) => {
  let at = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[at]) at = i;
  return at;
};

export function demographics(/** @type {Float32Array} */ logits) {
  if (logits.length !== 18) throw new Error(`FairFace gives 18 values, not ${logits.length}`);
  return {
    race: FAIRFACE_RACES[best(logits.subarray(0, 7))],
    gender: FAIRFACE_GENDERS[best(logits.subarray(7, 9))],
    age: FAIRFACE_AGES[best(logits.subarray(9))],
  };
}

/** @param {ArrayLike<number>} points 68 (x, y) pairs, flattened */
export function landmarkFeatures(points) {
  if (points.length !== 136) throw new Error(`expected 68 landmarks, not ${points.length / 2}`);
  const distances = DISTANCES.map(([a, b]) =>
    Math.hypot(points[2 * a] - points[2 * b], points[2 * a + 1] - points[2 * b + 1]),
  );
  const ratios = RATIOS.map(([top, bottom]) =>
    distances[bottom] ? distances[top] / distances[bottom] : 0,
  );
  return [...distances, ...ratios];
}

export function assemble(
  /** @type {ArrayLike<number>} */ embedding,
  /** @type {number[]} */ landmarks,
  /** @type {{race: string, gender: string, age: string}} */ who,
) {
  const hot = (/** @type {string} */ value, /** @type {string[]} */ columns) =>
    columns.map((column) => Number(column === value));
  const row = Float32Array.from([
    ...Array.from(embedding),
    ...landmarks,
    ...hot(who.race, TRAINED_RACES),
    ...hot(who.gender, TRAINED_GENDERS),
    ...hot(who.age, TRAINED_AGES),
  ]);
  if (row.length !== 535) throw new Error(`expected 535 features, not ${row.length}`);
  return row;
}
