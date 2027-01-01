// Evaluates the committed XGBoost JSON model: a sum of regression trees plus a starting value.

export function regressor(/** @type {any} */ model) {
  const start = Number(String(model.learner.learner_model_param.base_score).replace(/[[\]]/g, ""));
  const trees = model.learner.gradient_booster.model.trees;
  return (/** @type {Float32Array} */ row) => {
    let sum = Math.fround(start);
    for (const tree of trees) {
      let node = 0;
      while (tree.left_children[node] !== -1) {
        const value = row[tree.split_indices[node]];
        const left = value < Math.fround(tree.split_conditions[node]);
        node = left ? tree.left_children[node] : tree.right_children[node];
      }
      sum = Math.fround(sum + Math.fround(tree.split_conditions[node]));
    }
    return sum;
  };
}
