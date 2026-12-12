import fs from "node:fs";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";
import {
  findCell,
  review,
  query,
  methods,
  domain,
} from "../website/engine.mjs";
const data = JSON.parse(fs.readFileSync("website/evidence.json"));
assert.deepEqual(
  JSON.parse(gunzipSync(fs.readFileSync("website/evidence.json.gz"))),
  data,
);
const sources = fs
  .readFileSync("results/first-fits.jsonl", "utf8")
  .trim()
  .split("\n")
  .map(JSON.parse);
assert.equal(sources.length, 216);
let count = 0;
for (const c of sources) {
  const state = {
    n: c.n,
    rho: c.rho,
    seed: c.seed,
    epsilon: c.epsilon,
    method: "product",
    query: "same",
  };
  const p = findCell(data, state);
  assert.deepEqual(p.population, c.population);
  for (const method of Object.keys(methods)) {
    const expected = structuredClone(c.methods[method]);
    delete expected.raw_mean;
    delete expected.released_mean;
    if (expected.solver) delete expected.solver.gradient;
    assert.deepEqual(p.methods[method], expected);
    for (const event of ["same", "upper", "marginal"]) {
      state.method = method;
      state.query = event;
      const r = review(data, state, "A note");
      const truth = c.population.reduce(
        (s, v, i) =>
          s +
          (event === "same"
            ? (domain[i][0] - 0.5) * (domain[i][1] - 0.5) > 0 &&
              domain[i][2] === 1
              ? v
              : 0
            : event === "upper"
              ? domain[i][0] > 0.5 && domain[i][1] > 0.5 && domain[i][2] === 1
                ? v
                : 0
              : domain[i][2] === 1
                ? v
                : 0),
        0,
      );
      assert.equal(r.query.true_probability, truth);
      assert.equal(r.query.reconstructed_probability, query(expected.q, event));
      assert.deepEqual(r.reconstruction, expected);
      count++;
    }
  }
}
const rows = [];
for (const n of [128, 512, 2048])
  for (const rho of [-0.8, 0, 0.8])
    for (const eps of [0.3, 1, null])
      for (let seed = 0; seed < 8; seed++) {
        const c = findCell(data, { n, rho, epsilon: eps, seed }),
          m = c.methods.product.metrics;
        const a = query(c.population, "same"),
          b = query(c.methods.product.q, "same");
        rows.push(
          [
            n,
            rho,
            eps === null ? "none" : eps,
            seed,
            (100 * a).toFixed(2) + "%",
            (100 * b).toFixed(2) + "%",
            (b - a > 0 ? "+" : "") +
              (100 * (b - a)).toFixed(2) +
              " percentage points",
            ...[
              "tv",
              "numeric_marginal_tv",
              "categorical_marginal_tv",
              "coupling_abs_error",
            ].map((k) => m[k].toFixed(3)),
          ].join("|"),
        );
      }
let hash = 2166136261;
for (const ch of rows.join("\n"))
  hash = Math.imul(hash ^ ch.charCodeAt(0), 16777619) >>> 0;
assert.equal(hash, 2084469262);
console.log(
  JSON.stringify({
    status: "pass",
    review_states: count,
    native_conditions: 216,
    native_digest: hash,
  }),
);
