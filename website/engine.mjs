export const methods = {
  additive: "Additive",
  product: "Product",
  mixed: "Mixed",
  histogram: "Histogram",
};
export const grid = [0.125, 0.375, 0.625, 0.875];
export const domain = grid.flatMap((x) =>
  grid.flatMap((y) => [0, 1].map((c) => [x, y, c])),
);
export const events = {
  same: {
    name: "Same-side coordinates & category 1",
    test: ([x, y, c]) => (x - 0.5) * (y - 0.5) > 0 && c === 1,
    description:
      "Both numeric coordinates are below 0.5, or both are above 0.5, and category is 1.",
  },
  upper: {
    name: "Upper-right quadrant & category 1",
    test: ([x, y, c]) => x > 0.5 && y > 0.5 && c === 1,
    description: "Both numeric coordinates exceed 0.5 and category is 1.",
  },
  marginal: {
    name: "Category 1 · marginal control",
    test: ([x, y, c]) => c === 1,
    description:
      "Category 1 regardless of the numeric coordinates. This checks one marginal, not the relationship.",
  },
};
export function findCell(data, state) {
  const c = data.cells.find(
    (c) =>
      c.n === +state.n &&
      c.rho === +state.rho &&
      c.seed === +state.seed &&
      c.epsilon === state.epsilon,
  );
  if (!c) throw Error("Unknown saved condition");
  return c;
}
export function query(q, event) {
  if (!Object.hasOwn(events, event)) throw Error("Unknown event");
  return q.reduce(
    (sum, v, i) => sum + (events[event].test(domain[i]) ? v : 0),
    0,
  );
}
export function review(data, state, note) {
  const c = findCell(data, state);
  if (!Object.hasOwn(methods, state.method)) throw Error("Unknown method");
  const m = c.methods[state.method];
  const truth = query(c.population, state.query),
    estimate = query(m.q, state.query);
  return {
    schema: 1,
    study: "Coupling Check",
    condition: {
      n: c.n,
      rho: c.rho,
      seed: c.seed,
      epsilon: c.epsilon,
      delta: c.delta,
    },
    method: state.method,
    query: {
      id: state.query,
      name: events[state.query].name,
      true_probability: truth,
      reconstructed_probability: estimate,
      signed_error: estimate - truth,
    },
    reconstruction: m,
    population: c.population,
    note: String(note).slice(0, 3000),
    provenance: {
      protocol_commit: data.protocol_commit,
      first_results_commit: data.first_results_commit,
      first_fits_sha256: data.fits_sha256,
    },
    scope: [
      "Public authored 32-state simulation; not a real confidential-data release.",
      "Nominal epsilon describes one mechanism, not the combined published portfolio.",
      "Histogram has a smaller known support and tighter sensitivity.",
      "A finite-support reconstruction is not unrestricted continuous generation.",
    ],
  };
}
export function noteKey(s) {
  return (
    "coupling-check:v1:" + JSON.stringify([+s.n, +s.rho, +s.seed, s.epsilon])
  );
}
