import {
  methods,
  events,
  domain,
  grid,
  findCell,
  query,
  review,
  noteKey,
} from "./engine.mjs";
const $ = (id) => document.getElementById(id),
  state = {
    n: 512,
    rho: 0.8,
    epsilon: 1,
    seed: 0,
    method: "product",
    query: "same",
  };
let data, timer, undo;
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const f = (x, d = 3) => Number(x).toFixed(d),
  pct = (x) => (100 * x).toFixed(2) + "%";
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = motion.matches ? "Use Next seed" : "Play seeds";
  $("play").disabled = motion.matches;
}
function note() {
  try {
    return localStorage.getItem(noteKey(state)) || "";
  } catch {
    $("note-status").textContent =
      "Browser storage is unavailable. Export to keep your note.";
    return "";
  }
}
function loadNote() {
  $("note-status").textContent = "";
  $("note").value = note();
  undo = null;
  $("undo").disabled = true;
}
function heatmap(q, title) {
  let s = `<svg viewBox="0 0 460 265" role="img" aria-label="${title}; numeric table available"><text x="125" y="24" fill="#3c2e24" text-anchor="middle">Category 0</text><text x="345" y="24" fill="#3c2e24" text-anchor="middle">Category 1</text>`;
  for (let c = 0; c < 2; c++) {
    const base = 35 + 220 * c;
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 4; j++) {
        const v = q[(i * 4 + j) * 2 + c],
          alpha = Math.min(1, v / 0.12);
        const low = [239, 224, 203],
          high = c ? [166, 61, 23] : [40, 84, 126],
          rgb = low.map((a, k) => Math.round(a + (high[k] - a) * alpha));
        s += `<rect x="${base + i * 43}" y="${40 + (3 - j) * 43}" width="40" height="40" rx="1" fill="rgb(${rgb.join(",")})"><title>x1=${grid[i]}, x2=${grid[j]}, category${c}: ${pct(v)}</title></rect>`;
      }
    for (let i = 0; i < 4; i++)
      s += `<text x="${base + i * 43 + 20}" y="230" text-anchor="middle" fill="#66513f">${grid[i]}</text><text x="${base - 7}" y="${40 + (3 - i) * 43 + 24}" text-anchor="end" fill="#66513f">${grid[i]}</text>`;
  }
  return s + "</svg>";
}
function primaryPlot() {
  const vals = data.summary.primary.paired_seed_differences,
    L = 50,
    W = 390,
    H = 135,
    x = (v) => L + ((v + 0.25) / 0.25) * (W - L - 20);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Eight primary product-minus-additive TV differences; all below zero"><line x1="${x(0)}" x2="${x(0)}" y1="8" y2="110" stroke="#66513f"/>`;
  for (const [i, v] of vals.entries())
    s += `<text x="25" y="${16 + i * 12}" fill="#66513f">${i}</text><line x1="${x(v)}" x2="${x(0)}" y1="${12 + i * 12}" y2="${12 + i * 12}" stroke="#b8a28c"/><circle cx="${x(v)}" cy="${12 + i * 12}" r="3" fill="#aa3e16"/>`;
  for (const v of [-0.25, -0.125, 0])
    s += `<text x="${x(v)}" y="130" text-anchor="middle" fill="#66513f">${f(v, 3)}</text>`;
  return s + "</svg>";
}
function bars(a, b) {
  const x = (v) => Math.max(0, Math.min(1, v)) * 350;
  return `<svg viewBox="0 0 410 90" role="img" aria-label="True and reconstructed query probability"><text x="0" y="15" fill="#66513f">True</text><rect x="0" y="22" width="${x(a)}" height="12" fill="#3c2e24"/><text x="0" y="55" fill="#66513f">Reconstruction</text><rect x="0" y="62" width="${x(b)}" height="12" fill="#aa3e16"/></svg>`;
}
function draw() {
  const c = findCell(data, state),
    m = c.methods[state.method],
    truth = query(c.population, state.query),
    estimate = query(m.q, state.query);
  for (const [id, val] of Object.entries({
    n: state.n,
    rho: state.rho,
    epsilon: state.epsilon === null ? "none" : state.epsilon,
    seed: state.seed,
  }))
    $(id).value = String(val);
  for (const b of $("methods").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset.method === state.method));
    $("tv-" + b.dataset.method).textContent =
      f(c.methods[b.dataset.method].metrics.tv) + " TV";
  }
  for (const b of $("queries").querySelectorAll("button"))
    b.setAttribute("aria-pressed", String(b.dataset.query === state.query));
  $("condition").textContent =
    `${c.n} training rows · coupling ${c.rho > 0 ? "+" : ""}${c.rho} · nominal ε ${c.epsilon === null ? "∞" : c.epsilon} · seed ${c.seed}`;
  $("seed-readout").textContent = `Seed ${c.seed}/7`;
  $("previous").disabled = c.seed === 0;
  $("next").disabled = c.seed === 7;
  $("truth").innerHTML = heatmap(c.population, "True joint probabilities");
  $("estimate").innerHTML = heatmap(
    m.q,
    methods[state.method] + " joint probabilities",
  );
  $("estimate-name").textContent = methods[state.method] + " reconstruction";
  $("solver").textContent = m.solver
    ? m.solver.success
      ? `Convex fit · ${m.solver.iterations} iterations`
      : `Solver flag ${m.solver.status} · inspect evidence`
    : "Simplex-projected histogram";
  $("query-values").innerHTML =
    `<div><dt>True probability</dt><dd>${pct(truth)}</dd></div><div><dt>Reconstructed</dt><dd>${pct(estimate)}</dd></div><div><dt>Signed query error</dt><dd>${estimate - truth > 0 ? "+" : ""}${f(100 * (estimate - truth), 2)} percentage points</dd></div>`;
  $("query-bars").innerHTML = bars(truth, estimate);
  $("query-explanation").textContent = events[state.query].description;
  $("metrics").innerHTML =
    `<div><dt>Joint TV · lower is better</dt><dd>${f(m.metrics.tv)}</dd></div><div><dt>Numeric marginal TV</dt><dd>${f(m.metrics.numeric_marginal_tv)}</dd></div><div><dt>Categorical marginal TV</dt><dd>${f(m.metrics.categorical_marginal_tv)}</dd></div><div><dt>Coupling error</dt><dd>${f(m.metrics.coupling_abs_error)}</dd></div>`;
  $("method-limit").textContent =
    state.method === "histogram"
      ? "Histogram advantage: 32 known public bins and tighter sensitivity √2/n; RFF methods release 128 coordinates at a common bound 2/n."
      : "All RFF methods release 128 coordinates at the same conservative sensitivity 2/n. Equal dimension does not imply equal computation or optimal privacy calibration.";
  const r = data.neural.find(
    (r) => r.seed === c.seed && r.method === state.method,
  );
  const relevant = c.n === 512 && c.rho === 0.8 && c.epsilon === 1 && r;
  $("neural-result").innerHTML =
    relevant && r.status === "complete"
      ? `<h3>${methods[state.method]} · saved seed ${c.seed}</h3><p>Snapped TV ${f(r.metrics.tv)} · numeric snap MSE ${f(r.mean_numeric_snap_squared_distance, 5)} · soft category entropy ${f(r.mean_soft_category_entropy)}.</p><p class="fine">Raw training objective, not a direct measure of joint fidelity. The final curve point is step 600; no best checkpoint was selected.</p>${lossPlot(r.curve)}`
      : '<p class="fine">No neural fit is implied for this selected condition/method. Use the button above for the registered neural-check condition.</p>';
}
function lossPlot(curve) {
  const max = Math.max(...curve.map((v) => v.loss)),
    W = 640,
    H = 190,
    L = 55,
    T = 20,
    B = 32,
    x = (v) => L + (v / 600) * (W - L - 20),
    y = (v) => T + (1 - v / (max || 1)) * (H - T - B);
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Saved neural training loss across 600 steps"><line x1="${L}" x2="${W - 20}" y1="${H - B}" y2="${H - B}" stroke="#b8a28c"/><text x="${L - 7}" y="${T + 5}" text-anchor="end" fill="#66513f">${f(max, 2)}</text><text x="${L - 7}" y="${H - B}" text-anchor="end" fill="#66513f">0</text><polyline points="${curve.map((v) => x(v.step) + "," + y(v.loss)).join(" ")}" fill="none" stroke="#aa3e16" stroke-width="2.5"/><text x="${L}" y="${H - 6}" fill="#66513f">Step 1</text><text x="${W - 20}" y="${H - 6}" text-anchor="end" fill="#66513f">600</text></svg>`;
}
function table(head, rows, caption) {
  return `<div class="table-wrap" tabindex="0" role="region" aria-label="${caption}"><table><caption>${caption}</caption><thead><tr>${head.map((v) => `<th scope="col">${v}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => "<tr>" + row.map((v, i) => (i ? `<td>${v}</td>` : `<th scope="row">${v}</th>`)).join("") + "</tr>").join("")}</tbody></table></div>`;
}
function numbers() {
  const c = findCell(data, state);
  $("numeric-condition").textContent = $("condition").textContent;
  $("numeric-body").innerHTML =
    "<h3>Four methods and controls</h3>" +
    table(
      [
        "Method",
        "Joint TV",
        "Numeric TV",
        "Category TV",
        "Coupling error",
        "Rule accuracy",
      ],
      Object.entries(c.methods).map(([name, m]) => [
        methods[name],
        ...[
          "tv",
          "numeric_marginal_tv",
          "categorical_marginal_tv",
          "coupling_abs_error",
          "population_rule_accuracy",
        ].map((k) => f(m.metrics[k], 5)),
      ]),
      "Saved method metrics; reconstruction is over a public finite support",
    ) +
    "<h3>All 32 states</h3>" +
    table(
      ["x1, x2, category", "True", "Additive", "Product", "Mixed", "Histogram"],
      domain.map((d, i) => [
        d.join(", "),
        f(c.population[i], 6),
        ...Object.keys(methods).map((m) => f(c.methods[m].q[i], 6)),
      ]),
      "All joint probabilities; precision six decimal places",
    ) +
    "<h3>Registered primary paired differences</h3>" +
    table(
      ["Seed", "Product minus additive TV"],
      data.summary.primary.paired_seed_differences.map((v, i) => [i, f(v, 6)]),
      "All eight primary seed differences",
    );
  const saved = data.neural.find(
    (r) =>
      r.seed === c.seed && r.method === state.method && r.status === "complete",
  );
  if (c.n === 512 && c.rho === 0.8 && c.epsilon === 1 && saved)
    $("numeric-body").innerHTML +=
      "<h3>Saved neural loss values</h3>" +
      table(
        ["Step", "Objective"],
        saved.curve.map((v) => [v.step, f(v.loss, 7)]),
        "All recorded training-curve points for the selected neural check",
      );
  $("numeric").showModal();
  $("close").focus();
}
async function load() {
  $("loading").hidden = false;
  $("workspace").hidden = true;
  $("error").hidden = true;
  try {
    let r = await fetch("evidence.json.gz", { cache: "no-cache" });
    if (!r.ok) throw Error("Evidence HTTP " + r.status);
    if (typeof DecompressionStream === "undefined") {
      r = await fetch("evidence.json", { cache: "no-cache" });
      if (!r.ok) throw Error("Evidence HTTP " + r.status);
      data = await r.json();
    } else
      data = await new Response(
        r.body.pipeThrough(new DecompressionStream("gzip")),
      ).json();
    if (data.schema !== 1 || data.cells.length !== 216)
      throw Error("Evidence schema differs");
    $("primary-plot").innerHTML = primaryPlot();
    draw();
    loadNote();
    $("secondary").innerHTML = table(
      [
        "n",
        "Coupling",
        "Nominal ε",
        "Method",
        "Mean TV",
        "Mean joint-rule accuracy",
      ],
      data.summary.secondary.map((v) => [
        v.n,
        v.rho,
        v.epsilon === null ? "∞" : v.epsilon,
        methods[v.method],
        f(v.mean_metrics.tv, 4),
        pct(v.mean_metrics.population_rule_accuracy),
      ]),
      "All 108 secondary rows, eight simulation seeds per row",
    );
    $("workspace").hidden = false;
  } catch (e) {
    data = null;
    $("error").hidden = false;
    console.error(e);
  } finally {
    $("loading").hidden = true;
  }
}
for (const id of ["n", "rho", "epsilon", "seed"])
  $(id).addEventListener("change", () => {
    stop();
    state[id] =
      id === "epsilon" && $(id).value === "none" ? null : +$(id).value;
    loadNote();
    draw();
  });
for (const b of $("methods").querySelectorAll("button"))
  b.addEventListener("click", () => {
    state.method = b.dataset.method;
    draw();
  });
for (const b of $("queries").querySelectorAll("button"))
  b.addEventListener("click", () => {
    state.query = b.dataset.query;
    draw();
  });
function step(d) {
  stop();
  state.seed = Math.max(0, Math.min(7, state.seed + d));
  loadNote();
  draw();
}
$("previous").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("play").addEventListener("click", () => {
  if (timer) {
    stop();
    return;
  }
  if (motion.matches) return;
  if (state.seed === 7) state.seed = 0;
  loadNote();
  draw();
  $("play").textContent = "Pause seeds";
  timer = setInterval(() => {
    state.seed++;
    loadNote();
    draw();
    if (state.seed === 7) stop();
  }, 850);
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
new IntersectionObserver((entries) => {
  if (!entries[0].isIntersecting) stop();
}).observe($("truth"));
motion.addEventListener("change", stop);
$("save").addEventListener("click", () => {
  try {
    localStorage.setItem(noteKey(state), $("note").value);
    $("note-status").textContent =
      "Note saved in this browser for this condition.";
  } catch {
    $("note-status").textContent =
      "Storage failed. Export to keep the current note.";
  }
});
$("clear").addEventListener("click", () => {
  undo = { text: $("note").value, saved: note() };
  $("note").value = "";
  $("undo").disabled = false;
  try {
    localStorage.removeItem(noteKey(state));
    $("note-status").textContent =
      "Note cleared. Undo is available until you change conditions.";
  } catch {
    $("note-status").textContent =
      "Text cleared; stored note could not be removed.";
  }
});
$("undo").addEventListener("click", () => {
  if (!undo) return;
  $("note").value = undo.text;
  try {
    if (undo.saved) localStorage.setItem(noteKey(state), undo.saved);
    else localStorage.removeItem(noteKey(state));
    $("note-status").textContent = "Previous note restored.";
  } catch {
    $("note-status").textContent =
      "Text restored; storage could not be restored.";
  }
  undo = null;
  $("undo").disabled = true;
});
$("export").addEventListener("click", () => {
  const r = review(data, state, $("note").value),
    url = URL.createObjectURL(
      new Blob([JSON.stringify(r, null, 2) + "\n"], {
        type: "application/json",
      }),
    );
  const a = document.createElement("a");
  a.href = url;
  a.download = `coupling-check-${state.n}-${state.rho}-${state.seed}-${state.epsilon === null ? "nonprivate" : state.epsilon}-${state.method}-${state.query}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  $("note-status").textContent =
    "Review prepared for download with this query, condition and evidence hash.";
});
$("numbers").addEventListener("click", () => {
  stop();
  numbers();
});
$("close").addEventListener("click", () => $("numeric").close());
$("retry").addEventListener("click", load);
$("load-neural").addEventListener("click", () => {
  stop();
  state.n = 512;
  state.rho = 0.8;
  state.epsilon = 1;
  if (state.method === "histogram") state.method = "product";
  loadNote();
  draw();
});
stop();
load();
