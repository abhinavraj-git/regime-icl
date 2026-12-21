// regime-icl project page: loads results/runs.csv and renders a sortable, filterable run log.
"use strict";

const REPO = "https://github.com/abhinavraj-git/regime-icl";
const RAW = "https://raw.githubusercontent.com/abhinavraj-git/regime-icl/main/";
// on GitHub Pages read the CSV from the repo; when previewing locally read the file next door
const LOCAL = ["localhost", "127.0.0.1", ""].includes(location.hostname);
const CSV_URL = LOCAL ? "../results/runs.csv" : RAW + "results/runs.csv";
const PAGE = 50;

const EXPERIMENTS = [
  ["configs/synth_main.yaml", "Synthetic sweep"],
  ["baselines", "Classical baselines"],
  ["planted", "Planted signal"],
  ["configs/real_main.yaml", "Jane Street: models"],
  ["real_baselines", "Jane Street: baselines"],
  ["configs/synth_sanity.yaml", "Sanity runs"],
];
const EXP_NAME = Object.fromEntries(EXPERIMENTS);
const EXP_ORDER = Object.fromEntries(EXPERIMENTS.map(([k], i) => [k, i]));

const state = { rows: [], sortKey: null, sortDir: -1, showAll: false };

// ---------- CSV ----------
function parseCSV(text) {
  const out = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n") { row.push(field); out.push(row); row = []; field = ""; }
    else if (ch !== "\r") field += ch;
  }
  if (field || row.length) { row.push(field); out.push(row); }
  const [head, ...body] = out;
  return body.filter((r) => r.length === head.length).map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}

const num = (s) => (s === "" || s == null ? null : Number(s));

function toRow(r) {
  return {
    id: r.run_id,
    model: r.model,
    exp: EXP_NAME[r.config] || r.config,
    expOrder: EXP_ORDER[r.config] ?? 99,
    cell: r.cell,
    seed: r.seed,
    r2: num(r.r2),
    lo: num(r.r2_lo),
    hi: num(r.r2_hi),
    fk: num(r.frac_kalman),
    time: num(r.wall_time_s),
    commit: r.git_commit,
    dirty: r.git_dirty === "True",
  };
}

// ---------- formatting ----------
const pct = (x) => (x == null || isNaN(x) ? "—" : (x * 100).toFixed(Math.abs(x) < 0.01 ? 3 : 2));
const ratio = (x) => (x == null || isNaN(x) ? "—" : x.toFixed(2));
function dur(s) {
  if (s == null || isNaN(s) || s === 0) return "—";
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}

// ---------- filtering, sorting, drawing ----------
function filtered() {
  const exp = document.getElementById("f-exp").value;
  const cell = document.getElementById("f-cell").value;
  const q = document.getElementById("f-q").value.trim().toLowerCase();
  let rows = state.rows.filter(
    (r) =>
      (!exp || r.exp === exp) &&
      (!cell || r.cell === cell) &&
      (!q || `${r.model} ${r.id} ${r.commit} ${r.cell} ${r.exp}`.toLowerCase().includes(q))
  );
  const k = state.sortKey;
  if (k) {
    rows = rows.slice().sort((a, b) => {
      const x = a[k], y = b[k];
      if (x == null) return 1;
      if (y == null) return -1;
      return (x > y ? 1 : x < y ? -1 : 0) * state.sortDir;
    });
  } else {
    rows = rows.slice().sort((a, b) => a.expOrder - b.expOrder || a.cell.localeCompare(b.cell) || (b.r2 ?? -1e9) - (a.r2 ?? -1e9));
  }
  return rows;
}

function draw() {
  const rows = filtered();
  const shown = state.showAll ? rows : rows.slice(0, PAGE);
  const body = document.getElementById("runs-body");
  body.replaceChildren();
  if (!rows.length) {
    const tr = el("tr");
    tr.append(el("td", { colspan: "9", class: "dim" }, "No runs match these filters."));
    body.append(tr);
  }
  for (const r of shown) {
    const tr = el("tr", { title: r.id });
    tr.append(
      el("td", { class: "strong" }, r.model),
      el("td", { class: "dim" }, r.exp),
      el("td", {}, r.cell),
      el("td", {}, r.seed),
      el("td", { class: "num" + (r.r2 < 0 ? " neg" : "") }, pct(r.r2)),
      el("td", { class: "num dim" }, r.lo == null ? "—" : `${pct(r.lo)} – ${pct(r.hi)}`),
      el("td", { class: "num" }, ratio(r.fk)),
      el("td", { class: "num dim" }, dur(r.time))
    );
    const c = el("td");
    const a = el("a", { href: `${REPO}/commit/${r.commit}`, style: "font-family: var(--mono)" }, r.commit);
    c.append(a);
    if (r.dirty) c.append(el("span", { class: "dim", title: "run made with uncommitted changes" }, " *"));
    tr.append(c);
    body.append(tr);
  }
  document.getElementById("runs-count").textContent = `Showing ${shown.length} of ${rows.length} runs` + (rows.length !== state.rows.length ? ` (${state.rows.length} in total)` : "");
  const more = document.getElementById("runs-more");
  more.hidden = rows.length <= PAGE;
  more.textContent = state.showAll ? `Show first ${PAGE}` : `Show all ${rows.length}`;

  document.querySelectorAll("#runs-table thead th").forEach((th) => {
    const on = th.dataset.key === state.sortKey;
    th.setAttribute("aria-sort", on ? (state.sortDir > 0 ? "ascending" : "descending") : "none");
    const b = th.querySelector("button");
    b.textContent = b.textContent.replace(/ [↑↓]$/, "") + (on ? (state.sortDir > 0 ? " ↑" : " ↓") : "");
  });
}

function fillCells() {
  const exp = document.getElementById("f-exp").value;
  const sel = document.getElementById("f-cell");
  const keep = sel.value;
  const cells = [...new Set(state.rows.filter((r) => !exp || r.exp === exp).map((r) => r.cell))].sort();
  sel.replaceChildren(el("option", { value: "" }, "All"), ...cells.map((c) => el("option", { value: c }, c)));
  sel.value = cells.includes(keep) ? keep : "";
}

function wire() {
  const expSel = document.getElementById("f-exp");
  for (const [, name] of EXPERIMENTS) {
    if (state.rows.some((r) => r.exp === name)) expSel.append(el("option", { value: name }, name));
  }
  fillCells();
  expSel.addEventListener("change", () => { fillCells(); state.showAll = false; draw(); });
  document.getElementById("f-cell").addEventListener("change", () => { state.showAll = false; draw(); });
  document.getElementById("f-q").addEventListener("input", () => { state.showAll = false; draw(); });
  document.getElementById("runs-more").addEventListener("click", () => { state.showAll = !state.showAll; draw(); });
  document.querySelectorAll("#runs-table thead th").forEach((th) => {
    th.querySelector("button").addEventListener("click", () => {
      const k = th.dataset.key;
      // numbers start high-to-low, text starts A-to-Z
      if (state.sortKey === k) state.sortDir *= -1;
      else { state.sortKey = k; state.sortDir = th.dataset.num ? -1 : 1; }
      draw();
    });
  });
}

async function main() {
  try {
    const res = await fetch(CSV_URL, { cache: "no-cache" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.rows = parseCSV(await res.text()).map(toRow);
    document.getElementById("n-runs").textContent = state.rows.length;
    wire();
    draw();
  } catch (err) {
    const body = document.getElementById("runs-body");
    body.replaceChildren();
    const tr = el("tr");
    const td = el("td", { colspan: "9", class: "dim" }, `Could not load runs.csv (${err.message}). `);
    td.append(el("a", { href: `${REPO}/blob/main/results/runs.csv` }, "Open it on GitHub"));
    tr.append(td);
    body.append(tr);
  }
}

main();
