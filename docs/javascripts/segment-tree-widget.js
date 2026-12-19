/**
 * Minimal interactive WebAssembly widget for the Segment Tree guide.
 *
 * Views:
 *   1. Intervals & Tree T(E): probe x tracing root-to-leaf path P(x),
 *      canonical cover C(I), boundary mode, and click-to-toggle intervals.
 *   2. Array & Lazy Ops: live binary heap over a 1D array with drag-selected
 *      query range [l, r), lazy range_add/range_assign, and find_first_ge.
 */

import initWasm, { SegmentTree } from "../assets/wasm/spatial_trees_wasm.js";

const INTERVAL_COLORS = [
  "#d63031",
  "#0984e3",
  "#00b894",
  "#6c5ce7",
  "#e17055",
  "#00a896",
  "#d97706",
  "#db2777",
];

const INTERVAL_PRESETS = {
  guide: {
    label: "Guide",
    intervals: [
      [1.0, 3.0],
      [3.0, 5.0],
      [3.0, 3.0],
      [6.0, 8.0],
    ],
    probeX: 3.0,
  },
  overlapping: {
    label: "Overlapping",
    intervals: [
      [0.5, 4.0],
      [2.0, 6.5],
      [4.0, 8.0],
      [2.0, 4.0],
      [6.5, 9.0],
    ],
    probeX: 3.2,
  },
  clusters: {
    label: "Two clusters",
    intervals: [
      [1.0, 2.5],
      [2.0, 4.0],
      [4.0, 4.0],
      [6.0, 8.5],
      [7.0, 9.5],
    ],
    probeX: 7.5,
  },
};

const DEFAULT_ARRAY = [3.0, -1.0, 5.0, 2.0, 8.0, 1.0, -4.0, 6.0];

function nextPow2(n) {
  let c = 1;
  while (c < n) c <<= 1;
  return c;
}

function getPalette() {
  const dark =
    document.body?.getAttribute("data-md-color-scheme") === "slate" ||
    document.documentElement?.getAttribute("data-md-color-scheme") === "slate";
  if (dark) {
    return {
      bg: "#161b26",
      grid: "rgba(148, 163, 184, 0.22)",
      axis: "#94a3b8",
      text: "#e2e8f0",
      muted: "#94a3b8",
      accent: "#f87171",
      accentSoft: "rgba(248, 113, 113, 0.18)",
      teal: "#2dd4bf",
      tealSoft: "rgba(45, 212, 191, 0.22)",
      nodeFill: "#1e293b",
      nodeStroke: "#475569",
      edge: "#475569",
      barPos: "#38bdf8",
      barNeg: "#f87171",
    };
  }
  return {
    bg: "#ffffff",
    grid: "rgba(100, 116, 139, 0.2)",
    axis: "#475569",
    text: "#0f172a",
    muted: "#64748b",
    accent: "#dc2626",
    accentSoft: "rgba(220, 38, 38, 0.12)",
    teal: "#0d9488",
    tealSoft: "rgba(13, 148, 136, 0.18)",
    nodeFill: "#ffffff",
    nodeStroke: "#94a3b8",
    edge: "#cbd5e1",
    barPos: "#0984e3",
    barNeg: "#dc2626",
  };
}

function fmtNum(v) {
  if (!Number.isFinite(v)) return String(v);
  return Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(2).replace(/\.?0+$/, "");
}

function lowerBound(arr, x) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function locateElementaryLeaf(endpoints, x) {
  const m = endpoints.length;
  if (m === 0) return -1;
  const eps = 1e-9;
  if (x < endpoints[0] - eps || x > endpoints[m - 1] + eps) return -1;
  for (let i = 0; i < m; i++) {
    if (Math.abs(x - endpoints[i]) <= eps) return 2 * i;
  }
  const idx = lowerBound(endpoints, x);
  if (idx > 0 && idx < m) return 2 * (idx - 1) + 1;
  return -1;
}

function leafRangeForInterval(endpoints, lo, hi, closed) {
  const m = endpoints.length;
  const iLo = Math.min(lowerBound(endpoints, lo), m - 1);
  const iHi = Math.min(lowerBound(endpoints, hi), m - 1);
  if (iLo === iHi) {
    return closed === "both" ? [2 * iLo, 2 * iLo + 1] : [2 * iLo, 2 * iLo];
  }
  const incLeft = closed === "both" || closed === "left";
  const incRight = closed === "both" || closed === "right";
  const lLeaf = incLeft ? 2 * iLo : 2 * iLo + 1;
  const rLeaf = incRight ? 2 * iHi + 1 : 2 * iHi;
  return [lLeaf, rLeaf];
}

function canonicalNodes(lLeaf, rLeaf, cap) {
  const nodes = [];
  let l = cap + lLeaf;
  let r = cap + rLeaf;
  while (l < r) {
    if (l & 1) {
      nodes.push(l);
      l += 1;
    }
    if (r & 1) {
      r -= 1;
      nodes.push(r);
    }
    l >>= 1;
    r >>= 1;
  }
  return nodes;
}

/** Exact real-line span S_v for the union of elementary leaves [loI, hiI). */
function elementarySpanLabel(endpoints, loI, hiI) {
  const lastI = hiI - 1;
  if (loI === lastI && (loI & 1) === 0) {
    return `[${fmtNum(endpoints[loI >> 1])}]`;
  }
  const lClosed = (loI & 1) === 0;
  const rClosed = (lastI & 1) === 0;
  const lVal = endpoints[loI >> 1];
  const rVal = rClosed ? endpoints[lastI >> 1] : endpoints[(lastI >> 1) + 1];
  return `${lClosed ? "[" : "("}${fmtNum(lVal)},${fmtNum(rVal)}${rClosed ? "]" : ")"}`;
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function randomIntervals() {
  const grid = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];
  const out = [];
  for (let i = 0; i < 5; i++) {
    let a = grid[Math.floor(Math.random() * grid.length)];
    let b = grid[Math.floor(Math.random() * grid.length)];
    if (a > b) [a, b] = [b, a];
    out.push([a, b]);
  }
  return out;
}

class SegmentTreeWidget {
  constructor(root) {
    this.root = root;
    this.mode = "intervals";
    this.state = {
      preset: "guide",
      closed: "both",
      items: [],
      probeX: 3.0,
      hoverItem: -1,
      intervalTree: null,
      laneRects: [],
      axisBounds: { x0: 0, x1: 1, lo: 0, hi: 10 },
      arrayOp: "sum",
      arrayTree: null,
      rangeL: 1,
      rangeR: 5,
      threshold: 6.0,
      draggingRange: false,
      dragAnchor: 0,
      barGeom: { x0: 0, barW: 1, n: 8 },
    };

    this.buildDom();
    this.loadIntervalPreset("guide");
    this.rebuildArrayTree(DEFAULT_ARRAY);
    this.renderControls();
    this.resizeCanvas();
    this.render();

    this.ro = new ResizeObserver(() => {
      this.resizeCanvas();
      this.render();
    });
    this.ro.observe(this.canvasWrap);

    this.mo = new MutationObserver(() => this.render());
    this.mo.observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    if (document.documentElement) {
      this.mo.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["data-md-color-scheme"],
      });
    }
  }

  buildDom() {
    this.root.innerHTML = "";
    const shell = makeEl("div", "sp-root sp-compact");

    const tabBar = makeEl("div", "sp-tabs");
    this.tabButtons = {};
    for (const [id, label] of [
      ["intervals", "Intervals & T(E)"],
      ["array", "Array & Lazy Ops"],
    ]) {
      const btn = makeEl("button", "sp-tab", label);
      btn.type = "button";
      btn.addEventListener("click", () => {
        if (this.mode === id) return;
        this.mode = id;
        this.syncTabClasses();
        this.renderControls();
        this.resizeCanvas();
        this.render();
      });
      tabBar.appendChild(btn);
      this.tabButtons[id] = btn;
    }
    shell.appendChild(tabBar);

    const workspace = makeEl("div", "sp-workspace");
    const stage = makeEl("div", "sp-stage");

    this.canvasWrap = makeEl("div", "sp-canvas-wrap");
    this.canvas = document.createElement("canvas");
    this.canvas.className = "sp-canvas";
    this.canvasWrap.appendChild(this.canvas);
    stage.appendChild(this.canvasWrap);

    this.telemetryEl = makeEl("div", "sp-telemetry");
    stage.appendChild(this.telemetryEl);
    workspace.appendChild(stage);

    this.controlsEl = makeEl("div", "sp-controls");
    workspace.appendChild(this.controlsEl);
    shell.appendChild(workspace);
    this.root.appendChild(shell);

    this.syncTabClasses();
    this.bindPointerEvents();
  }

  syncTabClasses() {
    for (const [id, btn] of Object.entries(this.tabButtons)) {
      btn.classList.toggle("is-active", this.mode === id);
    }
  }

  resizeCanvas() {
    const rect = this.canvasWrap.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(330, Math.floor(rect.height));
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.cssW = w;
    this.cssH = h;
    this.dpr = dpr;
  }

  loadIntervalPreset(presetKey, customPairs = null) {
    const s = this.state;
    s.preset = presetKey;
    const pairs = customPairs || INTERVAL_PRESETS[presetKey].intervals;
    if (!customPairs && INTERVAL_PRESETS[presetKey]) {
      s.probeX = INTERVAL_PRESETS[presetKey].probeX;
    }
    s.items = pairs.map((pair, idx) => ({
      lo: pair[0],
      hi: pair[1],
      active: true,
      wasmId: idx,
      color: INTERVAL_COLORS[idx % INTERVAL_COLORS.length],
    }));
    s.hoverItem = -1;
    this.rebuildIntervalTree();
  }

  rebuildIntervalTree() {
    const s = this.state;
    if (s.intervalTree) {
      s.intervalTree.free();
      s.intervalTree = null;
    }
    const flat = new Float64Array(s.items.length * 2);
    for (let i = 0; i < s.items.length; i++) {
      flat[2 * i] = s.items[i].lo;
      flat[2 * i + 1] = s.items[i].hi;
    }
    const tree = SegmentTree.from_intervals(flat, s.closed);
    for (let i = 0; i < s.items.length; i++) {
      s.items[i].wasmId = i;
      if (!s.items[i].active) {
        tree.delete_interval(i);
      }
    }
    s.intervalTree = tree;
  }

  toggleInterval(idx) {
    const s = this.state;
    const item = s.items[idx];
    if (!item || !s.intervalTree) return;
    if (item.active) {
      s.intervalTree.delete_interval(item.wasmId);
      item.active = false;
    } else {
      item.wasmId = s.intervalTree.insert_interval(item.lo, item.hi, s.closed, 1.0);
      item.active = true;
    }
    this.render();
  }

  rebuildArrayTree(values) {
    const s = this.state;
    if (s.arrayTree) {
      s.arrayTree.free();
      s.arrayTree = null;
    }
    s.arrayTree = new SegmentTree(new Float64Array(values), s.arrayOp);
  }

  bindPointerEvents() {
    const toLocal = (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
    };

    this.canvas.addEventListener("pointermove", (ev) => {
      const pt = toLocal(ev);
      if (this.mode === "intervals") this.onIntervalsMove(pt);
      else this.onArrayMove(pt);
    });

    this.canvas.addEventListener("pointerdown", (ev) => {
      const pt = toLocal(ev);
      if (this.mode === "intervals") {
        const hit = this.hitTestInterval(pt);
        if (hit >= 0) this.toggleInterval(hit);
      } else {
        this.onArrayDown(pt);
      }
    });

    window.addEventListener("pointerup", () => {
      if (this.state.draggingRange) this.state.draggingRange = false;
    });

    this.canvas.addEventListener("pointerleave", () => {
      if (this.mode === "intervals" && this.state.hoverItem !== -1) {
        this.state.hoverItem = -1;
        this.render();
      }
    });
  }

  hitTestInterval(pt) {
    for (const r of this.state.laneRects) {
      if (pt.x >= r.x0 && pt.x <= r.x1 && pt.y >= r.y0 && pt.y <= r.y1) return r.idx;
    }
    return -1;
  }

  onIntervalsMove(pt) {
    const s = this.state;
    const hit = this.hitTestInterval(pt);
    const { x0, x1, lo, hi } = s.axisBounds;
    if (pt.y < this.cssH * 0.48 && x1 > x0) {
      const t = Math.max(0, Math.min(1, (pt.x - x0) / (x1 - x0)));
      let raw = lo + t * (hi - lo);
      const eps = s.intervalTree ? s.intervalTree.endpoints() : [];
      const snapTol = (hi - lo) * 0.022;
      for (let i = 0; i < eps.length; i++) {
        if (Math.abs(raw - eps[i]) <= snapTol) {
          raw = eps[i];
          break;
        }
      }
      s.probeX = raw;
      if (this.probeSlider) {
        this.probeSlider.value = String(raw);
        this.probeBadge.textContent = fmtNum(raw);
      }
    }
    s.hoverItem = hit;
    this.canvas.style.cursor = hit >= 0 ? "pointer" : "crosshair";
    this.render();
  }

  barIndexAt(x) {
    const { x0, barW, n } = this.state.barGeom;
    if (barW <= 0) return 0;
    return Math.max(0, Math.min(n - 1, Math.floor((x - x0) / barW)));
  }

  onArrayDown(pt) {
    if (pt.y < this.cssH * 0.48) return;
    const idx = this.barIndexAt(pt.x);
    this.state.draggingRange = true;
    this.state.dragAnchor = idx;
    this.state.rangeL = idx;
    this.state.rangeR = idx + 1;
    this.render();
  }

  onArrayMove(pt) {
    this.canvas.style.cursor = pt.y >= this.cssH * 0.48 ? "ew-resize" : "default";
    if (!this.state.draggingRange) return;
    const idx = this.barIndexAt(pt.x);
    this.state.rangeL = Math.min(this.state.dragAnchor, idx);
    this.state.rangeR = Math.max(this.state.dragAnchor, idx) + 1;
    this.render();
  }

  renderControls() {
    const el = this.controlsEl;
    el.innerHTML = "";
    this.probeSlider = null;
    this.probeBadge = null;
    if (this.mode === "intervals") this.renderIntervalControls(el);
    else this.renderArrayControls(el);
  }

  renderIntervalControls(el) {
    const s = this.state;

    const presetField = makeEl("div", "sp-field");
    presetField.appendChild(makeEl("label", "sp-label", "Preset"));
    const presetSel = makeEl("select", "sp-select");
    for (const [k, info] of Object.entries(INTERVAL_PRESETS)) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = info.label;
      if (s.preset === k) opt.selected = true;
      presetSel.appendChild(opt);
    }
    presetSel.addEventListener("change", () => {
      this.loadIntervalPreset(presetSel.value);
      this.renderControls();
      this.render();
    });
    presetField.appendChild(presetSel);
    el.appendChild(presetField);

    const boundField = makeEl("div", "sp-field");
    boundField.appendChild(makeEl("label", "sp-label", "Boundary"));
    const boundSel = makeEl("select", "sp-select");
    for (const [val, label] of [
      ["both", "[a, b]"],
      ["left", "[a, b)"],
      ["right", "(a, b]"],
      ["neither", "(a, b)"],
    ]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      if (s.closed === val) opt.selected = true;
      boundSel.appendChild(opt);
    }
    boundSel.addEventListener("change", () => {
      s.closed = boundSel.value;
      this.rebuildIntervalTree();
      this.render();
    });
    boundField.appendChild(boundSel);
    el.appendChild(boundField);

    const eps = s.intervalTree ? s.intervalTree.endpoints() : new Float64Array([0, 10]);
    const lo = eps.length > 0 ? eps[0] - 0.5 : 0;
    const hi = eps.length > 0 ? eps[eps.length - 1] + 0.5 : 10;
    const probeField = makeEl("div", "sp-field");
    const probeRow = makeEl("div", "sp-field-row");
    probeRow.appendChild(makeEl("label", "sp-label", "Probe x"));
    const badge = makeEl("span", "sp-val-badge", fmtNum(s.probeX));
    probeRow.appendChild(badge);
    probeField.appendChild(probeRow);

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "sp-range";
    slider.min = String(lo);
    slider.max = String(hi);
    slider.step = "0.1";
    slider.value = String(s.probeX);
    slider.addEventListener("input", () => {
      s.probeX = parseFloat(slider.value);
      badge.textContent = fmtNum(s.probeX);
      this.render();
    });
    probeField.appendChild(slider);
    el.appendChild(probeField);
    this.probeSlider = slider;
    this.probeBadge = badge;

    const row = makeEl("div", "sp-btn-row");
    const randBtn = makeEl("button", "sp-btn", "Random");
    randBtn.type = "button";
    randBtn.addEventListener("click", () => {
      this.loadIntervalPreset(s.preset, randomIntervals());
      this.renderControls();
      this.render();
    });
    const resetBtn = makeEl("button", "sp-btn", "Reset");
    resetBtn.type = "button";
    resetBtn.addEventListener("click", () => {
      this.loadIntervalPreset(s.preset);
      this.renderControls();
      this.render();
    });
    row.appendChild(randBtn);
    row.appendChild(resetBtn);
    el.appendChild(row);
  }

  renderArrayControls(el) {
    const s = this.state;

    const opField = makeEl("div", "sp-field");
    opField.appendChild(makeEl("label", "sp-label", "Op"));
    const opSel = makeEl("select", "sp-select");
    for (const [val, label] of [
      ["sum", "sum"],
      ["min", "min"],
      ["max", "max"],
      ["argmin", "argmin"],
      ["argmax", "argmax"],
    ]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      if (s.arrayOp === val) opt.selected = true;
      opSel.appendChild(opt);
    }
    opSel.addEventListener("change", () => {
      const cur = s.arrayTree ? Array.from(s.arrayTree.to_array()) : DEFAULT_ARRAY;
      s.arrayOp = opSel.value;
      this.rebuildArrayTree(cur);
      this.render();
    });
    opField.appendChild(opSel);
    el.appendChild(opField);

    const row1 = makeEl("div", "sp-btn-row");
    const addBtn = makeEl("button", "sp-btn", "+2");
    addBtn.type = "button";
    addBtn.addEventListener("click", () => {
      s.arrayTree.range_add(s.rangeL, s.rangeR, 2.0);
      this.render();
    });
    const subBtn = makeEl("button", "sp-btn", "−2");
    subBtn.type = "button";
    subBtn.addEventListener("click", () => {
      s.arrayTree.range_add(s.rangeL, s.rangeR, -2.0);
      this.render();
    });
    row1.appendChild(addBtn);
    row1.appendChild(subBtn);
    el.appendChild(row1);

    const row2 = makeEl("div", "sp-btn-row");
    const setBtn = makeEl("button", "sp-btn", "= 4");
    setBtn.type = "button";
    setBtn.addEventListener("click", () => {
      s.arrayTree.range_assign(s.rangeL, s.rangeR, 4.0);
      this.render();
    });
    const resetBtn = makeEl("button", "sp-btn", "Reset");
    resetBtn.type = "button";
    resetBtn.addEventListener("click", () => {
      s.rangeL = 1;
      s.rangeR = 5;
      this.rebuildArrayTree(DEFAULT_ARRAY);
      this.render();
    });
    row2.appendChild(setBtn);
    row2.appendChild(resetBtn);
    el.appendChild(row2);

    const thField = makeEl("div", "sp-field");
    const thRow = makeEl("div", "sp-field-row");
    thRow.appendChild(makeEl("label", "sp-label", "first ≥"));
    const thBadge = makeEl("span", "sp-val-badge", fmtNum(s.threshold));
    thRow.appendChild(thBadge);
    thField.appendChild(thRow);

    const thSlider = document.createElement("input");
    thSlider.type = "range";
    thSlider.className = "sp-range";
    thSlider.min = "-6";
    thSlider.max = "14";
    thSlider.step = "0.5";
    thSlider.value = String(s.threshold);
    thSlider.addEventListener("input", () => {
      s.threshold = parseFloat(thSlider.value);
      thBadge.textContent = fmtNum(s.threshold);
      this.render();
    });
    thField.appendChild(thSlider);
    el.appendChild(thField);
  }

  setTelemetry(items) {
    this.telemetryEl.innerHTML = "";
    for (const [label, value] of items) {
      const m = makeEl("span", "sp-metric");
      m.appendChild(makeEl("span", "sp-metric-label", `${label}:`));
      m.appendChild(makeEl("span", "sp-metric-val", String(value)));
      this.telemetryEl.appendChild(m);
    }
  }

  render() {
    const ctx = this.canvas.getContext("2d");
    if (!ctx) return;
    // Always reset transform absolutely so exceptions or resizes can never compound scaling.
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    try {
      const pal = getPalette();
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, this.cssW, this.cssH);

      if (this.mode === "intervals") {
        this.renderIntervalsView(ctx, pal);
      } else {
        this.renderArrayView(ctx, pal);
      }
    } finally {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
  }

  renderIntervalsView(ctx, pal) {
    const s = this.state;
    const tree = s.intervalTree;
    if (!tree) return;

    const W = this.cssW;
    const H = this.cssH;
    const endpoints = tree.endpoints();
    const m = endpoints.length;
    const nLeaves = tree.len;
    const cap = nextPow2(Math.max(nLeaves, 1));
    const vals = tree.to_array();

    const hits = Array.from(tree.stab(s.probeX));
    const hitSet = new Set(hits);
    const measure = tree.measure();
    const comps = tree.n_components();

    const padX = 24;
    const topH = Math.round(H * 0.42);
    const axisY = topH - 22;
    const lo = m > 0 ? endpoints[0] - 0.5 : 0;
    const hi = m > 0 ? endpoints[m - 1] + 0.5 : 10;
    const span = hi > lo ? hi - lo : 1;
    const x0 = padX;
    const x1 = W - padX;
    s.axisBounds = { x0, x1, lo, hi };
    const mx = (v) => x0 + ((v - lo) / span) * (x1 - x0);

    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(10, topH + 2);
    ctx.lineTo(W - 10, topH + 2);
    ctx.stroke();

    // Endpoint guides & ticks
    ctx.save();
    ctx.strokeStyle = pal.grid;
    ctx.setLineDash([2.5, 2.5]);
    ctx.font = "9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    for (let i = 0; i < m; i++) {
      const px = mx(endpoints[i]);
      ctx.beginPath();
      ctx.moveTo(px, 18);
      ctx.lineTo(px, axisY + 3);
      ctx.stroke();
      ctx.fillStyle = pal.muted;
      ctx.fillText(fmtNum(endpoints[i]), px, axisY + 14);
    }
    ctx.restore();

    // Axis & union support
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x0 - 6, axisY);
    ctx.lineTo(x1 + 6, axisY);
    ctx.stroke();

    ctx.strokeStyle = pal.teal;
    ctx.lineWidth = 3.8;
    for (let i = 0; i < m - 1; i++) {
      if (vals[2 * i + 1] > 0) {
        ctx.beginPath();
        ctx.moveTo(mx(endpoints[i]), axisY);
        ctx.lineTo(mx(endpoints[i + 1]), axisY);
        ctx.stroke();
      }
    }
    for (let i = 0; i < m; i++) {
      if (vals[2 * i] > 0) {
        ctx.fillStyle = pal.teal;
        ctx.beginPath();
        ctx.arc(mx(endpoints[i]), axisY, 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Stacked intervals
    const laneTop = 20;
    const laneH = Math.max(15, (axisY - laneTop - 8) / Math.max(s.items.length, 1));
    s.laneRects = [];
    const incLeft = s.closed === "both" || s.closed === "left";
    const incRight = s.closed === "both" || s.closed === "right";

    ctx.font = "600 9.5px Inter, system-ui, sans-serif";
    ctx.textAlign = "left";
    for (let i = 0; i < s.items.length; i++) {
      const item = s.items[i];
      const ax = mx(item.lo);
      const bx = mx(item.hi);
      const iy = laneTop + (i + 0.45) * laneH;
      const isHit = item.active && hitSet.has(item.wasmId);
      const isHover = s.hoverItem === i;
      s.laneRects.push({
        idx: i,
        x0: Math.min(ax, bx) - 10,
        x1: Math.max(ax, bx) + 10,
        y0: iy - 8,
        y1: iy + 8,
      });

      ctx.save();
      ctx.globalAlpha = item.active ? 1.0 : 0.25;
      if (!item.active) ctx.setLineDash([3, 3]);
      ctx.strokeStyle = item.color;
      ctx.lineWidth = isHit || isHover ? 3.6 : 2.4;

      if (Math.abs(bx - ax) < 2) {
        ctx.beginPath();
        ctx.arc(ax, iy, isHit || isHover ? 5.5 : 4.4, 0, Math.PI * 2);
        ctx.stroke();
        if (incLeft && incRight) {
          ctx.fillStyle = item.color;
          ctx.beginPath();
          ctx.arc(ax, iy, 2.3, 0, Math.PI * 2);
          ctx.fill();
        }
      } else {
        ctx.beginPath();
        ctx.moveTo(ax, iy);
        ctx.lineTo(bx, iy);
        ctx.stroke();
        ctx.setLineDash([]);
        for (const [ex, filled] of [
          [ax, incLeft],
          [bx, incRight],
        ]) {
          ctx.beginPath();
          ctx.arc(ex, iy, 3.0, 0, Math.PI * 2);
          ctx.fillStyle = filled ? item.color : pal.bg;
          ctx.fill();
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = item.color;
          ctx.stroke();
        }
      }
      ctx.setLineDash([]);
      ctx.fillStyle = isHit ? pal.accent : item.color;
      const lblX = Math.abs(bx - ax) < 2 ? ax + 9 : (ax + bx) * 0.5 - 6;
      const lblY = Math.abs(bx - ax) < 2 ? iy + 3 : iy - 5;
      ctx.fillText(`I${i}`, lblX, lblY);
      ctx.restore();
    }

    // Probe line
    const probePx = mx(s.probeX);
    ctx.save();
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(probePx, 12);
    ctx.lineTo(probePx, axisY + 6);
    ctx.stroke();
    ctx.fillStyle = pal.accent;
    ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`x=${fmtNum(s.probeX)}`, probePx, 10);
    ctx.restore();

    // Bottom: binary tree T(E)
    this.renderElementaryTree(ctx, pal, endpoints, nLeaves, cap, topH + 14, H - topH - 18, hitSet);

    const activeHitLabels = [];
    for (let i = 0; i < s.items.length; i++) {
      if (s.items[i].active && hitSet.has(s.items[i].wasmId)) activeHitLabels.push(`I${i}`);
    }
    this.setTelemetry([
      ["x", fmtNum(s.probeX)],
      ["stab(x)", activeHitLabels.length ? `[${activeHitLabels.join(",")}]` : "∅"],
      ["measure", fmtNum(measure)],
      ["comps", comps],
    ]);
  }

  renderElementaryTree(ctx, pal, endpoints, nLeaves, cap, y0, h, hitSet) {
    const s = this.state;
    const W = this.cssW;
    const padX = 16;
    const spanX = Math.max(W - 2 * padX, 40);
    const levels = Math.min(Math.round(Math.log2(cap)) + 1, 5);
    const topY = y0 + 18;
    const botY = y0 + h - 12;
    const spanY = Math.max(botY - topY, 20);
    const denomY = Math.max(levels - 1, 1);

    const owners = new Map();
    const hoverNodes = new Set();
    for (let i = 0; i < s.items.length; i++) {
      const item = s.items[i];
      if (!item.active) continue;
      const [lLeaf, rLeaf] = leafRangeForInterval(endpoints, item.lo, item.hi, s.closed);
      for (const nid of canonicalNodes(lLeaf, rLeaf, cap)) {
        if (!owners.has(nid)) owners.set(nid, []);
        owners.get(nid).push(i);
        if (s.hoverItem === i) hoverNodes.add(nid);
      }
    }

    const probeLeaf = locateElementaryLeaf(endpoints, s.probeX);
    const probePath = new Set();
    if (probeLeaf >= 0) {
      let cur = cap + probeLeaf;
      while (cur >= 1) {
        probePath.add(cur);
        cur >>= 1;
      }
    }

    const coords = new Map();
    const spans = new Map();
    for (let lvl = 0; lvl < levels; lvl++) {
      const count = 1 << lvl;
      const segLen = Math.max(cap >> lvl, 1);
      const cy = topY + (lvl / denomY) * spanY;
      for (let j = 0; j < count; j++) {
        const loI = j * segLen;
        if (loI >= nLeaves) continue;
        const hiI = Math.min(loI + segLen, nLeaves);
        const nid = count + j;
        const cx = padX + ((loI + hiI) / (2 * nLeaves)) * spanX;
        coords.set(nid, [cx, cy]);
        spans.set(nid, [loI, hiI]);
      }
    }

    // Concise legend line
    ctx.fillStyle = pal.muted;
    ctx.font = "500 9.5px Inter, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("crimson = root-to-leaf path P(x), dots = canonical cover C(I)", 12, y0 + 2);

    // Edges
    for (const [nid, [cx, cy]] of coords.entries()) {
      if (nid <= 1) continue;
      const p = coords.get(nid >> 1);
      if (!p) continue;
      const onPath = probePath.has(nid) && probePath.has(nid >> 1);
      ctx.strokeStyle = onPath ? pal.accent : pal.edge;
      ctx.lineWidth = onPath ? 1.8 : 1.0;
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      ctx.lineTo(cx, cy);
      ctx.stroke();
    }

    // Nodes labeled by exact real-line span S_v
    const bh = levels <= 4 ? 20 : 18;
    ctx.textAlign = "center";
    for (const [nid, [cx, cy]] of coords.entries()) {
      const [loI, hiI] = spans.get(nid);
      const nodeOwners = owners.get(nid) || [];
      const onPath = probePath.has(nid);
      const isHoverNode = hoverNodes.has(nid);
      const hasHit = onPath && nodeOwners.some((idx) => hitSet.has(s.items[idx].wasmId));

      const cellW = ((hiI - loI) / nLeaves) * spanX;
      const bw = Math.min(Math.max(cellW - 4, 22), 54);

      ctx.fillStyle = hasHit
        ? pal.accentSoft
        : isHoverNode
          ? pal.tealSoft
          : pal.nodeFill;
      ctx.strokeStyle = onPath
        ? pal.accent
        : isHoverNode
          ? pal.teal
          : nodeOwners.length > 0
            ? s.items[nodeOwners[0]].color
            : pal.nodeStroke;
      ctx.lineWidth = onPath || isHoverNode ? 1.8 : nodeOwners.length > 0 ? 1.3 : 0.9;

      ctx.beginPath();
      ctx.roundRect(cx - bw / 2, cy - bh / 2, bw, bh, 3.5);
      ctx.fill();
      ctx.stroke();

      if (bw >= 24) {
        const label = elementarySpanLabel(endpoints, loI, hiI);
        ctx.fillStyle = onPath ? pal.accent : pal.text;
        ctx.font = `${onPath || nodeOwners.length ? "600" : "400"} 8.5px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.fillText(label, cx, cy + (nodeOwners.length ? 0.5 : 3));
      }

      if (nodeOwners.length > 0) {
        const shown = nodeOwners.slice(0, 5);
        const step = 5.5;
        const sx = cx - ((shown.length - 1) * step) / 2;
        const dy = cy + bh / 2 - 3;
        for (let k = 0; k < shown.length; k++) {
          ctx.fillStyle = s.items[shown[k]].color;
          ctx.beginPath();
          ctx.arc(sx + k * step, dy, 2.0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }

  renderArrayView(ctx, pal) {
    const s = this.state;
    const tree = s.arrayTree;
    if (!tree) return;

    const W = this.cssW;
    const H = this.cssH;
    const vals = tree.to_array();
    const n = vals.length;
    const cap = nextPow2(Math.max(n, 1));
    const ql = Math.max(0, Math.min(s.rangeL, n));
    const qr = Math.max(ql, Math.min(s.rangeR, n));
    const queryVal = tree.query(ql, qr);
    const queryIdx = tree.query_index(ql, qr);
    const firstGe = tree.find_first_ge(ql, qr, s.threshold);
    let prefIdx = undefined;
    if (s.arrayOp === "sum" && vals.every((v) => v >= 0)) {
      prefIdx = tree.prefix_lower_bound(s.threshold);
    }
    const coverSet = new Set(canonicalNodes(ql, qr, cap));

    const splitY = Math.round(H * 0.48);

    // Top half: iterative heap
    const heapVals = new Float64Array(2 * cap);
    const combine = (a, b) => {
      if (s.arrayOp === "sum") return a + b;
      if (s.arrayOp === "min" || s.arrayOp === "argmin") return Math.min(a, b);
      return Math.max(a, b);
    };
    const identity = s.arrayOp === "sum" ? 0 : s.arrayOp.includes("min") ? Infinity : -Infinity;
    heapVals.fill(identity);
    for (let i = 0; i < n; i++) heapVals[cap + i] = vals[i];
    for (let i = cap - 1; i >= 1; i--) heapVals[i] = combine(heapVals[2 * i], heapVals[2 * i + 1]);

    const levels = Math.round(Math.log2(cap)) + 1;
    const padX = 20;
    const spanX = Math.max(W - 2 * padX, 40);
    const topY = 22;
    const botY = splitY - 16;
    const spanY = Math.max(botY - topY, 20);
    const denomY = Math.max(levels - 1, 1);

    const coords = new Map();
    for (let lvl = 0; lvl < levels; lvl++) {
      const count = 1 << lvl;
      const cy = topY + (lvl / denomY) * spanY;
      for (let j = 0; j < count; j++) {
        coords.set(count + j, [padX + ((j + 0.5) / count) * spanX, cy]);
      }
    }

    for (let nid = 2; nid < 2 * cap; nid++) {
      const p = coords.get(nid >> 1);
      const c = coords.get(nid);
      if (!p || !c) continue;
      ctx.strokeStyle = pal.edge;
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      ctx.lineTo(c[0], c[1]);
      ctx.stroke();
    }

    const bh = 19;
    ctx.textAlign = "center";
    for (let lvl = 0; lvl < levels; lvl++) {
      const count = 1 << lvl;
      const bw = Math.min(Math.max(spanX / count - 8, 24), 52);
      for (let j = 0; j < count; j++) {
        const nid = count + j;
        const [cx, cy] = coords.get(nid);
        const inCover = coverSet.has(nid);
        ctx.fillStyle = inCover ? pal.accentSoft : pal.nodeFill;
        ctx.strokeStyle = inCover ? pal.accent : pal.nodeStroke;
        ctx.lineWidth = inCover ? 1.8 : 1.0;
        ctx.beginPath();
        ctx.roundRect(cx - bw / 2, cy - bh / 2, bw, bh, 3.5);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = inCover ? pal.accent : pal.text;
        ctx.font = `${inCover ? "700" : "500"} 9px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.fillText(fmtNum(heapVals[nid]), cx, cy + 3);
      }
    }

    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(10, splitY);
    ctx.lineTo(W - 10, splitY);
    ctx.stroke();

    // Bottom half: bar chart
    const bTop = splitY + 18;
    const bBot = H - 22;
    const plotH = Math.max(40, bBot - bTop);
    const barW = spanX / Math.max(n, 1);
    s.barGeom = { x0: padX, barW, n };

    let minV = Math.min(0, s.threshold);
    let maxV = Math.max(1, s.threshold);
    for (let i = 0; i < n; i++) {
      if (vals[i] < minV) minV = vals[i];
      if (vals[i] > maxV) maxV = vals[i];
    }
    const vSpan = maxV > minV ? maxV - minV : 1;
    const my = (v) => bBot - ((v - minV) / vSpan) * plotH;
    const zeroY = my(0);

    ctx.fillStyle = pal.accentSoft;
    ctx.fillRect(padX + ql * barW, bTop - 4, (qr - ql) * barW, plotH + 8);

    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(padX, zeroY);
    ctx.lineTo(padX + spanX, zeroY);
    ctx.stroke();

    const thY = my(s.threshold);
    ctx.save();
    ctx.strokeStyle = pal.teal;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padX, thY);
    ctx.lineTo(padX + spanX, thY);
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = "center";
    ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let i = 0; i < n; i++) {
      const bx = padX + i * barW + 5;
      const bw = Math.max(8, barW - 10);
      const vy = my(vals[i]);
      const top = Math.min(vy, zeroY);
      const bhBar = Math.max(2, Math.abs(zeroY - vy));
      const inRange = i >= ql && i < qr;
      const isWinner = queryIdx === i;
      const isFirstGe = firstGe === i;

      ctx.fillStyle = vals[i] >= 0 ? pal.barPos : pal.barNeg;
      ctx.globalAlpha = inRange ? 0.9 : 0.34;
      ctx.beginPath();
      ctx.roundRect(bx, top, bw, bhBar, 2.5);
      ctx.fill();
      ctx.globalAlpha = 1;

      if (isFirstGe || isWinner) {
        ctx.strokeStyle = isFirstGe ? pal.teal : pal.accent;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.roundRect(bx - 1, top - 1, bw + 2, bhBar + 2, 2.5);
        ctx.stroke();
      }

      ctx.fillStyle = pal.text;
      ctx.fillText(fmtNum(vals[i]), bx + bw / 2, top - 4);
      ctx.fillStyle = inRange ? pal.accent : pal.muted;
      ctx.fillText(String(i), bx + bw / 2, bBot + 13);
    }

    const ansText =
      queryIdx !== undefined ? `${fmtNum(queryVal)} @ ${queryIdx}` : fmtNum(queryVal);
    const metrics = [
      ["range", `[${ql}, ${qr})`],
      [s.arrayOp, ansText],
      ["first ≥", firstGe !== undefined ? String(firstGe) : "—"],
    ];
    if (prefIdx !== undefined) {
      metrics.push(["prefix", String(prefIdx)]);
    }
    this.setTelemetry(metrics);
  }
}

let wasmReadyPromise = null;

function ensureWasm() {
  if (!wasmReadyPromise) {
    wasmReadyPromise = initWasm();
  }
  return wasmReadyPromise;
}

async function mountWidgets() {
  const nodes = document.querySelectorAll("[data-segment-tree-widget]");
  if (nodes.length === 0) return;

  for (const el of nodes) {
    if (el.dataset.stWidgetMounted === "1") continue;
    el.dataset.stWidgetMounted = "1";
    el.innerHTML = '<div class="sp-loading">Loading WebAssembly...</div>';
    try {
      await ensureWasm();
      new SegmentTreeWidget(el);
    } catch (err) {
      el.innerHTML = `<div class="sp-error">Failed to load WebAssembly module: ${String(err)}</div>`;
    }
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", mountWidgets);
} else {
  mountWidgets();
}

if (typeof document$ !== "undefined" && document$.subscribe) {
  document$.subscribe(mountWidgets);
}
