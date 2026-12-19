/**
 * Interactive WebAssembly playground for `spatial-trees`.
 *
 * Loads the compiled `spatial_trees-wasm` module directly via ES modules (zero bundler)
 * and provides five interactive visual labs:
 *   1. Trees & Live Proximity (`KdTree`, `SplitTree`, `CoverTree`, `GreedyTree`, `QuadTree`, `SpatialBTree`)
 *   2. Well-Separated Pair Decomposition (`Wspd`: t-spanner, pairs, k-closest, diameter, all-NN)
 *   3. Minimum Spanning Trees (Dual-Tree Boruvka across metrics, WSPD BCP / approx)
 *   4. Barnes-Hut Kernel Sums (all 8 compiled kernels, order 0 vs 2, hover cell-opening inspector)
 *   5. Ordered & Interval (1D) (`IntervalTree` stabbing/overlap & `SegmentTree` lazy range ops)
 */

import initWasm, {
  CoverTree,
  GreedyTree,
  IntervalTree,
  KdTree,
  QuadTree,
  SegmentTree,
  SpatialBTree,
  SplitTree,
  Wspd,
  mst_mutual_reachability,
  morton_encode_2d,
  version as wasmVersion,
} from "../assets/wasm/spatial_trees_wasm.js";

// ---------------------------------------------------------------------------
// Deterministic PRNG & Point-Cloud Presets
// ---------------------------------------------------------------------------

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u = Math.max(1e-12, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function clamp01(v) {
  return Math.max(0.03, Math.min(0.97, v));
}

function generatePreset(preset, n, seed) {
  const rng = mulberry32(seed);
  const pts = new Float64Array(n * 2);

  if (preset === "clusters") {
    const centers = [
      [0.24, 0.28],
      [0.74, 0.30],
      [0.48, 0.75],
    ];
    for (let i = 0; i < n; i++) {
      const isOutlier = i >= Math.floor(n * 0.92);
      if (isOutlier) {
        pts[2 * i] = 0.08 + rng() * 0.84;
        pts[2 * i + 1] = 0.08 + rng() * 0.84;
      } else {
        const c = centers[i % centers.length];
        pts[2 * i] = clamp01(c[0] + randn(rng) * 0.085);
        pts[2 * i + 1] = clamp01(c[1] + randn(rng) * 0.085);
      }
    }
  } else if (preset === "uniform") {
    for (let i = 0; i < n; i++) {
      pts[2 * i] = 0.06 + rng() * 0.88;
      pts[2 * i + 1] = 0.06 + rng() * 0.88;
    }
  } else if (preset === "ring") {
    for (let i = 0; i < n; i++) {
      const theta = (2 * Math.PI * i) / n + (rng() - 0.5) * 0.14;
      const r = 0.34 + randn(rng) * 0.038;
      pts[2 * i] = clamp01(0.5 + r * Math.cos(theta));
      pts[2 * i + 1] = clamp01(0.5 + r * Math.sin(theta));
    }
  } else if (preset === "spiral") {
    for (let i = 0; i < n; i++) {
      const arm = i % 2;
      const t = (i / Math.max(1, n - 1)) * 2.6 * Math.PI;
      const r = 0.05 + 0.38 * (i / Math.max(1, n - 1));
      const ang = t + arm * Math.PI;
      pts[2 * i] = clamp01(0.5 + r * Math.cos(ang) + randn(rng) * 0.018);
      pts[2 * i + 1] = clamp01(0.5 + r * Math.sin(ang) + randn(rng) * 0.018);
    }
  } else if (preset === "grid") {
    const side = Math.ceil(Math.sqrt(n));
    for (let i = 0; i < n; i++) {
      const gx = i % side;
      const gy = Math.floor(i / side);
      const step = 0.82 / Math.max(1, side - 1);
      pts[2 * i] = clamp01(0.09 + gx * step + (rng() - 0.5) * step * 0.24);
      pts[2 * i + 1] = clamp01(0.09 + gy * step + (rng() - 0.5) * step * 0.24);
    }
  } else {
    // adversarial: exponentially decaying 2^-i geometric cluster toward lower-left
    const half = Math.max(2, Math.floor(n * 0.55));
    for (let i = 0; i < n; i++) {
      if (i < half) {
        const s = Math.pow(0.86, i);
        pts[2 * i] = clamp01(0.08 + 0.84 * s + (rng() - 0.5) * 0.015 * s);
        pts[2 * i + 1] = clamp01(0.08 + 0.82 * s + (rng() - 0.5) * 0.02 * s);
      } else {
        const j = i - half;
        const s = Math.pow(0.84, j);
        pts[2 * i] = clamp01(0.12 + 0.78 * s + (rng() - 0.5) * 0.03);
        pts[2 * i + 1] = clamp01(0.88 - 0.74 * s + (rng() - 0.5) * 0.03);
      }
    }
  }
  return pts;
}

function generateIntervals(count, seed) {
  const rng = mulberry32(seed + 101);
  const intervals = new Float64Array(count * 2);
  for (let i = 0; i < count; i++) {
    const a = 0.3 + rng() * 8.2;
    const len = 0.65 + rng() * 2.5;
    const b = Math.min(9.7, a + len);
    intervals[2 * i] = Number(a.toFixed(2));
    intervals[2 * i + 1] = Number(b.toFixed(2));
  }
  const nPts = 14;
  const pts1d = new Float64Array(nPts);
  for (let i = 0; i < nPts; i++) {
    pts1d[i] = Number((0.4 + rng() * 9.2).toFixed(2));
  }
  pts1d.sort();
  return { intervals, pts1d };
}

function generateSegmentValues(n, seed) {
  const rng = mulberry32(seed + 202);
  const vals = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    vals[i] = Math.round((1 + rng() * 9) * 2) / 2;
  }
  return vals;
}

// ---------------------------------------------------------------------------
// Theme Palette & Canvas Drawing Helpers
// ---------------------------------------------------------------------------

function isDarkTheme() {
  return document.body?.getAttribute("data-md-color-scheme") === "slate";
}

function palette() {
  if (isDarkTheme()) {
    return {
      bg: "#151922",
      plotBg: "#1a202c",
      grid: "rgba(148, 163, 184, 0.12)",
      border: "rgba(148, 163, 184, 0.28)",
      text: "#e2e8f0",
      muted: "#94a3b8",
      point: "#cbd5e1",
      pointStroke: "#0f172a",
      primary: "#f87171",
      primaryFill: "rgba(248, 113, 113, 0.16)",
      teal: "#2dd4bf",
      tealFill: "rgba(45, 212, 191, 0.18)",
      amber: "#fbbf24",
      amberFill: "rgba(251, 191, 36, 0.18)",
      blue: "#60a5fa",
      blueFill: "rgba(96, 165, 250, 0.16)",
      violet: "#c084fc",
      splitX: "rgba(248, 113, 113, 0.55)",
      splitY: "rgba(96, 165, 250, 0.55)",
      quadCell: "rgba(148, 163, 184, 0.28)",
    };
  }
  return {
    bg: "#ffffff",
    plotBg: "#fafbfd",
    grid: "rgba(100, 116, 139, 0.10)",
    border: "rgba(100, 116, 139, 0.28)",
    text: "#0f172a",
    muted: "#64748b",
    point: "#334155",
    pointStroke: "#ffffff",
    primary: "#dc2626",
    primaryFill: "rgba(220, 38, 38, 0.12)",
    teal: "#0d9488",
    tealFill: "rgba(13, 148, 136, 0.15)",
    amber: "#d97706",
    amberFill: "rgba(217, 119, 6, 0.16)",
    blue: "#2563eb",
    blueFill: "rgba(37, 99, 235, 0.14)",
    violet: "#7c3aed",
    splitX: "rgba(220, 38, 38, 0.45)",
    splitY: "rgba(37, 99, 235, 0.45)",
    quadCell: "rgba(100, 116, 139, 0.28)",
  };
}

function getPlotBox(width, height) {
  const pad = 26;
  const size = Math.max(80, Math.min(width - 2 * pad, height - 2 * pad));
  const x0 = (width - size) / 2;
  const y0 = (height - size) / 2;
  return { x0, y0, size };
}

function worldToPx(box, x, y) {
  return [box.x0 + x * box.size, box.y0 + (1 - y) * box.size];
}

function pxToWorld(box, px, py) {
  return [(px - box.x0) / box.size, 1 - (py - box.y0) / box.size];
}

function drawPlotFrame(ctx, box, pal) {
  ctx.fillStyle = pal.plotBg;
  ctx.fillRect(box.x0, box.y0, box.size, box.size);

  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < 4; i++) {
    const t = i / 4;
    const gx = box.x0 + t * box.size;
    const gy = box.y0 + t * box.size;
    ctx.moveTo(gx, box.y0);
    ctx.lineTo(gx, box.y0 + box.size);
    ctx.moveTo(box.x0, gy);
    ctx.lineTo(box.x0 + box.size, gy);
  }
  ctx.stroke();

  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(box.x0, box.y0, box.size, box.size);
}

function drawLpBall(ctx, box, cx, cy, r, metric, stroke, fill, dashed = false) {
  if (!Number.isFinite(r) || r <= 0) return;
  const [px, py] = worldToPx(box, cx, cy);
  const rp = r * box.size;
  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x0, box.y0, box.size, box.size);
  ctx.clip();

  ctx.beginPath();
  if (metric === "manhattan") {
    ctx.moveTo(px, py - rp);
    ctx.lineTo(px + rp, py);
    ctx.lineTo(px, py + rp);
    ctx.lineTo(px - rp, py);
    ctx.closePath();
  } else if (metric === "chebyshev") {
    ctx.rect(px - rp, py - rp, 2 * rp, 2 * rp);
  } else {
    ctx.arc(px, py, rp, 0, Math.PI * 2);
  }
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }
  ctx.restore();
}

function drawPoints(ctx, box, pts, pal, highlightMap = null, radius = 3.8) {
  const n = pts.length / 2;
  for (let i = 0; i < n; i++) {
    const [px, py] = worldToPx(box, pts[2 * i], pts[2 * i + 1]);
    const hl = highlightMap ? highlightMap.get(i) : null;
    ctx.beginPath();
    ctx.arc(px, py, hl ? hl.r ?? radius + 1.8 : radius, 0, Math.PI * 2);
    ctx.fillStyle = hl ? hl.color : pal.point;
    ctx.fill();
    ctx.lineWidth = hl ? 1.5 : 1;
    ctx.strokeStyle = pal.pointStroke;
    ctx.stroke();
  }
}

function drawArrow(ctx, x1, y1, x2, y2, headLen = 6) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1.5) return;
  const ang = Math.atan2(dy, dx);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  const hl = Math.min(headLen, len * 0.45);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hl * Math.cos(ang - 0.42), y2 - hl * Math.sin(ang - 0.42));
  ctx.lineTo(x2 - hl * Math.cos(ang + 0.42), y2 - hl * Math.sin(ang + 0.42));
  ctx.closePath();
  ctx.fill();
}

function heatColor(t, dark) {
  const x = Math.max(0, Math.min(1, t));
  // Smooth perceptual ramp: cool indigo/teal -> warm amber -> crimson
  const stops = dark
    ? [
        [20, 28, 44],
        [20, 96, 128],
        [32, 168, 152],
        [234, 179, 8],
        [239, 68, 68],
      ]
    : [
        [244, 247, 252],
        [153, 216, 224],
        [45, 168, 154],
        [245, 158, 11],
        [220, 38, 38],
      ];
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

function edgeWeightColor(t, dark) {
  const [r, g, b] = heatColor(0.2 + 0.8 * t, dark);
  return `rgb(${r}, ${g}, ${b})`;
}

// ---------------------------------------------------------------------------
// Equivalent Python Code Generator
// ---------------------------------------------------------------------------

function buildPythonSnippet(state) {
  const n = state.points.length / 2;
  if (state.tab === "trees") {
    const t = state.treeKind;
    const m = state.metric;
    const lines = ["import numpy as np"];
    if (t === "kdtree") {
      lines.push("from spatial_trees import KdTree", "");
      lines.push(`# points: (${n}, 2) float64 array`);
      lines.push(
        `tree = KdTree(points, metric="${m}", leaf_size=${state.leafSize}, split_rule="${state.splitRule}")`
      );
      if (state.layout !== "dfs") {
        lines.push(`tree.compact(layout="${state.layout}")`);
      }
    } else if (t === "splittree") {
      lines.push("from spatial_trees import SplitTree", "");
      lines.push(`tree = SplitTree(points, metric="${m}")`);
      if (state.layout !== "dfs") {
        lines.push(`tree.compact(layout="${state.layout}")`);
      }
    } else if (t === "covertree") {
      lines.push("from spatial_trees import CoverTree", "");
      lines.push(`tree = CoverTree(points, metric="${m}", base=${state.coverBase.toFixed(2)})`);
    } else if (t === "greedytree") {
      lines.push("from spatial_trees import GreedyTree", "");
      lines.push(`tree = GreedyTree(points, metric="${m}")`);
      lines.push(`landmarks = tree.prefix_net(${state.greedyK})`);
    } else if (t === "quadtree") {
      lines.push("from spatial_trees import QuadTree", "");
      lines.push(`tree = QuadTree(points, leaf_size=${state.leafSize})`);
    } else {
      lines.push("from spatial_trees import SpatialBTree", "");
      lines.push(`tree = SpatialBTree(points, order=${state.btreeOrder})`);
    }

    if (t === "spatial_btree" || state.queryMode === "box") {
      const [x0, y0, x1, y1] = state.boxRect;
      lines.push(
        `hits = tree.query_box([${x0.toFixed(2)}, ${y0.toFixed(2)}], [${x1.toFixed(2)}, ${y1.toFixed(2)}])`
      );
    } else if (state.queryMode === "knn") {
      const epsArg =
        state.knnEps > 0 && (t === "kdtree" || t === "splittree" || t === "covertree" || t === "greedytree")
          ? `, eps=${state.knnEps.toFixed(2)}`
          : "";
      lines.push(`res = tree.query_knn(query_point, k=${state.knnK}${epsArg})`);
    } else {
      lines.push(`graph = tree.query_radius(query_point, radius=${state.radius.toFixed(3)})`);
    }
    return lines.join("\n");
  }

  if (state.tab === "wspd") {
    if (state.wspdMode === "spanner") {
      const s = (4 * (state.wspdStretch + 1)) / (state.wspdStretch - 1);
      return [
        "from spatial_trees import t_spanner",
        "",
        `# Certified stretch t <= ${state.wspdStretch.toFixed(2)} via WSPD separation s = 4(t+1)/(t-1) = ${s.toFixed(2)}`,
        `spanner = t_spanner(points, t=${state.wspdStretch.toFixed(2)})`,
      ].join("\n");
    }
    const lines = [
      "from spatial_trees import SplitTree, Wspd",
      "",
      "tree = SplitTree(points)",
      `wspd = Wspd(tree, s=${state.wspdS.toFixed(2)})`,
    ];
    if (state.wspdMode === "inspect") {
      lines.push(`# ${state.wspdS.toFixed(2)}-well-separated node pairs`);
      lines.push(`u, v = wspd.pairs[${state.wspdPairIdx}]`);
      lines.push("rho_u, rho_v = tree.enclosing_radius(u), tree.enclosing_radius(v)");
    } else if (state.wspdMode === "closest") {
      lines.push("closest = wspd.closest_pair()");
      lines.push(`top_k = wspd.k_closest_pairs(k=${state.wspdClosestK})`);
    } else if (state.wspdMode === "diameter") {
      lines.push("diam = wspd.diameter()  # (1 - 4/s)-approx diameter & upper bound");
    } else {
      lines.push(`ann = wspd.all_nearest_neighbors(approx=${state.wspdAnnApprox ? "True" : "False"})`);
    }
    return lines.join("\n");
  }

  if (state.tab === "mst") {
    if (state.mstMode === "wspd_bcp") {
      return [
        "from spatial_trees import Wspd",
        "",
        "wspd = Wspd(points, s=2.5)",
        'mst = wspd.mst(method="bcp")  # exact via bichromatic closest pairs',
      ].join("\n");
    }
    if (state.mstMode === "wspd_approx") {
      const s = Math.max(2.05, 4.0 / Math.max(0.05, state.mstEps));
      return [
        "from spatial_trees import Wspd",
        "",
        `wspd = Wspd(points, s=${s.toFixed(2)})  # (1 + ${state.mstEps.toFixed(2)})-approx MST`,
        'mst = wspd.mst(method="approx")',
      ].join("\n");
    }
    const treeArg = state.mstMode === "splittree" ? 'tree="splittree"' : 'tree="kdtree"';
    if (state.mstMetric === "mutual_reachability") {
      return [
        "from spatial_trees import MutualReachability, mst",
        "",
        `mst = mst(points, metric=MutualReachability(k=${state.mrK}), ${treeArg})`,
      ].join("\n");
    }
    return [
      "from spatial_trees import mst",
      "",
      `mst = mst(points, metric="${state.mstMetric}", ${treeArg})`,
    ].join("\n");
  }

  if (state.tab === "barnes_hut") {
    const kernelExpr = {
      gaussian: `Gaussian(bandwidth=${state.bhParam.toFixed(3)})`,
      laplace: `Laplace(bandwidth=${state.bhParam.toFixed(3)})`,
      scalar_cauchy: `ScalarCauchy(bandwidth=${state.bhParam.toFixed(3)})`,
      matern32: `Matern32(bandwidth=${state.bhParam.toFixed(3)})`,
      logarithmic: `Logarithmic(eps=${state.bhParam.toFixed(3)})`,
      inverse_square: `InverseSquare(eps=${state.bhParam.toFixed(3)})`,
      inverse_distance: `InverseDistance(eps=${state.bhParam.toFixed(3)})`,
      cauchy: `Cauchy(bandwidth=${state.bhParam.toFixed(3)})`,
    }[state.bhKernel];
    const clsName = kernelExpr.split("(")[0];
    return [
      `from spatial_trees import QuadTree, ${clsName}`,
      "",
      "tree = QuadTree(points, leaf_size=8)",
      `kernel = ${kernelExpr}`,
      `res = tree.barnes_hut(kernel=kernel, theta=${state.bhTheta.toFixed(2)}, order=${state.bhOrder})`,
    ].join("\n");
  }

  // Tab 5: 1D ordered / interval
  if (state.oneDMode === "interval") {
    const lines = [
      "from spatial_trees import IntervalTree",
      "",
      "tree = IntervalTree(intervals, points=points_1d)",
      `stabbed = tree.stab(${state.probeX.toFixed(2)})`,
    ];
    if (state.overlapWin) {
      const [lo, hi] = state.overlapWin;
      lines.push(`overlapping = tree.query_overlap(${lo.toFixed(2)}, ${hi.toFixed(2)})`);
      lines.push(`in_window = tree.query_points(${lo.toFixed(2)}, ${hi.toFixed(2)})`);
    }
    return lines.join("\n");
  }
  if (state.oneDMode === "seg_geom") {
    return [
      "from spatial_trees import SegmentTree",
      "",
      `seg = SegmentTree.from_intervals(intervals, closed="${state.segClosed}")`,
      `stabbed = seg.stab(${state.probeX.toFixed(2)})`,
      `depth = seg.stab_count(${state.probeX.toFixed(2)})`,
      "length = seg.measure()          # O(1) exact union measure",
      "comps = seg.n_components()      # O(1) connected union components",
      "max_d, x_star = seg.max_depth() # maximum overlap clique",
    ].join("\n");
  }
  const [s, e] = state.segRange;
  return [
    "from spatial_trees import SegmentTree",
    "",
    `seg = SegmentTree(values, op="${state.segOp}")`,
    `ans = seg.query(${s}, ${e})  # half-open [${s}, ${e})`,
    `seg.range_add(${s}, ${e}, delta=2.0)  # O(log n) lazy range update`,
  ].join("\n");
}

// ---------------------------------------------------------------------------
// Main Playground Application
// ---------------------------------------------------------------------------

class SpatialPlayground {
  constructor(mount) {
    this.mount = mount;
    this.state = {
      tab: "trees",
      preset: "clusters",
      seed: 42,
      nPoints: 96,
      points: generatePreset("clusters", 96, 42),
      hoverWorld: [0.52, 0.48],
      pointerInside: false,
      dragIndex: -1,
      boxDragStart: null,
      boxRect: [0.22, 0.22, 0.64, 0.62],

      // Tab 1: Trees
      treeKind: "kdtree",
      metric: "euclidean",
      leafSize: 8,
      splitRule: "sliding_midpoint",
      layout: "dfs",
      coverBase: 1.4,
      showCoverBalls: true,
      showSplitBalls: false,
      greedyK: 14,
      showGreedyPred: true,
      btreeOrder: 16,
      queryMode: "knn",
      knnK: 6,
      knnEps: 0.0,
      radius: 0.16,

      // Tab 2: WSPD
      wspdS: 3.0,
      wspdStretch: 2.5,
      wspdMode: "spanner",
      wspdPairIdx: 0,
      wspdClosestK: 8,
      wspdAnnApprox: false,

      // Tab 3: MST
      mstMode: "kdtree",
      mstMetric: "euclidean",
      mstEps: 0.25,
      mrK: 5,
      colorByWeight: true,

      // Tab 4: Barnes-Hut
      bhKernel: "gaussian",
      bhTheta: 0.5,
      bhOrder: 2,
      bhParam: 0.12,
      bhShowCells: true,

      // Tab 5: 1D
      oneDMode: "seg_geom",
      segClosed: "both",
      ...generateIntervals(18, 42),
      probeX: 4.8,
      overlapWin: [2.6, 5.8],
      winDragStart: null,
      segValues: generateSegmentValues(16, 42),
      segOp: "sum",
      segRange: [3, 10],
      segDragStart: null,
    };

    this.cache = {};
    this.offscreen = document.createElement("canvas");
    this.telemetryItems = [];

    this.buildShell();
    this.rebuildActiveCache();
    this.renderControls();
    this.updateCodeDrawer();
    this.resizeAndDraw();

    this.resizeObserver = new ResizeObserver(() => this.resizeAndDraw());
    this.resizeObserver.observe(this.canvasWrap);

    this.themeObserver = new MutationObserver(() => {
      if (this.state.tab === "barnes_hut") this.rebuildHeatmapBitmap();
      this.draw();
    });
    if (document.body) {
      this.themeObserver.observe(document.body, {
        attributes: true,
        attributeFilter: ["data-md-color-scheme"],
      });
    }
  }

  freeCache() {
    for (const key of Object.keys(this.cache)) {
      const v = this.cache[key];
      if (v && typeof v.free === "function") {
        try {
          v.free();
        } catch {
          // already freed
        }
      }
    }
    this.cache = {};
  }

  buildShell() {
    this.mount.innerHTML = "";
    const root = document.createElement("div");
    root.className = "sp-root";

    // Tab bar
    const tabs = document.createElement("div");
    tabs.className = "sp-tabs";
    tabs.setAttribute("role", "tablist");
    const tabDefs = [
      ["trees", "Trees & Proximity"],
      ["wspd", "WSPD"],
      ["mst", "MST"],
      ["barnes_hut", "Kernel Sums"],
      ["one_d", "Interval & Segment (1D)"],
    ];
    this.tabButtons = new Map();
    for (const [id, label] of tabDefs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sp-tab" + (this.state.tab === id ? " is-active" : "");
      btn.textContent = label;
      btn.setAttribute("role", "tab");
      btn.addEventListener("click", () => this.switchTab(id));
      tabs.appendChild(btn);
      this.tabButtons.set(id, btn);
    }
    root.appendChild(tabs);

    // Workspace: stage + controls
    const workspace = document.createElement("div");
    workspace.className = "sp-workspace";

    const stage = document.createElement("div");
    stage.className = "sp-stage";

    this.canvasWrap = document.createElement("div");
    this.canvasWrap.className = "sp-canvas-wrap";

    this.canvas = document.createElement("canvas");
    this.canvas.className = "sp-canvas";
    this.canvasWrap.appendChild(this.canvas);

    this.hintOverlay = document.createElement("div");
    this.hintOverlay.className = "sp-hint-overlay";
    this.canvasWrap.appendChild(this.hintOverlay);

    stage.appendChild(this.canvasWrap);

    this.telemetryBar = document.createElement("div");
    this.telemetryBar.className = "sp-telemetry";
    stage.appendChild(this.telemetryBar);

    this.controlsEl = document.createElement("aside");
    this.controlsEl.className = "sp-controls";

    workspace.appendChild(stage);
    workspace.appendChild(this.controlsEl);
    root.appendChild(workspace);

    // Collapsible Equivalent Python Code Drawer
    this.codeDrawer = document.createElement("details");
    this.codeDrawer.className = "sp-code-drawer";
    const summary = document.createElement("summary");
    summary.textContent = `Equivalent Python code  (spatial-trees WASM v${wasmVersion()})`;
    this.codeDrawer.appendChild(summary);

    const codeHeader = document.createElement("div");
    codeHeader.className = "sp-code-header";
    const codeNote = document.createElement("span");
    codeNote.className = "sp-note";
    codeNote.textContent = "Updates live with active tab, tree, metric, and parameters.";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "sp-copy-btn";
    copyBtn.textContent = "Copy Python";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(this.codeEl.textContent || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy Python";
        }, 1400);
      } catch {
        copyBtn.textContent = "Select & Copy";
      }
    });
    codeHeader.appendChild(codeNote);
    codeHeader.appendChild(copyBtn);
    this.codeDrawer.appendChild(codeHeader);

    const pre = document.createElement("pre");
    pre.className = "sp-code-pre";
    this.codeEl = document.createElement("code");
    pre.appendChild(this.codeEl);
    this.codeDrawer.appendChild(pre);

    root.appendChild(this.codeDrawer);
    this.mount.appendChild(root);

    this.bindPointerEvents();
  }

  switchTab(tabId) {
    if (this.state.tab === tabId) return;
    this.state.tab = tabId;
    for (const [id, btn] of this.tabButtons.entries()) {
      btn.classList.toggle("is-active", id === tabId);
    }
    this.rebuildActiveCache();
    this.renderControls();
    this.updateCodeDrawer();
    this.draw();
  }

  updateCodeDrawer() {
    this.codeEl.textContent = buildPythonSnippet(this.state);
  }

  setTelemetry(items) {
    this.telemetryBar.innerHTML = "";
    for (const [label, value] of items) {
      const span = document.createElement("span");
      span.className = "sp-metric";
      const l = document.createElement("span");
      l.className = "sp-metric-label";
      l.textContent = label + ":";
      const v = document.createElement("span");
      v.className = "sp-metric-val";
      v.textContent = String(value);
      span.appendChild(l);
      span.appendChild(v);
      this.telemetryBar.appendChild(span);
    }
  }

  // -------------------------------------------------------------------------
  // Cache Rebuilding (Runs WASM Construction Only on Structural Changes)
  // -------------------------------------------------------------------------

  rebuildActiveCache() {
    this.freeCache();
    const s = this.state;
    const pts = s.points;
    const n = pts.length / 2;
    const t0 = performance.now();

    if (s.tab === "trees") {
      if (s.treeKind === "kdtree") {
        const tree = new KdTree(pts, 2, s.metric, null, s.leafSize, s.splitRule);
        if (s.layout !== "dfs") tree.compact(s.layout);
        const st = tree.structure_flat();
        this.cache = {
          tree,
          nNodes: st.n_nodes,
          height: tree.height,
          splitDim: st.split_dim(),
          splitVal: st.split_val(),
          depths: st.depths(),
          aabbMins: st.aabb_mins(),
          aabbMaxs: st.aabb_maxs(),
        };
        st.free();
      } else if (s.treeKind === "splittree") {
        const tree = new SplitTree(pts, 2, s.metric, null);
        if (s.layout !== "dfs") tree.compact(s.layout);
        const st = tree.structure_flat();
        this.cache = {
          tree,
          nNodes: st.n_nodes,
          height: tree.height,
          splitDim: st.split_dim(),
          splitVal: st.split_val(),
          radii: st.radii(),
          depths: st.depths(),
          aabbMins: st.aabb_mins(),
          aabbMaxs: st.aabb_maxs(),
          rootRadius: tree.root_radius,
        };
        st.free();
      } else if (s.treeKind === "covertree") {
        const tree = new CoverTree(pts, 2, s.metric, null, s.coverBase);
        const st = tree.structure_flat();
        this.cache = {
          tree,
          nNodes: st.n_nodes,
          height: tree.height,
          base: st.base,
          pointIds: st.point_ids(),
          parent: st.parent(),
          level: st.level(),
          maxDist: st.max_dist(),
          counts: st.counts(),
        };
        st.free();
      } else if (s.treeKind === "greedytree") {
        const tree = new GreedyTree(pts, 2, s.metric, null, 0);
        const st = tree.structure_flat();
        this.cache = {
          tree,
          nNodes: tree.n_nodes,
          height: tree.height,
          order: st.order(),
          predecessors: st.predecessors(),
          radii: st.radii(),
        };
        st.free();
      } else if (s.treeKind === "quadtree") {
        const tree = new QuadTree(pts, null, s.leafSize, 16);
        const st = tree.structure_flat();
        this.cache = {
          tree,
          nNodes: st.n_nodes,
          height: tree.height,
          children: st.children(),
          depths: st.depths(),
          counts: st.counts(),
          cellCenters: st.cell_centers(),
          cellSides: st.cell_sides(),
          centroids: st.centroids(),
        };
        st.free();
      } else {
        const tree = new SpatialBTree(pts, s.btreeOrder);
        // Compute Morton Z-order sorting via WASM morton_encode_2d
        const xs = new Uint32Array(n);
        const ys = new Uint32Array(n);
        for (let i = 0; i < n; i++) {
          xs[i] = Math.max(0, Math.min(65535, Math.round(pts[2 * i] * 65535)));
          ys[i] = Math.max(0, Math.min(65535, Math.round(pts[2 * i + 1] * 65535)));
        }
        const codes = morton_encode_2d(xs, ys);
        const order = Array.from({ length: n }, (_, i) => i).sort((a, b) =>
          codes[a] < codes[b] ? -1 : codes[a] > codes[b] ? 1 : a - b
        );
        this.cache = { tree, mortonOrder: order };
      }
      this.cache.buildMs = performance.now() - t0;
      return;
    }

    if (s.tab === "wspd") {
      const effS =
        s.wspdMode === "spanner"
          ? (4.0 * (s.wspdStretch + 1.0)) / (s.wspdStretch - 1.0)
          : s.wspdS;
      const splitTree = new SplitTree(pts, 2, "euclidean", null);
      const wspd = Wspd.from_split_tree(splitTree, effS);
      const nPairs = wspd.n_pairs;
      if (s.wspdPairIdx >= nPairs) s.wspdPairIdx = Math.max(0, nPairs - 1);

      const closest = effS > 2.0 ? wspd.closest_pair() : new Float64Array(0);
      const kClosestRes = wspd.k_closest_pairs(s.wspdClosestK);
      const kClosestPairs = kClosestRes.pairs();
      const kClosestDists = kClosestRes.distances();
      kClosestRes.free();

      const spannerRes = wspd.spanner();
      const spannerEdges = spannerRes.edges();
      const spannerStretch = spannerRes.stretch;
      spannerRes.free();

      const diamRes = wspd.diameter();
      const diam = {
        u: diamRes.u,
        v: diamRes.v,
        distance: diamRes.distance,
        upperBound: diamRes.upper_bound,
        approxRatio: diamRes.approx_ratio,
      };
      diamRes.free();

      let annExactIdx = null;
      let annApproxIdx = null;
      let annDiffs = 0;
      if (effS > 2.0) {
        const annExactRes = wspd.all_nearest_neighbors(false);
        annExactIdx = annExactRes.indices();
        annExactRes.free();

        const annApproxRes = wspd.all_nearest_neighbors(true);
        annApproxIdx = annApproxRes.indices();
        annApproxRes.free();

        for (let i = 0; i < annExactIdx.length; i++) {
          if (annExactIdx[i] !== annApproxIdx[i]) annDiffs++;
        }
      }

      const st = splitTree.structure_flat();
      this.cache = {
        splitTree,
        wspd,
        effS,
        nPairs,
        closest,
        kClosestPairs,
        kClosestDists,
        spannerEdges,
        spannerStretch,
        diam,
        annExactIdx,
        annApproxIdx,
        annDiffs,
        splitDim: st.split_dim(),
        splitVal: st.split_val(),
        aabbMins: st.aabb_mins(),
        aabbMaxs: st.aabb_maxs(),
        nNodes: st.n_nodes,
        buildMs: performance.now() - t0,
      };
      st.free();
      return;
    }

    if (s.tab === "mst") {
      // Also compute exact weight baseline for approx comparison
      let edges, weights, totalWeight, coreDistances = null, exactWeight = null;
      if (s.mstMode === "wspd_bcp" || s.mstMode === "wspd_approx") {
        const sep = s.mstMode === "wspd_bcp" ? 2.5 : Math.max(2.05, 4.0 / Math.max(0.05, s.mstEps));
        const wspd = new Wspd(pts, 2, sep);
        const res = wspd.mst(s.mstMode === "wspd_bcp" ? "bcp" : "approx");
        edges = res.edges();
        weights = res.weights();
        totalWeight = res.total_weight;
        res.free();
        if (s.mstMode === "wspd_approx") {
          const ex = wspd.mst("bcp");
          exactWeight = ex.total_weight;
          ex.free();
        }
        wspd.free();
      } else if (s.mstMetric === "mutual_reachability") {
        const res = mst_mutual_reachability(pts, 2, s.mrK, "euclidean", null);
        edges = res.edges();
        weights = res.weights();
        totalWeight = res.total_weight;
        coreDistances = res.core_distances();
        res.free();
      } else if (s.mstMode === "splittree") {
        const tree = new SplitTree(pts, 2, s.mstMetric, null);
        const res = tree.mst();
        edges = res.edges();
        weights = res.weights();
        totalWeight = res.total_weight;
        res.free();
        tree.free();
      } else {
        const tree = new KdTree(pts, 2, s.mstMetric, null, 12, "sliding_midpoint");
        const res = tree.mst();
        edges = res.edges();
        weights = res.weights();
        totalWeight = res.total_weight;
        res.free();
        tree.free();
      }

      let minW = Infinity, maxW = 0;
      for (let i = 0; i < weights.length; i++) {
        if (weights[i] < minW) minW = weights[i];
        if (weights[i] > maxW) maxW = weights[i];
      }
      this.cache = {
        edges,
        weights,
        totalWeight,
        exactWeight,
        coreDistances,
        minW: Number.isFinite(minW) ? minW : 0,
        maxW,
        buildMs: performance.now() - t0,
      };
      return;
    }

    if (s.tab === "barnes_hut") {
      const tree = new QuadTree(pts, null, 6, 16);
      const st = tree.structure_flat();
      const isVector =
        s.bhKernel === "inverse_square" ||
        s.bhKernel === "inverse_distance" ||
        s.bhKernel === "cauchy";

      // Self-evaluation accuracy against exact theta=0
      const tEval = performance.now();
      const approxSelf = tree.barnes_hut(s.bhKernel, s.bhOrder, s.bhTheta, s.bhParam, null, true);
      const evalMs = performance.now() - tEval;
      const approxVals = approxSelf.values();
      const directEvals = approxSelf.direct_evals;
      const farEvals = approxSelf.far_field_evals;
      approxSelf.free();

      const exactSelf = tree.barnes_hut(s.bhKernel, 0, 0.0, s.bhParam, null, true);
      const exactVals = exactSelf.values();
      exactSelf.free();

      let errSq = 0, normSq = 0;
      for (let i = 0; i < exactVals.length; i++) {
        const d = approxVals[i] - exactVals[i];
        errSq += d * d;
        normSq += exactVals[i] * exactVals[i];
      }
      const relL2 = normSq > 1e-24 ? Math.sqrt(errSq / normSq) : 0;

      // Grid evaluation for heatmap or quiver field
      const gridN = isVector ? 15 : 34;
      const targets = new Float64Array(gridN * gridN * 2);
      for (let gy = 0; gy < gridN; gy++) {
        const wy = (gy + 0.5) / gridN;
        for (let gx = 0; gx < gridN; gx++) {
          const wx = (gx + 0.5) / gridN;
          const idx = (gy * gridN + gx) * 2;
          targets[idx] = wx;
          targets[idx + 1] = wy;
        }
      }
      const gridRes = tree.barnes_hut(s.bhKernel, s.bhOrder, s.bhTheta, s.bhParam, targets, false);
      const gridVals = gridRes.values();
      gridRes.free();

      this.cache = {
        tree,
        isVector,
        gridN,
        gridVals,
        relL2,
        directEvals,
        farEvals,
        evalMs,
        nNodes: st.n_nodes,
        children: st.children(),
        counts: st.counts(),
        cellCenters: st.cell_centers(),
        cellSides: st.cell_sides(),
        centroids: st.centroids(),
      };
      st.free();
      this.rebuildHeatmapBitmap();
      return;
    }

    if (s.tab === "one_d") {
      if (s.oneDMode === "interval" || s.oneDMode === "seg_geom") {
        const tree =
          s.oneDMode === "interval"
            ? new IntervalTree(s.intervals, s.pts1d)
            : SegmentTree.from_intervals(s.intervals, s.segClosed, null, "sum");
        const endpoints = s.oneDMode === "seg_geom" ? tree.endpoints() : null;
        // Greedy lane assignment for clean non-overlapping interval bars
        const m = s.intervals.length / 2;
        const order = Array.from({ length: m }, (_, i) => i).sort(
          (a, b) => s.intervals[2 * a] - s.intervals[2 * b]
        );
        const laneEnds = [];
        const lanes = new Int32Array(m);
        for (const id of order) {
          const lo = s.intervals[2 * id];
          const hi = s.intervals[2 * id + 1];
          let placed = -1;
          for (let l = 0; l < laneEnds.length; l++) {
            if (laneEnds[l] + 0.22 <= lo) {
              placed = l;
              laneEnds[l] = hi;
              break;
            }
          }
          if (placed === -1) {
            placed = laneEnds.length;
            laneEnds.push(hi);
          }
          lanes[id] = placed;
        }
        this.cache = { tree, endpoints, lanes, nLanes: Math.max(1, laneEnds.length) };
      } else {
        const tree = new SegmentTree(s.segValues, s.segOp);
        this.cache = { tree };
      }
    }
  }

  rebuildHeatmapBitmap() {
    if (!this.cache || this.cache.isVector || !this.cache.gridVals) return;
    const { gridN, gridVals } = this.cache;
    this.offscreen.width = gridN;
    this.offscreen.height = gridN;
    const octx = this.offscreen.getContext("2d");
    const img = octx.createImageData(gridN, gridN);
    let minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < gridVals.length; i++) {
      if (Number.isFinite(gridVals[i])) {
        if (gridVals[i] < minV) minV = gridVals[i];
        if (gridVals[i] > maxV) maxV = gridVals[i];
      }
    }
    const span = Math.max(1e-12, maxV - minV);
    const dark = isDarkTheme();
    for (let gy = 0; gy < gridN; gy++) {
      for (let gx = 0; gx < gridN; gx++) {
        // Flip y so gy=0 (bottom) renders at bottom of offscreen canvas
        const v = gridVals[(gridN - 1 - gy) * gridN + gx];
        const t = Number.isFinite(v) ? (v - minV) / span : 0;
        const [r, g, b] = heatColor(t, dark);
        const off = (gy * gridN + gx) * 4;
        img.data[off] = r;
        img.data[off + 1] = g;
        img.data[off + 2] = b;
        img.data[off + 3] = dark ? 215 : 195;
      }
    }
    octx.putImageData(img, 0, 0);
  }

  // -------------------------------------------------------------------------
  // Controls Panel Builder
  // -------------------------------------------------------------------------

  renderControls() {
    const el = this.controlsEl;
    el.innerHTML = "";
    const s = this.state;

    const addTitle = (text) => {
      const h = document.createElement("div");
      h.className = "sp-section-title";
      h.textContent = text;
      el.appendChild(h);
    };

    const addDivider = () => {
      const hr = document.createElement("hr");
      hr.className = "sp-divider";
      el.appendChild(hr);
    };

    const addSelect = (label, value, options, onChange, disabled = false) => {
      const f = document.createElement("div");
      f.className = "sp-field";
      const l = document.createElement("label");
      l.className = "sp-label";
      l.textContent = label;
      const sel = document.createElement("select");
      sel.className = "sp-select";
      sel.disabled = disabled;
      for (const [val, text] of options) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = text;
        if (val === value) opt.selected = true;
        sel.appendChild(opt);
      }
      sel.addEventListener("change", () => onChange(sel.value));
      f.appendChild(l);
      f.appendChild(sel);
      el.appendChild(f);
    };

    const addSlider = (label, value, min, max, step, fmt, onInput) => {
      const f = document.createElement("div");
      f.className = "sp-field";
      const row = document.createElement("div");
      row.className = "sp-field-row";
      const l = document.createElement("label");
      l.className = "sp-label";
      l.textContent = label;
      const badge = document.createElement("span");
      badge.className = "sp-val-badge";
      badge.textContent = fmt(value);
      row.appendChild(l);
      row.appendChild(badge);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.className = "sp-range";
      inp.min = String(min);
      inp.max = String(max);
      inp.step = String(step);
      inp.value = String(value);
      inp.addEventListener("input", () => {
        const v = Number(inp.value);
        badge.textContent = fmt(v);
        onInput(v);
      });
      f.appendChild(row);
      f.appendChild(inp);
      el.appendChild(f);
    };

    const addCheck = (label, checked, onChange) => {
      const lbl = document.createElement("label");
      lbl.className = "sp-check";
      const inp = document.createElement("input");
      inp.type = "checkbox";
      inp.checked = checked;
      inp.addEventListener("change", () => onChange(inp.checked));
      lbl.appendChild(inp);
      lbl.appendChild(document.createTextNode(label));
      el.appendChild(lbl);
    };

    const addBtnGroup = (buttons) => {
      const row = document.createElement("div");
      row.className = "sp-btn-row";
      for (const { label, active, onClick } of buttons) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "sp-btn" + (active ? " is-active" : "");
        b.textContent = label;
        b.addEventListener("click", onClick);
        row.appendChild(b);
      }
      el.appendChild(row);
    };

    const addDatasetBlock = () => {
      addTitle("Dataset");
      addSelect(
        "Point Cloud Preset",
        s.preset,
        [
          ["clusters", "Clusters (3 blobs + outliers)"],
          ["uniform", "Uniform random"],
          ["ring", "Noisy ring"],
          ["spiral", "Two-arm spiral"],
          ["grid", "Jittered grid"],
          ["adversarial", "Adversarial 2^-i"],
        ],
        (v) => {
          s.preset = v;
          s.points = generatePreset(s.preset, s.nPoints, s.seed);
          s.greedyK = Math.min(s.greedyK, s.nPoints);
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        }
      );
      addSlider("Points N", s.nPoints, 16, 320, 4, (v) => String(v), (v) => {
        s.nPoints = v;
        s.points = generatePreset(s.preset, s.nPoints, s.seed);
        s.greedyK = Math.min(s.greedyK, s.nPoints);
        this.rebuildActiveCache();
        this.updateCodeDrawer();
        this.draw();
      });
      addBtnGroup([
        {
          label: "Reseed",
          onClick: () => {
            s.seed = (s.seed * 1664525 + 1013904223) >>> 0;
            s.points = generatePreset(s.preset, s.nPoints, s.seed);
            this.rebuildActiveCache();
            this.updateCodeDrawer();
            this.draw();
          },
        },
        {
          label: "Reset",
          onClick: () => {
            s.seed = 42;
            s.points = generatePreset(s.preset, s.nPoints, s.seed);
            this.rebuildActiveCache();
            this.updateCodeDrawer();
            this.draw();
          },
        },
      ]);
    };

    if (s.tab === "trees") {
      addTitle("Tree Structure");
      addSelect(
        "Index Family",
        s.treeKind,
        [
          ["kdtree", "KdTree (axis-aligned)"],
          ["splittree", "SplitTree (Callahan-Kosaraju)"],
          ["covertree", "CoverTree (nearest-ancestor)"],
          ["greedytree", "GreedyTree (r-net hierarchy)"],
          ["quadtree", "QuadTree (2D cells)"],
          ["spatial_btree", "SpatialBTree (Morton Z-order)"],
        ],
        (v) => {
          s.treeKind = v;
          if (v === "quadtree" || v === "spatial_btree") {
            s.metric = "euclidean";
          }
          if (v === "spatial_btree") {
            s.queryMode = "box";
          } else if ((v === "covertree" || v === "greedytree") && s.queryMode === "box") {
            s.queryMode = "knn";
          }
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        }
      );

      const supportsMetric = s.treeKind !== "quadtree" && s.treeKind !== "spatial_btree";
      addSelect(
        "Metric",
        supportsMetric ? s.metric : "euclidean",
        [
          ["euclidean", "Euclidean (L2)"],
          ["manhattan", "Manhattan (L1)"],
          ["chebyshev", "Chebyshev (Linf)"],
        ],
        (v) => {
          s.metric = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        },
        !supportsMetric
      );

      if (s.treeKind === "kdtree") {
        addSlider("Leaf size", s.leafSize, 1, 24, 1, (v) => String(v), (v) => {
          s.leafSize = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
        addSelect(
          "Split rule",
          s.splitRule,
          [
            ["sliding_midpoint", "Sliding midpoint"],
            ["median", "Median"],
          ],
          (v) => {
            s.splitRule = v;
            this.rebuildActiveCache();
            this.updateCodeDrawer();
            this.draw();
          }
        );
        addSelect(
          "Arena layout",
          s.layout,
          [
            ["dfs", "DFS (build order)"],
            ["bfs", "BFS (breadth-first)"],
            ["veb", "vEB (van Emde Boas)"],
          ],
          (v) => {
            s.layout = v;
            this.rebuildActiveCache();
            this.updateCodeDrawer();
            this.draw();
          }
        );
      } else if (s.treeKind === "splittree") {
        addSelect(
          "Arena layout",
          s.layout,
          [
            ["dfs", "DFS (build order)"],
            ["bfs", "BFS (breadth-first)"],
            ["veb", "vEB (van Emde Boas)"],
          ],
          (v) => {
            s.layout = v;
            this.rebuildActiveCache();
            this.updateCodeDrawer();
            this.draw();
          }
        );
        addCheck("Show enclosing balls", s.showSplitBalls, (c) => {
          s.showSplitBalls = c;
          this.draw();
        });
      } else if (s.treeKind === "covertree") {
        addSlider("Scale base b", s.coverBase, 1.15, 2.4, 0.05, (v) => v.toFixed(2), (v) => {
          s.coverBase = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
        addCheck("Show cover balls", s.showCoverBalls, (c) => {
          s.showCoverBalls = c;
          this.draw();
        });
      } else if (s.treeKind === "greedytree") {
        const n = s.points.length / 2;
        addSlider("Prefix r-net k", Math.min(s.greedyK, n), 2, Math.max(2, n), 1, (v) => String(v), (v) => {
          s.greedyK = v;
          this.updateCodeDrawer();
          this.draw();
        });
        addCheck("Show predecessor edges", s.showGreedyPred, (c) => {
          s.showGreedyPred = c;
          this.draw();
        });
      } else if (s.treeKind === "quadtree") {
        addSlider("Leaf size", s.leafSize, 1, 16, 1, (v) => String(v), (v) => {
          s.leafSize = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
      } else {
        addSlider("B-tree order", s.btreeOrder, 4, 32, 2, (v) => String(v), (v) => {
          s.btreeOrder = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
      }

      addDivider();
      addTitle("Live Query");
      const queryButtons = [];
      if (s.treeKind !== "spatial_btree") {
        queryButtons.push({
          label: "k-NN",
          active: s.queryMode === "knn",
          onClick: () => {
            s.queryMode = "knn";
            this.renderControls();
            this.updateCodeDrawer();
            this.draw();
          },
        });
        queryButtons.push({
          label: "Radius",
          active: s.queryMode === "radius",
          onClick: () => {
            s.queryMode = "radius";
            this.renderControls();
            this.updateCodeDrawer();
            this.draw();
          },
        });
      }
      if (s.treeKind !== "covertree" && s.treeKind !== "greedytree") {
        queryButtons.push({
          label: "Box",
          active: s.queryMode === "box",
          onClick: () => {
            s.queryMode = "box";
            this.renderControls();
            this.updateCodeDrawer();
            this.draw();
          },
        });
      }
      addBtnGroup(queryButtons);

      if (s.queryMode === "knn") {
        addSlider("Neighbors k", s.knnK, 1, 20, 1, (v) => String(v), (v) => {
          s.knnK = v;
          this.updateCodeDrawer();
          this.draw();
        });
        if (s.treeKind !== "quadtree" && s.treeKind !== "spatial_btree") {
          addSlider("Approx eps", s.knnEps, 0, 1.0, 0.05, (v) => v.toFixed(2), (v) => {
            s.knnEps = v;
            this.updateCodeDrawer();
            this.draw();
          });
        }
      } else if (s.queryMode === "radius") {
        addSlider("Radius r", s.radius, 0.03, 0.45, 0.01, (v) => v.toFixed(2), (v) => {
          s.radius = v;
          this.updateCodeDrawer();
          this.draw();
        });
      }

      addDivider();
      addDatasetBlock();
      return;
    }

    if (s.tab === "wspd") {
      addTitle("Geometric Solver");
      addSelect(
        "Overlay",
        s.wspdMode,
        [
          ["spanner", "Geometric t-spanner"],
          ["inspect", "Inspect well-separated pairs"],
          ["closest", "Exact closest & k-closest pairs"],
          ["diameter", "(1 - 4/s)-approximate diameter"],
          ["ann", "All-nearest neighbors (exact vs approx)"],
        ],
        (v) => {
          s.wspdMode = v;
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        }
      );

      if (s.wspdMode === "spanner") {
        addTitle("Spanner Stretch");
        const sNote = document.createElement("p");
        sNote.className = "sp-note";
        const fmtSNote = (t) => {
          const cs = (4 * (t + 1)) / (t - 1);
          return `Maps to WSPD separation s = 4(t+1)/(t-1) = ${cs.toFixed(2)}. Smaller t increases s and edge density.`;
        };
        addSlider("Stretch factor t", s.wspdStretch, 1.5, 8.0, 0.1, (v) => v.toFixed(1), (v) => {
          s.wspdStretch = v;
          sNote.textContent = fmtSNote(v);
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
        sNote.textContent = fmtSNote(s.wspdStretch);
        el.appendChild(sNote);
      } else {
        addTitle("WSPD Configuration");
        addSlider("Separation s", s.wspdS, 0.5, 10.0, 0.25, (v) => v.toFixed(2), (v) => {
          s.wspdS = v;
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        });
      }

      if (s.wspdMode === "inspect") {
        const maxIdx = Math.max(0, (this.cache.nPairs || 1) - 1);
        addSlider(
          "Pair index",
          Math.min(s.wspdPairIdx, maxIdx),
          0,
          maxIdx,
          1,
          (v) => `${v} / ${maxIdx}`,
          (v) => {
            s.wspdPairIdx = v;
            this.updateCodeDrawer();
            this.draw();
          }
        );
        addBtnGroup([
          {
            label: "Prev",
            onClick: () => {
              s.wspdPairIdx = (s.wspdPairIdx - 1 + this.cache.nPairs) % Math.max(1, this.cache.nPairs);
              this.renderControls();
              this.updateCodeDrawer();
              this.draw();
            },
          },
          {
            label: "Next",
            onClick: () => {
              s.wspdPairIdx = (s.wspdPairIdx + 1) % Math.max(1, this.cache.nPairs);
              this.renderControls();
              this.updateCodeDrawer();
              this.draw();
            },
          },
        ]);
      } else if (s.wspdMode === "closest") {
        addSlider("Top k pairs", s.wspdClosestK, 1, 24, 1, (v) => String(v), (v) => {
          s.wspdClosestK = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
      } else if (s.wspdMode === "ann") {
        addCheck("Use (1 + 2/s)-approximate All-NN", s.wspdAnnApprox, (c) => {
          s.wspdAnnApprox = c;
          this.updateCodeDrawer();
          this.draw();
        });
      }

      addDivider();
      addDatasetBlock();
      return;
    }

    if (s.tab === "mst") {
      addTitle("Spanning Tree Algorithm");
      addSelect(
        "Solver",
        s.mstMode,
        [
          ["kdtree", "KdTree Dual-Tree Boruvka (exact)"],
          ["splittree", "SplitTree Dual-Tree Boruvka (exact)"],
          ["wspd_bcp", "WSPD BCP (exact)"],
          ["wspd_approx", "WSPD (1 + eps)-approx MST"],
        ],
        (v) => {
          s.mstMode = v;
          if (v === "wspd_bcp" || v === "wspd_approx") s.mstMetric = "euclidean";
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        }
      );

      const canPickMetric = s.mstMode !== "wspd_bcp" && s.mstMode !== "wspd_approx";
      addSelect(
        "Metric",
        canPickMetric ? s.mstMetric : "euclidean",
        [
          ["euclidean", "Euclidean (L2)"],
          ["manhattan", "Manhattan (L1)"],
          ["chebyshev", "Chebyshev (Linf)"],
          ["mutual_reachability", "Mutual reachability (k-core)"],
        ],
        (v) => {
          s.mstMetric = v;
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        },
        !canPickMetric
      );

      if (s.mstMode === "wspd_approx") {
        addSlider("Approx eps", s.mstEps, 0.05, 1.0, 0.05, (v) => v.toFixed(2), (v) => {
          s.mstEps = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
      } else if (canPickMetric && s.mstMetric === "mutual_reachability") {
        addSlider("Core neighbor k", s.mrK, 2, 16, 1, (v) => String(v), (v) => {
          s.mrK = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        });
      }
      addCheck("Color edges by weight", s.colorByWeight, (c) => {
        s.colorByWeight = c;
        this.draw();
      });

      addDivider();
      addDatasetBlock();
      return;
    }

    if (s.tab === "barnes_hut") {
      addTitle("Kernel & Expansion");
      addSelect(
        "Kernel",
        s.bhKernel,
        [
          ["gaussian", "Gaussian (scalar RBF)"],
          ["laplace", "Laplace / Exponential (scalar)"],
          ["scalar_cauchy", "Scalar Cauchy (scalar)"],
          ["matern32", "Matern-3/2 (scalar)"],
          ["logarithmic", "Logarithmic potential (scalar)"],
          ["inverse_square", "Inverse Square (vector field)"],
          ["inverse_distance", "Inverse Distance (vector field)"],
          ["cauchy", "Cauchy 1/(r^2+eps^2) (vector)"],
        ],
        (v) => {
          s.bhKernel = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        }
      );

      addSlider("Opening theta", s.bhTheta, 0.0, 1.2, 0.05, (v) => v.toFixed(2), (v) => {
        s.bhTheta = v;
        this.rebuildActiveCache();
        this.updateCodeDrawer();
        this.draw();
      });

      addBtnGroup([
        {
          label: "Order 0 (Centroid)",
          active: s.bhOrder === 0,
          onClick: () => {
            s.bhOrder = 0;
            this.rebuildActiveCache();
            this.renderControls();
            this.updateCodeDrawer();
            this.draw();
          },
        },
        {
          label: "Order 2 (Quadratic)",
          active: s.bhOrder === 2,
          onClick: () => {
            s.bhOrder = 2;
            this.rebuildActiveCache();
            this.renderControls();
            this.updateCodeDrawer();
            this.draw();
          },
        },
      ]);

      addSlider("Scale / softening", s.bhParam, 0.02, 0.35, 0.01, (v) => v.toFixed(2), (v) => {
        s.bhParam = v;
        this.rebuildActiveCache();
        this.updateCodeDrawer();
        this.draw();
      });

      addCheck("Inspect hovered cell opening", s.bhShowCells, (c) => {
        s.bhShowCells = c;
        this.draw();
      });

      const note = document.createElement("p");
      note.className = "sp-note";
      note.textContent =
        "Move pointer across the canvas: teal cells satisfy side/dist < theta (far-field summary); amber cells are opened directly.";
      el.appendChild(note);

      addDivider();
      addDatasetBlock();
      return;
    }

    // Tab 5: 1D
    addTitle("1D Data Structure");
    addBtnGroup([
      {
        label: "SegTree (Intervals)",
        active: s.oneDMode === "seg_geom",
        onClick: () => {
          s.oneDMode = "seg_geom";
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        },
      },
      {
        label: "SegTree (Lazy)",
        active: s.oneDMode === "segment",
        onClick: () => {
          s.oneDMode = "segment";
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        },
      },
      {
        label: "IntervalTree",
        active: s.oneDMode === "interval",
        onClick: () => {
          s.oneDMode = "interval";
          this.rebuildActiveCache();
          this.renderControls();
          this.updateCodeDrawer();
          this.draw();
        },
      },
    ]);

    if (s.oneDMode === "seg_geom") {
      addSelect(
        "Boundary convention",
        s.segClosed,
        [
          ["both", "Closed [a, b]"],
          ["left", "Left-closed [a, b)"],
          ["right", "Right-closed (a, b]"],
          ["neither", "Open (a, b)"],
        ],
        (v) => {
          s.segClosed = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        }
      );
      addSlider("Probe line x", s.probeX, 0.0, 10.0, 0.05, (v) => v.toFixed(2), (v) => {
        s.probeX = v;
        this.updateCodeDrawer();
        this.draw();
      });
      addBtnGroup([
        {
          label: "New Intervals",
          onClick: () => {
            s.seed = (s.seed * 1664525 + 1013904223) >>> 0;
            Object.assign(s, generateIntervals(18, s.seed));
            this.rebuildActiveCache();
            this.draw();
          },
        },
      ]);
      const note = document.createElement("p");
      note.className = "sp-note";
      note.textContent =
        "Lee's 2m - 1 elementary-interval partition over sorted endpoints. Hover horizontally to query stab(x) and stab_count(x) with live union measure, components, and max depth.";
      el.appendChild(note);
    } else if (s.oneDMode === "interval") {
      addSlider("Probe line x", s.probeX, 0.0, 10.0, 0.05, (v) => v.toFixed(2), (v) => {
        s.probeX = v;
        this.updateCodeDrawer();
        this.draw();
      });
      addBtnGroup([
        {
          label: "New Intervals",
          onClick: () => {
            s.seed = (s.seed * 1664525 + 1013904223) >>> 0;
            Object.assign(s, generateIntervals(18, s.seed));
            this.rebuildActiveCache();
            this.draw();
          },
        },
        {
          label: "Clear Window",
          onClick: () => {
            s.overlapWin = null;
            this.updateCodeDrawer();
            this.draw();
          },
        },
      ]);
      const note = document.createElement("p");
      note.className = "sp-note";
      note.textContent =
        "Hover horizontally to scrub stab(x); drag horizontally to sweep a query_overlap(l, r) window.";
      el.appendChild(note);
    } else {
      addSelect(
        "Monoid Aggregate",
        s.segOp,
        [
          ["sum", "Sum"],
          ["min", "Min"],
          ["max", "Max"],
        ],
        (v) => {
          s.segOp = v;
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
        }
      );

      addTitle("Lazy Range Updates on [l, r)");
      addBtnGroup([
        {
          label: "Add +2",
          onClick: () => {
            const [l, r] = s.segRange;
            this.cache.tree.range_add(l, r, 2.0);
            s.segValues = this.cache.tree.to_array();
            this.draw();
          },
        },
        {
          label: "Add -2",
          onClick: () => {
            const [l, r] = s.segRange;
            this.cache.tree.range_add(l, r, -2.0);
            s.segValues = this.cache.tree.to_array();
            this.draw();
          },
        },
        {
          label: "Assign = 5",
          onClick: () => {
            const [l, r] = s.segRange;
            this.cache.tree.range_assign(l, r, 5.0);
            s.segValues = this.cache.tree.to_array();
            this.draw();
          },
        },
      ]);
      addBtnGroup([
        {
          label: "Randomize Array",
          onClick: () => {
            s.seed = (s.seed * 1664525 + 1013904223) >>> 0;
            s.segValues = generateSegmentValues(16, s.seed);
            this.rebuildActiveCache();
            this.draw();
          },
        },
      ]);
      const note = document.createElement("p");
      note.className = "sp-note";
      note.textContent = "Drag across bars to select half-open range [start, end) and apply O(log n) lazy updates.";
      el.appendChild(note);
    }
  }

  // -------------------------------------------------------------------------
  // Pointer Interaction
  // -------------------------------------------------------------------------

  bindPointerEvents() {
    const getLocalPx = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      return [e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height];
    };

    this.canvas.addEventListener("pointerdown", (e) => {
      const [px, py, w, h] = getLocalPx(e);
      const s = this.state;

      if (s.tab === "one_d") {
        this.canvas.setPointerCapture(e.pointerId);
        if (s.oneDMode === "interval") {
          const xVal = this.pxTo1D(px, w);
          s.winDragStart = xVal;
          s.probeX = xVal;
          s.overlapWin = null;
          this.draw();
        } else if (s.oneDMode === "seg_geom") {
          s.probeX = this.pxTo1D(px, w);
          this.updateCodeDrawer();
          this.draw();
        } else {
          const idx = this.pxToBarIndex(px, w);
          s.segDragStart = idx;
          s.segRange = [idx, idx + 1];
          this.updateCodeDrawer();
          this.draw();
        }
        return;
      }

      const box = getPlotBox(w, h);
      const [wx, wy] = pxToWorld(box, px, py);
      if (wx < 0 || wx > 1 || wy < 0 || wy > 1) return;

      if (s.tab === "trees" && s.queryMode === "box") {
        this.canvas.setPointerCapture(e.pointerId);
        s.boxDragStart = [wx, wy];
        s.boxRect = [wx, wy, wx, wy];
        this.draw();
        return;
      }

      // Check hit against existing points
      const pts = s.points;
      const n = pts.length / 2;
      let hit = -1;
      let bestDist = 11;
      for (let i = 0; i < n; i++) {
        const [ppx, ppy] = worldToPx(box, pts[2 * i], pts[2 * i + 1]);
        const d = Math.hypot(px - ppx, py - ppy);
        if (d < bestDist) {
          bestDist = d;
          hit = i;
        }
      }

      if (hit >= 0) {
        if (e.shiftKey && n > 3) {
          const next = new Float64Array((n - 1) * 2);
          let out = 0;
          for (let i = 0; i < n; i++) {
            if (i === hit) continue;
            next[out++] = pts[2 * i];
            next[out++] = pts[2 * i + 1];
          }
          s.points = next;
          s.nPoints = n - 1;
          s.greedyK = Math.min(s.greedyK, s.nPoints);
          this.rebuildActiveCache();
          this.updateCodeDrawer();
          this.draw();
          return;
        }
        this.canvas.setPointerCapture(e.pointerId);
        s.dragIndex = hit;
        return;
      }

      // Add a new point on click
      const next = new Float64Array((n + 1) * 2);
      next.set(pts);
      next[2 * n] = clamp01(wx);
      next[2 * n + 1] = clamp01(wy);
      s.points = next;
      s.nPoints = n + 1;
      this.rebuildActiveCache();
      this.updateCodeDrawer();
      this.draw();
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const [px, py, w, h] = getLocalPx(e);
      const s = this.state;

      if (s.tab === "one_d") {
        if (s.oneDMode === "interval") {
          const xVal = this.pxTo1D(px, w);
          s.probeX = xVal;
          if (s.winDragStart !== null && Math.abs(xVal - s.winDragStart) > 0.12) {
            s.overlapWin = [
              Math.min(s.winDragStart, xVal),
              Math.max(s.winDragStart, xVal),
            ];
            this.updateCodeDrawer();
          }
          this.draw();
        } else if (s.oneDMode === "seg_geom") {
          s.probeX = this.pxTo1D(px, w);
          this.updateCodeDrawer();
          this.draw();
        } else if (s.segDragStart !== null) {
          const idx = this.pxToBarIndex(px, w);
          s.segRange = [Math.min(s.segDragStart, idx), Math.max(s.segDragStart, idx) + 1];
          this.updateCodeDrawer();
          this.draw();
        }
        return;
      }

      const box = getPlotBox(w, h);
      const [wx, wy] = pxToWorld(box, px, py);
      s.pointerInside = wx >= 0 && wx <= 1 && wy >= 0 && wy <= 1;
      if (s.pointerInside) {
        s.hoverWorld = [wx, wy];
      }

      if (s.boxDragStart) {
        const [sx, sy] = s.boxDragStart;
        const cx = Math.max(0, Math.min(1, wx));
        const cy = Math.max(0, Math.min(1, wy));
        s.boxRect = [Math.min(sx, cx), Math.min(sy, cy), Math.max(sx, cx), Math.max(sy, cy)];
        this.updateCodeDrawer();
        this.draw();
        return;
      }

      if (s.dragIndex >= 0) {
        s.points[2 * s.dragIndex] = clamp01(wx);
        s.points[2 * s.dragIndex + 1] = clamp01(wy);
        this.rebuildActiveCache();
        this.draw();
        return;
      }

      if (s.tab === "trees" || s.tab === "barnes_hut") {
        this.draw();
      }
    });

    const release = () => {
      const s = this.state;
      s.dragIndex = -1;
      s.boxDragStart = null;
      s.winDragStart = null;
      s.segDragStart = null;
    };
    this.canvas.addEventListener("pointerup", release);
    this.canvas.addEventListener("pointercancel", release);
    this.canvas.addEventListener("pointerleave", () => {
      this.state.pointerInside = false;
      if (this.state.tab === "barnes_hut") this.draw();
    });
  }

  pxTo1D(px, width) {
    const pad = 42;
    const t = Math.max(0, Math.min(1, (px - pad) / Math.max(1, width - 2 * pad)));
    return Number((t * 10).toFixed(2));
  }

  pxToBarIndex(px, width) {
    const pad = 40;
    const n = this.state.segValues.length;
    const t = Math.max(0, Math.min(0.9999, (px - pad) / Math.max(1, width - 2 * pad)));
    return Math.floor(t * n);
  }

  // -------------------------------------------------------------------------
  // Canvas Rendering Dispatch
  // -------------------------------------------------------------------------

  resizeAndDraw() {
    const rect = this.canvasWrap.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.width = rect.width;
    this.height = rect.height;
    this.dpr = dpr;
    this.draw();
  }

  draw() {
    if (!this.width || !this.height) return;
    const ctx = this.canvas.getContext("2d");
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const pal = palette();
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, this.width, this.height);

    if (this.state.tab === "trees") {
      this.hintOverlay.textContent =
        this.state.queryMode === "box"
          ? "Drag to draw box query"
          : "Move pointer to query · Click to add · Drag to move · Shift+click to delete";
      this.drawTreesTab(ctx, pal);
    } else if (this.state.tab === "wspd") {
      this.hintOverlay.textContent = "Click to add · Drag points live · Shift+click to delete";
      this.drawWspdTab(ctx, pal);
    } else if (this.state.tab === "mst") {
      this.hintOverlay.textContent = "Click to add · Drag points to watch MST rewire live";
      this.drawMstTab(ctx, pal);
    } else if (this.state.tab === "barnes_hut") {
      this.hintOverlay.textContent = "Hover to inspect Barnes-Hut cell opening · Click/drag points";
      this.drawBarnesHutTab(ctx, pal);
    } else {
      this.hintOverlay.textContent =
        this.state.oneDMode === "interval"
          ? "Move pointer to stab(x) · Drag to sweep overlap window [l, r]"
          : "Drag across bars to select range [start, end)";
      this.drawOneDTab(ctx, pal);
    }

    ctx.restore();
  }

  // -------------------------------------------------------------------------
  // Tab 1: Trees & Live Proximity
  // -------------------------------------------------------------------------

  drawTreesTab(ctx, pal) {
    const s = this.state;
    const c = this.cache;
    const box = getPlotBox(this.width, this.height);
    drawPlotFrame(ctx, box, pal);
    const pts = s.points;
    const n = pts.length / 2;

    // 1. Draw tree geometric partition / balls / space-filling curve
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x0, box.y0, box.size, box.size);
    ctx.clip();

    if (s.treeKind === "kdtree" || s.treeKind === "splittree") {
      for (let i = 0; i < c.nNodes; i++) {
        const sd = c.splitDim[i];
        if (sd < 0) continue;
        const val = c.splitVal[i];
        const minX = c.aabbMins[2 * i];
        const minY = c.aabbMins[2 * i + 1];
        const maxX = c.aabbMaxs[2 * i];
        const maxY = c.aabbMaxs[2 * i + 1];
        const depth = c.depths[i];
        ctx.strokeStyle = sd === 0 ? pal.splitX : pal.splitY;
        ctx.lineWidth = Math.max(0.7, 2.2 - depth * 0.25);
        ctx.beginPath();
        if (sd === 0) {
          const [x1, y1] = worldToPx(box, val, minY);
          const [x2, y2] = worldToPx(box, val, maxY);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
        } else {
          const [x1, y1] = worldToPx(box, minX, val);
          const [x2, y2] = worldToPx(box, maxX, val);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
        }
        ctx.stroke();
      }
      if (s.treeKind === "splittree" && s.showSplitBalls) {
        for (let i = 0; i < c.nNodes; i++) {
          if (c.depths[i] > 3 || c.radii[i] <= 0) continue;
          const cx = 0.5 * (c.aabbMins[2 * i] + c.aabbMaxs[2 * i]);
          const cy = 0.5 * (c.aabbMins[2 * i + 1] + c.aabbMaxs[2 * i + 1]);
          drawLpBall(ctx, box, cx, cy, c.radii[i], s.metric, pal.teal, null, true);
        }
      }
    } else if (s.treeKind === "covertree") {
      // Parent-child edges & upper-level covering balls
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1;
      for (let i = 0; i < c.nNodes; i++) {
        const p = c.parent[i];
        if (p < 0) continue;
        const ci = c.pointIds[i];
        const pi = c.pointIds[p];
        const [x1, y1] = worldToPx(box, pts[2 * pi], pts[2 * pi + 1]);
        const [x2, y2] = worldToPx(box, pts[2 * ci], pts[2 * ci + 1]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }
      if (s.showCoverBalls) {
        let drawn = 0;
        for (let i = 0; i < c.nNodes && drawn < 14; i++) {
          if (c.maxDist[i] <= 0.015 || c.counts[i] < 3) continue;
          const pid = c.pointIds[i];
          drawLpBall(
            ctx,
            box,
            pts[2 * pid],
            pts[2 * pid + 1],
            c.maxDist[i],
            s.metric,
            "rgba(13, 148, 136, 0.36)",
            null,
            false
          );
          drawn++;
        }
      }
    } else if (s.treeKind === "greedytree") {
      const k = Math.max(2, Math.min(s.greedyK, n));
      const rk = k < n ? c.radii[k] : c.radii[Math.max(1, n - 1)];
      if (s.showGreedyPred) {
        ctx.strokeStyle = pal.blue;
        ctx.globalAlpha = 0.35;
        ctx.lineWidth = 1.2;
        for (let i = 1; i < k; i++) {
          const u = c.order[i];
          const p = c.predecessors[i];
          if (p < 0) continue;
          const [x1, y1] = worldToPx(box, pts[2 * p], pts[2 * p + 1]);
          const [x2, y2] = worldToPx(box, pts[2 * u], pts[2 * u + 1]);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }
      if (Number.isFinite(rk) && rk > 0) {
        for (let i = 0; i < k; i++) {
          const u = c.order[i];
          drawLpBall(
            ctx,
            box,
            pts[2 * u],
            pts[2 * u + 1],
            rk,
            s.metric,
            pal.primary,
            pal.primaryFill,
            false
          );
        }
      }
    } else if (s.treeKind === "quadtree") {
      for (let i = 0; i < c.nNodes; i++) {
        const cx = c.cellCenters[2 * i];
        const cy = c.cellCenters[2 * i + 1];
        const half = c.cellSides[i] * 0.5;
        const [x0, y1] = worldToPx(box, cx - half, cy - half);
        const [x1, y0] = worldToPx(box, cx + half, cy + half);
        ctx.strokeStyle = pal.quadCell;
        ctx.lineWidth = 1;
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    } else if (s.treeKind === "spatial_btree") {
      // Draw Morton Z-order space-filling polyline
      const ord = c.mortonOrder || [];
      if (ord.length > 1) {
        ctx.strokeStyle = pal.teal;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        for (let i = 0; i < ord.length; i++) {
          const id = ord[i];
          const [px, py] = worldToPx(box, pts[2 * id], pts[2 * id + 1]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }
    ctx.restore();

    // 2. Run live proximity query
    const highlight = new Map();
    if (s.treeKind === "greedytree") {
      const k = Math.max(2, Math.min(s.greedyK, n));
      for (let i = 0; i < k; i++) {
        highlight.set(c.order[i], { color: pal.primary, r: 5.2 });
      }
    }

    let queryMs = 0;
    let querySummary = "";
    const [qx, qy] = s.hoverWorld;
    const qArr = new Float64Array([qx, qy]);

    if (s.treeKind === "spatial_btree" || s.queryMode === "box") {
      const [x0, y0, x1, y1] = s.boxRect;
      const tq = performance.now();
      let hits;
      if (s.treeKind === "quadtree" || s.treeKind === "spatial_btree") {
        hits = c.tree.query_box(x0, y0, x1, y1);
      } else {
        hits = c.tree.query_box(new Float64Array([x0, y0]), new Float64Array([x1, y1]));
      }
      queryMs = performance.now() - tq;
      const [px0, py1] = worldToPx(box, x0, y0);
      const [px1, py0] = worldToPx(box, x1, y1);
      ctx.fillStyle = pal.tealFill;
      ctx.fillRect(px0, py0, px1 - px0, py1 - py0);
      ctx.strokeStyle = pal.teal;
      ctx.lineWidth = 1.8;
      ctx.strokeRect(px0, py0, px1 - px0, py1 - py0);
      for (const id of hits) highlight.set(id, { color: pal.teal, r: 5.4 });
      querySummary = `${hits.length} inside box`;
    } else if (s.queryMode === "knn") {
      const tq = performance.now();
      const res =
        s.treeKind === "quadtree"
          ? c.tree.query_knn(qArr, s.knnK)
          : c.tree.query_knn(qArr, s.knnK, s.knnEps);
      queryMs = performance.now() - tq;
      const ids = res.indices();
      const dists = res.distances();
      res.free();

      const maxD = dists.length > 0 ? dists[dists.length - 1] : 0;
      drawLpBall(ctx, box, qx, qy, maxD, s.metric, pal.primary, pal.primaryFill, s.knnEps > 0);

      const [qpx, qpy] = worldToPx(box, qx, qy);
      ctx.strokeStyle = pal.primary;
      ctx.lineWidth = 1.3;
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        highlight.set(id, { color: pal.primary, r: 5.4 });
        const [px, py] = worldToPx(box, pts[2 * id], pts[2 * id + 1]);
        ctx.beginPath();
        ctx.moveTo(qpx, qpy);
        ctx.lineTo(px, py);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(qpx, qpy, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = pal.amber;
      ctx.fill();
      ctx.strokeStyle = pal.pointStroke;
      ctx.stroke();
      querySummary = `d_k = ${maxD.toFixed(4)}`;
    } else {
      const tq = performance.now();
      const res = c.tree.query_radius(qArr, s.radius);
      queryMs = performance.now() - tq;
      const ids = res.indices();
      res.free();
      drawLpBall(ctx, box, qx, qy, s.radius, s.metric, pal.teal, pal.tealFill, false);
      for (const id of ids) highlight.set(id, { color: pal.teal, r: 5.4 });
      const [qpx, qpy] = worldToPx(box, qx, qy);
      ctx.beginPath();
      ctx.arc(qpx, qpy, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = pal.amber;
      ctx.fill();
      querySummary = `${ids.length} in ball`;
    }

    drawPoints(ctx, box, pts, pal, highlight);

    const metrics = [
      ["Points", n],
      ["Nodes", c.nNodes ?? "—"],
      ["Height", c.height ?? "—"],
      ["Build", `${(c.buildMs || 0).toFixed(2)} ms`],
      ["Query", `${queryMs.toFixed(2)} ms`],
      ["Result", querySummary],
    ];
    this.setTelemetry(metrics);
  }

  // -------------------------------------------------------------------------
  // Tab 2: Well-Separated Pair Decomposition (WSPD)
  // -------------------------------------------------------------------------

  drawWspdTab(ctx, pal) {
    const s = this.state;
    const c = this.cache;
    const box = getPlotBox(this.width, this.height);
    drawPlotFrame(ctx, box, pal);
    const pts = s.points;
    const n = pts.length / 2;

    // Subtle faint split lines for spatial context
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x0, box.y0, box.size, box.size);
    ctx.clip();
    ctx.globalAlpha = 0.25;
    for (let i = 0; i < c.nNodes; i++) {
      const sd = c.splitDim[i];
      if (sd < 0) continue;
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      if (sd === 0) {
        const [x1, y1] = worldToPx(box, c.splitVal[i], c.aabbMins[2 * i + 1]);
        const [x2, y2] = worldToPx(box, c.splitVal[i], c.aabbMaxs[2 * i + 1]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      } else {
        const [x1, y1] = worldToPx(box, c.aabbMins[2 * i], c.splitVal[i]);
        const [x2, y2] = worldToPx(box, c.aabbMaxs[2 * i], c.splitVal[i]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
    }
    ctx.restore();

    const highlight = new Map();
    const extraMetrics = [];

    if (s.wspdMode === "inspect" && c.nPairs > 0) {
      const idx = Math.min(s.wspdPairIdx, c.nPairs - 1);
      const geom = c.wspd.pair_geometry(idx);
      const aIds = geom.a_ids();
      const bIds = geom.b_ids();
      const ca = geom.center_a();
      const cb = geom.center_b();
      const ra = geom.radius_a;
      const rb = geom.radius_b;
      const dist = geom.center_dist;
      geom.free();

      const rho = Math.max(ra, rb);
      drawLpBall(ctx, box, ca[0], ca[1], Math.max(ra, 0.012), "euclidean", pal.teal, pal.tealFill);
      drawLpBall(ctx, box, cb[0], cb[1], Math.max(rb, 0.012), "euclidean", pal.primary, pal.primaryFill);

      // Center-to-center gap segment
      const [ax, ay] = worldToPx(box, ca[0], ca[1]);
      const [bx, by] = worldToPx(box, cb[0], cb[1]);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = pal.amber;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
      ctx.restore();

      for (const id of aIds) highlight.set(id, { color: pal.teal, r: 5.5 });
      for (const id of bIds) highlight.set(id, { color: pal.primary, r: 5.5 });

      const ratio = rho > 1e-12 ? dist / rho : Infinity;
      extraMetrics.push(
        ["|A|, |B|", `${aIds.length}, ${bIds.length}`],
        ["max rho", rho.toFixed(4)],
        ["d(cA,cB)/rho", Number.isFinite(ratio) ? `${ratio.toFixed(2)} >= ${(s.wspdS + 2).toFixed(2)}` : "singleton"]
      );
    } else if (s.wspdMode === "closest") {
      const pairs = c.kClosestPairs;
      const dists = c.kClosestDists;
      for (let i = dists.length - 1; i >= 0; i--) {
        const u = pairs[2 * i];
        const v = pairs[2 * i + 1];
        const [x1, y1] = worldToPx(box, pts[2 * u], pts[2 * u + 1]);
        const [x2, y2] = worldToPx(box, pts[2 * v], pts[2 * v + 1]);
        ctx.strokeStyle = i === 0 ? pal.primary : pal.amber;
        ctx.lineWidth = i === 0 ? 3.0 : 1.6;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        highlight.set(u, { color: i === 0 ? pal.primary : pal.amber, r: i === 0 ? 6 : 4.8 });
        highlight.set(v, { color: i === 0 ? pal.primary : pal.amber, r: i === 0 ? 6 : 4.8 });
      }
      if (c.closest.length === 3) {
        extraMetrics.push(["Closest dist", c.closest[2].toFixed(4)]);
      }
    } else if (s.wspdMode === "spanner") {
      const edges = c.spannerEdges;
      ctx.strokeStyle = pal.teal;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i < edges.length; i += 2) {
        const u = edges[i];
        const v = edges[i + 1];
        const [x1, y1] = worldToPx(box, pts[2 * u], pts[2 * u + 1]);
        const [x2, y2] = worldToPx(box, pts[2 * v], pts[2 * v + 1]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      const nEdges = edges.length / 2;
      extraMetrics.push(
        ["Spanner |E|", nEdges],
        ["Avg deg", (2 * nEdges / Math.max(1, n)).toFixed(1)],
        ["Stretch t", Number.isFinite(c.spannerStretch) ? c.spannerStretch.toFixed(2) : "s <= 4"],
        ["s", (c.effS || s.wspdS).toFixed(2)]
      );
    } else if (s.wspdMode === "diameter") {
      const { u, v, distance, upperBound, approxRatio } = c.diam;
      const [x1, y1] = worldToPx(box, pts[2 * u], pts[2 * u + 1]);
      const [x2, y2] = worldToPx(box, pts[2 * v], pts[2 * v + 1]);
      ctx.strokeStyle = pal.primary;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      highlight.set(u, { color: pal.primary, r: 6.2 });
      highlight.set(v, { color: pal.primary, r: 6.2 });
      extraMetrics.push(
        ["d(u, v)", distance.toFixed(4)],
        ["Upper bound", upperBound.toFixed(4)],
        ["1 - 4/s", Number.isFinite(approxRatio) && approxRatio > 0 ? approxRatio.toFixed(3) : "s <= 4"]
      );
    } else if (s.wspdMode === "ann") {
      const idx = s.wspdAnnApprox ? c.annApproxIdx : c.annExactIdx;
      if (!idx) {
        ctx.fillStyle = pal.muted;
        ctx.font = "600 13px Inter, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("All-NN requires separation s > 2.0 (raise s slider)", box.x0 + box.size / 2, box.y0 + 28);
        extraMetrics.push(["All-NN", "requires s > 2.0"]);
      } else {
        for (let i = 0; i < idx.length; i++) {
          const j = idx[i];
          const differs = s.wspdAnnApprox && c.annApproxIdx[i] !== c.annExactIdx[i];
          const [x1, y1] = worldToPx(box, pts[2 * i], pts[2 * i + 1]);
          const [x2, y2] = worldToPx(box, pts[2 * j], pts[2 * j + 1]);
          ctx.strokeStyle = differs ? pal.primary : pal.teal;
          ctx.fillStyle = differs ? pal.primary : pal.teal;
          ctx.lineWidth = differs ? 2.0 : 1.2;
          drawArrow(ctx, x1, y1, x2, y2, 5.5);
        }
        extraMetrics.push(["Differs from exact", `${c.annDiffs} / ${n}`]);
      }
    }

    drawPoints(ctx, box, pts, pal, highlight);

    const allPairs = (n * (n - 1)) / 2;
    this.setTelemetry([
      ["Points", n],
      ["WSPD pairs", `${c.nPairs} (vs ${allPairs} total)`],
      ["Compression", `${(allPairs / Math.max(1, c.nPairs)).toFixed(1)}x`],
      ["Build", `${c.buildMs.toFixed(2)} ms`],
      ...extraMetrics,
    ]);
  }

  // -------------------------------------------------------------------------
  // Tab 3: Minimum Spanning Trees
  // -------------------------------------------------------------------------

  drawMstTab(ctx, pal) {
    const s = this.state;
    const c = this.cache;
    const box = getPlotBox(this.width, this.height);
    drawPlotFrame(ctx, box, pal);
    const pts = s.points;
    const n = pts.length / 2;
    const dark = isDarkTheme();

    // Draw per-point core distance disks when mutual reachability metric is active
    if (s.mstMetric === "mutual_reachability" && c.coreDistances) {
      for (let i = 0; i < n; i++) {
        drawLpBall(
          ctx,
          box,
          pts[2 * i],
          pts[2 * i + 1],
          c.coreDistances[i],
          "euclidean",
          "rgba(13, 148, 136, 0.25)",
          "rgba(13, 148, 136, 0.05)"
        );
      }
    }

    // Draw MST edges
    const edges = c.edges;
    const weights = c.weights;
    const span = Math.max(1e-12, c.maxW - c.minW);
    for (let i = 0; i < weights.length; i++) {
      const u = edges[2 * i];
      const v = edges[2 * i + 1];
      const [x1, y1] = worldToPx(box, pts[2 * u], pts[2 * u + 1]);
      const [x2, y2] = worldToPx(box, pts[2 * v], pts[2 * v + 1]);
      const t = (weights[i] - c.minW) / span;
      ctx.strokeStyle = s.colorByWeight ? edgeWeightColor(t, dark) : pal.primary;
      ctx.lineWidth = 1.6 + t * 1.4;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    drawPoints(ctx, box, pts, pal, null, 3.6);

    const items = [
      ["Edges", weights.length],
      ["Total weight", c.totalWeight.toFixed(4)],
      ["Max edge", c.maxW.toFixed(4)],
      ["Time", `${c.buildMs.toFixed(2)} ms`],
    ];
    if (c.exactWeight !== null && c.exactWeight > 0) {
      const overhead = ((c.totalWeight - c.exactWeight) / c.exactWeight) * 100;
      items.push(["Overhead vs exact", `+${overhead.toFixed(2)}%`]);
    }
    this.setTelemetry(items);
  }

  // -------------------------------------------------------------------------
  // Tab 4: Barnes-Hut Kernel Sums
  // -------------------------------------------------------------------------

  drawBarnesHutTab(ctx, pal) {
    const s = this.state;
    const c = this.cache;
    const box = getPlotBox(this.width, this.height);
    drawPlotFrame(ctx, box, pal);
    const pts = s.points;

    // 1. Scalar heatmap or vector quiver field
    if (!c.isVector) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.offscreen, box.x0, box.y0, box.size, box.size);
      ctx.restore();
    } else {
      const { gridN, gridVals } = c;
      let maxMag = 0;
      for (let i = 0; i < gridVals.length; i += 2) {
        const m = Math.hypot(gridVals[i], gridVals[i + 1]);
        if (Number.isFinite(m) && m > maxMag) maxMag = m;
      }
      const stepPx = box.size / gridN;
      ctx.strokeStyle = pal.blue;
      ctx.fillStyle = pal.blue;
      ctx.lineWidth = 1.25;
      for (let gy = 0; gy < gridN; gy++) {
        for (let gx = 0; gx < gridN; gx++) {
          const idx = (gy * gridN + gx) * 2;
          const vx = gridVals[idx];
          const vy = gridVals[idx + 1];
          const mag = Math.hypot(vx, vy);
          if (!Number.isFinite(mag) || mag < 1e-12) continue;
          const norm = Math.log1p(mag) / Math.max(1e-12, Math.log1p(maxMag));
          const len = stepPx * (0.22 + 0.62 * norm);
          const wx = (gx + 0.5) / gridN;
          const wy = (gy + 0.5) / gridN;
          const [px, py] = worldToPx(box, wx, wy);
          const dx = (vx / mag) * len;
          const dy = -(vy / mag) * len;
          drawArrow(ctx, px - dx * 0.4, py - dy * 0.4, px + dx * 0.6, py + dy * 0.6, 4.5);
        }
      }
    }

    // 2. Hover cell-opening visualization on cached QuadTree structure
    let hoverFar = 0;
    let hoverDirect = 0;
    if (s.bhShowCells && c.nNodes > 0) {
      const [tx, ty] = s.hoverWorld;
      const [tpx, tpy] = worldToPx(box, tx, ty);
      const stack = [0];
      ctx.save();
      ctx.beginPath();
      ctx.rect(box.x0, box.y0, box.size, box.size);
      ctx.clip();

      while (stack.length > 0) {
        const u = stack.pop();
        if (c.counts[u] === 0) continue;
        const cx = c.cellCenters[2 * u];
        const cy = c.cellCenters[2 * u + 1];
        const side = c.cellSides[u];
        const half = side * 0.5;
        const centX = c.centroids[2 * u];
        const centY = c.centroids[2 * u + 1];
        const dist = Math.hypot(tx - centX, ty - centY);

        let hasChild = false;
        for (let q = 0; q < 4; q++) {
          if (c.children[4 * u + q] >= 0) hasChild = true;
        }

        const [x0, y1] = worldToPx(box, cx - half, cy - half);
        const [x1, y0] = worldToPx(box, cx + half, cy + half);

        if (hasChild && s.bhTheta > 0 && dist > 1e-12 && side / dist < s.bhTheta) {
          // Accepted far-field cell
          hoverFar++;
          ctx.fillStyle = pal.tealFill;
          ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
          ctx.strokeStyle = pal.teal;
          ctx.lineWidth = 1.25;
          ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

          const [cpx, cpy] = worldToPx(box, centX, centY);
          ctx.beginPath();
          ctx.arc(cpx, cpy, 2.5, 0, Math.PI * 2);
          ctx.fillStyle = pal.teal;
          ctx.fill();
        } else if (hasChild) {
          for (let q = 0; q < 4; q++) {
            const ch = c.children[4 * u + q];
            if (ch >= 0) stack.push(ch);
          }
        } else {
          // Opened leaf (direct evaluation)
          hoverDirect += c.counts[u];
          ctx.fillStyle = pal.amberFill;
          ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
          ctx.strokeStyle = pal.amber;
          ctx.lineWidth = 1.25;
          ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        }
      }

      // Target marker
      ctx.beginPath();
      ctx.arc(tpx, tpy, 5.2, 0, Math.PI * 2);
      ctx.fillStyle = pal.primary;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
    }

    drawPoints(ctx, box, pts, pal, null, 3.0);

    const total = c.directEvals + c.farEvals;
    const farPct = total > 0 ? (100 * c.farEvals) / total : 0;
    this.setTelemetry([
      ["Rel L2 error", c.relL2 < 1e-12 ? "0 (exact)" : c.relL2.toExponential(2)],
      ["Direct", c.directEvals],
      ["Far-field", `${c.farEvals} (${farPct.toFixed(0)}%)`],
      ["Hover cells", `${hoverFar} far / ${hoverDirect} direct`],
      ["Eval", `${c.evalMs.toFixed(2)} ms`],
    ]);
  }

  // -------------------------------------------------------------------------
  // Tab 5: Ordered & Interval (1D)
  // -------------------------------------------------------------------------

  drawOneDTab(ctx, pal) {
    const s = this.state;
    const c = this.cache;
    const padX = 42;
    const padTop = 34;
    const padBot = 46;
    const plotW = Math.max(100, this.width - 2 * padX);
    const plotH = Math.max(100, this.height - padTop - padBot);

    ctx.fillStyle = pal.plotBg;
    ctx.fillRect(padX, padTop, plotW, plotH);
    ctx.strokeStyle = pal.border;
    ctx.strokeRect(padX, padTop, plotW, plotH);

    if (s.oneDMode === "seg_geom") {
      const toX = (v) => padX + (v / 10) * plotW;
      const eps = c.endpoints || [];

      // Faint vertical lines showing Lee's elementary endpoint partition
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      for (let i = 0; i < eps.length; i++) {
        const gx = toX(eps[i]);
        ctx.beginPath();
        ctx.moveTo(gx, padTop);
        ctx.lineTo(gx, padTop + plotH);
        ctx.stroke();
      }

      // Axis ticks
      ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
      ctx.textAlign = "center";
      for (let t = 0; t <= 10; t += 2) {
        const gx = toX(t);
        ctx.fillStyle = pal.muted;
        ctx.fillText(String(t), gx, padTop + plotH + 16);
      }

      const stabbed = new Set(c.tree.stab(s.probeX));
      const stabDepth = c.tree.stab_count(s.probeX);
      const totalMeasure = c.tree.measure(null, null);
      const comps = c.tree.n_components();
      const maxD = c.tree.max_depth(null, null);

      const m = s.intervals.length / 2;
      const laneH = (plotH - 36) / Math.max(1, c.nLanes);
      const barH = Math.min(14, Math.max(6, laneH * 0.56));
      for (let i = 0; i < m; i++) {
        const lo = s.intervals[2 * i];
        const hi = s.intervals[2 * i + 1];
        const y = padTop + 12 + c.lanes[i] * laneH;
        const x1 = toX(lo);
        const x2 = toX(hi);
        const isStab = stabbed.has(i);
        ctx.fillStyle = isStab ? pal.primary : pal.blue;
        ctx.globalAlpha = isStab ? 0.92 : 0.45;
        ctx.beginPath();
        ctx.roundRect(x1, y, Math.max(3, x2 - x1), barH, 3);
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      // Union support bar along bottom showing covered open gaps
      const unionY = padTop + plotH - 14;
      for (let i = 0; i + 1 < eps.length; i++) {
        const mid = 0.5 * (eps[i] + eps[i + 1]);
        if (c.tree.stab_count(mid) > 0) {
          ctx.fillStyle = pal.teal;
          ctx.fillRect(toX(eps[i]), unionY, Math.max(1, toX(eps[i + 1]) - toX(eps[i])), 5);
        }
      }

      // Probe line x
      const probePx = toX(s.probeX);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = pal.primary;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(probePx, padTop);
      ctx.lineTo(probePx, padTop + plotH);
      ctx.stroke();
      ctx.restore();

      const items = [
        ["Leaves (2m-1)", c.tree.len],
        ["probe x", s.probeX.toFixed(2)],
        ["stab(x)", `${stabbed.size} (depth ${stabDepth.toFixed(0)})`],
        ["measure()", totalMeasure.toFixed(2)],
        ["components", comps],
      ];
      if (maxD.length === 2) {
        items.push(["max_depth", `${maxD[0].toFixed(0)} @ ${maxD[1].toFixed(2)}`]);
      }
      this.setTelemetry(items);
      return;
    }

    if (s.oneDMode === "interval") {
      const toX = (v) => padX + (v / 10) * plotW;

      // Vertical grid & axis ticks
      ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
      ctx.textAlign = "center";
      for (let t = 0; t <= 10; t += 2) {
        const gx = toX(t);
        ctx.strokeStyle = pal.grid;
        ctx.beginPath();
        ctx.moveTo(gx, padTop);
        ctx.lineTo(gx, padTop + plotH);
        ctx.stroke();
        ctx.fillStyle = pal.muted;
        ctx.fillText(String(t), gx, padTop + plotH + 16);
      }

      // Overlap window shading
      let overlapSet = new Set();
      let pointSet = new Set();
      if (s.overlapWin) {
        const [lo, hi] = s.overlapWin;
        for (const id of c.tree.query_overlap(lo, hi)) overlapSet.add(id);
        for (const id of c.tree.query_points(lo, hi)) pointSet.add(id);
        const x1 = toX(lo);
        const x2 = toX(hi);
        ctx.fillStyle = pal.tealFill;
        ctx.fillRect(x1, padTop, x2 - x1, plotH);
        ctx.strokeStyle = pal.teal;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x1, padTop, x2 - x1, plotH);
      }

      // Stab query
      const stabbed = new Set(c.tree.stab(s.probeX));

      // Draw interval bars by lane
      const m = s.intervals.length / 2;
      const laneH = (plotH - 36) / Math.max(1, c.nLanes);
      const barH = Math.min(14, Math.max(6, laneH * 0.56));
      for (let i = 0; i < m; i++) {
        const lo = s.intervals[2 * i];
        const hi = s.intervals[2 * i + 1];
        const y = padTop + 12 + c.lanes[i] * laneH;
        const x1 = toX(lo);
        const x2 = toX(hi);
        const isStab = stabbed.has(i);
        const isOver = overlapSet.has(i);

        ctx.fillStyle = isStab ? pal.primary : isOver ? pal.teal : pal.muted;
        ctx.globalAlpha = isStab || isOver ? 0.92 : 0.45;
        ctx.beginPath();
        ctx.roundRect(x1, y, Math.max(3, x2 - x1), barH, 3);
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      // 1D indexed points along bottom baseline
      const baseY = padTop + plotH - 12;
      ctx.strokeStyle = pal.border;
      ctx.beginPath();
      ctx.moveTo(padX, baseY);
      ctx.lineTo(padX + plotW, baseY);
      ctx.stroke();

      for (let i = 0; i < s.pts1d.length; i++) {
        const px = toX(s.pts1d[i]);
        const inWin = pointSet.has(i);
        ctx.beginPath();
        ctx.arc(px, baseY, inWin ? 5 : 3.4, 0, Math.PI * 2);
        ctx.fillStyle = inWin ? pal.teal : pal.point;
        ctx.fill();
      }

      // Probe line x
      const probePx = toX(s.probeX);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = pal.primary;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(probePx, padTop);
      ctx.lineTo(probePx, padTop + plotH);
      ctx.stroke();
      ctx.restore();

      const items = [
        ["Intervals", m],
        ["probe x", s.probeX.toFixed(2)],
        ["stab(x)", `${stabbed.size} hits`],
      ];
      if (s.overlapWin) {
        items.push(
          ["Window", `[${s.overlapWin[0].toFixed(2)}, ${s.overlapWin[1].toFixed(2)}]`],
          ["Overlaps", `${overlapSet.size} ivs · ${pointSet.size} pts`]
        );
      }
      this.setTelemetry(items);
      return;
    }

    // SegmentTree bar chart
    const vals = s.segValues;
    const n = vals.length;
    const [ql, qr] = s.segRange;
    const ans = c.tree.query(ql, qr);

    let minV = 0, maxV = 10;
    for (let i = 0; i < n; i++) {
      if (vals[i] < minV) minV = vals[i];
      if (vals[i] > maxV) maxV = vals[i];
    }
    const padV = Math.max(1, (maxV - minV) * 0.15);
    const loV = Math.min(0, minV - padV);
    const hiV = Math.max(1, maxV + padV);
    const toY = (v) => padTop + plotH - ((v - loV) / (hiV - loV)) * plotH;
    const zeroY = toY(0);

    const slotW = plotW / n;
    // Highlight selected range [ql, qr)
    ctx.fillStyle = pal.primaryFill;
    ctx.fillRect(padX + ql * slotW, padTop, (qr - ql) * slotW, plotH);

    // Zero baseline
    ctx.strokeStyle = pal.border;
    ctx.beginPath();
    ctx.moveTo(padX, zeroY);
    ctx.lineTo(padX + plotW, zeroY);
    ctx.stroke();

    ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
    ctx.textAlign = "center";
    for (let i = 0; i < n; i++) {
      const inRange = i >= ql && i < qr;
      const isWinner =
        inRange && (s.segOp === "min" || s.segOp === "max") && Math.abs(vals[i] - ans) < 1e-9;
      const x = padX + i * slotW + slotW * 0.14;
      const bw = slotW * 0.72;
      const y = toY(vals[i]);
      const top = Math.min(y, zeroY);
      const bh = Math.max(2, Math.abs(zeroY - y));
      ctx.fillStyle = isWinner ? pal.teal : inRange ? pal.primary : pal.blue;
      ctx.globalAlpha = isWinner ? 0.98 : inRange ? 0.85 : 0.45;
      ctx.beginPath();
      ctx.roundRect(x, top, bw, bh, 3);
      ctx.fill();
      ctx.globalAlpha = 1;

      ctx.fillStyle = pal.text;
      ctx.fillText(vals[i].toFixed(1), x + bw / 2, top - 5);
      ctx.fillStyle = pal.muted;
      ctx.fillText(String(i), x + bw / 2, padTop + plotH + 16);
    }

    this.setTelemetry([
      ["Length n", n],
      ["Range", `[${ql}, ${qr})`],
      [`${s.segOp}(${ql}, ${qr})`, Number.isFinite(ans) ? ans.toFixed(3) : String(ans)],
    ]);
  }
}

// ---------------------------------------------------------------------------
// Bootstrap (Supports Zensical / MkDocs Instant Navigation)
// ---------------------------------------------------------------------------

let wasmReadyPromise = null;

function ensureWasm() {
  if (!wasmReadyPromise) {
    wasmReadyPromise = initWasm();
  }
  return wasmReadyPromise;
}

async function mountPlaygrounds() {
  const nodes = document.querySelectorAll("[data-spatial-playground]");
  if (nodes.length === 0) return;

  for (const el of nodes) {
    if (el.dataset.spMounted === "1") continue;
    el.dataset.spMounted = "1";
    el.innerHTML = '<div class="sp-loading">Loading spatial-trees WebAssembly kernel...</div>';
    try {
      await ensureWasm();
      new SpatialPlayground(el);
    } catch (err) {
      el.innerHTML = `<div class="sp-error">Failed to load WebAssembly module: ${String(err)}</div>`;
    }
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", mountPlaygrounds);
} else {
  mountPlaygrounds();
}

// Support Material/Zensical instant-navigation page swaps
if (typeof document$ !== "undefined" && document$.subscribe) {
  document$.subscribe(mountPlaygrounds);
}
