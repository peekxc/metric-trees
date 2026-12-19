"""Mosaic card gallery and benchmark chart helpers for `spatial_trees` documentation."""

from __future__ import annotations

import re

import numpy as np

from spatial_trees import (
    CoverTree,
    GreedyTree,
    IntervalTree,
    KdTree,
    QuadTree,
    SegmentTree,
    SpatialBTree,
    SplitTree,
    Wspd,
    morton_encode,
    mst,
)
from spatial_trees.display import to_svg

_SVG_RE = re.compile(r"<svg\b.*?</svg>", flags=re.DOTALL)
_VIEWBOX_RE = re.compile(r'viewBox="[^"]+"')


def _extract_svg(
    raw: str,
    crop: tuple[int, int, int, int] | None = None,
) -> str:
    """Extract the inner `<svg>` element and optionally tighten its viewBox."""
    match = _SVG_RE.search(raw)
    svg = match.group(0) if match else raw
    if crop is not None:
        x, y, w, h = crop
        svg = _VIEWBOX_RE.sub(
            f'viewBox="{x} {y} {w} {h}" preserveAspectRatio="xMidYMid meet"',
            svg,
            count=1,
        )
    return svg


def _svg_comparison_icon() -> str:
    """Minimal schematic SVG representing the tree-comparison matrix."""
    rows = [
        ("#dc2626", [True, True, True, False]),
        ("#2563eb", [True, True, True, True]),
        ("#0d9488", [True, True, True, True]),
        ("#d97706", [True, True, False, True]),
        ("#7c3aed", [False, False, True, True]),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">',
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        '<rect x="14" y="14" width="152" height="14" rx="3" fill="#f1f5f9"/>',
    ]
    for r_idx, (color, checks) in enumerate(rows):
        y = 36 + r_idx * 15
        parts.append(
            f'<rect x="16" y="{y}" width="38" height="7" rx="3" fill="{color}" opacity="0.8"/>'
        )
        for c_idx, ok in enumerate(checks):
            cx = 74 + c_idx * 26
            fill = "#16a34a" if ok else "#cbd5e1"
            parts.append(f'<circle cx="{cx}" cy="{y + 3.5:.1f}" r="4" fill="{fill}"/>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_metrics_icon() -> str:
    """Schematic SVG showing L1, L2, and Linf unit balls alongside a geodesic arc."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">'
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>'
        '<line x1="20" y1="60" x2="108" y2="60" stroke="#cbd5e1" stroke-width="1"/>'
        '<line x1="64" y1="16" x2="64" y2="104" stroke="#cbd5e1" stroke-width="1"/>'
        '<rect x="30" y="26" width="68" height="68" fill="none" stroke="#94a3b8" '
        'stroke-width="1.5" stroke-dasharray="3 2"/>'
        '<circle cx="64" cy="60" r="34" fill="#ef4444" fill-opacity="0.1" '
        'stroke="#dc2626" stroke-width="2"/>'
        '<polygon points="64,26 98,60 64,94 30,60" fill="#2563eb" fill-opacity="0.1" '
        'stroke="#2563eb" stroke-width="1.8"/>'
        '<circle cx="138" cy="60" r="24" fill="#f8fafc" stroke="#0d9488" stroke-width="1.8"/>'
        '<ellipse cx="138" cy="60" rx="24" ry="8" fill="none" stroke="#99f6e4" stroke-width="1.2"/>'
        '<path d="M123 48 Q138 38 154 64" fill="none" stroke="#dc2626" stroke-width="2"/>'
        '<circle cx="123" cy="48" r="2.8" fill="#dc2626"/>'
        '<circle cx="154" cy="64" r="2.8" fill="#dc2626"/>'
        "</svg>"
    )


def _svg_dual_tree_icon() -> str:
    """Schematic SVG showing paired Query (T_Q) and Reference (T_R) trees with pruning."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">'
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>'
        # Left tree T_Q
        '<line x1="46" y1="28" x2="28" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="46" y1="28" x2="64" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="28" y1="58" x2="20" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="28" y1="58" x2="38" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="64" y1="58" x2="54" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="64" y1="58" x2="72" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<circle cx="46" cy="28" r="5" fill="#dc2626"/>'
        '<circle cx="28" cy="58" r="4.5" fill="#dc2626"/>'
        '<circle cx="64" cy="58" r="4.5" fill="#dc2626"/>'
        '<circle cx="20" cy="88" r="3.5" fill="#fca5a5"/>'
        '<circle cx="38" cy="88" r="3.5" fill="#fca5a5"/>'
        '<circle cx="54" cy="88" r="3.5" fill="#fca5a5"/>'
        '<circle cx="72" cy="88" r="3.5" fill="#fca5a5"/>'
        # Right tree T_R
        '<line x1="134" y1="28" x2="116" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="134" y1="28" x2="152" y2="58" stroke="#94a3b8" stroke-width="1.5"/>'
        '<line x1="116" y1="58" x2="108" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="116" y1="58" x2="126" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="152" y1="58" x2="142" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<line x1="152" y1="58" x2="160" y2="88" stroke="#cbd5e1" stroke-width="1.2"/>'
        '<circle cx="134" cy="28" r="5" fill="#2563eb"/>'
        '<circle cx="116" cy="58" r="4.5" fill="#2563eb"/>'
        '<circle cx="152" cy="58" r="4.5" fill="#2563eb"/>'
        '<circle cx="108" cy="88" r="3.5" fill="#93c5fd"/>'
        '<circle cx="126" cy="88" r="3.5" fill="#93c5fd"/>'
        '<circle cx="142" cy="88" r="3.5" fill="#93c5fd"/>'
        '<circle cx="160" cy="88" r="3.5" fill="#93c5fd"/>'
        # Cross-tree score edges: green pruned, orange visited
        '<path d="M68 58 Q90 42 112 58" fill="none" stroke="#16a34a" stroke-width="1.8" '
        'stroke-dasharray="3 2"/>'
        '<path d="M68 62 Q90 78 148 62" fill="none" stroke="#ea580c" stroke-width="1.6"/>'
        "</svg>"
    )


def _svg_kernel_sums_icon() -> str:
    """Schematic SVG illustrating Barnes-Hut far-field cell approximation."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">'
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>'
        '<rect x="104" y="24" width="52" height="52" rx="3" fill="#eff6ff" '
        'stroke="#2563eb" stroke-width="1.6"/>'
        '<circle cx="118" cy="38" r="2.6" fill="#64748b"/>'
        '<circle cx="138" cy="34" r="2.6" fill="#64748b"/>'
        '<circle cx="144" cy="58" r="2.6" fill="#64748b"/>'
        '<circle cx="122" cy="62" r="2.6" fill="#64748b"/>'
        '<circle cx="130" cy="48" r="4.5" fill="#2563eb"/>'
        '<line x1="36" y1="82" x2="130" y2="48" stroke="#dc2626" stroke-width="1.8" '
        'stroke-dasharray="4 3"/>'
        '<circle cx="36" cy="82" r="4.5" fill="#dc2626"/>'
        '<text x="72" y="55" font-family="ui-monospace,monospace" font-size="10" '
        'fill="#dc2626">s / r &lt; θ</text>'
        "</svg>"
    )


def _svg_benchmarks_icon() -> str:
    """Schematic SVG showing comparative horizontal speedup bars."""
    bars = [
        (24, 38, "#dc2626"),
        (44, 62, "#f97316"),
        (64, 96, "#2563eb"),
        (84, 134, "#94a3b8"),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">',
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        '<line x1="24" y1="18" x2="24" y2="100" stroke="#94a3b8" stroke-width="1.4"/>',
    ]
    for y, width, color in bars:
        parts.append(f'<rect x="25" y="{y}" width="{width}" height="12" rx="3" fill="{color}"/>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_api_icon() -> str:
    """Schematic SVG showing the layered acyclic module architecture."""
    layers = [
        (18, 40, 100, "#dc2626"),
        (40, 26, 128, "#2563eb"),
        (62, 18, 144, "#0d9488"),
        (84, 34, 112, "#64748b"),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">',
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
    ]
    for y, x, w, color in layers:
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="14" rx="4" '
            f'fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.4"/>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _render_mosaic(
    cards: list[tuple[str, str, str, str, tuple[int, int, int, int] | None]],
    *,
    grid_class: str,
) -> str:
    """Render a responsive mosaic of clickable cards with SVG thumbnails and labels."""
    parts = [f'<div class="{grid_class}">']
    for title, subtitle, href, raw_svg, crop in cards:
        inner_svg = _extract_svg(raw_svg, crop=crop)
        parts.append(
            f'<a class="mt-mosaic-card" href="{href}" '
            f'title="{title} — {subtitle}" aria-label="{title}">'
            f'<div class="mt-mosaic-thumb">{inner_svg}</div>'
            f'<div class="mt-mosaic-meta">'
            f'<span class="mt-mosaic-title">{title}</span>'
            f'<span class="mt-mosaic-tag">{subtitle}</span>'
            f"</div></a>"
        )
    parts.append("</div>")
    return "".join(parts)


def _svg_spatial_btree_tile(pts: np.ndarray) -> str:
    """Render a compact Z-order Spatial B-Tree + query-box thumbnail."""
    sbt = SpatialBTree(pts, bounds=(0.0, 0.0, 10.0, 10.0), order=8)
    hits = set(sbt.query_box([3.0, 3.0], [7.2, 7.2]).tolist())
    q = np.clip(np.round(pts / 10.0 * 65535.0), 0, 65535).astype(np.uint32)
    z_ord = np.argsort(morton_encode(q))

    def _px(x: float) -> float:
        return 16.0 + x * 14.8

    def _py(y: float) -> float:
        return 108.0 - y * 9.6

    poly = " ".join(f"{_px(pts[i, 0]):.1f},{_py(pts[i, 1]):.1f}" for i in z_ord)
    rx, ry = _px(3.0), _py(7.2)
    rw, rh = _px(7.2) - rx, _py(3.0) - ry
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">',
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<polyline points="{poly}" fill="none" stroke="#0984e3" stroke-width="1.3" '
        'stroke-opacity="0.55"/>',
        f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
        'fill="#dc2626" fill-opacity="0.12" stroke="#dc2626" stroke-width="1.6" '
        'stroke-dasharray="3 2"/>',
    ]
    for i in range(len(pts)):
        fill = "#dc2626" if i in hits else "#475569"
        r = "3.0" if i in hits else "2.2"
        cx, cy = _px(pts[i, 0]), _py(pts[i, 1])
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}"/>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_playground_icon() -> str:
    """Schematic SVG representing the interactive browser WebAssembly playground."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 120" '
        'preserveAspectRatio="xMidYMid meet">'
        '<rect x="6" y="6" width="168" height="108" rx="8" fill="#ffffff" stroke="#e2e8f0"/>'
        '<rect x="14" y="14" width="152" height="14" rx="3" fill="#f1f5f9"/>'
        '<circle cx="24" cy="21" r="3" fill="#dc2626"/>'
        '<circle cx="34" cy="21" r="3" fill="#f59e0b"/>'
        '<circle cx="44" cy="21" r="3" fill="#16a34a"/>'
        '<circle cx="72" cy="68" r="24" fill="#ef4444" fill-opacity="0.12" '
        'stroke="#dc2626" stroke-width="1.6" stroke-dasharray="3 2"/>'
        '<line x1="72" y1="68" x2="58" y2="54" stroke="#dc2626" stroke-width="1.4"/>'
        '<line x1="72" y1="68" x2="88" y2="60" stroke="#dc2626" stroke-width="1.4"/>'
        '<line x1="72" y1="68" x2="78" y2="86" stroke="#dc2626" stroke-width="1.4"/>'
        '<circle cx="58" cy="54" r="3.2" fill="#dc2626"/>'
        '<circle cx="88" cy="60" r="3.2" fill="#dc2626"/>'
        '<circle cx="78" cy="86" r="3.2" fill="#dc2626"/>'
        '<circle cx="72" cy="68" r="3.8" fill="#f59e0b" stroke="#ffffff" stroke-width="1"/>'
        '<circle cx="36" cy="48" r="2.6" fill="#64748b"/>'
        '<circle cx="42" cy="90" r="2.6" fill="#64748b"/>'
        '<rect x="116" y="36" width="44" height="6" rx="3" fill="#e2e8f0"/>'
        '<rect x="116" y="36" width="28" height="6" rx="3" fill="#dc2626"/>'
        '<rect x="116" y="52" width="44" height="6" rx="3" fill="#e2e8f0"/>'
        '<rect x="116" y="52" width="34" height="6" rx="3" fill="#0d9488"/>'
        '<rect x="116" y="68" width="44" height="6" rx="3" fill="#e2e8f0"/>'
        '<rect x="116" y="68" width="20" height="6" rx="3" fill="#2563eb"/>'
        '<text x="138" y="96" text-anchor="middle" font-family="ui-monospace,monospace" '
        'font-size="9.5" font-weight="700" fill="#654ff0">WASM</text>'
        "</svg>"
    )


def gallery_trees_mosaic() -> str:
    """Render the 9-tile Trees mosaic linking to each tree guide and the comparison matrix."""
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.0, 10.0, size=(32, 2))
    clusters = np.vstack(
        [
            rng.normal([2.5, 3.0], 0.9, size=(12, 2)),
            rng.normal([7.5, 7.0], 0.9, size=(12, 2)),
        ]
    )

    kd = KdTree(pts, leaf_size=4)
    ct = CoverTree(clusters[:18], base=1.6)
    gt = GreedyTree(pts[:28])
    sp = SplitTree(pts[:28])
    qt = QuadTree(pts, leaf_size=4)
    st = SegmentTree([3.0, 1.0, 4.0, 2.0, 5.0, 2.0, 6.0, 1.0])
    it = IntervalTree([(0.5, 3.0), (1.5, 5.0), (2.0, 4.0), (4.5, 8.0), (6.0, 9.5), (7.0, 8.5)])

    cards: list[tuple[str, str, str, str, tuple[int, int, int, int] | None]] = [
        (
            "k-d Trees",
            "Lp · axis splits",
            "guides/kdtree/",
            to_svg(kd, width=320, height=220),
            (10, 26, 300, 184),
        ),
        (
            "Cover Trees",
            "metric · dynamic",
            "guides/covertree/",
            to_svg(ct, width=320, height=220),
            (10, 24, 300, 186),
        ),
        (
            "Greedy Trees",
            "r-nets · (1+ε)-NN",
            "guides/greedy_tree/",
            to_svg(gt, width=320, height=220),
            (10, 26, 300, 184),
        ),
        (
            "Split Trees",
            "O(dn log n) · WSPD",
            "guides/split_tree/",
            to_svg(sp, width=320, height=220),
            (10, 26, 300, 184),
        ),
        (
            "Quadtrees",
            "2D · kernel sums",
            "guides/quadtree/",
            to_svg(qt, width=320, height=220),
            (10, 26, 300, 184),
        ),
        (
            "Spatial B-Trees",
            "SFC · dynamic",
            "guides/btree/",
            _svg_spatial_btree_tile(pts[:24]),
            None,
        ),
        (
            "Segment Trees",
            "monoids · lazy",
            "guides/segment_tree/",
            to_svg(st, width=340, height=220),
            (10, 26, 320, 184),
        ),
        (
            "Interval Trees",
            "stabbing · O(m)",
            "guides/interval_tree/",
            to_svg(it, width=340, height=220),
            (10, 26, 320, 184),
        ),
        ("Comparison", "selection matrix", "guides/comparison/", _svg_comparison_icon(), None),
    ]
    return _render_mosaic(cards, grid_class="mt-mosaic-grid mt-mosaic-3")


def gallery_algorithms_mosaic() -> str:
    """Render the 8-tile Algorithms & Reference mosaic."""
    rng = np.random.default_rng(11)
    pts = np.vstack(
        [
            rng.normal([2.0, 2.5], 0.7, size=(12, 2)),
            rng.normal([7.0, 6.5], 0.8, size=(12, 2)),
            rng.normal([6.5, 2.0], 0.6, size=(10, 2)),
        ]
    )
    tree_mst = mst(pts)
    wspd = Wspd(pts, s=2.5)
    cards: list[tuple[str, str, str, str, tuple[int, int, int, int] | None]] = [
        ("Metrics", "Lp · geodesic · stat", "guides/metrics/", _svg_metrics_icon(), None),
        ("Dual-Tree", "Q × R pruning", "guides/dual_tree/", _svg_dual_tree_icon(), None),
        (
            "WSPD",
            "spanners · closest pair",
            "guides/wspd/",
            to_svg(wspd, width=320, height=220),
            (10, 26, 300, 184),
        ),
        (
            "MST",
            "Dual-Tree Borůvka",
            "guides/mst/",
            to_svg(tree_mst, width=320, height=220),
            (10, 26, 300, 184),
        ),
        (
            "Kernel Sums",
            "Barnes-Hut · order 0/2",
            "guides/kernel_sums/",
            _svg_kernel_sums_icon(),
            None,
        ),
        ("Playground", "live Rust WASM", "playground/", _svg_playground_icon(), None),
        ("Benchmarks", "Python & Rust CPU", "benchmarks/", _svg_benchmarks_icon(), None),
        ("API Reference", "modules · types", "api/", _svg_api_icon(), None),
    ]
    return _render_mosaic(cards, grid_class="mt-mosaic-grid mt-mosaic-4")


def render_bar_chart(
    title: str,
    rows: list[tuple[str, float, str]],
    *,
    unit: str = "ms",
    width: int = 620,
) -> str:
    """Render a clean horizontal bar chart SVG for benchmark comparisons."""
    label_w = 215
    right_pad = 78
    bar_max = width - label_w - right_pad
    row_h = 28
    top = 34
    height = top + len(rows) * row_h + 14
    max_val = max(v for _, v, _ in rows) if rows else 1.0
    max_val = max(max_val, 1e-9)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="max-width:100%;height:auto;display:block;'
        f'margin:0.6rem auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="14" y="21" font-family="Inter,system-ui,sans-serif" font-size="12" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
    ]
    for idx, (label, val, color) in enumerate(rows):
        y = top + idx * row_h
        bw = max(3.0, (val / max_val) * bar_max)
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 14}" text-anchor="end" '
            f'font-family="Inter,system-ui,sans-serif" font-size="11" fill="#334155">'
            f"{label}</text>"
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 3}" width="{bw:.1f}" height="15" rx="3" '
            f'fill="{color}" opacity="0.88"/>'
        )
        parts.append(
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 14}" '
            f'font-family="ui-monospace,monospace" font-size="11" fill="#0f172a">'
            f"{val:.2f} {unit}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def render_line_chart(
    title: str,
    x_labels: list[str],
    series: list[tuple[str, list[float], str]],
    *,
    x_title: str = "",
    y_unit: str = "ms",
    width: int = 640,
    height: int = 270,
) -> str:
    """Render a clean multi-series SVG line chart for dimension and size sweeps."""
    left, right, top, bottom = 58, 22, 46, 44
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_y = max((v for _, ys, _ in series for v in ys if v == v), default=1.0)
    max_y = max(max_y * 1.1, 1e-6)
    n_x = max(len(x_labels), 1)

    def _x(i: int) -> float:
        return left + (plot_w * i / max(n_x - 1, 1))

    def _y(v: float) -> float:
        return top + plot_h * (1.0 - v / max_y)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="max-width:100%;height:auto;display:block;'
        f'margin:0.6rem auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="14" y="20" font-family="Inter,system-ui,sans-serif" font-size="12" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
    ]
    # Legend row under title
    lx = 14.0
    for name, _, color in series:
        parts.append(
            f'<line x1="{lx:.1f}" y1="34" x2="{lx + 14:.1f}" y2="34" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        parts.append(
            f'<text x="{lx + 18:.1f}" y="37" font-family="Inter,system-ui,sans-serif" '
            f'font-size="10" fill="#334155">{name}</text>'
        )
        lx += 26.0 + len(name) * 6.0

    # Horizontal gridlines & y ticks
    for tick in range(5):
        val = max_y * tick / 4.0
        yy = _y(val)
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 6}" y="{yy + 3:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,monospace" font-size="9.5" fill="#64748b">'
            f"{val:.0f}</text>"
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    for i, lbl in enumerate(x_labels):
        xx = _x(i)
        parts.append(
            f'<text x="{xx:.1f}" y="{top + plot_h + 15}" text-anchor="middle" '
            f'font-family="ui-monospace,monospace" font-size="10" fill="#475569">{lbl}</text>'
        )
    if x_title:
        parts.append(
            f'<text x="{left + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" '
            f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b">'
            f"{x_title}</text>"
        )
    parts.append(
        f'<text x="14" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-family="Inter,system-ui,sans-serif" font-size="10" fill="#64748b" '
        f'transform="rotate(-90 14 {top + plot_h / 2:.1f})">{y_unit}</text>'
    )
    for _, ys, color in series:
        pts_str = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(ys) if v == v)
        parts.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{color}" stroke-width="2.2"/>'
        )
        for i, v in enumerate(ys):
            if v == v:
                parts.append(f'<circle cx="{_x(i):.1f}" cy="{_y(v):.1f}" r="3.2" fill="{color}"/>')
    parts.append("</svg>")
    return "".join(parts)
