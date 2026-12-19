"""Contains accessible SVG and HTML renderers for inspecting spatial and metric trees."""

from __future__ import annotations

import html
import sys
from collections.abc import Sequence

import numpy as np

from .btree import BTree
from .covertree import CoverTree
from .greedy_tree import GreedyTree
from .kdtree import KdTree
from .quadtree import QuadTree
from .segment_tree import IntervalTree, SegmentTree
from .split_tree import SplitTree
from .types import (
    BTreeStructure,
    CoverTreeStructure,
    GreedyTreeStructure,
    IntervalTreeStructure,
    KdTreeStructure,
    MstResult,
    Points,
    QuadTreeStructure,
    RadiusGraph,
    SegmentTreeStructure,
    SplitTreeStructure,
)
from .utility import ensure
from .wspd import Wspd

type Displayable = (
    KdTree
    | CoverTree
    | GreedyTree
    | SplitTree
    | QuadTree
    | SegmentTree
    | IntervalTree
    | BTree
    | Wspd
    | MstResult
    | RadiusGraph
)

_AXIS_PALETTE: tuple[str, ...] = (
    "#d63031",
    "#0984e3",
    "#00b894",
    "#6c5ce7",
    "#e17055",
    "#00cec9",
)


def _axis_color(axis: int) -> str:
    return _AXIS_PALETTE[axis % len(_AXIS_PALETTE)]


def _svg_open(width: int, height: int, aria_label: str) -> list[str]:
    safe_label = html.escape(aria_label, quote=True)
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_label}" '
        'style="max-width:100%;height:auto;font-family:Inter,system-ui,sans-serif;">',
        "<style>"
        ".mt-bg{fill:var(--mt-bg,#ffffff);stroke:var(--mt-border,#d8dee9);stroke-width:1}"
        ".mt-panel{fill:var(--mt-panel,#f8fafc);stroke:var(--mt-border,#d8dee9);stroke-width:1}"
        ".mt-title{font-size:12px;font-weight:600;fill:var(--mt-fg,#1e293b)}"
        ".mt-sub{font-size:10px;fill:var(--mt-muted,#64748b)}"
        ".mt-edge{stroke:var(--mt-edge,#94a3b8);stroke-width:1.25;fill:none}"
        ".mt-pt{fill:var(--mt-pt,#0f172a);opacity:0.8}"
        ".mt-leaf{fill:var(--mt-leaf,#f1f5f9);stroke:var(--mt-fg,#334155);stroke-width:1.2}"
        ".mt-lbl{font-size:9px;fill:var(--mt-fg,#1e293b);text-anchor:middle}"
        ".mt-nlbl{font-size:8.5px;fill:#ffffff;font-weight:600;text-anchor:middle}"
        "</style>",
        f'<rect class="mt-bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8"/>',
    ]


def _render_empty_svg(title: str, subtitle: str, width: int) -> str:
    height = 84
    parts = _svg_open(width, height, f"{title}: {subtitle}")
    parts.append(f'<text class="mt-title" x="18" y="34">{html.escape(title)}</text>')
    parts.append(f'<text class="mt-sub" x="18" y="56">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _select_visible_nodes(struct: KdTreeStructure, max_nodes: int) -> list[int]:
    """Select up to `max_nodes` nodes in breadth-first order starting from root 0."""
    if struct.n_nodes == 0:
        return []
    queue = [0]
    visible: list[int] = []
    head = 0
    while head < len(queue) and len(visible) < max_nodes:
        nid = queue[head]
        head += 1
        visible.append(nid)
        left = int(struct.left[nid])
        right = int(struct.right[nid])
        if left >= 0:
            queue.append(left)
        if right >= 0:
            queue.append(right)
    return visible


def _compute_tree_layout(
    struct: KdTreeStructure,
    visible: Sequence[int],
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> dict[int, tuple[float, float]]:
    """Assign 2D coordinates to visible binary-tree nodes using in-order x placement."""
    vis_set = set(visible)
    order: list[int] = []

    def _inorder(nid: int) -> None:
        left = int(struct.left[nid])
        right = int(struct.right[nid])
        if left in vis_set:
            _inorder(left)
        order.append(nid)
        if right in vis_set:
            _inorder(right)

    _inorder(0)
    max_d = max((int(struct.depth[n]) for n in visible), default=0)
    pad_x = 18.0
    pad_y = 22.0
    span_x = max(w - 2.0 * pad_x, 1.0)
    span_y = max(h - 2.0 * pad_y, 1.0)
    n_ord = max(len(order) - 1, 1)

    coords: dict[int, tuple[float, float]] = {}
    for rank, nid in enumerate(order):
        frac_x = 0.5 if len(order) == 1 else rank / n_ord
        frac_y = 0.0 if max_d == 0 else int(struct.depth[nid]) / max_d
        coords[nid] = (x0 + pad_x + frac_x * span_x, y0 + pad_y + frac_y * span_y)
    return coords


def _draw_hierarchy_node(
    parts: list[str],
    struct: KdTreeStructure,
    nid: int,
    cx: float,
    cy: float,
    radius: float,
) -> None:
    if int(struct.left[nid]) < 0:
        parts.append(f'<circle class="mt-leaf" cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}"/>')
        if radius >= 9.0:
            cnt = int(struct.counts[nid])
            parts.append(f'<text class="mt-lbl" x="{cx:.1f}" y="{cy + 3.0:.1f}">{cnt}</text>')
        return
    sdim = int(struct.split_dim[nid])
    fill = _axis_color(sdim)
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
        f'fill="{fill}" stroke="#ffffff" stroke-width="1"/>'
    )
    if radius >= 9.0:
        parts.append(f'<text class="mt-nlbl" x="{cx:.1f}" y="{cy + 3.0:.1f}">x{sdim}</text>')


def _draw_hierarchy_panel(
    parts: list[str],
    struct: KdTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    visible = _select_visible_nodes(struct, max_nodes)
    vis_set = set(visible)
    coords = _compute_tree_layout(struct, visible, x0, y0, w, h)

    for nid in visible:
        px, py = coords[nid]
        for child in (int(struct.left[nid]), int(struct.right[nid])):
            if child in vis_set:
                cx, cy = coords[child]
                parts.append(
                    f'<line class="mt-edge" x1="{px:.1f}" y1="{py:.1f}" '
                    f'x2="{cx:.1f}" y2="{cy:.1f}"/>'
                )

    radius = 10.0 if len(visible) <= 31 else 7.0
    for nid in visible:
        cx, cy = coords[nid]
        _draw_hierarchy_node(parts, struct, nid, cx, cy, radius)


def _map_bounds_2d(
    struct: KdTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> tuple[float, float, float, float, float, float]:
    pad = 16.0
    lo_x = float(struct.aabb_mins[0, 0])
    hi_x = float(struct.aabb_maxs[0, 0])
    lo_y = float(struct.aabb_mins[0, 1])
    hi_y = float(struct.aabb_maxs[0, 1])
    span_x = hi_x - lo_x if hi_x > lo_x else 1.0
    span_y = hi_y - lo_y if hi_y > lo_y else 1.0
    sx = (w - 2.0 * pad) / span_x
    sy = (h - 2.0 * pad) / span_y
    return lo_x, lo_y, x0 + pad, y0 + h - pad, sx, sy


def _split_child_cells(
    cell: tuple[float, float, float, float],
    sdim: int,
    sval: float,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    cx0, cx1, cy0, cy1 = cell
    if sdim == 0:
        return (cx0, sval, cy0, cy1), (sval, cx1, cy0, cy1)
    return (cx0, cx1, cy0, sval), (cx0, cx1, sval, cy1)


def _append_kd_split_line(
    parts: list[str],
    cell: tuple[float, float, float, float],
    sdim: int,
    sval: float,
    depth: int,
    xform: tuple[float, float, float, float, float, float],
) -> None:
    lo_x, lo_y, ox, oy, sx, sy = xform
    cx0, cx1, cy0, cy1 = cell
    color = _axis_color(sdim)
    opacity = max(0.32, 0.88 - 0.09 * depth)
    gap_px = 2.0
    if sdim == 0:
        x_c = ox + (sval - lo_x) * sx
        y_hi = oy - (cy1 - lo_y) * sy + gap_px
        y_lo = oy - (cy0 - lo_y) * sy - gap_px
        if y_lo > y_hi:
            parts.append(
                f'<line x1="{x_c:.1f}" y1="{y_lo:.1f}" x2="{x_c:.1f}" y2="{y_hi:.1f}" '
                f'stroke="{color}" stroke-width="1.4" stroke-opacity="{opacity:.2f}"/>'
            )
        return
    y_c = oy - (sval - lo_y) * sy
    x_lo = ox + (cx0 - lo_x) * sx + gap_px
    x_hi = ox + (cx1 - lo_x) * sx - gap_px
    if x_hi > x_lo:
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{y_c:.1f}" x2="{x_hi:.1f}" y2="{y_c:.1f}" '
            f'stroke="{color}" stroke-width="1.4" stroke-opacity="{opacity:.2f}"/>'
        )


def _draw_spatial_2d_panel(
    parts: list[str],
    struct: KdTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
    max_points: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    xform = _map_bounds_2d(struct, x0, y0, w, h)
    lo_x, lo_y, ox, oy, sx, sy = xform

    root_box = (
        float(struct.aabb_mins[0, 0]),
        float(struct.aabb_maxs[0, 0]),
        float(struct.aabb_mins[0, 1]),
        float(struct.aabb_maxs[0, 1]),
    )
    cells: dict[int, tuple[float, float, float, float]] = {0: root_box}
    for nid in _select_visible_nodes(struct, max_nodes):
        sdim = int(struct.split_dim[nid])
        if sdim < 0 or nid not in cells:
            continue
        sval = float(struct.split_val[nid])
        _append_kd_split_line(parts, cells[nid], sdim, sval, int(struct.depth[nid]), xform)
        left_cell, right_cell = _split_child_cells(cells[nid], sdim, sval)
        left_id, right_id = int(struct.left[nid]), int(struct.right[nid])
        if left_id >= 0:
            cells[left_id] = left_cell
        if right_id >= 0:
            cells[right_id] = right_cell

    n_pts = struct.n_points
    step = max(1, n_pts // max_points) if n_pts > max_points else 1
    pts = struct.points[::step]
    pt_r = 2.6 if pts.shape[0] <= 200 else 1.8
    for row in pts:
        cx = ox + (float(row[0]) - lo_x) * sx
        cy = oy - (float(row[1]) - lo_y) * sy
        parts.append(f'<circle class="mt-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="{pt_r:.1f}"/>')


def _render_kdtree_svg(
    tree: KdTree,
    *,
    width: int,
    height: int,
    max_nodes: int,
    max_points: int,
) -> str:
    struct = tree.structure()
    header = f"KdTree ({tree.metric}, {tree.split_rule})"
    sub = (
        f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}, "
        f"height={struct.height}, leaf_size={tree.leaf_size}"
    )
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)

    aria = f"{header} diagram with {sub}"
    parts = _svg_open(width, height, aria)
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')

    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    if struct.dim == 2:
        gap = 12.0
        panel_w = (width - 32.0 - gap) * 0.5
        _draw_spatial_2d_panel(parts, struct, 16.0, top_y, panel_w, panel_h, max_nodes, max_points)
        _draw_hierarchy_panel(
            parts, struct, 16.0 + panel_w + gap, top_y, panel_w, panel_h, max_nodes
        )
    else:
        _draw_hierarchy_panel(parts, struct, 16.0, top_y, width - 32.0, panel_h, max_nodes)

    parts.append("</svg>")
    return "\n".join(parts)


def _map_points_2d(
    pts: Points,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> tuple[float, float, float, float, float, float]:
    pad = 16.0
    lo_x = float(np.min(pts[:, 0]))
    hi_x = float(np.max(pts[:, 0]))
    lo_y = float(np.min(pts[:, 1]))
    hi_y = float(np.max(pts[:, 1]))
    span_x = hi_x - lo_x if hi_x > lo_x else 1.0
    span_y = hi_y - lo_y if hi_y > lo_y else 1.0
    sx = (w - 2.0 * pad) / span_x
    sy = (h - 2.0 * pad) / span_y
    return lo_x, lo_y, x0 + pad, y0 + h - pad, sx, sy


def _map_points_2d_iso(
    pts: Points,
    x0: float,
    y0: float,
    w: float,
    h: float,
    pad: float = 20.0,
) -> tuple[float, float, float, float, float]:
    """Return an isotropic, centered 2D projection `(mid_x, mid_y, cx, cy, scale)`."""
    lo_x = float(np.min(pts[:, 0]))
    hi_x = float(np.max(pts[:, 0]))
    lo_y = float(np.min(pts[:, 1]))
    hi_y = float(np.max(pts[:, 1]))
    span_x = hi_x - lo_x if hi_x > lo_x else 1.0
    span_y = hi_y - lo_y if hi_y > lo_y else 1.0
    scale = min(max(w - 2.0 * pad, 1.0) / span_x, max(h - 2.0 * pad, 1.0) / span_y)
    return 0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y), x0 + 0.5 * w, y0 + 0.5 * h, scale


def _draw_histogram_panel(
    parts: list[str],
    values: np.ndarray,
    label: str,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    parts.append(f'<text class="mt-sub" x="{x0 + 12:.1f}" y="{y0 + 18:.1f}">{label}</text>')
    if values.size == 0:
        return
    bins = min(14, max(4, int(np.sqrt(values.size))))
    counts, edges = np.histogram(values, bins=bins)
    max_c = int(np.max(counts))
    if max_c == 0:
        return
    pad_x = 14.0
    top_y = y0 + 28.0
    bot_y = y0 + h - 22.0
    bar_area_w = max(w - 2.0 * pad_x, 10.0)
    bar_area_h = max(bot_y - top_y, 10.0)
    bar_w = bar_area_w / len(counts)
    for i, c in enumerate(counts):
        bh = (int(c) / max_c) * bar_area_h
        bx = x0 + pad_x + i * bar_w + 1.0
        by = bot_y - bh
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bar_w - 2.0, 1.0):.1f}" '
            f'height="{bh:.1f}" fill="#0984e3" fill-opacity="0.78" rx="1.5"/>'
        )
    lo_lbl = f"{float(edges[0]):.2g}"
    hi_lbl = f"{float(edges[-1]):.2g}"
    parts.append(f'<text class="mt-sub" x="{x0 + pad_x:.1f}" y="{y0 + h - 7:.1f}">{lo_lbl}</text>')
    parts.append(
        f'<text class="mt-sub" x="{x0 + w - pad_x:.1f}" y="{y0 + h - 7:.1f}" '
        f'text-anchor="end">{hi_lbl}</text>'
    )


def _draw_mst_2d_panel(
    parts: list[str],
    result: MstResult,
    pts: Points,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_points: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    lo_x, lo_y, ox, oy, sx, sy = _map_points_2d(pts, x0, y0, w, h)
    w_max = float(np.max(result.weights)) if result.weights.size > 0 else 1.0
    w_scale = w_max if w_max > 0.0 else 1.0
    for idx in range(min(result.edges.shape[0], max_points * 2)):
        u = int(result.edges[idx, 0])
        v = int(result.edges[idx, 1])
        frac = float(result.weights[idx]) / w_scale
        stroke = "#d63031" if frac > 0.65 else "#0984e3"
        sw = 1.2 + 1.4 * frac
        x1, y1 = ox + (float(pts[u, 0]) - lo_x) * sx, oy - (float(pts[u, 1]) - lo_y) * sy
        x2, y2 = ox + (float(pts[v, 0]) - lo_x) * sx, oy - (float(pts[v, 1]) - lo_y) * sy
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw:.2f}" stroke-opacity="0.85"/>'
        )
    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    pt_r = 2.6 if pts.shape[0] <= 200 else 1.8
    for row in pts[::step]:
        cx = ox + (float(row[0]) - lo_x) * sx
        cy = oy - (float(row[1]) - lo_y) * sy
        parts.append(f'<circle class="mt-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="{pt_r:.1f}"/>')


def _render_mst_svg(
    result: MstResult,
    *,
    width: int,
    height: int,
    max_points: int,
) -> str:
    n_edges = int(result.edges.shape[0])
    header = "MstResult (Dual-Tree Borůvka)"
    sub = (
        f"edges={n_edges}, total_weight={result.total_weight:.4g}, "
        f"rounds={result.stats.rounds}, base_cases={result.stats.base_cases}, "
        f"prunes={result.stats.prunes}"
    )
    if n_edges == 0:
        return _render_empty_svg(header, f"empty spanning tree ({sub})", width)

    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    if result.points is not None and result.points.shape[1] == 2:
        gap = 12.0
        panel_w = (width - 32.0 - gap) * 0.5
        _draw_mst_2d_panel(parts, result, result.points, 16.0, top_y, panel_w, panel_h, max_points)
        _draw_histogram_panel(
            parts,
            result.weights,
            "Edge weight distribution",
            16.0 + panel_w + gap,
            top_y,
            panel_w,
            panel_h,
        )
    else:
        _draw_histogram_panel(
            parts,
            result.weights,
            "Edge weight distribution",
            16.0,
            top_y,
            width - 32.0,
            panel_h,
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _draw_radius_2d_panel(
    parts: list[str],
    graph: RadiusGraph,
    pts: Points,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_points: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    lo_x, lo_y, ox, oy, sx, sy = _map_points_2d(pts, x0, y0, w, h)
    drawn = 0
    max_edges = max_points * 4
    for i in range(graph.num_rows):
        if drawn >= max_edges:
            break
        row_idx, _ = graph.row(i)
        x1 = ox + (float(pts[i, 0]) - lo_x) * sx
        y1 = oy - (float(pts[i, 1]) - lo_y) * sy
        for nbr in row_idx:
            j = int(nbr)
            if j <= i:
                continue
            x2 = ox + (float(pts[j, 0]) - lo_x) * sx
            y2 = oy - (float(pts[j, 1]) - lo_y) * sy
            parts.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                'stroke="#0984e3" stroke-width="0.9" stroke-opacity="0.35"/>'
            )
            drawn += 1
            if drawn >= max_edges:
                break
    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    pt_r = 2.6 if pts.shape[0] <= 200 else 1.8
    for row in pts[::step]:
        cx = ox + (float(row[0]) - lo_x) * sx
        cy = oy - (float(row[1]) - lo_y) * sy
        parts.append(f'<circle class="mt-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="{pt_r:.1f}"/>')


def _render_radius_svg(
    graph: RadiusGraph,
    *,
    width: int,
    height: int,
    max_points: int,
) -> str:
    n_rows = graph.num_rows
    header = "RadiusGraph (CSR)"
    stats_txt = (
        f", base_cases={graph.stats.base_cases}, prunes={graph.stats.prunes}"
        if graph.stats is not None
        else ""
    )
    sub = f"rows={n_rows}, nnz={graph.nnz}{stats_txt}"
    if n_rows == 0:
        return _render_empty_svg(header, f"empty graph ({sub})", width)

    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    degrees = np.diff(graph.indptr)
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    if graph.points is not None and graph.points.shape[1] == 2 and graph.points.shape[0] == n_rows:
        gap = 12.0
        panel_w = (width - 32.0 - gap) * 0.5
        _draw_radius_2d_panel(parts, graph, graph.points, 16.0, top_y, panel_w, panel_h, max_points)
        _draw_histogram_panel(
            parts,
            degrees.astype(np.float64),
            "Degree distribution",
            16.0 + panel_w + gap,
            top_y,
            panel_w,
            panel_h,
        )
    else:
        _draw_histogram_panel(
            parts,
            degrees.astype(np.float64),
            "Degree distribution",
            16.0,
            top_y,
            width - 32.0,
            panel_h,
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _cover_children_map(struct: CoverTreeStructure) -> list[list[int]]:
    children: list[list[int]] = [[] for _ in range(struct.n_nodes)]
    for nid in range(1, struct.n_nodes):
        pid = int(struct.parent[nid])
        if pid >= 0:
            children[pid].append(nid)
    return children


def _select_cover_visible(
    struct: CoverTreeStructure,
    children: list[list[int]],
    max_nodes: int,
) -> tuple[list[int], dict[int, int]]:
    queue = [(0, 0)]
    visible: list[int] = []
    depths: dict[int, int] = {}
    head = 0
    while head < len(queue) and len(visible) < max_nodes:
        nid, d = queue[head]
        head += 1
        visible.append(nid)
        depths[nid] = d
        for cid in children[nid]:
            queue.append((cid, d + 1))
    return visible, depths


def _cover_level_coords(
    struct: CoverTreeStructure,
    visible: list[int],
    children: list[list[int]],
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> tuple[dict[int, tuple[float, float]], list[tuple[int, float]]]:
    vis_set = set(visible)
    order: list[int] = []
    stack = [0]
    while stack:
        nid = stack.pop()
        order.append(nid)
        for cid in reversed(children[nid]):
            if cid in vis_set:
                stack.append(cid)

    levels = sorted({int(struct.level[n]) for n in visible}, reverse=True)
    lvl_rank = {lvl: idx for idx, lvl in enumerate(levels)}
    left_margin = 36.0
    pad_r, pad_y = 16.0, 22.0
    span_x = max(w - left_margin - pad_r, 1.0)
    span_y = max(h - 2.0 * pad_y, 1.0)
    denom_x = max(len(order) - 1, 1)
    denom_y = max(len(levels) - 1, 1)

    level_ys = [(lvl, y0 + pad_y + (idx / denom_y) * span_y) for idx, lvl in enumerate(levels)]
    coords: dict[int, tuple[float, float]] = {}
    for rank, nid in enumerate(order):
        fx = 0.5 if len(order) == 1 else rank / denom_x
        fy = 0.0 if len(levels) == 1 else lvl_rank[int(struct.level[nid])] / denom_y
        coords[nid] = (x0 + left_margin + fx * span_x, y0 + pad_y + fy * span_y)
    return coords, level_ys


def _draw_cover_hierarchy_panel(
    parts: list[str],
    struct: CoverTreeStructure,
    children: list[list[int]],
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    visible, _ = _select_cover_visible(struct, children, max_nodes)
    vis_set = set(visible)
    coords, level_ys = _cover_level_coords(struct, visible, children, x0, y0, w, h)

    for lvl, ly in level_ys:
        parts.append(
            f'<line x1="{x0 + 30.0:.1f}" y1="{ly:.1f}" x2="{x0 + w - 8.0:.1f}" y2="{ly:.1f}" '
            'stroke="#e2e8f0" stroke-width="0.8" stroke-dasharray="2,3"/>'
        )
        parts.append(f'<text class="mt-sub" x="{x0 + 6.0:.1f}" y="{ly + 3.0:.1f}">i={lvl}</text>')

    for nid in visible:
        px, py = coords[nid]
        for cid in children[nid]:
            if cid in vis_set:
                cx, cy = coords[cid]
                parts.append(
                    f'<line class="mt-edge" x1="{px:.1f}" y1="{py:.1f}" '
                    f'x2="{cx:.1f}" y2="{cy:.1f}"/>'
                )

    radius = 8.5 if len(visible) <= 31 else 6.0
    for nid in visible:
        cx, cy = coords[nid]
        lvl = int(struct.level[nid])
        fill = _axis_color(abs(lvl))
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
            f'fill="{fill}" stroke="#ffffff" stroke-width="1"/>'
        )
        if radius >= 8.0:
            parts.append(f'<text class="mt-nlbl" x="{cx:.1f}" y="{cy + 3.0:.1f}">{lvl}</text>')


def _draw_cover_2d_panel(
    parts: list[str],
    struct: CoverTreeStructure,
    children: list[list[int]],
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
    max_points: int,
) -> None:
    clip_id = "mt-clip-cover-2d"
    parts.append(
        f'<defs><clipPath id="{clip_id}">'
        f'<rect x="{x0 + 1.0:.1f}" y="{y0 + 1.0:.1f}" '
        f'width="{w - 2.0:.1f}" height="{h - 2.0:.1f}" rx="5"/>'
        "</clipPath></defs>"
    )
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    pts = struct.points
    mid_x, mid_y, pcx, pcy, scale = _map_points_2d_iso(pts, x0, y0, w, h, pad=22.0)
    visible, depths = _select_cover_visible(struct, children, max_nodes)

    parts.append(f'<g clip-path="url(#{clip_id})">')
    for nid in visible:
        md = float(struct.max_dist[nid])
        if md <= 0.0 or depths[nid] > 3:
            continue
        pid = int(struct.point_ids[nid])
        cx = pcx + (float(pts[pid, 0]) - mid_x) * scale
        cy = pcy - (float(pts[pid, 1]) - mid_y) * scale
        rad_px = md * scale
        color = _axis_color(abs(int(struct.level[nid])))
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad_px:.1f}" '
            f'fill="{color}" fill-opacity="0.06" stroke="{color}" '
            f'stroke-width="1.1" stroke-opacity="0.58" stroke-dasharray="3,2"/>'
        )

    for nid in visible[1:]:
        par = int(struct.parent[nid])
        if par < 0:
            continue
        u = int(struct.point_ids[par])
        v = int(struct.point_ids[nid])
        x1 = pcx + (float(pts[u, 0]) - mid_x) * scale
        y1 = pcy - (float(pts[u, 1]) - mid_y) * scale
        x2 = pcx + (float(pts[v, 0]) - mid_x) * scale
        y2 = pcy - (float(pts[v, 1]) - mid_y) * scale
        parts.append(
            f'<line class="mt-edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
        )

    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    pt_r = 2.6 if pts.shape[0] <= 200 else 1.8
    for row in pts[::step]:
        cx = pcx + (float(row[0]) - mid_x) * scale
        cy = pcy - (float(row[1]) - mid_y) * scale
        parts.append(f'<circle class="mt-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="{pt_r:.1f}"/>')
    parts.append("</g>")


def _render_covertree_svg(
    tree: CoverTree,
    *,
    width: int,
    height: int,
    max_nodes: int,
    max_points: int,
) -> str:
    struct = tree.structure()
    header = f"CoverTree ({tree.metric}, base={tree.base:g})"
    sub = f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)

    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    children = _cover_children_map(struct)
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    if struct.dim == 2 and struct.points.shape[0] == struct.n_points:
        gap = 12.0
        panel_w = (width - 32.0 - gap) * 0.5
        _draw_cover_2d_panel(
            parts, struct, children, 16.0, top_y, panel_w, panel_h, max_nodes, max_points
        )
        _draw_cover_hierarchy_panel(
            parts, struct, children, 16.0 + panel_w + gap, top_y, panel_w, panel_h, max_nodes
        )
    else:
        _draw_cover_hierarchy_panel(
            parts, struct, children, 16.0, top_y, width - 32.0, panel_h, max_nodes
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _draw_quad_cells_panel(
    parts: list[str],
    struct: QuadTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
    max_points: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    pad = 16.0
    rcx = float(struct.cell_centers[0, 0])
    rcy = float(struct.cell_centers[0, 1])
    rside = float(struct.cell_sides[0])
    side = rside if rside > 0.0 else 1.0
    lo_x = rcx - 0.5 * side
    lo_y = rcy - 0.5 * side
    scale = min(w - 2.0 * pad, h - 2.0 * pad) / side
    ox = x0 + 0.5 * (w - side * scale)
    oy = y0 + 0.5 * (h + side * scale)

    for nid in range(min(struct.n_nodes, max_nodes * 4)):
        cx = float(struct.cell_centers[nid, 0])
        cy = float(struct.cell_centers[nid, 1])
        s = float(struct.cell_sides[nid])
        rx = ox + (cx - 0.5 * s - lo_x) * scale
        ry = oy - (cy + 0.5 * s - lo_y) * scale
        rw = max(s * scale, 1.0)
        opacity = max(0.22, 0.72 - 0.08 * int(struct.depth[nid]))
        parts.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rw:.1f}" '
            f'fill="none" stroke="#0984e3" stroke-width="1.0" stroke-opacity="{opacity:.2f}"/>'
        )

    # Highlight weighted centroids for internal nodes in top 3 levels.
    root_weight = abs(float(struct.total_weight[0]))
    weight_scale = root_weight if root_weight > 0.0 else 1.0
    for nid in range(1, min(struct.n_nodes, max_nodes)):
        if int(struct.depth[nid]) > 3 or int(struct.counts[nid]) <= 1:
            continue
        mx = ox + (float(struct.centroids[nid, 0]) - lo_x) * scale
        my = oy - (float(struct.centroids[nid, 1]) - lo_y) * scale
        mr = 2.5 + 3.5 * float(np.sqrt(abs(float(struct.total_weight[nid])) / weight_scale))
        parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{mr:.1f}" '
            'fill="#d63031" fill-opacity="0.30" stroke="#d63031" stroke-width="0.9"/>'
        )

    pts = struct.points
    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    pt_r = 2.4 if pts.shape[0] <= 200 else 1.6
    for row in pts[::step]:
        px = ox + (float(row[0]) - lo_x) * scale
        py = oy - (float(row[1]) - lo_y) * scale
        parts.append(f'<circle class="mt-pt" cx="{px:.1f}" cy="{py:.1f}" r="{pt_r:.1f}"/>')


def _render_quadtree_svg(
    tree: QuadTree,
    *,
    width: int,
    height: int,
    max_nodes: int,
    max_points: int,
) -> str:
    struct = tree.structure()
    header = f"QuadTree (leaf_size={tree.leaf_size}, max_depth={tree.max_depth})"
    sub = f"n={struct.n_points}, nodes={struct.n_nodes}, height={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)

    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    gap = 12.0
    panel_w = (width - 32.0 - gap) * 0.5
    _draw_quad_cells_panel(parts, struct, 16.0, top_y, panel_w, panel_h, max_nodes, max_points)
    _draw_histogram_panel(
        parts,
        struct.depth.astype(np.float64),
        "Node depth distribution",
        16.0 + panel_w + gap,
        top_y,
        panel_w,
        panel_h,
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _draw_segment_tree_edges(
    parts: list[str],
    coords: dict[int, tuple[float, float]],
    max_nodes: int,
) -> None:
    for nid in range(1, max_nodes):
        if nid not in coords:
            continue
        px, py = coords[nid]
        for cid in (2 * nid, 2 * nid + 1):
            if cid in coords:
                cx, cy = coords[cid]
                parts.append(
                    f'<line class="mt-edge" x1="{px:.1f}" y1="{py:.1f}" '
                    f'x2="{cx:.1f}" y2="{cy:.1f}"/>'
                )


def _draw_segment_node_box(
    parts: list[str],
    nid: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    lo_i: int,
    hi_i: int,
    val: float,
    active: bool,
    is_leaf_row: bool,
) -> None:
    fill = "#cbd5e1" if not active else ("#00b894" if is_leaf_row else "#0984e3")
    parts.append(
        f'<rect x="{cx - 0.5 * bw:.1f}" y="{cy - 0.5 * bh:.1f}" width="{bw:.1f}" '
        f'height="{bh:.1f}" rx="4" fill="#ffffff" stroke="{fill}" stroke-width="1.3"/>'
    )
    if not (active and np.isfinite(val)):
        return
    lbl = f"{val:.3g}"
    if bw >= 52.0:
        parts.append(
            f'<text class="mt-sub" x="{cx:.1f}" y="{cy - 2.5:.1f}" '
            f'text-anchor="middle" style="font-size:8px">#{nid} [{lo_i},{hi_i})</text>'
        )
        parts.append(
            f'<text class="mt-lbl" x="{cx:.1f}" y="{cy + 9.0:.1f}" '
            f'style="font-weight:600">{lbl}</text>'
        )
    else:
        parts.append(f'<text class="mt-lbl" x="{cx:.1f}" y="{cy + 3.0:.1f}">{lbl}</text>')


def _draw_segment_heap_panel(
    parts: list[str],
    struct: SegmentTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    levels = struct.cap.bit_length()
    max_levels = min(levels, 4)
    pad_x, pad_y = 16.0, 22.0
    span_x = max(w - 2.0 * pad_x, 20.0)
    span_y = max(h - 2.0 * pad_y, 20.0)
    denom_y = max(max_levels - 1, 1)

    coords: dict[int, tuple[float, float]] = {}
    for lvl in range(max_levels):
        count = 1 << lvl
        cy = y0 + pad_y + (lvl / denom_y) * span_y
        for j in range(count):
            coords[count + j] = (x0 + pad_x + ((j + 0.5) / count) * span_x, cy)

    _draw_segment_tree_edges(parts, coords, 1 << max_levels)

    bh = 26.0 if max_levels <= 4 else 20.0
    for lvl in range(max_levels):
        count = 1 << lvl
        seg_len = max(struct.cap >> lvl, 1)
        bw = min(max(span_x / count - 6.0, 18.0), 86.0)
        is_leaf_row = lvl == max_levels - 1
        for j in range(count):
            nid = count + j
            cx, cy = coords[nid]
            lo_i = j * seg_len
            hi_i = min(lo_i + seg_len, struct.n)
            _draw_segment_node_box(
                parts,
                nid,
                cx,
                cy,
                bw,
                bh,
                lo_i,
                hi_i,
                float(struct.tree_values[nid]),
                lo_i < struct.n,
                is_leaf_row,
            )


def _draw_value_bars_panel(
    parts: list[str],
    values: np.ndarray,
    label: str,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    parts.append(f'<text class="mt-sub" x="{x0 + 12:.1f}" y="{y0 + 18:.1f}">{label}</text>')
    n = values.size
    if n == 0:
        return
    step = max(1, n // 48)
    shown = values[::step]
    lo = min(0.0, float(np.min(shown)))
    hi = max(0.0, float(np.max(shown)))
    span = hi - lo if hi > lo else 1.0
    pad_x = 14.0
    top_y, bot_y = y0 + 28.0, y0 + h - 16.0
    area_h = max(bot_y - top_y, 10.0)
    zero_y = bot_y - ((0.0 - lo) / span) * area_h
    parts.append(
        f'<line x1="{x0 + pad_x:.1f}" y1="{zero_y:.1f}" x2="{x0 + w - pad_x:.1f}" '
        f'y2="{zero_y:.1f}" stroke="#94a3b8" stroke-width="0.9"/>'
    )
    bar_w = max((w - 2.0 * pad_x) / len(shown), 1.5)
    for i, v in enumerate(shown):
        vy = bot_y - ((float(v) - lo) / span) * area_h
        top = min(vy, zero_y)
        bh = max(abs(zero_y - vy), 1.2)
        bx = x0 + pad_x + i * bar_w + 0.8
        color = "#0984e3" if float(v) >= 0.0 else "#d63031"
        parts.append(
            f'<rect x="{bx:.1f}" y="{top:.1f}" width="{max(bar_w - 1.6, 1.0):.1f}" '
            f'height="{bh:.1f}" fill="{color}" fill-opacity="0.78" rx="1"/>'
        )


def _collect_canonical_nodes(
    left: int,
    right: int,
    idx: int,
    owners: dict[int, list[int]],
) -> None:
    while left < right:
        if left & 1:
            owners.setdefault(left, []).append(idx)
            left += 1
        if right & 1:
            right -= 1
            owners.setdefault(right, []).append(idx)
        left >>= 1
        right >>= 1


def _elementary_canonical_owners(
    endpoints: np.ndarray,
    intervals: np.ndarray | None,
    values: np.ndarray,
    cap: int,
) -> dict[int, list[int]]:
    """Map canonical heap node indices to the interval IDs stored at each node."""
    owners: dict[int, list[int]] = {}
    if intervals is None or intervals.size == 0 or endpoints.size == 0:
        return owners
    m = endpoints.size
    for idx in range(intervals.shape[0]):
        i_lo = min(int(np.searchsorted(endpoints, float(intervals[idx, 0]))), m - 1)
        i_hi = min(int(np.searchsorted(endpoints, float(intervals[idx, 1]))), m - 1)
        l_leaf = 2 * i_lo + (1 if i_lo < i_hi and float(values[2 * i_lo]) == 0.0 else 0)
        r_leaf = 2 * i_hi + (0 if i_lo < i_hi and float(values[2 * i_hi]) == 0.0 else 1)
        _collect_canonical_nodes(cap + l_leaf, cap + r_leaf, idx, owners)
    return owners


def _elementary_span_label(endpoints: np.ndarray, lo_i: int, hi_i: int) -> str:
    """Format the real-line span S_v for elementary leaves `[lo_i, hi_i)`."""
    last_i = hi_i - 1
    if lo_i == last_i and lo_i % 2 == 0:
        return f"[{float(endpoints[lo_i // 2]):.3g}]"
    l_br = "[" if lo_i % 2 == 0 else "("
    r_br = "]" if last_i % 2 == 0 else ")"
    l_val = float(endpoints[lo_i // 2])
    r_idx = last_i // 2 if last_i % 2 == 0 else last_i // 2 + 1
    r_val = float(endpoints[r_idx])
    return f"{l_br}{l_val:.3g},{r_val:.3g}{r_br}"


def _draw_elementary_axis(
    parts: list[str],
    endpoints: np.ndarray,
    values: np.ndarray,
    x0: float,
    w: float,
    pad_x: float,
    top_y: float,
    axis_y: float,
    lo: float,
    span: float,
) -> None:
    usable_w = max(w - 2.0 * pad_x, 20.0)
    show_all = endpoints.size <= 10
    for i, ep in enumerate(endpoints):
        px = x0 + pad_x + ((float(ep) - lo) / span) * usable_w
        parts.append(
            f'<line x1="{px:.1f}" y1="{top_y:.1f}" x2="{px:.1f}" y2="{axis_y + 4:.1f}" '
            'stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="2.5,2.5" opacity="0.7"/>'
        )
        if show_all or i in (0, endpoints.size - 1):
            parts.append(
                f'<text class="mt-lbl" x="{px:.1f}" y="{axis_y + 16:.1f}" '
                f'style="font-size:8.5px">{float(ep):.3g}</text>'
            )

    parts.append(
        f'<line x1="{x0 + pad_x - 6:.1f}" y1="{axis_y:.1f}" '
        f'x2="{x0 + w - pad_x + 6:.1f}" y2="{axis_y:.1f}" '
        'stroke="#64748b" stroke-width="1.2"/>'
    )
    for i in range(endpoints.size - 1):
        if float(values[2 * i + 1]) > 0.0:
            gx0 = x0 + pad_x + ((float(endpoints[i]) - lo) / span) * usable_w
            gx1 = x0 + pad_x + ((float(endpoints[i + 1]) - lo) / span) * usable_w
            parts.append(
                f'<line x1="{gx0:.1f}" y1="{axis_y:.1f}" x2="{gx1:.1f}" y2="{axis_y:.1f}" '
                'stroke="#00b894" stroke-width="4.2" stroke-linecap="butt" opacity="0.85"/>'
            )
    for i, ep in enumerate(endpoints):
        if float(values[2 * i]) > 0.0:
            px = x0 + pad_x + ((float(ep) - lo) / span) * usable_w
            parts.append(
                f'<circle cx="{px:.1f}" cy="{axis_y:.1f}" r="3.2" '
                'fill="#00b894" stroke="var(--mt-bg,#ffffff)" stroke-width="1"/>'
            )


def _draw_elementary_interval_lanes(
    parts: list[str],
    intervals: np.ndarray | None,
    x0: float,
    w: float,
    pad_x: float,
    top_y: float,
    axis_y: float,
    lo: float,
    span: float,
) -> None:
    if intervals is None or intervals.size == 0:
        return
    usable_w = max(w - 2.0 * pad_x, 20.0)
    shown = min(int(intervals.shape[0]), 10)
    lane_h = max((axis_y - top_y - 12.0) / max(shown, 1), 12.0)
    for idx in range(shown):
        ax = x0 + pad_x + ((float(intervals[idx, 0]) - lo) / span) * usable_w
        bx = x0 + pad_x + ((float(intervals[idx, 1]) - lo) / span) * usable_w
        iy = top_y + 10.0 + idx * lane_h
        col = _axis_color(idx)
        if abs(bx - ax) < 1.5:
            parts.append(
                f'<circle cx="{ax:.1f}" cy="{iy:.1f}" r="5.5" fill="none" '
                f'stroke="{col}" stroke-width="1.6"/>'
            )
            parts.append(f'<circle cx="{ax:.1f}" cy="{iy:.1f}" r="2.8" fill="{col}"/>')
            lbl_x = min(ax + 15.0, x0 + w - 16.0)
            parts.append(
                f'<text class="mt-lbl" x="{lbl_x:.1f}" y="{iy + 3.0:.1f}" '
                f'style="font-size:8.5px;fill:{col};font-weight:600">I{idx}</text>'
            )
        else:
            parts.append(
                f'<line x1="{ax:.1f}" y1="{iy:.1f}" x2="{bx:.1f}" y2="{iy:.1f}" '
                f'stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>'
            )
            parts.append(f'<circle cx="{ax:.1f}" cy="{iy:.1f}" r="3.0" fill="{col}"/>')
            parts.append(f'<circle cx="{bx:.1f}" cy="{iy:.1f}" r="3.0" fill="{col}"/>')
            parts.append(
                f'<text class="mt-lbl" x="{0.5 * (ax + bx):.1f}" y="{iy - 5.0:.1f}" '
                f'style="font-size:8.5px;fill:{col};font-weight:600">I{idx}</text>'
            )


def _draw_elementary_intervals_panel(
    parts: list[str],
    struct: SegmentTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    endpoints = struct.endpoints
    if endpoints is None or endpoints.size == 0:
        return
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    parts.append(
        f'<text class="mt-sub" x="{x0 + 10:.1f}" y="{y0 + 16:.1f}">'
        "Intervals and elementary partition E</text>"
    )
    lo = float(endpoints[0])
    hi = float(endpoints[-1])
    span = hi - lo if hi > lo else 1.0
    pad_x, top_y, axis_y = 18.0, y0 + 28.0, y0 + h - 26.0
    _draw_elementary_axis(parts, endpoints, struct.values, x0, w, pad_x, top_y, axis_y, lo, span)
    _draw_elementary_interval_lanes(parts, struct.intervals, x0, w, pad_x, top_y, axis_y, lo, span)


def _draw_elementary_node(
    parts: list[str],
    nid: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    label: str,
    owners: list[int],
    is_leaf: bool,
) -> None:
    stroke = _axis_color(owners[0]) if owners else ("#334155" if is_leaf else "#94a3b8")
    sw = 1.7 if owners else 1.1
    fill = "var(--mt-bg,#ffffff)"
    parts.append(
        f'<rect x="{cx - 0.5 * bw:.1f}" y="{cy - 0.5 * bh:.1f}" width="{bw:.1f}" '
        f'height="{bh:.1f}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"/>'
    )
    if bw >= 22.0:
        ty = cy + (1.5 if owners else 3.0)
        weight = "600" if owners else "400"
        parts.append(
            f'<text class="mt-lbl" x="{cx:.1f}" y="{ty:.1f}" '
            f'style="font-size:8px;font-weight:{weight}">{html.escape(label)}</text>'
        )
    if not owners:
        return
    shown = owners[:4]
    spacing = 6.5
    start_x = cx - 0.5 * (len(shown) - 1) * spacing
    dy = cy + 0.5 * bh - 3.2
    for k, iid in enumerate(shown):
        parts.append(
            f'<circle cx="{start_x + k * spacing:.1f}" cy="{dy:.1f}" r="2.2" '
            f'fill="{_axis_color(iid)}"/>'
        )


def _draw_elementary_tree_panel(
    parts: list[str],
    struct: SegmentTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    endpoints = struct.endpoints
    if endpoints is None or endpoints.size == 0:
        return
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    parts.append(
        f'<text class="mt-sub" x="{x0 + 10:.1f}" y="{y0 + 16:.1f}">'
        "Binary tree T(E) and canonical cover nodes</text>"
    )
    levels = struct.cap.bit_length()
    max_levels = min(levels, 5)
    pad_x, top_y, bot_y = 14.0, y0 + 34.0, y0 + h - 18.0
    span_x = max(w - 2.0 * pad_x, 20.0)
    span_y = max(bot_y - top_y, 20.0)
    denom_y = max(max_levels - 1, 1)
    n = struct.n

    coords: dict[int, tuple[float, float]] = {}
    spans: dict[int, tuple[int, int]] = {}
    for lvl in range(max_levels):
        count = 1 << lvl
        seg_len = max(struct.cap >> lvl, 1)
        cy = top_y + (lvl / denom_y) * span_y
        for j in range(count):
            lo_i = j * seg_len
            if lo_i >= n:
                continue
            hi_i = min(lo_i + seg_len, n)
            nid = count + j
            cx = x0 + pad_x + ((lo_i + hi_i) / (2.0 * n)) * span_x
            coords[nid] = (cx, cy)
            spans[nid] = (lo_i, hi_i)

    _draw_segment_tree_edges(parts, coords, 1 << max_levels)
    owners_map = _elementary_canonical_owners(
        endpoints, struct.intervals, struct.values, struct.cap
    )
    bh = 21.0 if max_levels <= 5 else 18.0
    for nid, (cx, cy) in coords.items():
        lo_i, hi_i = spans[nid]
        is_leaf = nid >= struct.cap and hi_i - lo_i == 1
        cell_w = ((hi_i - lo_i) / n) * span_x
        bw = min(max(cell_w - 3.0, 14.0), 46.0 if not is_leaf else 42.0)
        label = _elementary_span_label(endpoints, lo_i, hi_i)
        _draw_elementary_node(parts, nid, cx, cy, bw, bh, label, owners_map.get(nid, []), is_leaf)


def _render_segment_tree_svg(tree: SegmentTree, *, width: int, height: int) -> str:
    struct = tree.structure()
    if struct.endpoints is not None and struct.endpoints.size > 0:
        m = struct.endpoints.size
        n_iv = int(struct.intervals.shape[0]) if struct.intervals is not None else 0
        header = "SegmentTree (elementary intervals)"
        sub = f"m={m} endpoints, {struct.n} leaves, {n_iv} intervals"
        parts = _svg_open(width, height, f"{header} diagram with {sub}")
        parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
        parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
        top_y = 50.0
        panel_h = max(height - top_y - 12.0, 60.0)
        gap = 12.0
        left_w = (width - 32.0 - gap) * 0.45
        right_w = (width - 32.0 - gap) - left_w
        _draw_elementary_intervals_panel(parts, struct, 16.0, top_y, left_w, panel_h)
        _draw_elementary_tree_panel(parts, struct, 16.0 + left_w + gap, top_y, right_w, panel_h)
        parts.append("</svg>")
        return "\n".join(parts)

    header = f"SegmentTree (op={struct.op})"
    sub = f"n={struct.n}, cap={struct.cap}"
    if struct.n == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)
    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    gap = 12.0
    left_w = (width - 32.0 - gap) * 0.64
    right_w = (width - 32.0 - gap) - left_w
    _draw_segment_heap_panel(parts, struct, 16.0, top_y, left_w, panel_h)
    _draw_value_bars_panel(
        parts,
        struct.values,
        "Leaf array values",
        16.0 + left_w + gap,
        top_y,
        right_w,
        panel_h,
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _centered_interval_nodes(
    intervals: Points,
) -> tuple[list[tuple[float, int, int, int, int]], dict[int, int]]:
    """Reconstruct centered split nodes `(split, parent, depth, count, left_flag)` and owners."""
    nodes: list[tuple[float, int, int, int, int]] = []
    owners: dict[int, int] = {}

    def _build(ids: list[int], parent: int, depth: int, side: int) -> None:
        if not ids:
            return
        pts = np.sort(intervals[ids].ravel())
        split = float(pts[pts.size // 2])
        left_ids: list[int] = []
        right_ids: list[int] = []
        center_ids: list[int] = []
        for idx in ids:
            lo, hi = float(intervals[idx, 0]), float(intervals[idx, 1])
            if hi < split:
                left_ids.append(idx)
            elif lo > split:
                right_ids.append(idx)
            else:
                center_ids.append(idx)
        nid = len(nodes)
        nodes.append((split, parent, depth, len(center_ids), side))
        for idx in center_ids:
            owners[idx] = nid
        _build(left_ids, nid, depth + 1, -1)
        _build(right_ids, nid, depth + 1, 1)

    _build(list(range(intervals.shape[0])), -1, 0, 0)
    return nodes, owners


def _draw_interval_tracks(
    parts: list[str],
    struct: IntervalTreeStructure,
    nodes: list[tuple[float, int, int, int, int]],
    owners: dict[int, int],
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_items: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    pad_x, pad_top, pad_bot = 16.0, 22.0, 24.0
    lo = float(struct.endpoints[0])
    hi = float(struct.endpoints[-1])
    if struct.points.size > 0:
        lo = min(lo, float(np.min(struct.points)))
        hi = max(hi, float(np.max(struct.points)))
    span = hi - lo if hi > lo else 1.0
    scale = (w - 2.0 * pad_x) / span
    ox = x0 + pad_x

    for nid, (split, _par, depth, _cnt, _side) in enumerate(nodes[:7]):
        if depth > 2:
            continue
        sx = ox + (split - lo) * scale
        color = _axis_color(nid)
        parts.append(
            f'<line x1="{sx:.1f}" y1="{y0 + pad_top - 4.0:.1f}" x2="{sx:.1f}" '
            f'y2="{y0 + h - pad_bot:.1f}" stroke="{color}" stroke-width="1.2" '
            'stroke-opacity="0.65" stroke-dasharray="4,2"/>'
        )
        parts.append(
            f'<text class="mt-sub" x="{sx:.1f}" y="{y0 + 13.0:.1f}" '
            f'text-anchor="middle" style="fill:{color};font-size:8.5px">x={split:.2g}</text>'
        )

    shown = min(struct.n_intervals, max_items)
    track_h = max((h - pad_top - pad_bot) / max(shown, 1), 3.0)
    for idx in range(shown):
        a, b = float(struct.intervals[idx, 0]), float(struct.intervals[idx, 1])
        x1 = ox + (a - lo) * scale
        x2 = max(ox + (b - lo) * scale, x1 + 3.0)
        ym = y0 + pad_top + (idx + 0.5) * track_h
        color = _axis_color(owners.get(idx, idx))
        parts.append(
            f'<line x1="{x1:.1f}" y1="{ym:.1f}" x2="{x2:.1f}" y2="{ym:.1f}" '
            f'stroke="{color}" stroke-width="2.6" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{x1:.1f}" cy="{ym:.1f}" r="2.2" fill="{color}"/>')
        parts.append(f'<circle cx="{x2:.1f}" cy="{ym:.1f}" r="2.2" fill="{color}"/>')

    axis_y = y0 + h - pad_bot + 10.0
    parts.append(
        f'<line x1="{ox:.1f}" y1="{axis_y:.1f}" x2="{x0 + w - pad_x:.1f}" '
        f'y2="{axis_y:.1f}" stroke="#64748b" stroke-width="1"/>'
    )
    if struct.points.size > 0:
        p_step = max(1, struct.points.size // 200)
        for pt in struct.points[::p_step]:
            px = ox + (float(pt) - lo) * scale
            parts.append(f'<circle class="mt-pt" cx="{px:.1f}" cy="{axis_y:.1f}" r="2.2"/>')


def _draw_interval_split_tree(
    parts: list[str],
    nodes: list[tuple[float, int, int, int, int]],
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    shown = min(len(nodes), 15)
    by_depth: dict[int, list[int]] = {}
    for nid in range(shown):
        by_depth.setdefault(nodes[nid][2], []).append(nid)
    max_d = max(by_depth.keys(), default=0)
    pad_x, pad_y = 24.0, 26.0
    span_x = max(w - 2.0 * pad_x, 10.0)
    span_y = max(h - 2.0 * pad_y, 10.0)
    coords: dict[int, tuple[float, float]] = {}
    for d, nids in by_depth.items():
        cy = y0 + pad_y + (0.0 if max_d == 0 else (d / max_d) * span_y)
        for pos, nid in enumerate(nids):
            coords[nid] = (x0 + pad_x + ((pos + 0.5) / len(nids)) * span_x, cy)

    for nid in range(1, shown):
        par = nodes[nid][1]
        if par in coords:
            px, py = coords[par]
            cx, cy = coords[nid]
            parts.append(
                f'<line class="mt-edge" x1="{px:.1f}" y1="{py:.1f}" x2="{cx:.1f}" y2="{cy:.1f}"/>'
            )

    for nid, (cx, cy) in coords.items():
        split, _par, _d, cnt, _side = nodes[nid]
        color = _axis_color(nid)
        pw, ph = 54.0, 22.0
        parts.append(
            f'<rect x="{cx - 0.5 * pw:.1f}" y="{cy - 0.5 * ph:.1f}" width="{pw:.1f}" '
            f'height="{ph:.1f}" rx="5" fill="#ffffff" stroke="{color}" stroke-width="1.3"/>'
        )
        parts.append(
            f'<text class="mt-lbl" x="{cx:.1f}" y="{cy + 3.0:.1f}" '
            f'style="font-size:8.5px;font-weight:600">x={split:.2g} ({cnt})</text>'
        )


def _render_interval_tree_svg(tree: IntervalTree, *, width: int, height: int) -> str:
    struct = tree.structure()
    header = "IntervalTree (centered)"
    sub = (
        f"intervals={struct.n_intervals}, endpoints={struct.endpoints.size}, "
        f"points={struct.points.size}"
    )
    if struct.n_intervals == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)
    nodes, owners = _centered_interval_nodes(struct.intervals)
    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    gap = 12.0
    left_w = (width - 32.0 - gap) * 0.56
    right_w = (width - 32.0 - gap) - left_w
    _draw_interval_tracks(parts, struct, nodes, owners, 16.0, top_y, left_w, panel_h, max_items=24)
    _draw_interval_split_tree(parts, nodes, 16.0 + left_w + gap, top_y, right_w, panel_h)
    parts.append("</svg>")
    return "\n".join(parts)


def _btree_node_coords(
    struct: BTreeStructure,
    shown: int,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> dict[int, tuple[float, float]]:
    by_depth: dict[int, list[int]] = {}
    for nid in range(shown):
        by_depth.setdefault(int(struct.depth[nid]), []).append(nid)
    max_d = max(by_depth.keys(), default=0)
    pad_x, pad_y = 20.0, 24.0
    span_x = max(w - 2.0 * pad_x, 10.0)
    span_y = max(h - 2.0 * pad_y, 10.0)
    coords: dict[int, tuple[float, float]] = {}
    for d, nids in by_depth.items():
        fy = 0.0 if max_d == 0 else d / max_d
        cy = y0 + pad_y + fy * span_y
        for pos, nid in enumerate(nids):
            coords[nid] = (x0 + pad_x + ((pos + 0.5) / len(nids)) * span_x, cy)
    return coords


def _draw_btree_hierarchy_panel(
    parts: list[str],
    struct: BTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    shown = min(struct.n_nodes, max_nodes)
    coords = _btree_node_coords(struct, shown, x0, y0, w, h)

    for nid in range(1, shown):
        pid = int(struct.parent[nid])
        if pid in coords:
            px, py = coords[pid]
            cx, cy = coords[nid]
            parts.append(
                f'<line class="mt-edge" x1="{px:.1f}" y1="{py:.1f}" x2="{cx:.1f}" y2="{cy:.1f}"/>'
            )

    pw = 26.0 if shown <= 24 else 16.0
    ph = 16.0 if shown <= 24 else 11.0
    for nid, (cx, cy) in coords.items():
        fill = _axis_color(int(struct.depth[nid]))
        k_cnt = int(struct.key_counts[nid])
        parts.append(
            f'<rect x="{cx - 0.5 * pw:.1f}" y="{cy - 0.5 * ph:.1f}" width="{pw:.1f}" '
            f'height="{ph:.1f}" rx="4" fill="{fill}" stroke="#ffffff" stroke-width="1"/>'
        )
        if pw >= 24.0:
            parts.append(f'<text class="mt-nlbl" x="{cx:.1f}" y="{cy + 3.0:.1f}">{k_cnt}</text>')


def _render_btree_svg(tree: BTree, *, width: int, height: int, max_nodes: int) -> str:
    struct = tree.structure()
    header = f"BTree (order={struct.order})"
    sub = f"entries={struct.n_entries}, nodes={struct.n_nodes}, height={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)
    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    gap = 12.0
    panel_w = (width - 32.0 - gap) * 0.5
    _draw_btree_hierarchy_panel(parts, struct, 16.0, top_y, panel_w, panel_h, max_nodes)
    _draw_histogram_panel(
        parts,
        struct.key_counts.astype(np.float64),
        "Keys per node",
        16.0 + panel_w + gap,
        top_y,
        panel_w,
        panel_h,
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _greedy_prefix_size(n_points: int) -> int:
    if n_points <= 6:
        return n_points
    return min(10, max(5, n_points // 12))


def _draw_greedy_2d_panel(
    parts: list[str],
    struct: GreedyTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_points: int,
) -> int:
    clip_id = "mt-clip-greedy-2d"
    parts.append(
        f'<defs><clipPath id="{clip_id}">'
        f'<rect x="{x0 + 1.0:.1f}" y="{y0 + 1.0:.1f}" '
        f'width="{w - 2.0:.1f}" height="{h - 2.0:.1f}" rx="5"/>'
        "</clipPath></defs>"
    )
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    pts = struct.points
    mid_x, mid_y, pcx, pcy, scale = _map_points_2d_iso(pts, x0, y0, w, h, pad=22.0)
    k = _greedy_prefix_size(struct.n_points)
    r_pack = 0.5 * float(struct.insertion_radii[k - 1]) if k >= 2 else 0.0
    r_cov = float(struct.insertion_radii[k]) if k < struct.n_points else 0.0

    parts.append(f'<g clip-path="url(#{clip_id})">')
    # Draw covering disks of radius r_k (light tint) and disjoint packing balls of radius r_{k-1}/2.
    for rank in range(k):
        pid = int(struct.permutation[rank])
        cx = pcx + (float(pts[pid, 0]) - mid_x) * scale
        cy = pcy - (float(pts[pid, 1]) - mid_y) * scale
        if r_cov > 0.0:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_cov * scale:.1f}" '
                'fill="#0984e3" fill-opacity="0.06" stroke="#0984e3" '
                'stroke-width="0.8" stroke-opacity="0.30" stroke-dasharray="3,2"/>'
            )
        if r_pack > 0.0:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_pack * scale:.1f}" '
                'fill="#d63031" fill-opacity="0.11" stroke="#d63031" '
                'stroke-width="1.25" stroke-opacity="0.85"/>'
            )

    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    for row in pts[::step]:
        px = pcx + (float(row[0]) - mid_x) * scale
        py = pcy - (float(row[1]) - mid_y) * scale
        parts.append(f'<circle class="mt-pt" cx="{px:.1f}" cy="{py:.1f}" r="2.0"/>')

    for rank in range(k):
        pid = int(struct.permutation[rank])
        px = pcx + (float(pts[pid, 0]) - mid_x) * scale
        py = pcy - (float(pts[pid, 1]) - mid_y) * scale
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="#d63031" '
            'stroke="#ffffff" stroke-width="1.0"/>'
        )
    parts.append("</g>")
    parts.append(
        f'<text class="mt-sub" x="{x0 + 10.0:.1f}" y="{y0 + 15.0:.1f}">'
        f"P_{k}: packing r/2={r_pack:.2f} (red), covering r={r_cov:.2f}</text>"
    )
    return k


def _render_greedy_tree_svg(
    tree: GreedyTree,
    *,
    width: int,
    height: int,
    max_points: int,
) -> str:
    struct = tree.structure()
    header = f"GreedyTree ({tree.metric})"
    sub = f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}, height={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)
    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    radii = struct.insertion_radii[1:] if struct.n_points > 1 else np.zeros(0, dtype=np.float64)
    if struct.dim == 2 and struct.points.shape[0] == struct.n_points:
        gap = 12.0
        panel_w = (width - 32.0 - gap) * 0.5
        k = _draw_greedy_2d_panel(parts, struct, 16.0, top_y, panel_w, panel_h, max_points)
        _draw_value_bars_panel(
            parts,
            radii,
            f"Greedy insertion radii r_i (k={k})",
            16.0 + panel_w + gap,
            top_y,
            panel_w,
            panel_h,
        )
    else:
        _draw_value_bars_panel(
            parts,
            radii,
            "Greedy insertion radii r_i",
            16.0,
            top_y,
            width - 32.0,
            panel_h,
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _draw_split_2d_panel(
    parts: list[str],
    struct: SplitTreeStructure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    max_nodes: int,
    max_points: int,
) -> None:
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    pad = 16.0
    lo = struct.aabb_mins[0]
    hi = struct.aabb_maxs[0]
    span_x = max(float(hi[0] - lo[0]), 1e-9)
    span_y = max(float(hi[1] - lo[1]), 1e-9)
    scale = min((w - 2.0 * pad) / span_x, (h - 2.0 * pad) / span_y)
    ox = x0 + 0.5 * (w - span_x * scale)
    oy = y0 + 0.5 * (h + span_y * scale)

    for nid in range(min(struct.n_nodes, max_nodes * 3)):
        bx0 = ox + (float(struct.aabb_mins[nid, 0]) - float(lo[0])) * scale
        bx1 = ox + (float(struct.aabb_maxs[nid, 0]) - float(lo[0])) * scale
        by0 = oy - (float(struct.aabb_maxs[nid, 1]) - float(lo[1])) * scale
        by1 = oy - (float(struct.aabb_mins[nid, 1]) - float(lo[1])) * scale
        if bx1 - bx0 < 1.0 and by1 - by0 < 1.0:
            continue
        opacity = max(0.2, 0.72 - 0.08 * int(struct.depth[nid]))
        parts.append(
            f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{max(bx1 - bx0, 1.0):.1f}" '
            f'height="{max(by1 - by0, 1.0):.1f}" fill="none" stroke="#94a3b8" '
            f'stroke-width="0.9" stroke-opacity="{opacity:.2f}"/>'
        )
        sd = int(struct.split_dim[nid])
        if sd >= 0:
            sv = float(struct.split_val[nid])
            col = _axis_color(sd)
            if sd == 0:
                sx = ox + (sv - float(lo[0])) * scale
                parts.append(
                    f'<line x1="{sx:.1f}" y1="{by0:.1f}" x2="{sx:.1f}" y2="{by1:.1f}" '
                    f'stroke="{col}" stroke-width="1.4" stroke-dasharray="3 2" '
                    f'stroke-opacity="{opacity:.2f}"/>'
                )
            else:
                sy = oy - (sv - float(lo[1])) * scale
                parts.append(
                    f'<line x1="{bx0:.1f}" y1="{sy:.1f}" x2="{bx1:.1f}" y2="{sy:.1f}" '
                    f'stroke="{col}" stroke-width="1.4" stroke-dasharray="3 2" '
                    f'stroke-opacity="{opacity:.2f}"/>'
                )

    pts = struct.points
    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    for row in pts[::step]:
        px = ox + (float(row[0]) - float(lo[0])) * scale
        py = oy - (float(row[1]) - float(lo[1])) * scale
        parts.append(f'<circle class="mt-pt" cx="{px:.1f}" cy="{py:.1f}" r="2.4"/>')


def _render_splittree_svg(
    tree: SplitTree,
    *,
    width: int,
    height: int,
    max_nodes: int,
    max_points: int,
) -> str:
    struct = tree.structure()
    header = f"SplitTree (metric={tree.metric}, layout={tree.layout})"
    sub = f"n={struct.n_points}, d={struct.dim}, nodes={struct.n_nodes}, h={struct.height}"
    if struct.n_nodes == 0:
        return _render_empty_svg(header, f"empty tree ({sub})", width)
    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    top_y = 52.0
    panel_h = max(height - top_y - 14.0, 60.0)
    if struct.dim == 2:
        _draw_split_2d_panel(
            parts, struct, 16.0, top_y, width - 32.0, panel_h, max_nodes, max_points
        )
    else:
        parts.append(
            f'<text class="mt-sub" x="16" y="{top_y + 24:.1f}">'
            f"root enclosing radius = {tree.root_radius:.4g}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _draw_wspd_highlight(
    parts: list[str],
    wspd: Wspd,
    pts: Points,
    lo: np.ndarray,
    ox: float,
    oy: float,
    scale: float,
) -> None:
    """Highlight one non-trivial well-separated pair with enclosing balls."""
    best_idx = -1
    best_score = 0
    for idx in range(min(wspd.n_pairs, 256)):
        a_ids, b_ids = wspd.pair_points(idx)
        score = a_ids.size * b_ids.size
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx < 0:
        return
    a_ids, b_ids = wspd.pair_points(best_idx)
    centers: list[tuple[float, float]] = []
    for ids, col in ((a_ids, "#dc2626"), (b_ids, "#2563eb")):
        sub = pts[ids]
        c = 0.5 * (sub.min(axis=0) + sub.max(axis=0))
        rad = float(np.max(np.linalg.norm(sub - c, axis=1)))
        cx = ox + (float(c[0]) - float(lo[0])) * scale
        cy = oy - (float(c[1]) - float(lo[1])) * scale
        cr = max(rad * scale, 5.0)
        centers.append((cx, cy))
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{cr:.1f}" '
            f'fill="{col}" fill-opacity="0.14" stroke="{col}" stroke-width="1.6"/>'
        )
    parts.append(
        f'<line x1="{centers[0][0]:.1f}" y1="{centers[0][1]:.1f}" '
        f'x2="{centers[1][0]:.1f}" y2="{centers[1][1]:.1f}" '
        'stroke="#0f172a" stroke-width="1.6" stroke-dasharray="4 3"/>'
    )


def _render_wspd_svg(
    wspd: Wspd,
    *,
    width: int,
    height: int,
    max_points: int,
) -> str:
    header = f"Wspd (s={wspd.s:.3g}, pairs={wspd.n_pairs})"
    sub = f"n={wspd.n_points}, tree={type(wspd.tree).__name__}"
    if wspd.n_points == 0 or wspd.tree.dim != 2:
        return _render_empty_svg(header, sub, width)
    pts = wspd.tree.points
    parts = _svg_open(width, height, f"{header} diagram with {sub}")
    parts.append(f'<text class="mt-title" x="16" y="24">{html.escape(header)}</text>')
    parts.append(f'<text class="mt-sub" x="16" y="40">{html.escape(sub)}</text>')
    x0, y0 = 16.0, 52.0
    w = width - 32.0
    h = max(height - y0 - 14.0, 60.0)
    parts.append(
        f'<rect class="mt-panel" x="{x0:.1f}" y="{y0:.1f}" '
        f'width="{w:.1f}" height="{h:.1f}" rx="6"/>'
    )
    pad = 22.0
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span_x = max(float(hi[0] - lo[0]), 1e-9)
    span_y = max(float(hi[1] - lo[1]), 1e-9)
    scale = min((w - 2.0 * pad) / span_x, (h - 2.0 * pad) / span_y)
    ox = x0 + 0.5 * (w - span_x * scale)
    oy = y0 + 0.5 * (h + span_y * scale)

    edges, _ = wspd.representative_edges()
    edge_step = max(1, edges.shape[0] // 220) if edges.shape[0] > 220 else 1
    for u, v in edges[::edge_step]:
        x1 = ox + (float(pts[u, 0]) - float(lo[0])) * scale
        y1 = oy - (float(pts[u, 1]) - float(lo[1])) * scale
        x2 = ox + (float(pts[v, 0]) - float(lo[0])) * scale
        y2 = oy - (float(pts[v, 1]) - float(lo[1])) * scale
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            'stroke="#94a3b8" stroke-width="0.9" stroke-opacity="0.45"/>'
        )
    _draw_wspd_highlight(parts, wspd, pts, lo, ox, oy, scale)
    step = max(1, pts.shape[0] // max_points) if pts.shape[0] > max_points else 1
    for row in pts[::step]:
        px = ox + (float(row[0]) - float(lo[0])) * scale
        py = oy - (float(row[1]) - float(lo[1])) * scale
        parts.append(f'<circle class="mt-pt" cx="{px:.1f}" cy="{py:.1f}" r="2.4"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def to_svg(
    obj: Displayable,
    *,
    width: int = 740,
    height: int = 320,
    max_nodes: int = 63,
    max_points: int = 600,
) -> str:
    """Render a spatial tree or graph result as a standalone accessible SVG string.

    This function constructs a self-contained inline SVG illustrating a tree's
    spatial partition and hierarchy, or a planar graph overlay alongside summary
    distributions for minimum spanning trees and radius graphs.

    Args:
        obj: Tree or graph result instance to render.
        width: Output SVG viewport width in pixels.
        height: Output SVG viewport height in pixels.
        max_nodes: Maximum number of breadth-first arena nodes rendered.
        max_points: Maximum number of points plotted in spatial panels.

    Returns:
        Standalone ``<svg>...</svg>`` markup string.
    """
    ensure(width >= 160, f"width must be at least 160, got {width}")
    ensure(height >= 120, f"height must be at least 120, got {height}")
    ensure(max_nodes >= 1, f"max_nodes must be at least 1, got {max_nodes}")
    ensure(max_points >= 1, f"max_points must be at least 1, got {max_points}")
    dispatch = (
        (
            KdTree,
            lambda o: _render_kdtree_svg(
                o, width=width, height=height, max_nodes=max_nodes, max_points=max_points
            ),
        ),
        (
            CoverTree,
            lambda o: _render_covertree_svg(
                o, width=width, height=height, max_nodes=max_nodes, max_points=max_points
            ),
        ),
        (
            GreedyTree,
            lambda o: _render_greedy_tree_svg(o, width=width, height=height, max_points=max_points),
        ),
        (
            SplitTree,
            lambda o: _render_splittree_svg(
                o, width=width, height=height, max_nodes=max_nodes, max_points=max_points
            ),
        ),
        (
            QuadTree,
            lambda o: _render_quadtree_svg(
                o, width=width, height=height, max_nodes=max_nodes, max_points=max_points
            ),
        ),
        (SegmentTree, lambda o: _render_segment_tree_svg(o, width=width, height=height)),
        (IntervalTree, lambda o: _render_interval_tree_svg(o, width=width, height=height)),
        (BTree, lambda o: _render_btree_svg(o, width=width, height=height, max_nodes=max_nodes)),
        (Wspd, lambda o: _render_wspd_svg(o, width=width, height=height, max_points=max_points)),
        (
            MstResult,
            lambda o: _render_mst_svg(o, width=width, height=height, max_points=max_points),
        ),
        (
            RadiusGraph,
            lambda o: _render_radius_svg(o, width=width, height=height, max_points=max_points),
        ),
    )
    for cls, renderer in dispatch:
        if isinstance(obj, cls):
            return renderer(obj)
    msg = f"unsupported object for SVG rendering: {type(obj).__name__}"
    raise ValueError(msg)


def to_html(
    obj: Displayable,
    *,
    width: int = 740,
    height: int = 320,
    max_nodes: int = 63,
    max_points: int = 600,
) -> str:
    """Render a spatial tree or graph result as an HTML fragment suitable for notebooks.

    This function wraps [to_svg][spatial_trees.display.to_svg] inside a lightweight
    container element compatible with JupyterLab, VS Code notebooks, and static docs.

    Args:
        obj: Tree or graph result instance to render.
        width: Output SVG viewport width in pixels.
        height: Output SVG viewport height in pixels.
        max_nodes: Maximum number of breadth-first arena nodes rendered.
        max_points: Maximum number of points plotted in spatial panels.

    Returns:
        HTML fragment containing the rendered SVG figure.
    """
    svg = to_svg(obj, width=width, height=height, max_nodes=max_nodes, max_points=max_points)
    return f'<div class="spatial-trees-display">{svg}</div>'


def register_ipython_display() -> bool:
    """Register HTML formatters with an active IPython shell when present.

    This function checks whether IPython is already imported and has an active shell,
    registering [to_html][spatial_trees.display.to_html] on its ``text/html`` display
    formatter and performing no action in non-notebook environments.

    Returns:
        ``True`` if formatters were registered with an active shell, ``False`` otherwise.
    """
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return False
    get_ipython = getattr(ipython, "get_ipython", None)
    if get_ipython is None:
        return False
    shell = get_ipython()
    if shell is None:
        return False
    formatter = getattr(shell, "display_formatter", None)
    formatters = getattr(formatter, "formatters", None)
    html_fmt = formatters.get("text/html") if isinstance(formatters, dict) else None
    if html_fmt is None:
        return False
    for cls in (
        KdTree,
        CoverTree,
        GreedyTree,
        SplitTree,
        QuadTree,
        SegmentTree,
        IntervalTree,
        BTree,
        Wspd,
        MstResult,
        RadiusGraph,
    ):
        html_fmt.for_type(cls, to_html)
    return True
