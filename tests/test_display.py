"""Tests for accessible SVG/HTML tree rendering and IPython display registration."""

from __future__ import annotations

import sys
import types
import xml.etree.ElementTree as ET
from collections.abc import Callable

import numpy as np
import pytest

from spatial_trees import (
    BTree,
    CoverTree,
    GreedyTree,
    IntervalTree,
    KdTree,
    MstResult,
    QuadTree,
    RadiusGraph,
    SegmentTree,
    dual_radius_graph,
    mst,
    to_html,
    to_svg,
)
from spatial_trees.display import register_ipython_display


class _StubHtmlFormatter:
    def __init__(self) -> None:
        self.registered: dict[type, Callable[..., str]] = {}

    def for_type(self, typ: type, fn: Callable[..., str]) -> None:
        self.registered[typ] = fn


class _StubDisplayFormatter:
    def __init__(self, html_fmt: _StubHtmlFormatter) -> None:
        self.formatters = {"text/html": html_fmt}


class _StubShell:
    def __init__(self, html_fmt: _StubHtmlFormatter) -> None:
        self.display_formatter = _StubDisplayFormatter(html_fmt)


def test_kdtree_svg_and_html_well_formed() -> None:
    rng = np.random.default_rng(7)
    cases = (
        KdTree(np.zeros((0, 2)), leaf_size=4),
        KdTree(np.array([[1.0, 2.0]]), leaf_size=4),
        KdTree(rng.normal(size=(40, 2)), leaf_size=4, split_rule="sliding_midpoint"),
        KdTree(rng.normal(size=(40, 2)), leaf_size=4, split_rule="median"),
        KdTree(rng.normal(size=(30, 1)), leaf_size=4),
        KdTree(rng.normal(size=(50, 4)), leaf_size=6),
        KdTree(rng.normal(size=(1200, 2)), leaf_size=16),
    )
    for tree in cases:
        svg = to_svg(tree, width=640, height=280, max_nodes=31, max_points=200)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.attrib.get("role") == "img"
        assert "KdTree" in root.attrib.get("aria-label", "")
        assert "viewBox" in root.attrib

        frag = to_html(tree)
        assert frag.startswith('<div class="spatial-trees-display">')
        assert "<svg " in frag

    with pytest.raises(ValueError):
        to_svg(cases[2], width=50)
    with pytest.raises(ValueError):
        to_svg("unsupported")  # pyrefly: ignore[bad-argument-type]


def test_covertree_svg_well_formed() -> None:
    rng = np.random.default_rng(29)
    cases = (
        CoverTree(np.zeros((0, 2))),
        CoverTree(np.array([[1.0, 2.0]])),
        CoverTree(rng.normal(size=(40, 2)), base=1.4),
        CoverTree(rng.normal(size=(35, 4)), metric="cosine", base=1.5),
        CoverTree.from_precomputed(
            np.abs(np.arange(12)[:, None] - np.arange(12)[None, :]).astype(np.float64)
        ),
    )
    for tree in cases:
        svg = to_svg(tree, width=640, height=280, max_nodes=31)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.attrib.get("role") == "img"
        assert "CoverTree" in root.attrib.get("aria-label", "")
        assert "<svg " in to_html(tree)


def test_quadtree_svg_well_formed() -> None:
    rng = np.random.default_rng(43)
    cases = (
        QuadTree(np.zeros((0, 2))),
        QuadTree(np.array([[0.0, 0.0]])),
        QuadTree(rng.normal(size=(60, 2)), leaf_size=4),
        QuadTree(rng.normal(size=(60, 2)), weights=rng.uniform(0.5, 3.0, size=60), leaf_size=4),
    )
    for tree in cases:
        svg = to_svg(tree, width=640, height=280, max_nodes=48)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.attrib.get("role") == "img"
        assert "QuadTree" in root.attrib.get("aria-label", "")
        assert "<svg " in to_html(tree)


def test_mst_and_radius_graph_svg_well_formed() -> None:
    rng = np.random.default_rng(19)
    pts2 = rng.normal(size=(35, 2))
    pts3 = rng.normal(size=(25, 3))
    tree2 = KdTree(pts2, leaf_size=4)
    tree3 = KdTree(pts3, leaf_size=4)

    renderables = (
        mst(pts2, leaf_size=4),
        mst(pts3, leaf_size=4),
        mst(np.zeros((0, 2))),
        dual_radius_graph(tree2, radius=0.9, exclude_self=True),
        dual_radius_graph(tree3, radius=1.2),
        tree2.query_radius(np.zeros((0, 2)), radius=1.0),
    )
    for obj in renderables:
        svg = to_svg(obj, width=640, height=280)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.attrib.get("role") == "img"
        assert "viewBox" in root.attrib
        assert "<svg " in to_html(obj)


def test_register_ipython_display_detects_active_shell() -> None:
    prev = sys.modules.get("IPython")
    try:
        sys.modules.pop("IPython", None)
        assert register_ipython_display() is False

        html_fmt = _StubHtmlFormatter()
        stub_mod = types.ModuleType("IPython")
        stub_mod.get_ipython = lambda: _StubShell(html_fmt)  # pyrefly: ignore[missing-attribute]
        sys.modules["IPython"] = stub_mod

        assert register_ipython_display() is True
        assert KdTree in html_fmt.registered
        assert CoverTree in html_fmt.registered
        assert QuadTree in html_fmt.registered
        assert SegmentTree in html_fmt.registered
        assert IntervalTree in html_fmt.registered
        assert BTree in html_fmt.registered
        assert MstResult in html_fmt.registered
        assert RadiusGraph in html_fmt.registered
        sample = KdTree([[0.0, 0.0], [1.0, 1.0]], leaf_size=1)
        rendered = html_fmt.registered[KdTree](sample)
        assert "<svg " in rendered
    finally:
        if prev is None:
            sys.modules.pop("IPython", None)
        else:
            sys.modules["IPython"] = prev


def test_segment_interval_and_btree_svg_well_formed() -> None:
    rng = np.random.default_rng(89)
    objs = (
        SegmentTree([], op="sum"),
        SegmentTree([3.0, -1.0, 5.0, 2.0, 8.0, 1.0, -4.0, 6.0], op="sum"),
        SegmentTree(rng.normal(size=100), op="min"),
        SegmentTree.from_endpoints([1.0, 3.0, 5.0, 8.0]),
        SegmentTree.from_intervals(
            [[1.0, 3.0], [3.0, 5.0], [3.0, 3.0], [6.0, 8.0]],
            closed="both",
        ),
        SegmentTree.from_intervals(
            [[0.0, 2.0], [1.0, 4.0], [2.0, 6.0]],
            closed="left",
        ),
        IntervalTree(np.zeros((0, 2))),
        IntervalTree(
            [[0.0, 2.0], [1.0, 4.0], [3.0, 3.0], [3.5, 6.0]],
            points=rng.uniform(0, 6, 30),
        ),
        BTree(order=8),
        BTree(rng.uniform(-10.0, 10.0, size=60), order=8),
        GreedyTree(np.zeros((0, 2))),
        GreedyTree(rng.normal(size=(50, 2))),
        GreedyTree(rng.normal(size=(30, 4))),
    )
    for obj in objs:
        svg = to_svg(obj, width=640, height=280, max_nodes=32)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.attrib.get("role") == "img"
        assert "viewBox" in root.attrib
        assert "<svg " in to_html(obj)
