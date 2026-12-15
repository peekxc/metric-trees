# Metrics

A [metric](https://en.wikipedia.org/wiki/Metric_space) on a point set $X$ assigns every pair of points $(x, y) \in X \times X$ a non-negative distance $d(x, y)$ obeying symmetry and the triangle inequality. Axis-aligned spatial trees such as [KdTree][metric_trees.kdtree.KdTree] operate on coordinate-separable [$L_p$ spaces](https://en.wikipedia.org/wiki/Lp_space) where distances decompose cleanly across axes:

$$
d_p(x, y) = \left( \sum_{j=0}^{d-1} \lvert x_j - y_j \rvert^p \right)^{1/p}, \qquad 1 \le p < \infty,
$$

with the limiting Chebyshev norm $d_\infty(x, y) = \max_{0 \le j < d} \lvert x_j - y_j \rvert$. Every coordinate axis contributes independently, so the exact minimum and maximum distances from a query point to an axis-aligned bounding box can be computed without visiting the points inside it.

## Selecting a metric

Pass a canonical string name to select Euclidean ($L_2$), Manhattan ($L_1$), or Chebyshev ($L_\infty$) distance.

```python exec="on" source="material-block" session="metrics"
import numpy as np
from metric_trees import KdTree

pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
tree_l1 = KdTree(pts, metric="manhattan")
tree_l1.query_knn([[0.5, 0.5]], k=2).distances
```

For general finite exponents $p \ge 1$, wrap the exponent in [Minkowski][metric_trees.metrics.Minkowski] so validation happens once at construction.

```python exec="on" source="material-block" session="metrics"
from metric_trees import Minkowski

tree_l3 = KdTree(pts, metric=Minkowski(3.0))
tree_l3.query_knn([[0.5, 0.5]], k=2).distances
```

## Comparing norms

Different $L_p$ norms reshape unit balls from diamonds ($L_1$) through circles ($L_2$) to squares ($L_\infty$), which changes which reference points fall within a fixed radius.

=== "Euclidean ($L_2$)"

    ```python exec="on" source="material-block" session="metrics-tab"
    import numpy as np
    from metric_trees import KdTree

    grid = np.array([[0.0, 0.0], [1.0, 0.0], [0.8, 0.8], [0.0, 1.0]])
    g = KdTree(grid, metric="euclidean").query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

=== "Manhattan ($L_1$)"

    ```python exec="on" source="material-block" session="metrics-tab"
    g = KdTree(grid, metric="manhattan").query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

=== "Chebyshev ($L_\infty$)"

    ```python exec="on" source="material-block" session="metrics-tab"
    g = KdTree(grid, metric="chebyshev").query_radius([[0.0, 0.0]], 1.0)
    print(g.row(0))
    ```

## Supported specifications

| Name | Formula | Specification |
|---|---|---|
| Euclidean | $\sqrt{\sum_j (x_j - y_j)^2}$ | `"euclidean"` or `Minkowski(2.0)` |
| Manhattan | $\sum_j \lvert x_j - y_j \rvert$ | `"manhattan"` or `Minkowski(1.0)` |
| Chebyshev | $\max_j \lvert x_j - y_j \rvert$ | `"chebyshev"` or `Minkowski(math.inf)` |
| Minkowski | $(\sum_j \lvert x_j - y_j \rvert^p)^{1/p}$ | `Minkowski(p)` or `metric="minkowski", p=p` |
