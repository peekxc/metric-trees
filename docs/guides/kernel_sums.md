# Hierarchical Kernel Sums

Given a planar source set $X \subset \mathbb{R}^2$ ($X \cong \{0, \dots, n - 1\}$) with source values $w_x$, a target set $T \subset \mathbb{R}^2$ ($T \cong \{0, \dots, m - 1\}$), and a smooth pairwise kernel $K : \mathbb{R}^2 \times \mathbb{R}^2 \to \mathbb{R}^q$, the all-pairs kernel summation problem evaluates

$$
\Phi(t) = \sum_{x \in X} w_x \, K(t, x) \qquad \text{for every } t \in T.
$$

Direct summation requires $\Theta(m n)$ kernel evaluations. The [Barnes–Hut algorithm](https://en.wikipedia.org/wiki/Barnes%E2%80%93Hut_simulation)[^1] reduces this cost to $O((m + n) \log n)$ by organizing $X$ in a [QuadTree][metric_trees.quadtree.QuadTree], summarizing each spatial cell $u$ with a low-dimensional algebraic summary, and substituting a far-field approximation whenever a cell is well separated from the target $t$.

Kernel sums of this form unify repulsive layout gradients, [kernel density estimation](https://en.wikipedia.org/wiki/Kernel_density_estimation), radial basis interpolation, and two-dimensional Green's-function evaluations. The engine in `metric_trees` separates the quadtree traversal from both the cell summary and the kernel formula so built-in compiled kernels and arbitrary caller-defined expansions share one mathematical framework.

## Cell summaries and Taylor expansion

For any quadtree node $u$ enclosing a nonempty subset $X_u \subseteq X$ with positive total weight $W_u$, define its zeroth-, first-, and second-order central moments as

$$
W_u = \sum_{x \in X_u} w_x, \qquad
c_u = \frac{1}{W_u} \sum_{x \in X_u} w_x \, x, \qquad
M_u = \sum_{x \in X_u} w_x \, (x - c_u)(x - c_u)^\top.
$$

Here $c_u \in \mathbb{R}^2$ is the weighted centroid of $X_u$ and $M_u \in \mathbb{R}^{2 \times 2}$ is its symmetric second central moment matrix. Expanding $K(t, x)$ in the source argument around $c_u$ with displacement $\delta = x - c_u$ by [Taylor's theorem](https://en.wikipedia.org/wiki/Taylor%27s_theorem) yields

$$
K(t, x) = K(t, c_u) + \nabla_x K(t, c_u) \cdot \delta
  + \frac{1}{2} \delta^\top H_x K(t, c_u) \, \delta + O\!\left(\|\delta\|_2^3\right).
$$

Multiplying by $w_x$ and summing over $x \in X_u$, the linear term vanishes identically because $\sum_{x \in X_u} w_x (x - c_u) = 0$ by the definition of $c_u$. What remains is an exact hierarchy of truncated cell approximations:

$$
\sum_{x \in X_u} w_x \, K(t, x) \approx
\underbrace{W_u \, K(t, c_u)}_{\text{order } 0}
+ \underbrace{\frac{1}{2} \sum_{\alpha,\beta \in \{0, 1\}} M_{u,\alpha\beta} \, \frac{\partial^2 K(t, c_u)}{\partial x_\alpha \, \partial x_\beta}}_{\text{order } 2 \text{ correction}}.
$$

For a cell $u$ with square side length $s_u$, the opening criterion accepts this summary whenever

$$
\frac{s_u}{\|t - c_u\|_2} < \theta,
$$

where $\theta \ge 0$ is the opening angle. Setting $\theta = 0$ disables far-field acceptance and recovers exact $O(m n)$ direct summation; keeping $\theta$ fixed while raising the expansion order from `0` to `2` eliminates the leading $O(\theta^2)$ truncation error without changing the number of tree nodes visited.

## Associative merging

Both summary orders are accumulated bottom-up in $O(n)$ time because combining two disjoint child cells $A$ and $B$ requires only their stored summaries. Let $(W_A, c_A, M_A)$ and $(W_B, c_B, M_B)$ denote the summaries of disjoint subsets $X_A$ and $X_B$, and set $\Delta = c_A - c_B$. Then the combined summary $(W, c, M)$ for $X_A \cup X_B$ satisfies

$$
W = W_A + W_B, \qquad
c = \frac{W_A c_A + W_B c_B}{W}, \qquad
M = M_A + M_B + \frac{W_A W_B}{W} \, \Delta \Delta^\top.
$$

This identity is the bivariate form of the [parallel-axis theorem](https://en.wikipedia.org/wiki/Parallel_axis_theorem) (equivalently, the parallel covariance merge formula of Chan, Golub, and LeVeque[^2]). Because the merge operator is associative, the quadtree computes every internal cell's exact central moments in a single post-order pass without revisiting leaf points.

## Built-in kernels

Let $r = t - x \in \mathbb{R}^2$ denote the displacement from source $x$ to target $t$, with $\varepsilon \ge 0$ a regularization length and $h > 0$ a scale bandwidth. The compiled Rust engine ships five analytical kernels with exact closed-form order-0 and order-2 derivatives:

$$
\begin{aligned}
K_{\text{inv2}}(t, x) &= \frac{r}{\left(\|r\|_2^2 + \varepsilon^2\right)^{3/2}}, &
K_{\text{inv1}}(t, x) &= \frac{r}{\|r\|_2^2 + \varepsilon^2}, &
K_{\text{cauchy}}(t, x) &= \frac{r}{\left(1 + \|r\|_2^2 / h^2\right)^2}, \\[6pt]
K_{\text{gauss}}(t, x) &= \exp\!\left(-\frac{\|r\|_2^2}{2 h^2}\right), &
K_{\text{log}}(t, x) &= \frac{1}{2} \ln\!\left(\|r\|_2^2 + \varepsilon^2\right).
\end{aligned}
$$

Each kernel can be passed to [QuadTree.barnes_hut][metric_trees.quadtree.QuadTree.barnes_hut] either as a typed descriptor object or by its string identifier.

| Kernel | Formula ($r = t - x$) | Output | API |
|---|---|---|---|
| Inverse-square | $r / (\lVert r \rVert_2^2 + \varepsilon^2)^{3/2}$ | `(m, 2)` vector | [InverseSquare][metric_trees.quadtree.InverseSquare] |
| Inverse-distance | $r / (\lVert r \rVert_2^2 + \varepsilon^2)$ | `(m, 2)` vector | [InverseDistance][metric_trees.quadtree.InverseDistance] |
| Cauchy | $r / (1 + \lVert r \rVert_2^2 / h^2)^2$ | `(m, 2)` vector | [Cauchy][metric_trees.quadtree.Cauchy] |
| Gaussian | $\exp(-\lVert r \rVert_2^2 / (2 h^2))$ | `(m,)` scalar | [Gaussian][metric_trees.quadtree.Gaussian] |
| Logarithmic | $\tfrac{1}{2} \ln(\lVert r \rVert_2^2 + \varepsilon^2)$ | `(m,)` scalar | [Logarithmic][metric_trees.quadtree.Logarithmic] |

## Comparing expansion orders

Fixing a planar point set and opening angle $\theta = 0.5$ isolates the accuracy gain of adding the second-moment Hessian contraction (`order=2`) over the centroid-only approximation (`order=0`).

=== "Order 0 (centroid)"

    ```python exec="on" source="material-block" session="ks-cmp"
    import numpy as np
    from metric_trees import InverseSquare, QuadTree

    rng = np.random.default_rng(7)
    pts = rng.uniform(-6.0, 6.0, size=(160, 2))
    tree = QuadTree(pts, leaf_size=4)
    kernel = InverseSquare(eps=0.25)
    exact = tree.barnes_hut(kernel=kernel, theta=0.0).values
    ord0 = tree.barnes_hut(kernel=kernel, order=0, theta=0.5)
    err0 = np.linalg.norm(ord0.values - exact) / np.linalg.norm(exact)
    print(f"order=0 rel_l2={err0:.2e}, direct={ord0.direct_evals}, far={ord0.far_field_evals}")
    ```

=== "Order 2 (second moment)"

    ```python exec="on" source="material-block" session="ks-cmp"
    ord2 = tree.barnes_hut(kernel=kernel, order=2, theta=0.5)
    err2 = np.linalg.norm(ord2.values - exact) / np.linalg.norm(exact)
    print(f"order=2 rel_l2={err2:.2e}, direct={ord2.direct_evals}, far={ord2.far_field_evals}")
    ```

=== "Gaussian density"

    ```python exec="on" source="material-block" session="ks-cmp"
    from metric_trees import Gaussian

    g_ker = Gaussian(bandwidth=2.5)
    g_ref = tree.barnes_hut(kernel=g_ker, theta=0.0, exclude_self=False).values
    g_ord2 = tree.barnes_hut(kernel=g_ker, order=2, theta=0.4, exclude_self=False)
    g_err = np.linalg.norm(g_ord2.values - g_ref) / np.linalg.norm(g_ref)
    print(f"Gaussian order=2 rel_l2={g_err:.2e}, far={g_ord2.far_field_evals}")
    ```

## Custom user-defined expansions

Many applications require source payloads or expansions outside the five scalar-weight built-ins—for instance, vector-valued source coefficients, directional derivative kernels, higher-order polynomial moments, or custom tensor summaries. Any expansion whose summary space $\mathcal{S}$ satisfies an associative merge rule

$$
\text{merge} : \mathcal{S} \times \mathcal{S} \to \mathcal{S}, \qquad
\text{merge}(\text{merge}(A, B), C) = \text{merge}(A, \text{merge}(B, C))
$$

can be evaluated over a [QuadTree][metric_trees.quadtree.QuadTree] via [QuadTree.evaluate_kernel][metric_trees.quadtree.QuadTree.evaluate_kernel] by supplying five functions:

- `from_point(pos, value)` constructs the singleton summary $s \in \mathcal{S}$ for one point $x$ and its source value $v_x$.
- `merge(a, b)` combines two disjoint summaries in $O(1)$ time to accumulate every internal cell bottom-up.
- `center(summary)` returns the 2D expansion center $c_u \in \mathbb{R}^2$ tested against $s_u / \|t - c_u\|_2 < \theta$.
- `direct(target, src_pos, src_value)` evaluates the exact point-to-point kernel $K(t, x; v_x)$ for near-field leaves.
- `far_field(target, summary)` evaluates the cell approximation from $s \in \mathcal{S}$ when a cell passes the opening test.

As a concrete example, consider a directional kernel where each source carries a 2D vector coefficient $v_x \in \mathbb{R}^2$ instead of a scalar weight:

$$
\Phi(t) = \sum_{x \in X} \frac{\langle v_x, \, t - x \rangle}{\|t - x\|_2^2 + \varepsilon^2}.
$$

We summarize each cell $u$ by the tuple $(W_u, c_u, V_u)$ where $W_u = \sum_{x \in X_u} \|v_x\|_2$ weights the expansion center $c_u$ and $V_u = \sum_{x \in X_u} v_x$ is the net vector coefficient.

```python exec="on" source="material-block" session="ks-custom"
import numpy as np
from metric_trees import QuadTree

rng = np.random.default_rng(13)
pts = rng.uniform(-5.0, 5.0, size=(60, 2))
vecs = rng.normal(size=(60, 2))
qt = QuadTree(pts, leaf_size=4)
```

Next, define the singleton builder, associative merge, and expansion center for the tuple summary `(weight, centroid, net_vector)`.

```python exec="on" source="material-block" session="ks-custom"
def from_point(pos, vec):
    w = float(np.linalg.norm(vec)) + 1e-12
    return (w, np.asarray(pos, dtype=np.float64), np.asarray(vec, dtype=np.float64))


def merge(a, b):
    wa, ca, va = a
    wb, cb, vb = b
    w = wa + wb
    return (w, (wa * ca + wb * cb) / w, va + vb)


def center(summary):
    return summary[1]
```

Define the exact direct interaction and its far-field evaluation using the merged net vector $V_u$ placed at $c_u$.

```python exec="on" source="material-block" session="ks-custom"
def direct(target, src_pos, vec):
    r = target - src_pos
    return np.array([float(np.dot(vec, r)) / (float(np.dot(r, r)) + 0.5)])


def far_field(target, summary):
    return direct(target, summary[1], summary[2])
```

Finally, compare the $\theta = 0.4$ approximation against the exact $\theta = 0$ reference returned by [QuadTree.evaluate_kernel][metric_trees.quadtree.QuadTree.evaluate_kernel].

```python exec="on" source="material-block" session="ks-custom"
ref = qt.evaluate_kernel(
    from_point=from_point,
    merge=merge,
    center=center,
    direct=direct,
    far_field=far_field,
    values=vecs,
    theta=0.0,
)
approx = qt.evaluate_kernel(
    from_point=from_point,
    merge=merge,
    center=center,
    direct=direct,
    far_field=far_field,
    values=vecs,
    theta=0.4,
)
rel = np.linalg.norm(approx.values - ref.values) / np.linalg.norm(ref.values)
print(f"custom rel_l2={rel:.2e}, direct={approx.direct_evals}, far={approx.far_field_evals}")
```

In Rust (`metric_trees_core::dual_tree::barnes_hut`), the exact same protocol is expressed zero-overhead via the `CellSummary` and `KernelSum<S>` traits, so custom compiled expansions execute with identical cache locality to the five built-in kernels.

[^1]: Barnes, J., & Hut, P. (1986). *A hierarchical $O(N \log N)$ force-calculation algorithm*. Nature, 324(6096), 446–449.
[^2]: Chan, T. F., Golub, G. H., & LeVeque, R. J. (1979). *Updating formulae and a pairwise algorithm for computing sample variances*. Stanford University Technical Report STAN-CS-79-773.
