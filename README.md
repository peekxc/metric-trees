# metric_trees

Various spatial indexing trees for metric spaces backed by a Rust core.

## Workspace Layout

- `crates/metric_trees-core` — standalone Rust crate (zero Python/FFI dependencies).
- `crates/metric_trees-py` — PyO3 (`abi3-py312`) + `rust-numpy` extension exposing `metric_trees._core`.
- `src/metric_trees` — typed Python API (`py.typed` and `_core.pyi`).
- `tests` — Python unit and invariant test suite.
- `docs` — Zensical documentation site with KaTeX math and executable examples.

## Development

```sh
just setup
just develop
just check
just docs
```
