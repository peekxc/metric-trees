# spatial-trees

Spatial, metric, and ordered indexing trees backed by a pure-Rust core.

## Workspace Layout

- `crates/spatial_trees-core` — standalone pure-Rust crate (zero Python/FFI dependencies, `wasm32`-clean).
- `crates/spatial_trees-py` — PyO3 (`abi3-py312`) + `rust-numpy` extension exposing `spatial_trees._core`.
- `crates/spatial_trees-wasm` — `wasm-bindgen` WebAssembly bindings powering the interactive browser playground.
- `src/spatial_trees` — typed Python API (`py.typed` and `_core.pyi`).
- `tests` — Python unit and invariant test suite.
- `benchmarks` — Python and ecosystem benchmark scripts.
- `docs` — Zensical documentation site with KaTeX math, executable figures, and live WASM playground.

## Development

```sh
just setup
just develop
just check
just docs
```
