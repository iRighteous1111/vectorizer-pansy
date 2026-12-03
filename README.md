# Lokal Vectorizer AI

Local raster-to-SVG/PDF/DXF vectorizer built in Rust with a shared-edge Vector Graph engine, Faz 3/4 local AI cleanup & structure hints, native geometric primitives (`<circle>`, `<ellipse>`, `<rect>`, `<polygon>`), and a minimalist local Web UI.

## Quick Start

**Prerequisites:** [Rust](https://rustup.rs/) (`cargo` & `rustc`).

### 1. Clone and enter the repository
```bash
git clone https://github.com/iRighteous1111/vectorizer-pansy.git
cd vectorizer-pansy
```

### 2. Launch the Local Web UI
Double-click [`start.bat`](start.bat) on Windows, or run:
```bash
cargo run --release -p vectorizer-app
```
This starts the local server at `http://127.0.0.1:3000` and opens your default browser automatically. Drop a PNG/JPG/WEBP image (or press `Ctrl+V`) to vectorize, inspect nodes, and download SVG, PDF, or DXF.

*(Use `cargo run --release -p vectorizer-app -- serve --port 3000 --no-open` to skip opening the browser.)*

### 3. Convert files via CLI
```bash
cargo run --release -p vectorizer-app -- vectorize input.png -o output.svg
cargo run --release -p vectorizer-app -- vectorize input.png -o output.pdf
cargo run --release -p vectorizer-app -- batch ./input_dir -o ./output_dir --format svg
```

---

## Engines

- `vector_graph_ai` *(default)*: Runs Faz 3 AI cleanup (`VectorCleanNet` + automatic clean-input bypass gate) and Faz 4 `StructureHintNet` corner/straightness guidance, followed by the shared-edge Vector Graph engine, sub-pixel edge coverage optimization, native primitive detection, and cubic Bézier fairing.
- `vector_graph`: Raw Vector Graph engine without AI preprocessing.
- `open_vectorizer`: MIT sub-pixel coverage baseline.
- `vtracer_stacked` / `vtracer_cutout`: VTracer 1.0 baselines (also used as fallback for photographic inputs).

## Benchmarks & Tests

```bash
cargo test --workspace
cargo run --release -p bench -- generate-synthetic
cargo run --release -p bench -- run
```

The HTML benchmark report is written to `bench/out/report.html`.

## License

Dual-licensed under `MIT OR Apache-2.0` ([LICENSE](LICENSE)). All crate and dataset licenses are tracked in [LICENSES.md](LICENSES.md).
