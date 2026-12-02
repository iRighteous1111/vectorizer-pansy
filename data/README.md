# Benchmark Data (`data/`)

## Two-Tier Benchmark Policy
1. **Real Set (`data/real/`) — MERGE GATE:**
   - Open-licensed (CC0 / MIT / ISC) real-world icons, logos, flat illustrations, line-art, low-res JPEGs, and wordmarks (OFL fonts).
   - **No PR may be merged if scores regress on the Real Set.**
2. **Synthetic Golden Set (`data/synthetic/`) — FAST FEEDBACK:**
   - Generated deterministically by `bench generate-synthetic` using `config/bench.toml`.
   - Used for rapid iteration, structural primitive accuracy (`<circle>`, `<ellipse>`, `<rect rx>`), and color-space coverage verification.
   - Its generator (`bench_golden_v1`) and seed are isolated from `ml/` training generators.
