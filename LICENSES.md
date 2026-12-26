# License Ledger (`LICENSES.md`)

> **Policy:** No GPL-licensed code or weights may enter the main repository. Every Rust crate, Python dependency, font, model weight, and benchmark dataset source must be recorded below with its SPDX license before use.

## Rust Crates (Workspace)

| Crate | Version | License (SPDX) | Purpose |
| --- | --- | --- | --- |
| `resvg` (incl. `usvg`, `tiny-skia`) | `>= 0.45` | `MIT OR Apache-2.0` | SVG parsing and rasterization for the benchmark, synthetic data generation, PNG export and checking a drawing against its picture |
| `vtracer` | `1.0.x` | `MIT OR Apache-2.0` | Faz 1 baseline engine (stacked & cutout/mosaic) and photo fallback |
| `png2svg-core` (`vardirhq/open-vectorizer`) | `0.1.0` (git `main`) | `MIT` | Faz 1 baseline engine with sub-pixel coverage and primitive output |
| `tiny_http` | `0.12.x` | `MIT OR Apache-2.0` | Local Web UI HTTP server (`app`) |
| `base64` | `0.22.x` | `MIT OR Apache-2.0` | Image payload decoding for `/api/vectorize` |
| `image` | `0.25` | `MIT OR Apache-2.0` | PNG / JPEG / WebP loading and encoding |
| `serde` | `1.x` | `MIT OR Apache-2.0` | Serialization/deserialization for IR, manifests, and configs |
| `serde_json` | `1.x` | `MIT OR Apache-2.0` | JSON IR, API payloads, and benchmark result serialization |
| `toml` | `0.8` | `MIT OR Apache-2.0` | Externalized configuration parsing (`config/bench.toml`) |
| `clap` | `4.x` | `MIT OR Apache-2.0` | CLI argument parsing |
| `thiserror` | `2.x` | `MIT OR Apache-2.0` | Structured library error types |
| `anyhow` | `1.x` | `MIT OR Apache-2.0` | CLI/benchmark error handling |

## Benchmark Real-Image Sources (`data/real/`)

| Source | License (SPDX) | Repository / URL | Notes |
| --- | --- | --- | --- |
| Lucide Icons | `ISC` | https://github.com/lucide-icons/lucide | Line-art / stroke-oriented icons |
| Heroicons (Solid) | `MIT` | https://github.com/tailwindlabs/heroicons | Solid monochrome UI icons |
| Microsoft Fluent UI Emoji (Flat) | `MIT` | https://github.com/microsoft/fluentui-emoji | Multi-color flat vector illustrations & low-res JPEG derivations |

## Fonts (Typography Benchmarks & Synthetic Training)

| Font Family | License (SPDX) | Source | Notes |
| --- | --- | --- | --- |
| *(Reserved for OFL fonts)* | `OFL-1.1` | Google Fonts / Open Font Library | Only SIL Open Font License (`OFL-1.1`) fonts permitted |

## Embedded & ML Models (`models/` & `ml/`)

| Component | License (SPDX) | Phase | Notes |
| --- | --- | --- | --- |
| `VectorCleanNet` (`models/vector_clean_v1.onnx`, `models/vector_clean_v1.vcw`) | `MIT OR Apache-2.0` | Faz 3 | Self-trained compact flat-graphic restoration model trained exclusively on procedural synthetic pairs |
| `StructureHintNet` (`models/structure_hint_v1.onnx`, `models/structure_hint_v1.vcw`) | `MIT OR Apache-2.0` | Faz 4 | Self-trained corner & straight-vs-curve structural hint predictor trained on isolated procedural shapes |
| Reading network (`models/reader_v1.bin`) | `MIT OR Apache-2.0` | 1.3 | Self-trained by `ml/reader`, only on drawings of the public domain |
| Openclipart drawings ([`nyuuzyou/openclipart`](https://huggingface.co/datasets/nyuuzyou/openclipart)) | `CC0-1.0` | 1.3 | Training data of the reading network; not in the repository |
| `zstandard`, `resvg-py` | `BSD-3-Clause` / `MIT` | 1.3 | Offline sample generation in `ml/reader`, not linked into the program |
| `PyTorch`, `numpy`, `pillow`, `opencv-python-headless`, `onnx`, `onnxruntime` | `BSD-3-Clause` / `MIT` / `Apache-2.0` / `HPND` | Faz 3 | Offline training & ONNX export toolchain (`ml/.venv/`, not linked into Rust binary) |
| `realesr-animevideov3` (Real-ESRGAN) | `BSD-3-Clause` | Faz 3 | Optional external animation upscaler reference (no GPL) |
