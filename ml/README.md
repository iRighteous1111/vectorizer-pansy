# ML Pipeline (`ml/`)

PyTorch training and ONNX export pipeline for Faz 3 (AI Preprocessing) and Faz 4 (AI Structural Prediction).

## Strict Data-Leakage Rule
- The synthetic data generator and random seeds used for training in `ml/` **MUST remain strictly separate** from `bench`'s golden synthetic benchmark (`bench_golden_v1`, seed in `config/bench.toml`).
- Typography training samples must only use `OFL-1.1` licensed fonts recorded in `LICENSES.md`.
- All models must target `< 100 MB` ONNX artifacts runnable on CPU with optional CUDA/DirectML acceleration via `ort` in Rust.
