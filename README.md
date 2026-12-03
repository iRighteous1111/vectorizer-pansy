# Lokal Vectorizer AI

Turn any PNG, JPG, or WEBP image into a crisp **SVG, PDF, or DXF** vector — completely offline on your PC.

## Download & Run (Windows)

No Rust, Python, or setup required.

1. Open the [**Latest Release**](https://github.com/iRighteous1111/vectorizer-pansy/releases/latest) page.
2. Download **`vectorizer-pansy-windows-x64.zip`** and extract it.
3. Double-click **`Vectorizer.exe`** — your browser will open automatically.
4. Drag & drop an image (or press `Ctrl+V`) and click **Download SVG / PDF / DXF**.

> **Windows SmartScreen:** If Windows says *"Windows protected your PC"*, click **More info** → **Run anyway**. Close the console window when you are done.

---

<details>
<summary>Build from Source (Developers)</summary>

Requires [Rust](https://rustup.rs/):

```bash
git clone https://github.com/iRighteous1111/vectorizer-pansy.git
cd vectorizer-pansy
```

Double-click [`start.bat`](start.bat) on Windows, or run:

```bash
cargo run --release -p vectorizer-app
```

CLI usage:

```bash
cargo run --release -p vectorizer-app -- vectorize input.png -o output.svg
cargo run --release -p vectorizer-app -- batch ./input_dir -o ./output_dir --format svg
```

</details>

## License

Dual-licensed under `MIT OR Apache-2.0` ([LICENSE](LICENSE)). Third-party licenses are listed in [LICENSES.md](LICENSES.md).
