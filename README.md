# Lokal Vectorizer AI

Turns PNG, JPG and WEBP images into clean **SVG, PDF, EPS or DXF** vectors, or a sharp transparent **PNG**. Everything runs on your own PC: no account, no upload, no internet.

![The app: result on the right, its outlines and nodes on the left](docs/app.png)

## Download and run (Windows)

1. Open the [latest release](https://github.com/iRighteous1111/vectorizer-pansy/releases/latest) and download `vectorizer-pansy-windows-x64.zip`.
2. Extract it and double-click `Vectorizer.exe`. The app opens in your browser.
3. Drop an image or press `Ctrl+V`, then save it in the format you need.

If Windows says *"Windows protected your PC"*, click **More info**, then **Run anyway**. Close the console window to quit.

## What it is good at

| Image | Result |
| --- | --- |
| Logos, icons, lettering, flat illustrations | Exact shapes with few nodes, real circles and rectangles |
| Stickers, also WhatsApp ones | Clean rim, and the soft shadow stays a soft shadow under it |
| Pixel figures and block letters | Straight sides, even from small JPEGs |
| Transparent PNGs | Same quality; empty areas and see-through shadows stay as they are |
| Small, blurred or compressed pictures from chats and the web | Repaired first by a small network of our own (it runs offline on the processor), then drawn; very small print can still be lost |
| Cartoons and line art | Continuous outlines, thin lines as strokes |
| Photos | A posterised look with thousands of shapes |
| Gradients | Linear, round and elliptical ones stay real gradients, also where several meet; very free shading becomes steps of flat colour |

A larger, cleaner original always gives a better result.

## Editing

| Tab | What you can do |
| --- | --- |
| Result, Split, Inspect | Look at the drawing; compare its outlines and nodes with your original picture |
| Corners | Make a corner sharp or round, for one or for all |
| Shapes, Symmetry, Repeats | Switch recognised shapes, symmetry and repeated outlines on or off |
| Regions | Recolour or remove regions. `Shift` selects more, *Select same colour* takes all of one colour |

Keys: `1` to `8` switch tabs, `Ctrl+Z` undoes, `Ctrl+Y` redoes. Scroll to zoom, drag to move, double-click to fit.

## Command line

```bash
vectorizer-app vectorize logo.png -o logo.svg
vectorizer-app vectorize logo.png -o logo.dxf          # the format follows the file name
vectorizer-app vectorize logo.png -o logo.dxf --format dxf-cut   # shared edges once, for cutters
vectorizer-app batch ./images -o ./vectors --format eps
vectorizer-app serve --port 8080 --no-open
```

## Build from source

Needs [Rust](https://rustup.rs/).

```bash
git clone https://github.com/iRighteous1111/vectorizer-pansy.git
cd vectorizer-pansy
cargo run --release -p vectorizer-app     # or double-click start.bat on Windows
cargo test --workspace --release
cargo run --release -p bench -- run       # quality report in bench/out/report.html
```

## License

Dual-licensed under `MIT OR Apache-2.0` ([LICENSE](LICENSE)). Third-party licenses are listed in [LICENSES.md](LICENSES.md).
