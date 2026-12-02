#!/usr/bin/env python3
"""Fetches an open-licensed (MIT / ISC) starter set of real-world SVGs and
rasterizes them via the Rust `bench rasterize-svg` subcommand into `data/real/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "real"
SVG_CACHE_DIR = REAL_DIR / "svg_src"

ASSETS = [
    # Lucide Icons (ISC) -> line_art
    ("lucide_star", "line_art", "ISC", "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/star.svg"),
    ("lucide_heart", "line_art", "ISC", "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/heart.svg"),
    ("lucide_shield", "line_art", "ISC", "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/shield.svg"),
    ("lucide_compass", "line_art", "ISC", "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/compass.svg"),
    ("lucide_camera", "line_art", "ISC", "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/camera.svg"),
    ("lucide_layers", "line_art", "ISC", "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/layers.svg"),
    # Heroicons Solid (MIT) -> icon
    ("hero_academic_cap", "icon", "MIT", "https://raw.githubusercontent.com/tailwindlabs/heroicons/master/optimized/24/solid/academic-cap.svg"),
    ("hero_bell", "icon", "MIT", "https://raw.githubusercontent.com/tailwindlabs/heroicons/master/optimized/24/solid/bell.svg"),
    ("hero_bolt", "icon", "MIT", "https://raw.githubusercontent.com/tailwindlabs/heroicons/master/optimized/24/solid/bolt.svg"),
    ("hero_globe_alt", "icon", "MIT", "https://raw.githubusercontent.com/tailwindlabs/heroicons/master/optimized/24/solid/globe-alt.svg"),
    ("hero_puzzle_piece", "icon", "MIT", "https://raw.githubusercontent.com/tailwindlabs/heroicons/master/optimized/24/solid/puzzle-piece.svg"),
    ("hero_sparkles", "icon", "MIT", "https://raw.githubusercontent.com/tailwindlabs/heroicons/master/optimized/24/solid/sparkles.svg"),
    # Microsoft Fluent UI Emoji Flat (MIT) -> flat_illustration
    ("fluent_rocket", "flat_illustration", "MIT", "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/Rocket/Flat/rocket_flat.svg"),
    ("fluent_rainbow", "flat_illustration", "MIT", "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/Rainbow/Flat/rainbow_flat.svg"),
    ("fluent_gem_stone", "flat_illustration", "MIT", "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/Gem%20stone/Flat/gem_stone_flat.svg"),
    ("fluent_palette", "flat_illustration", "MIT", "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/Artist%20palette/Flat/artist_palette_flat.svg"),
    ("fluent_trophy", "flat_illustration", "MIT", "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/Trophy/Flat/trophy_flat.svg"),
    ("fluent_fire", "flat_illustration", "MIT", "https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/Fire/Flat/fire_flat.svg"),
]

LOW_RES_JPEG_SOURCES = [
    "hero_bolt",
    "hero_globe_alt",
    "fluent_rocket",
    "fluent_trophy",
]


def find_bench_cmd() -> list[str]:
    release_bin = ROOT / "target" / "release" / "bench.exe"
    debug_bin = ROOT / "target" / "debug" / "bench.exe"
    if release_bin.exists():
        return [str(release_bin)]
    if debug_bin.exists():
        return [str(debug_bin)]
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo.exe")
    return [cargo, "run", "--release", "-p", "bench", "--"]


def download_svg(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "LokalVectorizerBench/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        dest.write_bytes(data)
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"[warn] failed to fetch {url}: {exc}", file=sys.stderr)
        return False


def main() -> int:
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    SVG_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    bench_cmd = find_bench_cmd()
    manifest_cases: list[dict[str, str]] = []
    downloaded: dict[str, tuple[Path, str, str]] = {}

    for item_id, category, lic, url in ASSETS:
        svg_path = SVG_CACHE_DIR / f"{item_id}.svg"
        if not svg_path.exists():
            ok = download_svg(url, svg_path)
            if not ok:
                continue
        png_rel = f"{item_id}.png"
        png_path = REAL_DIR / png_rel
        cmd = bench_cmd + [
            "rasterize-svg",
            str(svg_path),
            str(png_path),
            "--size",
            "256",
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[warn] rasterize failed for {item_id}: {res.stderr}", file=sys.stderr)
            continue

        manifest_cases.append(
            {
                "id": item_id,
                "category": category,
                "path": png_rel,
                "source_url": url,
                "license": lic,
            }
        )
        downloaded[item_id] = (svg_path, url, lic)

    # Derive 4 low-res JPEG real test cases (128x128, quality=35)
    for src_id in LOW_RES_JPEG_SOURCES:
        if src_id not in downloaded:
            continue
        svg_path, url, lic = downloaded[src_id]
        jpg_id = f"{src_id}_lowres_q35"
        jpg_rel = f"{jpg_id}.jpg"
        jpg_path = REAL_DIR / jpg_rel
        cmd = bench_cmd + [
            "rasterize-svg",
            str(svg_path),
            str(jpg_path),
            "--size",
            "128",
            "--jpeg-quality",
            "35",
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[warn] jpeg rasterize failed for {jpg_id}: {res.stderr}", file=sys.stderr)
            continue

        manifest_cases.append(
            {
                "id": jpg_id,
                "category": "lowres_jpeg",
                "path": jpg_rel,
                "source_url": url,
                "license": lic,
            }
        )

    manifest_path = REAL_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"cases": manifest_cases}, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(manifest_cases)} real benchmark images in {REAL_DIR}")
    if len(manifest_cases) < 15:
        print(f"ERROR: expected >= 15 real benchmark images, got {len(manifest_cases)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
