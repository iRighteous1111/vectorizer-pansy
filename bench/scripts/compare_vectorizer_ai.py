"""Side-by-side comparison of our vectorizer against vectorizer.ai.

For every input image this script
  1. vectorizes it with our engine (target/release/vectorizer-app.exe),
  2. gets vectorizer.ai's SVG for the same image, either
       - from a file you downloaded yourself next to the image: <name>.vai.svg, or
       - from the vectorizer.ai API when VECTORIZER_AI_ID / VECTORIZER_AI_SECRET are set
         (results are cached, so each image is only sent once),
  3. rasterizes both SVGs at the original size and scores them against the original,
  4. writes an HTML report showing *where* we lose: a heat map of the tiles in which our
     error is higher than vectorizer.ai's, plus per-image numbers.

Use it as the tuning loop: run it on a folder of hard images, open the report, fix the
worst tiles, run it again. The summary table makes regressions visible at a glance.

Usage:
  python bench/scripts/compare_vectorizer_ai.py IMAGES_DIR [--out compare_out]
         [--mode test|preview|production] [--app PATH] [--extra "--colors 24"]

API notes: the API needs your own API id + secret (vectorizer.ai account). `--mode test` is
free but its output may be watermarked, which hurts its score; `production` uses credits.
Uploading an image sends it to vectorizer.ai, so only use images you are fine sharing.
"""

import argparse
import base64
import html
import io
import json
import os
import re
import shlex
import subprocess
import sys
import time

import numpy as np
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXTS = (".png", ".jpg", ".jpeg", ".webp")
API_URL = "https://api.vectorizer.ai/api/v1/vectorize"


def find_exe(name):
    for sub in ("target-dev", "target"):
        p = os.path.join(REPO, sub, "release", name + (".exe" if os.name == "nt" else ""))
        if os.path.exists(p):
            return p
    sys.exit(f"{name} not found - build first: cargo build --release -p vectorizer-app -p bench")


def fetch_vai(img_path, out_svg, mode):
    api_id = os.environ.get("VECTORIZER_AI_ID")
    secret = os.environ.get("VECTORIZER_AI_SECRET")
    if not api_id or not secret:
        return False
    import requests

    with open(img_path, "rb") as f:
        r = requests.post(
            API_URL,
            files={"image": f},
            data={"mode": mode},
            auth=(api_id, secret),
            timeout=180,
        )
    if r.status_code != 200:
        print(f"  vectorizer.ai error {r.status_code}: {r.text[:200]}")
        return False
    with open(out_svg, "wb") as f:
        f.write(r.content)
    return True


def rasterize(bench, svg, size_wh, tmp_png):
    w, h = size_wh
    s = max(w, h)
    subprocess.run([bench, "rasterize-svg", svg, tmp_png, "--size", str(s)], check=True, capture_output=True)
    im = Image.open(tmp_png).convert("RGB")
    if im.size != (s, s):
        im = im.resize((s, s), Image.LANCZOS)
    ox, oy = (s - w) // 2, (s - h) // 2
    return im.crop((ox, oy, ox + w, oy + h))


def svg_stats(svg):
    txt = open(svg, encoding="utf-8", errors="ignore").read()
    return {
        "paths": len(re.findall(r"<path\b", txt)) + len(re.findall(r"<(circle|ellipse|rect|polygon)\b", txt)),
        "colors": len(set(re.findall(r'fill="(#[0-9a-fA-F]{3,6})"', txt))),
        "kb": round(len(txt) / 1024, 1),
    }


def to_data_uri(im, fmt="PNG"):
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def tile_errors(err, tile):
    h, w = err.shape
    th, tw = (h + tile - 1) // tile, (w + tile - 1) // tile
    out = np.zeros((th, tw))
    for ty in range(th):
        for tx in range(tw):
            out[ty, tx] = err[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile].mean()
    return out


def loss_map(src, err_ours, err_vai, tile=16):
    """Red where we are worse than vectorizer.ai, green where we are better."""
    to, tv = tile_errors(err_ours, tile), tile_errors(err_vai, tile)
    d = to - tv
    h, w = err_ours.shape
    over = np.zeros((h, w, 3), np.float32)
    for ty in range(d.shape[0]):
        for tx in range(d.shape[1]):
            v = d[ty, tx]
            if abs(v) < 2:
                continue
            a = min(abs(v) / 20.0, 1.0) * 0.6
            col = (255, 40, 40) if v > 0 else (40, 200, 80)
            over[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile, :] = np.array(col) * a
    base = np.asarray(src.convert("L").convert("RGB"), np.float32) * 0.55
    img = base + over
    worst = sorted(
        ((d[ty, tx], tx * tile, ty * tile) for ty in range(d.shape[0]) for tx in range(d.shape[1])),
        reverse=True,
    )[:5]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("--out", default=os.path.join(REPO, "compare_out"))
    ap.add_argument("--mode", default="test", choices=["test", "test_preview", "preview", "production"])
    ap.add_argument("--app", default=None)
    ap.add_argument("--extra", default="", help="extra args for our vectorize command")
    args = ap.parse_args()

    app = args.app or find_exe("vectorizer-app")
    bench = find_exe("bench")
    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "_tmp.png")

    files = sorted(
        f for f in os.listdir(args.images) if f.lower().endswith(EXTS) and not f.endswith(".vai.png")
    )
    rows = []
    for f in files:
        name = os.path.splitext(f)[0]
        img_path = os.path.join(args.images, f)
        print(f"[{name}]")
        src = Image.open(img_path).convert("RGB")

        ours_svg = os.path.join(args.out, name + ".ours.svg")
        t0 = time.time()
        r = subprocess.run([app, "vectorize", img_path, "-o", ours_svg] + shlex.split(args.extra),
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("  our engine failed:", r.stderr[-300:])
            continue
        ours_t = time.time() - t0

        vai_svg = os.path.join(args.images, name + ".vai.svg")
        if not os.path.exists(vai_svg):
            vai_svg = os.path.join(args.out, name + ".vai.svg")
            if not os.path.exists(vai_svg) and not fetch_vai(img_path, vai_svg, args.mode):
                vai_svg = None

        ours_im = rasterize(bench, ours_svg, src.size, tmp)
        a = np.asarray(src, np.float32)
        err_o = np.abs(np.asarray(ours_im, np.float32) - a).mean(2)
        row = {"name": name, "ours_mae": float(err_o.mean()), "ours": svg_stats(ours_svg), "ours_s": ours_t}
        cells = [to_data_uri(src), to_data_uri(ours_im)]
        if vai_svg:
            vai_im = rasterize(bench, vai_svg, src.size, tmp)
            err_v = np.abs(np.asarray(vai_im, np.float32) - a).mean(2)
            row.update({"vai_mae": float(err_v.mean()), "vai": svg_stats(vai_svg)})
            lm, worst = loss_map(src, err_o, err_v)
            row["worst"] = [(round(v, 1), x, y) for v, x, y in worst]
            cells += [to_data_uri(vai_im), to_data_uri(lm)]
        row["cells"] = cells
        rows.append(row)
        msg = f"  ours MAE {row['ours_mae']:.2f} ({row['ours']['paths']} shapes)"
        if "vai_mae" in row:
            msg += f" | vectorizer.ai MAE {row['vai_mae']:.2f} ({row['vai']['paths']} shapes)"
        print(msg)

    if os.path.exists(tmp):
        os.remove(tmp)
    json.dump([{k: v for k, v in r.items() if k != "cells"} for r in rows],
              open(os.path.join(args.out, "summary.json"), "w"), indent=2)

    h = ["<!doctype html><meta charset=utf-8><title>Vectorizer comparison</title>",
         "<style>body{font:14px system-ui;margin:16px;background:#111;color:#eee}"
         "table{border-collapse:collapse}td,th{padding:4px 8px;border-bottom:1px solid #333}"
         "img{max-width:100%;image-rendering:pixelated;background:#fff}"
         ".g{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}.bad{color:#f66}.ok{color:#6d6}</style>",
         "<h1>Ours vs vectorizer.ai</h1><p>MAE = mean absolute RGB error against the original "
         "(lower is better). Loss map: <span class=bad>red</span> tiles are where we are worse, "
         "<span class=ok>green</span> where we are better.</p><table><tr><th>image</th><th>ours MAE</th>"
         "<th>vai MAE</th><th>ours shapes / colors / KB</th><th>vai shapes / colors / KB</th></tr>"]
    for r in rows:
        v = r.get("vai_mae")
        cls = "" if v is None else ("bad" if r["ours_mae"] > v * 1.05 else "ok")
        vs = r.get("vai", {})
        h.append(f"<tr><td><a href='#{html.escape(r['name'])}'>{html.escape(r['name'])}</a></td>"
                 f"<td class={cls}>{r['ours_mae']:.2f}</td><td>{'' if v is None else f'{v:.2f}'}</td>"
                 f"<td>{r['ours']['paths']} / {r['ours']['colors']} / {r['ours']['kb']}</td>"
                 f"<td>{vs.get('paths', '')} / {vs.get('colors', '')} / {vs.get('kb', '')}</td></tr>")
    h.append("</table>")
    for r in rows:
        labels = ["original", "ours", "vectorizer.ai", "loss map"][: len(r["cells"])]
        h.append(f"<h2 id='{html.escape(r['name'])}'>{html.escape(r['name'])}</h2>")
        if r.get("worst"):
            h.append("<p>Worst tiles (x, y): " + ", ".join(f"({x},{y}) +{v}" for v, x, y in r["worst"]) + "</p>")
        h.append("<div class=g>" + "".join(
            f"<figure><figcaption>{l}</figcaption><img src='{c}'></figure>" for l, c in zip(labels, r["cells"])
        ) + "</div>")
    report = os.path.join(args.out, "report.html")
    open(report, "w", encoding="utf-8").write("\n".join(h))
    print("report:", report)


if __name__ == "__main__":
    main()
