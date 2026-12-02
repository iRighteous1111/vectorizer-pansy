"""Procedural clean flat-graphic + degradation dataset generator.

Strictly isolated from `bench` (`bench_golden_v1` / 6840132920141414401)
using its own generator ID and seed namespace.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

ML_GENERATOR_ID = "ml_vector_clean_v1"
ML_TRAIN_SEED = 0xA1F3_0001_9999

# Curated crisp flat-design palette RGB tuples (high contrast & pastel mixes)
PALETTE = [
    (255, 255, 255),
    (248, 250, 252),
    (241, 245, 249),
    (226, 232, 240),
    (15, 23, 42),
    (30, 41, 59),
    (51, 65, 85),
    (239, 68, 68),
    (249, 115, 22),
    (245, 158, 11),
    (234, 179, 8),
    (34, 197, 94),
    (16, 185, 129),
    (20, 184, 166),
    (6, 182, 212),
    (59, 130, 246),
    (99, 102, 241),
    (139, 92, 246),
    (217, 70, 239),
    (236, 72, 153),
    (254, 226, 226),
    (254, 243, 199),
    (209, 250, 229),
    (219, 234, 254),
    (243, 232, 255),
]


def _pick_distinct_colors(rng: np.random.Generator, count: int) -> list[tuple[int, int, int]]:
    colors: list[tuple[int, int, int]] = []
    # Mix curated palette and clean saturated random colors
    pool = list(PALETTE)
    while len(colors) < count:
        if rng.random() < 0.78:
            idx = int(rng.integers(0, len(pool)))
            c = pool[idx]
        else:
            c = (
                int(rng.integers(10, 250)),
                int(rng.integers(10, 250)),
                int(rng.integers(10, 250)),
            )
        if all(sum(abs(c[k] - o[k]) for k in range(3)) > 65 for o in colors):
            colors.append(c)
    return colors


def _draw_rounded_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    r = max(1, min(radius, w // 2, h // 2))
    bgr = (color[2], color[1], color[0])
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), bgr, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), bgr, -1, lineType=cv2.LINE_AA)
        for cx, cy in [(x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)]:
            cv2.circle(img, (cx, cy), r, bgr, -1, lineType=cv2.LINE_AA)
    else:
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), bgr, thickness, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), bgr, thickness, cv2.LINE_AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - r), bgr, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y0 + r), (x1, y1 - r), bgr, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 0, 180, 270, bgr, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 0, 270, 360, bgr, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 0, 90, 180, bgr, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, bgr, thickness, cv2.LINE_AA)


def generate_clean_patch(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """Render a clean 128x128 RGB anti-aliased flat-graphic patch via 2x supersampling."""
    hi = size * 2
    colors = _pick_distinct_colors(rng, 6)
    bg = colors[0]
    canvas = np.zeros((hi, hi, 3), dtype=np.uint8)
    canvas[:, :, 0] = bg[2]
    canvas[:, :, 1] = bg[1]
    canvas[:, :, 2] = bg[0]

    # Optional two-tone split background (flat regions meeting cleanly)
    bg_mode = int(rng.integers(0, 5))
    if bg_mode == 1:
        split = int(rng.integers(hi // 4, 3 * hi // 4))
        c2 = colors[1]
        canvas[:, split:] = (c2[2], c2[1], c2[0])
    elif bg_mode == 2:
        split = int(rng.integers(hi // 4, 3 * hi // 4))
        c2 = colors[1]
        canvas[split:, :] = (c2[2], c2[1], c2[0])
    elif bg_mode == 3:
        c2 = colors[1]
        y0 = int(rng.integers(0, hi // 2))
        x1 = int(rng.integers(hi // 2, hi))
        pts = np.array([[0, y0], [hi, 0], [hi, hi], [x1, hi]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], (c2[2], c2[1], c2[0]), lineType=cv2.LINE_AA)

    n_shapes = int(rng.integers(3, 8))
    for i in range(n_shapes):
        col = colors[(i + 2) % len(colors)]
        bgr = (col[2], col[1], col[0])
        shape = int(rng.integers(0, 7))
        filled = bool(rng.random() < 0.72)
        thick = -1 if filled else int(rng.integers(3, 14))

        if shape == 0:  # Circle or ring
            cx = int(rng.integers(24, hi - 24))
            cy = int(rng.integers(24, hi - 24))
            r = int(rng.integers(14, hi // 2 - 8))
            cv2.circle(canvas, (cx, cy), r, bgr, thick, lineType=cv2.LINE_AA)
        elif shape == 1:  # Rounded rectangle / badge / pill
            x0 = int(rng.integers(12, hi - 70))
            y0 = int(rng.integers(12, hi - 70))
            x1 = min(hi - 8, x0 + int(rng.integers(36, 150)))
            y1 = min(hi - 8, y0 + int(rng.integers(36, 150)))
            rad = int(rng.integers(6, 40))
            _draw_rounded_rect(canvas, x0, y0, x1, y1, rad, col, thick)
        elif shape == 2:  # Polygon / star / triangle
            n_pts = int(rng.integers(3, 7))
            cx = int(rng.integers(36, hi - 36))
            cy = int(rng.integers(36, hi - 36))
            base_r = float(rng.integers(20, hi // 2 - 12))
            ang0 = float(rng.uniform(0, 2 * math.pi))
            pts = []
            for k in range(n_pts):
                a = ang0 + 2 * math.pi * k / n_pts
                rr = base_r * (0.45 if (n_pts >= 5 and k % 2 == 1 and rng.random() < 0.5) else 1.0)
                pts.append([int(cx + rr * math.cos(a)), int(cy + rr * math.sin(a))])
            arr = np.array(pts, dtype=np.int32)
            if filled:
                cv2.fillPoly(canvas, [arr], bgr, lineType=cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [arr], True, bgr, max(3, thick), lineType=cv2.LINE_AA)
        elif shape == 3:  # Thick line / diagonal bar / stroke
            p1 = (int(rng.integers(8, hi - 8)), int(rng.integers(8, hi - 8)))
            p2 = (int(rng.integers(8, hi - 8)), int(rng.integers(8, hi - 8)))
            t = int(rng.integers(4, 18))
            cv2.line(canvas, p1, p2, bgr, t, lineType=cv2.LINE_AA)
        elif shape == 4:  # Rotated ellipse / arc
            cx = int(rng.integers(32, hi - 32))
            cy = int(rng.integers(32, hi - 32))
            ax = int(rng.integers(16, 75))
            ay = int(rng.integers(12, 60))
            ang = int(rng.integers(0, 180))
            cv2.ellipse(canvas, (cx, cy), (ax, ay), ang, 0, 360, bgr, thick, lineType=cv2.LINE_AA)
        elif shape == 5:  # Concentric icon motif (circle + inner cutout)
            cx = int(rng.integers(40, hi - 40))
            cy = int(rng.integers(40, hi - 40))
            r1 = int(rng.integers(26, 74))
            r2 = int(max(8, r1 * rng.uniform(0.35, 0.65)))
            cv2.circle(canvas, (cx, cy), r1, bgr, -1, lineType=cv2.LINE_AA)
            inner_col = colors[0] if i % 2 == 0 else colors[(i + 3) % len(colors)]
            cv2.circle(canvas, (cx, cy), r2, (inner_col[2], inner_col[1], inner_col[0]), -1, lineType=cv2.LINE_AA)
        else:  # Crisp typographic-style glyph bars (horizontal/vertical capsules)
            gx = int(rng.integers(20, hi - 80))
            gy = int(rng.integers(20, hi - 80))
            bar_w = int(rng.integers(40, 110))
            bar_h = int(rng.integers(10, 22))
            cv2.rectangle(canvas, (gx, gy), (min(hi - 8, gx + bar_w), min(hi - 8, gy + bar_h)), bgr, -1, lineType=cv2.LINE_AA)
            cv2.rectangle(canvas, (gx, gy), (min(hi - 8, gx + bar_h), min(hi - 8, gy + bar_w)), bgr, -1, lineType=cv2.LINE_AA)

    small_bgr = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)


def degrade_patch(clean_rgb: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Apply realistic JPEG / resize-blur / ringing degradations. Returns (degraded_rgb, is_clean)."""
    h, w, _ = clean_rgb.shape
    mode = float(rng.random())

    if mode < 0.15:
        # Clean identity preservation sample
        return clean_rgb.copy(), True

    bgr = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)

    if mode < 0.60:
        # Direct JPEG compression artifacts (q=18..65)
        q = int(rng.integers(18, 66))
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                bgr = dec
        # Occasional second re-compression at slightly higher q
        if rng.random() < 0.25:
            q2 = int(rng.integers(32, 72))
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q2])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    bgr = dec
    else:
        # Downscale -> upscale blur -> optional Gaussian blur -> JPEG compression
        scale = float(rng.uniform(0.45, 0.78))
        sw = max(24, int(round(w * scale)))
        sh = max(24, int(round(h * scale)))
        down_interp = cv2.INTER_AREA if rng.random() < 0.6 else cv2.INTER_LINEAR
        up_interp = cv2.INTER_LINEAR if rng.random() < 0.65 else cv2.INTER_CUBIC
        tmp = cv2.resize(bgr, (sw, sh), interpolation=down_interp)
        bgr = cv2.resize(tmp, (w, h), interpolation=up_interp)
        if rng.random() < 0.45:
            sigma = float(rng.uniform(0.35, 0.85))
            bgr = cv2.GaussianBlur(bgr, (3, 3), sigmaX=sigma)
        q = int(rng.integers(20, 68))
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                bgr = dec

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), False


def build_validation_set(n: int = 128, seed: int = ML_TRAIN_SEED + 777) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic fixed validation pairs: (degraded_nchw, clean_nchw, is_clean_flags)."""
    rng = np.random.default_rng(seed)
    degs = []
    cleans = []
    flags = []
    for _ in range(n):
        clean = generate_clean_patch(rng, 128)
        deg, is_clean = degrade_patch(clean, rng)
        cleans.append(np.transpose(clean, (2, 0, 1)).astype(np.float32) / 255.0)
        degs.append(np.transpose(deg, (2, 0, 1)).astype(np.float32) / 255.0)
        flags.append(is_clean)
    return np.stack(degs, axis=0), np.stack(cleans, axis=0), np.array(flags, dtype=bool)
