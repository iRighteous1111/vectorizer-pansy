"""Procedural flat-graphic structure dataset (corner heatmap + straight/curve edge map).

Strictly isolated from `bench` (`bench_golden_v1`) and `ml_vector_clean_v1`.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

ML_STRUCT_GENERATOR_ID = "ml_struct_hints_v1"
ML_STRUCT_SEED = 0x57B0_0004_7777

PALETTE = [
    (255, 255, 255),
    (248, 250, 252),
    (241, 245, 249),
    (15, 23, 42),
    (30, 41, 59),
    (239, 68, 68),
    (249, 115, 22),
    (234, 179, 8),
    (34, 197, 94),
    (20, 184, 166),
    (59, 130, 246),
    (99, 102, 241),
    (168, 85, 247),
    (236, 72, 153),
]


def _pick_colors(rng: np.random.Generator, count: int) -> list[tuple[int, int, int]]:
    colors: list[tuple[int, int, int]] = []
    while len(colors) < count:
        if rng.random() < 0.8:
            c = PALETTE[int(rng.integers(0, len(PALETTE)))]
        else:
            c = (int(rng.integers(10, 250)), int(rng.integers(10, 250)), int(rng.integers(10, 250)))
        if all(sum(abs(c[k] - o[k]) for k in range(3)) > 70 for o in colors):
            colors.append(c)
    return colors


def generate_struct_sample(rng: np.random.Generator, size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (rgb_uint8[H,W,3], corner_map[H,W], straight_map[H,W], edge_mask[H,W])."""
    hi = size * 2
    colors = _pick_colors(rng, 6)
    bg = colors[0]
    img = np.zeros((hi, hi, 3), dtype=np.uint8)
    img[:, :] = (bg[2], bg[1], bg[0])

    # Track visible straight boundaries, curved boundaries, and occlusion mask at 256x256
    straight_edge = np.zeros((hi, hi), dtype=np.uint8)
    curve_edge = np.zeros((hi, hi), dtype=np.uint8)
    corners_hi: list[tuple[float, float]] = []

    def clear_underneath(draw_fill_fn) -> None:
        nonlocal corners_hi
        occ = np.zeros((hi, hi), dtype=np.uint8)
        draw_fill_fn(occ, 255)
        straight_edge[occ > 128] = 0
        curve_edge[occ > 128] = 0
        kept = []
        for cx, cy in corners_hi:
            ix = int(np.clip(round(cx), 0, hi - 1))
            iy = int(np.clip(round(cy), 0, hi - 1))
            if occ[iy, ix] < 128:
                kept.append((cx, cy))
        corners_hi = kept

    n_shapes = int(rng.integers(3, 7))
    for i in range(n_shapes):
        col = colors[(i + 1) % len(colors)]
        bgr = (col[2], col[1], col[0])
        shape = int(rng.integers(0, 6))
        ew = 3  # 256px boundary thickness -> ~1.5px at 128px

        if shape == 0:  # Filled circle (curved boundary, 0 corners)
            cx = int(rng.integers(32, hi - 32))
            cy = int(rng.integers(32, hi - 32))
            r = int(rng.integers(18, hi // 2 - 14))
            clear_underneath(lambda m, v: cv2.circle(m, (cx, cy), r, v, -1, lineType=cv2.LINE_AA))
            cv2.circle(img, (cx, cy), r, bgr, -1, lineType=cv2.LINE_AA)
            cv2.circle(curve_edge, (cx, cy), r, 255, ew, lineType=cv2.LINE_AA)

        elif shape == 1:  # Sharp rectangle (straight boundaries, 4 sharp corners)
            x0 = int(rng.integers(16, hi - 72))
            y0 = int(rng.integers(16, hi - 72))
            x1 = min(hi - 12, x0 + int(rng.integers(38, 140)))
            y1 = min(hi - 12, y0 + int(rng.integers(38, 140)))
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int32)
            clear_underneath(lambda m, v: cv2.fillPoly(m, [pts], v, lineType=cv2.LINE_AA))
            cv2.fillPoly(img, [pts], bgr, lineType=cv2.LINE_AA)
            cv2.polylines(straight_edge, [pts], True, 255, ew, lineType=cv2.LINE_AA)
            corners_hi.extend([(float(p[0]), float(p[1])) for p in pts])

        elif shape == 2:  # Rounded rectangle (4 straight sides + 4 corner arcs, 0 sharp corners)
            x0 = int(rng.integers(16, hi - 80))
            y0 = int(rng.integers(16, hi - 80))
            x1 = min(hi - 12, x0 + int(rng.integers(54, 145)))
            y1 = min(hi - 12, y0 + int(rng.integers(54, 145)))
            r = max(10, min(int(rng.integers(12, 34)), (x1 - x0) // 3, (y1 - y0) // 3))

            def draw_rr(m: np.ndarray, v) -> None:
                cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), v, -1, lineType=cv2.LINE_AA)
                cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), v, -1, lineType=cv2.LINE_AA)
                for px, py in [(x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)]:
                    cv2.circle(m, (px, py), r, v, -1, lineType=cv2.LINE_AA)

            clear_underneath(draw_rr)
            draw_rr(img, bgr)
            cv2.line(straight_edge, (x0 + r, y0), (x1 - r, y0), 255, ew, lineType=cv2.LINE_AA)
            cv2.line(straight_edge, (x0 + r, y1), (x1 - r, y1), 255, ew, lineType=cv2.LINE_AA)
            cv2.line(straight_edge, (x0, y0 + r), (x0, y1 - r), 255, ew, lineType=cv2.LINE_AA)
            cv2.line(straight_edge, (x1, y0 + r), (x1, y1 - r), 255, ew, lineType=cv2.LINE_AA)
            cv2.ellipse(curve_edge, (x0 + r, y0 + r), (r, r), 0, 180, 270, 255, ew, lineType=cv2.LINE_AA)
            cv2.ellipse(curve_edge, (x1 - r, y0 + r), (r, r), 0, 270, 360, 255, ew, lineType=cv2.LINE_AA)
            cv2.ellipse(curve_edge, (x0 + r, y1 - r), (r, r), 0, 90, 180, 255, ew, lineType=cv2.LINE_AA)
            cv2.ellipse(curve_edge, (x1 - r, y1 - r), (r, r), 0, 0, 90, 255, ew, lineType=cv2.LINE_AA)

        elif shape == 3:  # Triangle / polygon / star (straight edges + sharp corners)
            n_pts = int(rng.integers(3, 9))
            cx = int(rng.integers(40, hi - 40))
            cy = int(rng.integers(40, hi - 40))
            base_r = float(rng.integers(24, hi // 2 - 14))
            ang0 = float(rng.uniform(0, 2 * math.pi))
            is_star = n_pts >= 6 and n_pts % 2 == 0 and rng.random() < 0.65
            pts_list = []
            for k in range(n_pts):
                a = ang0 + 2 * math.pi * k / n_pts
                rr = base_r * (0.46 if (is_star and k % 2 == 1) else 1.0)
                pts_list.append([int(round(cx + rr * math.cos(a))), int(round(cy + rr * math.sin(a)))])
            pts = np.array(pts_list, dtype=np.int32)
            clear_underneath(lambda m, v: cv2.fillPoly(m, [pts], v, lineType=cv2.LINE_AA))
            cv2.fillPoly(img, [pts], bgr, lineType=cv2.LINE_AA)
            cv2.polylines(straight_edge, [pts], True, 255, ew, lineType=cv2.LINE_AA)
            corners_hi.extend([(float(p[0]), float(p[1])) for p in pts_list])

        elif shape == 4:  # Rotated ellipse (curved edges, 0 sharp corners)
            cx = int(rng.integers(40, hi - 40))
            cy = int(rng.integers(40, hi - 40))
            ax = int(rng.integers(20, 74))
            ay = int(rng.integers(14, 58))
            ang = int(rng.integers(0, 180))
            clear_underneath(lambda m, v: cv2.ellipse(m, (cx, cy), (ax, ay), ang, 0, 360, v, -1, lineType=cv2.LINE_AA))
            cv2.ellipse(img, (cx, cy), (ax, ay), ang, 0, 360, bgr, -1, lineType=cv2.LINE_AA)
            cv2.ellipse(curve_edge, (cx, cy), (ax, ay), ang, 0, 360, 255, ew, lineType=cv2.LINE_AA)

        else:  # Crisp straight rotated bar / thick chevron stroke
            ang = float(rng.uniform(0, math.pi))
            cx = float(rng.integers(48, hi - 48))
            cy = float(rng.integers(48, hi - 48))
            half_l = float(rng.integers(26, 72))
            half_w = float(rng.integers(6, 15))
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny = -sa, ca
            pts_f = [
                (cx - half_l * ca - half_w * nx, cy - half_l * sa - half_w * ny),
                (cx + half_l * ca - half_w * nx, cy + half_l * sa - half_w * ny),
                (cx + half_l * ca + half_w * nx, cy + half_l * sa + half_w * ny),
                (cx - half_l * ca + half_w * nx, cy - half_l * sa + half_w * ny),
            ]
            pts = np.array([[int(round(px)), int(round(py))] for px, py in pts_f], dtype=np.int32)
            clear_underneath(lambda m, v: cv2.fillPoly(m, [pts], v, lineType=cv2.LINE_AA))
            cv2.fillPoly(img, [pts], bgr, lineType=cv2.LINE_AA)
            cv2.polylines(straight_edge, [pts], True, 255, ew, lineType=cv2.LINE_AA)
            corners_hi.extend([(float(p[0]), float(p[1])) for p in pts])

    # Downsample RGB & edge masks 256 -> 128
    rgb = cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    s_128 = cv2.resize(straight_edge.astype(np.float32) / 255.0, (size, size), interpolation=cv2.INTER_AREA)
    c_128 = cv2.resize(curve_edge.astype(np.float32) / 255.0, (size, size), interpolation=cv2.INTER_AREA)

    total_edge = s_128 + c_128
    edge_mask = (total_edge > 0.10).astype(np.float32)
    straight_map = np.where(total_edge > 1e-4, s_128 / (total_edge + 1e-6), 0.5).astype(np.float32)

    corner_map = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    sigma2 = 2.0 * (1.55 ** 2)
    for cx_hi, cy_hi in corners_hi:
        cx = cx_hi * 0.5
        cy = cy_hi * 0.5
        if 2.0 <= cx <= size - 3.0 and 2.0 <= cy <= size - 3.0:
            x0 = max(0, int(math.floor(cx - 5)))
            x1 = min(size, int(math.ceil(cx + 6)))
            y0 = max(0, int(math.floor(cy - 5)))
            y1 = min(size, int(math.ceil(cy + 6)))
            g = np.exp(-((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / sigma2)
            corner_map[y0:y1, x0:x1] = np.maximum(corner_map[y0:y1, x0:x1], g.astype(np.float32))

    # 25% light JPEG/resize perturbation so hints generalize robustly on compressed inputs too
    if rng.random() < 0.25:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        q = int(rng.integers(32, 76))
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return rgb, corner_map, straight_map, edge_mask


def build_struct_validation_set(
    n: int = 96, seed: int = ML_STRUCT_SEED + 777
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, cs, ss, ems = [], [], [], []
    for _ in range(n):
        rgb, cm, sm, em = generate_struct_sample(rng, 128)
        xs.append(np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0)
        cs.append(cm[None, ...])
        ss.append(sm[None, ...])
        ems.append(em[None, ...])
    return np.stack(xs), np.stack(cs), np.stack(ss), np.stack(ems)
