use crate::fit::{FittedEdge, FittedSegment};
use crate::graph::{GraphEdge, OUTSIDE_LABEL};
use crate::palette::{composite_on_white, pixel_rgba, Palette};
use crate::segment::TRANSPARENT_LABEL;
use ir::{Point, Primitive, RasterImage, Rgba8};

#[inline]
fn signed_dist_primitive(prim: &Primitive, px: f64, py: f64) -> Option<f64> {
    match *prim {
        Primitive::Circle { cx, cy, r } => Some((px - cx).hypot(py - cy) - r),
        Primitive::Ellipse {
            cx,
            cy,
            rx,
            ry,
            rotation_deg,
        } => {
            let th = rotation_deg.to_radians();
            let ct = th.cos();
            let st = th.sin();
            let dx = px - cx;
            let dy = py - cy;
            let u = dx * ct + dy * st;
            let v = -dx * st + dy * ct;
            let q = (u / rx).hypot(v / ry);
            Some((q - 1.0) * rx.min(ry))
        }
        Primitive::Rect {
            x,
            y,
            width,
            height,
            rx,
            ry,
        } => {
            let r = rx.max(ry);
            let cx = x + 0.5 * width;
            let cy = y + 0.5 * height;
            let hw = 0.5 * width;
            let hh = 0.5 * height;
            let qx = (px - cx).abs() - (hw - r);
            let qy = (py - cy).abs() - (hh - r);
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            Some((ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r)
        }
        _ => None,
    }
}

fn primitive_bounds(prim: &Primitive) -> Option<(f64, f64, f64, f64)> {
    match *prim {
        Primitive::Circle { cx, cy, r } => Some((cx - r, cy - r, cx + r, cy + r)),
        Primitive::Ellipse {
            cx, cy, rx, ry, ..
        } => {
            let mr = rx.max(ry);
            Some((cx - mr, cy - mr, cx + mr, cy + mr))
        }
        Primitive::Rect {
            x,
            y,
            width,
            height,
            ..
        } => Some((x, y, x + width, y + height)),
        _ => None,
    }
}

/// Evaluates local 4x4 supersampled sRGB coverage error inside the primitive's expanded bounding box.
pub fn score_primitive_srgb(
    img: &RasterImage,
    prim: &Primitive,
    fg: Rgba8,
    bg: Rgba8,
) -> f64 {
    let (x0, y0, x1, y1) = match primitive_bounds(prim) {
        Some(b) => b,
        None => return f64::MAX,
    };
    let ix0 = (x0.floor() as isize - 2).max(0) as usize;
    let iy0 = (y0.floor() as isize - 2).max(0) as usize;
    let ix1 = (x1.ceil() as isize + 2).min(img.width as isize - 1).max(0) as usize;
    let iy1 = (y1.ceil() as isize + 2).min(img.height as isize - 1).max(0) as usize;

    let mut total_err = 0.0;
    let mut count = 0usize;

    for py in iy0..=iy1 {
        for px in ix0..=ix1 {
            let cx = px as f64 + 0.5;
            let cy = py as f64 + 0.5;
            let sd_center = match signed_dist_primitive(prim, cx, cy) {
                Some(v) => v,
                None => return f64::MAX,
            };

            let cov = if sd_center <= -1.0 {
                1.0
            } else if sd_center >= 1.0 {
                0.0
            } else {
                // 4x4 sub-pixel supersampling on boundary band
                let mut inside = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                        if signed_dist_primitive(prim, x, y).unwrap_or(1.0) <= 0.0 {
                            inside += 1;
                        }
                    }
                }
                inside as f64 / 16.0
            };

            let pred_r = fg.r as f64 * cov + bg.r as f64 * (1.0 - cov);
            let pred_g = fg.g as f64 * cov + bg.g as f64 * (1.0 - cov);
            let pred_b = fg.b as f64 * cov + bg.b as f64 * (1.0 - cov);
            let obs = composite_on_white(pixel_rgba(img, px, py));

            let err = (obs.r as f64 - pred_r).abs()
                + (obs.g as f64 - pred_g).abs()
                + (obs.b as f64 - pred_b).abs();
            total_err += err;
            count += 1;
        }
    }

    if count == 0 {
        f64::MAX
    } else {
        total_err / (count as f64 * 3.0)
    }
}

/// Rust-native coordinate-descent refinement against local sRGB raster coverage.
pub fn refine_primitive(
    img: &RasterImage,
    prim: Primitive,
    fg: Rgba8,
    bg: Rgba8,
) -> Primitive {
    let mut best = prim;
    let mut best_score = score_primitive_srgb(img, &best, fg, bg);

    for step in [0.25, 0.08, 0.025] {
        match best {
            Primitive::Circle {
                mut cx,
                mut cy,
                mut r,
            } => {
                for _ in 0..2 {
                    for d in [-step, step] {
                        let cand = Primitive::Circle { cx: cx + d, cy, r };
                        let s = score_primitive_srgb(img, &cand, fg, bg);
                        if s + 1e-6 < best_score {
                            best_score = s;
                            cx += d;
                        }
                        let cand = Primitive::Circle { cx, cy: cy + d, r };
                        let s = score_primitive_srgb(img, &cand, fg, bg);
                        if s + 1e-6 < best_score {
                            best_score = s;
                            cy += d;
                        }
                        if r + d >= 1.5 {
                            let cand = Primitive::Circle { cx, cy, r: r + d };
                            let s = score_primitive_srgb(img, &cand, fg, bg);
                            if s + 1e-6 < best_score {
                                best_score = s;
                                r += d;
                            }
                        }
                    }
                }
                best = Primitive::Circle { cx, cy, r };
            }
            Primitive::Ellipse {
                mut cx,
                mut cy,
                mut rx,
                mut ry,
                mut rotation_deg,
            } => {
                for d in [-step, step] {
                    let c1 = Primitive::Ellipse {
                        cx: cx + d,
                        cy,
                        rx,
                        ry,
                        rotation_deg,
                    };
                    let s1 = score_primitive_srgb(img, &c1, fg, bg);
                    if s1 + 1e-6 < best_score {
                        best_score = s1;
                        cx += d;
                    }
                    let c2 = Primitive::Ellipse {
                        cx,
                        cy: cy + d,
                        rx,
                        ry,
                        rotation_deg,
                    };
                    let s2 = score_primitive_srgb(img, &c2, fg, bg);
                    if s2 + 1e-6 < best_score {
                        best_score = s2;
                        cy += d;
                    }
                    if rx + d >= 1.5 {
                        let c3 = Primitive::Ellipse {
                            cx,
                            cy,
                            rx: rx + d,
                            ry,
                            rotation_deg,
                        };
                        let s3 = score_primitive_srgb(img, &c3, fg, bg);
                        if s3 + 1e-6 < best_score {
                            best_score = s3;
                            rx += d;
                        }
                    }
                    if ry + d >= 1.5 {
                        let c4 = Primitive::Ellipse {
                            cx,
                            cy,
                            rx,
                            ry: ry + d,
                            rotation_deg,
                        };
                        let s4 = score_primitive_srgb(img, &c4, fg, bg);
                        if s4 + 1e-6 < best_score {
                            best_score = s4;
                            ry += d;
                        }
                    }
                }
                for da in [-step * 2.0, step * 2.0] {
                    let c5 = Primitive::Ellipse {
                        cx,
                        cy,
                        rx,
                        ry,
                        rotation_deg: rotation_deg + da,
                    };
                    let s5 = score_primitive_srgb(img, &c5, fg, bg);
                    if s5 + 1e-6 < best_score {
                        best_score = s5;
                        rotation_deg += da;
                    }
                }
                best = Primitive::Ellipse {
                    cx,
                    cy,
                    rx,
                    ry,
                    rotation_deg,
                };
            }
            Primitive::Rect {
                mut x,
                mut y,
                mut width,
                mut height,
                mut rx,
                mut ry,
            } => {
                let is_rounded = rx > 1e-6 || ry > 1e-6;
                for d in [-step, step] {
                    let c1 = Primitive::Rect {
                        x: x + d,
                        y,
                        width,
                        height,
                        rx,
                        ry,
                    };
                    let s1 = score_primitive_srgb(img, &c1, fg, bg);
                    if s1 + 1e-6 < best_score {
                        best_score = s1;
                        x += d;
                    }
                    let c2 = Primitive::Rect {
                        x,
                        y: y + d,
                        width,
                        height,
                        rx,
                        ry,
                    };
                    let s2 = score_primitive_srgb(img, &c2, fg, bg);
                    if s2 + 1e-6 < best_score {
                        best_score = s2;
                        y += d;
                    }
                    if width + d >= 2.0 {
                        let c3 = Primitive::Rect {
                            x,
                            y,
                            width: width + d,
                            height,
                            rx,
                            ry,
                        };
                        let s3 = score_primitive_srgb(img, &c3, fg, bg);
                        if s3 + 1e-6 < best_score {
                            best_score = s3;
                            width += d;
                        }
                    }
                    if height + d >= 2.0 {
                        let c4 = Primitive::Rect {
                            x,
                            y,
                            width,
                            height: height + d,
                            rx,
                            ry,
                        };
                        let s4 = score_primitive_srgb(img, &c4, fg, bg);
                        if s4 + 1e-6 < best_score {
                            best_score = s4;
                            height += d;
                        }
                    }
                    if is_rounded && rx + d >= 1.0 && rx + d <= width.min(height) * 0.49 {
                        let c5 = Primitive::Rect {
                            x,
                            y,
                            width,
                            height,
                            rx: rx + d,
                            ry: rx + d,
                        };
                        let s5 = score_primitive_srgb(img, &c5, fg, bg);
                        if s5 + 1e-6 < best_score {
                            best_score = s5;
                            rx += d;
                            ry = rx;
                        }
                    }
                }
                best = Primitive::Rect {
                    x,
                    y,
                    width,
                    height,
                    rx,
                    ry,
                };
            }
            _ => break,
        }
    }

    best
}

#[inline]
fn eval_cubic_pt(p0: Point, p1: Point, p2: Point, p3: Point, t: f64) -> Point {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    let a = mt2 * mt;
    let b = 3.0 * mt2 * t;
    let c = 3.0 * mt * t2;
    let d = t2 * t;
    Point::new(
        p0.x * a + p1.x * b + p2.x * c + p3.x * d,
        p0.y * a + p1.y * b + p2.y * c + p3.y * d,
    )
}

#[inline]
fn resolve_label_rgb(label: u16, palette: &Palette) -> Option<Rgba8> {
    if label == OUTSIDE_LABEL {
        None
    } else if label == TRANSPARENT_LABEL {
        Some(Rgba8::rgb(255, 255, 255))
    } else {
        palette.colors.get(label as usize).copied()
    }
}

/// Evaluate local sub-pixel linear-sRGB coverage error for a single cubic `p0 -> c1 -> c2 -> to`
/// against the given boundary pixel band (`left_rgb` sits on the left normal `(T.y, -T.x)`).
fn score_cubic_band(
    img: &RasterImage,
    p0: Point,
    c1: Point,
    c2: Point,
    to: Point,
    left_rgb: Rgba8,
    right_rgb: Rgba8,
    band_pixels: &[(usize, usize)],
) -> f64 {
    if band_pixels.is_empty() {
        return 0.0;
    }

    const N_CHORDS: usize = 8;
    let mut poly = [Point::new(0.0, 0.0); N_CHORDS + 1];
    poly[0] = p0;
    for k in 1..N_CHORDS {
        poly[k] = eval_cubic_pt(p0, c1, c2, to, k as f64 / N_CHORDS as f64);
    }
    poly[N_CHORDS] = to;

    let mut total_err = 0.0;
    for &(px, py) in band_pixels {
        let obs = composite_on_white(pixel_rgba(img, px, py));

        let signed_dist_at = |qx: f64, qy: f64| -> f64 {
            let mut best_d2 = f64::MAX;
            let mut best_sd = 0.0;
            for k in 0..N_CHORDS {
                let a = poly[k];
                let b = poly[k + 1];
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let len2 = dx * dx + dy * dy;
                if len2 <= 1e-12 {
                    continue;
                }
                let t = (((qx - a.x) * dx + (qy - a.y) * dy) / len2).clamp(0.0, 1.0);
                let proj_x = a.x + t * dx;
                let proj_y = a.y + t * dy;
                let vx = qx - proj_x;
                let vy = qy - proj_y;
                let d2 = vx * vx + vy * vy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    let inv_l = 1.0 / len2.sqrt();
                    // Left-side unit normal for tangent (dx, dy) in screen coords (x right, y down) is (dy, -dx).
                    best_sd = (vx * dy - vy * dx) * inv_l;
                }
            }
            best_sd
        };

        let sd_center = signed_dist_at(px as f64 + 0.5, py as f64 + 0.5);
        let cov = if sd_center >= 0.9 {
            1.0
        } else if sd_center <= -0.9 {
            0.0
        } else {
            let mut inside = 0usize;
            for sy in 0..3 {
                let y = py as f64 + (sy as f64 + 0.5) / 3.0;
                for sx in 0..3 {
                    let x = px as f64 + (sx as f64 + 0.5) / 3.0;
                    if signed_dist_at(x, y) >= 0.0 {
                        inside += 1;
                    }
                }
            }
            inside as f64 / 9.0
        };

        let pred_r = left_rgb.r as f64 * cov + right_rgb.r as f64 * (1.0 - cov);
        let pred_g = left_rgb.g as f64 * cov + right_rgb.g as f64 * (1.0 - cov);
        let pred_b = left_rgb.b as f64 * cov + right_rgb.b as f64 * (1.0 - cov);
        total_err += (obs.r as f64 - pred_r).abs()
            + (obs.g as f64 - pred_g).abs()
            + (obs.b as f64 - pred_b).abs();
    }

    total_err / (band_pixels.len() as f64 * 3.0)
}

#[inline]
fn unit_dir(a: Point, b: Point) -> Point {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let l = dx.hypot(dy);
    if l <= 1e-12 {
        Point::new(1.0, 0.0)
    } else {
        Point::new(dx / l, dy / l)
    }
}

#[inline]
fn seg_end_tangents(p0: Point, seg: FittedSegment) -> (Point, Point) {
    match seg {
        FittedSegment::Line { to } => {
            let t = unit_dir(p0, to);
            (t, t)
        }
        FittedSegment::Cubic { c1, c2, to } => {
            let t_in = if (c1.x - p0.x).hypot(c1.y - p0.y) > 1e-6 {
                unit_dir(p0, c1)
            } else {
                unit_dir(p0, to)
            };
            let t_out = if (to.x - c2.x).hypot(to.y - c2.y) > 1e-6 {
                unit_dir(c2, to)
            } else {
                unit_dir(p0, to)
            };
            (t_in, t_out)
        }
    }
}

/// Optimize cubic Bézier control handles (`c1`, `c2`) along canonical graph edges directly
/// against the local sRGB coverage field, preserving G1 tangency at smooth joins and keeping
/// junction endpoints locked (zero seams).
pub fn optimize_fitted_edges(
    img: &RasterImage,
    edges: &[GraphEdge],
    fitted: &mut [FittedEdge],
    palette: &Palette,
    is_pixel_mode: bool,
) {
    if is_pixel_mode {
        return;
    }
    let w = img.width as isize;
    let h = img.height as isize;

    for (edge, fe) in edges.iter().zip(fitted.iter_mut()) {
        if edge.touches_border || fe.segments.is_empty() {
            continue;
        }
        let (Some(left_rgb), Some(right_rgb)) = (
            resolve_label_rgb(edge.left_label, palette),
            resolve_label_rgb(edge.right_label, palette),
        ) else {
            continue;
        };
        let cdiff = left_rgb.r.abs_diff(right_rgb.r)
            .max(left_rgb.g.abs_diff(right_rgb.g))
            .max(left_rgb.b.abs_diff(right_rgb.b));
        if cdiff < 12 {
            continue;
        }

        let seg_count = fe.segments.len();
        let mut tangents = Vec::with_capacity(seg_count);
        let mut p_scan = fe.start;
        for &s in &fe.segments {
            tangents.push(seg_end_tangents(p_scan, s));
            p_scan = match s {
                FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
            };
        }

        let mut cur = fe.start;
        for si in 0..seg_count {
            let seg = fe.segments[si];
            if let FittedSegment::Cubic { c1, c2, to } = seg {
                let chord = (to.x - cur.x).hypot(to.y - cur.y);
                if chord < 3.0 {
                    cur = to;
                    continue;
                }

                let start_g1 = if si > 0 {
                    let t_prev = tangents[si - 1].1;
                    let t_cur = tangents[si].0;
                    t_prev.x * t_cur.x + t_prev.y * t_cur.y > 0.94
                } else if edge.is_closed && seg_count > 1 {
                    let t_prev = tangents[seg_count - 1].1;
                    let t_cur = tangents[0].0;
                    t_prev.x * t_cur.x + t_prev.y * t_cur.y > 0.94
                } else {
                    false
                };

                let end_g1 = if si + 1 < seg_count {
                    let t_cur = tangents[si].1;
                    let t_next = tangents[si + 1].0;
                    t_cur.x * t_next.x + t_cur.y * t_next.y > 0.94
                } else if edge.is_closed && seg_count > 1 {
                    let t_cur = tangents[seg_count - 1].1;
                    let t_next = tangents[0].0;
                    t_cur.x * t_next.x + t_cur.y * t_next.y > 0.94
                } else {
                    false
                };

                let mut band_pixels: Vec<(usize, usize)> = Vec::new();
                for k in 0..=10 {
                    let pt = eval_cubic_pt(cur, c1, c2, to, k as f64 / 10.0);
                    let cx = pt.x.floor() as isize;
                    let cy = pt.y.floor() as isize;
                    for dy in -1..=1 {
                        let py = cy + dy;
                        if py < 0 || py >= h {
                            continue;
                        }
                        for dx in -1..=1 {
                            let px = cx + dx;
                            if px >= 0 && px < w {
                                let pair = (px as usize, py as usize);
                                if !band_pixels.contains(&pair) {
                                    band_pixels.push(pair);
                                }
                            }
                        }
                    }
                }
                if band_pixels.len() < 4 {
                    cur = to;
                    continue;
                }

                let orig_c1 = c1;
                let orig_c2 = c2;
                let t_start = unit_dir(cur, c1);
                let t_end = unit_dir(c2, to);
                let mut len1 = (c1.x - cur.x).hypot(c1.y - cur.y);
                let mut len2 = (to.x - c2.x).hypot(to.y - c2.y);
                let min_h = 0.1 * chord;
                let max_h = 1.2 * chord;

                let mut cur_c1 = c1;
                let mut cur_c2 = c2;
                let mut best = score_cubic_band(
                    img,
                    cur,
                    cur_c1,
                    cur_c2,
                    to,
                    left_rgb,
                    right_rgb,
                    &band_pixels,
                );

                for &step in &[0.25f64, 0.10f64] {
                    // Optimize c1 (along fixed tangent if G1 smooth, else free X/Y)
                    if start_g1 {
                        for &ds in &[-step, step] {
                            let cand_len = (len1 + ds).clamp(min_h, max_h);
                            let cand_c1 = Point::new(cur.x + t_start.x * cand_len, cur.y + t_start.y * cand_len);
                            if (cand_c1.x - orig_c1.x).hypot(cand_c1.y - orig_c1.y) > 1.25 {
                                continue;
                            }
                            let s = score_cubic_band(img, cur, cand_c1, cur_c2, to, left_rgb, right_rgb, &band_pixels);
                            if s + 1e-4 < best {
                                best = s;
                                len1 = cand_len;
                                cur_c1 = cand_c1;
                            }
                        }
                    } else {
                        for axis in 0..2 {
                            for &sign in &[-step, step] {
                                let mut cand_c1 = cur_c1;
                                if axis == 0 {
                                    cand_c1.x += sign;
                                } else {
                                    cand_c1.y += sign;
                                }
                                if (cand_c1.x - orig_c1.x).hypot(cand_c1.y - orig_c1.y) > 1.25 {
                                    continue;
                                }
                                let s = score_cubic_band(img, cur, cand_c1, cur_c2, to, left_rgb, right_rgb, &band_pixels);
                                if s + 1e-4 < best {
                                    best = s;
                                    cur_c1 = cand_c1;
                                }
                            }
                        }
                    }

                    // Optimize c2 (along fixed tangent if G1 smooth, else free X/Y)
                    if end_g1 {
                        for &ds in &[-step, step] {
                            let cand_len = (len2 + ds).clamp(min_h, max_h);
                            let cand_c2 = Point::new(to.x - t_end.x * cand_len, to.y - t_end.y * cand_len);
                            if (cand_c2.x - orig_c2.x).hypot(cand_c2.y - orig_c2.y) > 1.25 {
                                continue;
                            }
                            let s = score_cubic_band(img, cur, cur_c1, cand_c2, to, left_rgb, right_rgb, &band_pixels);
                            if s + 1e-4 < best {
                                best = s;
                                len2 = cand_len;
                                cur_c2 = cand_c2;
                            }
                        }
                    } else {
                        for axis in 0..2 {
                            for &sign in &[-step, step] {
                                let mut cand_c2 = cur_c2;
                                if axis == 0 {
                                    cand_c2.x += sign;
                                } else {
                                    cand_c2.y += sign;
                                }
                                if (cand_c2.x - orig_c2.x).hypot(cand_c2.y - orig_c2.y) > 1.25 {
                                    continue;
                                }
                                let s = score_cubic_band(img, cur, cur_c1, cand_c2, to, left_rgb, right_rgb, &band_pixels);
                                if s + 1e-4 < best {
                                    best = s;
                                    cur_c2 = cand_c2;
                                }
                            }
                        }
                    }
                }

                fe.segments[si] = FittedSegment::Cubic {
                    c1: cur_c1,
                    c2: cur_c2,
                    to,
                };
            }
            cur = match fe.segments[si] {
                FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
            };
        }
    }
}
