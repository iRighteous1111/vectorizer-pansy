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

fn collect_segment_band(
    p0: Point,
    seg: FittedSegment,
    w: isize,
    h: isize,
    out: &mut Vec<(usize, usize)>,
) {
    let to = match seg {
        FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
    };
    for k in 0..=10 {
        let t = k as f64 / 10.0;
        let pt = match seg {
            FittedSegment::Line { .. } => {
                Point::new(p0.x + (to.x - p0.x) * t, p0.y + (to.y - p0.y) * t)
            }
            FittedSegment::Cubic { c1, c2, .. } => eval_cubic_pt(p0, c1, c2, to, t),
        };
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
                    if !out.contains(&pair) {
                        out.push(pair);
                    }
                }
            }
        }
    }
}

/// Evaluate local 4x4 supersampled linear-sRGB coverage error for a Line or Cubic segment
/// against the given boundary pixel band (`left_rgb` sits on the left normal `(T.y, -T.x)`).
fn score_segment_band(
    img: &RasterImage,
    p0: Point,
    seg: FittedSegment,
    left_rgb: Rgba8,
    right_rgb: Rgba8,
    band_pixels: &[(usize, usize)],
) -> f64 {
    if band_pixels.is_empty() {
        return 0.0;
    }

    let mut poly = [Point::new(0.0, 0.0); 9];
    let n_chords = match seg {
        FittedSegment::Line { to } => {
            poly[0] = p0;
            poly[1] = to;
            1usize
        }
        FittedSegment::Cubic { c1, c2, to } => {
            poly[0] = p0;
            for k in 1..8 {
                poly[k] = eval_cubic_pt(p0, c1, c2, to, k as f64 / 8.0);
            }
            poly[8] = to;
            8usize
        }
    };

    let mut total_err = 0.0;
    for &(px, py) in band_pixels {
        let obs = composite_on_white(pixel_rgba(img, px, py));

        let signed_dist_at = |qx: f64, qy: f64| -> f64 {
            let mut best_d2 = f64::MAX;
            let mut best_sd = 0.0;
            for k in 0..n_chords {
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
                    best_sd = (vx * dy - vy * dx) * inv_l;
                }
            }
            best_sd
        };

        let sd_center = signed_dist_at(px as f64 + 0.5, py as f64 + 0.5);
        let cov = if sd_center >= 0.85 {
            1.0
        } else if sd_center <= -0.85 {
            0.0
        } else {
            let mut inside = 0usize;
            for sy in 0..4 {
                let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                for sx in 0..4 {
                    let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                    if signed_dist_at(x, y) >= 0.0 {
                        inside += 1;
                    }
                }
            }
            inside as f64 / 16.0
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
fn seg_to(seg: FittedSegment) -> Point {
    match seg {
        FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
    }
}

#[inline]
fn shift_seg_start_end(seg: FittedSegment, ds: Point, de: Point) -> FittedSegment {
    match seg {
        FittedSegment::Line { to } => FittedSegment::Line {
            to: Point::new(to.x + de.x, to.y + de.y),
        },
        FittedSegment::Cubic { c1, c2, to } => FittedSegment::Cubic {
            c1: Point::new(c1.x + ds.x * 0.5, c1.y + ds.y * 0.5),
            c2: Point::new(c2.x + de.x * 0.5, c2.y + de.y * 0.5),
            to: Point::new(to.x + de.x, to.y + de.y),
        },
    }
}

#[inline]
fn rotate_around(pt: Point, pivot: Point, angle_rad: f64) -> Point {
    let (s, c) = angle_rad.sin_cos();
    let dx = pt.x - pivot.x;
    let dy = pt.y - pivot.y;
    Point::new(pivot.x + dx * c - dy * s, pivot.y + dx * s + dy * c)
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

/// Optimize join vertices (sharp corners + interior curve knots) and cubic Bézier control handles
/// along canonical graph edges directly against the local 4x4 sRGB coverage field, preserving G1
/// tangency at smooth joins and keeping open-edge junction endpoints locked (zero seams).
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

        // Stage A: Joint vertex & sharp-corner apex coordinate descent (4 passes)
        if seg_count >= 2 {
            let join_limit = if edge.is_closed { seg_count } else { seg_count - 1 };
            for j in 0..join_limit {
                let si_prev = j;
                let si_next = (j + 1) % seg_count;
                let is_wrap = si_next == 0;

                let mut seg_starts = Vec::with_capacity(seg_count);
                let mut cur_s = fe.start;
                for &s in &fe.segments {
                    seg_starts.push(cur_s);
                    cur_s = seg_to(s);
                }

                let p_prev = seg_starts[si_prev];
                let orig_v = seg_to(fe.segments[si_prev]);
                let p_next_end = seg_to(fe.segments[si_next]);
                let (t_prev_out, t_next_in) = (
                    seg_end_tangents(p_prev, fe.segments[si_prev]).1,
                    seg_end_tangents(orig_v, fe.segments[si_next]).0,
                );
                let is_smooth = t_prev_out.x * t_next_in.x + t_prev_out.y * t_next_in.y > 0.94;
                let max_v_disp = if is_smooth { 0.85 } else { 2.4 };

                let mut band_a = Vec::new();
                let mut band_b = Vec::new();
                collect_segment_band(p_prev, fe.segments[si_prev], w, h, &mut band_a);
                collect_segment_band(orig_v, fe.segments[si_next], w, h, &mut band_b);
                let vx_i = orig_v.x.floor() as isize;
                let vy_i = orig_v.y.floor() as isize;
                for dy in -2..=2 {
                    let py = vy_i + dy;
                    if py < 0 || py >= h {
                        continue;
                    }
                    for dx in -2..=2 {
                        let px = vx_i + dx;
                        if px >= 0 && px < w {
                            let pair = (px as usize, py as usize);
                            if !band_a.contains(&pair) {
                                band_a.push(pair);
                            }
                            if !band_b.contains(&pair) {
                                band_b.push(pair);
                            }
                        }
                    }
                }
                band_a.retain(|&(px, py)| (px as f64 + 0.5 - orig_v.x).hypot(py as f64 + 0.5 - orig_v.y) <= 8.0);
                band_b.retain(|&(px, py)| (px as f64 + 0.5 - orig_v.x).hypot(py as f64 + 0.5 - orig_v.y) <= 8.0);
                if band_a.is_empty() && band_b.is_empty() {
                    continue;
                }

                let wa = band_a.len().max(1) as f64;
                let wb = band_b.len().max(1) as f64;
                let eval_pair = |sp: FittedSegment, sn: FittedSegment, v: Point| -> f64 {
                    let ea = score_segment_band(img, p_prev, sp, left_rgb, right_rgb, &band_a);
                    let eb = score_segment_band(img, v, sn, left_rgb, right_rgb, &band_b);
                    (ea * wa + eb * wb) / (wa + wb)
                };

                let mut cur_sp = fe.segments[si_prev];
                let mut cur_sn = fe.segments[si_next];
                let mut cur_v = orig_v;
                let mut best = eval_pair(cur_sp, cur_sn, cur_v);

                let zero = Point::new(0.0, 0.0);
                for &step in &[0.50f64, 0.25f64, 0.12f64, 0.05f64] {
                    for axis in 0..2 {
                        for &sign in &[-step, step] {
                            let d = if axis == 0 {
                                Point::new(sign, 0.0)
                            } else {
                                Point::new(0.0, sign)
                            };
                            let cand_v = Point::new(cur_v.x + d.x, cur_v.y + d.y);
                            if (cand_v.x - orig_v.x).hypot(cand_v.y - orig_v.y) > max_v_disp {
                                continue;
                            }
                            if (cand_v.x - p_prev.x).hypot(cand_v.y - p_prev.y) < 1.5
                                || (p_next_end.x - cand_v.x).hypot(p_next_end.y - cand_v.y) < 1.5
                            {
                                continue;
                            }
                            let cand_sp = shift_seg_start_end(cur_sp, zero, d);
                            let cand_sn = shift_seg_start_end(cur_sn, d, zero);
                            let s = eval_pair(cand_sp, cand_sn, cand_v);
                            if s + 1e-4 < best {
                                best = s;
                                cur_v = cand_v;
                                cur_sp = cand_sp;
                                cur_sn = cand_sn;
                            }
                        }
                    }
                }

                fe.segments[si_prev] = cur_sp;
                fe.segments[si_next] = cur_sn;
                if is_wrap {
                    fe.start = cur_v;
                }
            }
        }

        // Stage B: G1-preserving handle & joint-tangent refinement (4 passes)
        let mut tangents = Vec::with_capacity(seg_count);
        let mut p_scan = fe.start;
        for &s in &fe.segments {
            tangents.push(seg_end_tangents(p_scan, s));
            p_scan = seg_to(s);
        }

        let mut cur = fe.start;
        for si in 0..seg_count {
            let seg = fe.segments[si];
            if let FittedSegment::Cubic { c1, c2, to } = seg {
                let chord = (to.x - cur.x).hypot(to.y - cur.y);
                if chord < 2.5 {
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

                let mut band_pixels = Vec::new();
                collect_segment_band(cur, seg, w, h, &mut band_pixels);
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
                let mut best = score_segment_band(
                    img,
                    cur,
                    FittedSegment::Cubic {
                        c1: cur_c1,
                        c2: cur_c2,
                        to,
                    },
                    left_rgb,
                    right_rgb,
                    &band_pixels,
                );

                for &step in &[0.45f64, 0.22f64, 0.10f64, 0.04f64] {
                    if start_g1 {
                        for &ds in &[-step, step] {
                            let cand_len = (len1 + ds).clamp(min_h, max_h);
                            let cand_c1 = Point::new(cur.x + t_start.x * cand_len, cur.y + t_start.y * cand_len);
                            if (cand_c1.x - orig_c1.x).hypot(cand_c1.y - orig_c1.y) > 1.5 {
                                continue;
                            }
                            let s = score_segment_band(
                                img,
                                cur,
                                FittedSegment::Cubic { c1: cand_c1, c2: cur_c2, to },
                                left_rgb,
                                right_rgb,
                                &band_pixels,
                            );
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
                                if (cand_c1.x - orig_c1.x).hypot(cand_c1.y - orig_c1.y) > 1.5 {
                                    continue;
                                }
                                let s = score_segment_band(
                                    img,
                                    cur,
                                    FittedSegment::Cubic { c1: cand_c1, c2: cur_c2, to },
                                    left_rgb,
                                    right_rgb,
                                    &band_pixels,
                                );
                                if s + 1e-4 < best {
                                    best = s;
                                    cur_c1 = cand_c1;
                                }
                            }
                        }
                    }

                    if end_g1 {
                        for &ds in &[-step, step] {
                            let cand_len = (len2 + ds).clamp(min_h, max_h);
                            let cand_c2 = Point::new(to.x - t_end.x * cand_len, to.y - t_end.y * cand_len);
                            if (cand_c2.x - orig_c2.x).hypot(cand_c2.y - orig_c2.y) > 1.5 {
                                continue;
                            }
                            let s = score_segment_band(
                                img,
                                cur,
                                FittedSegment::Cubic { c1: cur_c1, c2: cand_c2, to },
                                left_rgb,
                                right_rgb,
                                &band_pixels,
                            );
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
                                if (cand_c2.x - orig_c2.x).hypot(cand_c2.y - orig_c2.y) > 1.5 {
                                    continue;
                                }
                                let s = score_segment_band(
                                    img,
                                    cur,
                                    FittedSegment::Cubic { c1: cur_c1, c2: cand_c2, to },
                                    left_rgb,
                                    right_rgb,
                                    &band_pixels,
                                );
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
            cur = seg_to(fe.segments[si]);
        }

        // Joint tangent rotation pass at G1-smooth Cubic-Cubic joins
        if seg_count >= 2 {
            let join_limit = if edge.is_closed { seg_count } else { seg_count - 1 };
            let mut seg_starts = Vec::with_capacity(seg_count);
            let mut cs = fe.start;
            for &s in &fe.segments {
                seg_starts.push(cs);
                cs = seg_to(s);
            }
            for j in 0..join_limit {
                let si_a = j;
                let si_b = (j + 1) % seg_count;
                let (
                    FittedSegment::Cubic { c1: ca1, c2: ca2, to: pivot },
                    FittedSegment::Cubic { c1: cb1, c2: cb2, to: end_b },
                ) = (fe.segments[si_a], fe.segments[si_b])
                else {
                    continue;
                };
                let p_a0 = seg_starts[si_a];
                let ta = unit_dir(ca2, pivot);
                let tb = unit_dir(pivot, cb1);
                if ta.x * tb.x + ta.y * tb.y <= 0.94 {
                    continue;
                }

                let mut band_a = Vec::new();
                let mut band_b = Vec::new();
                collect_segment_band(p_a0, fe.segments[si_a], w, h, &mut band_a);
                collect_segment_band(pivot, fe.segments[si_b], w, h, &mut band_b);
                let wa = band_a.len().max(1) as f64;
                let wb = band_b.len().max(1) as f64;

                let mut cur_a2 = ca2;
                let mut cur_b1 = cb1;
                let eval_rot = |a2: Point, b1: Point| -> f64 {
                    let ea = score_segment_band(
                        img,
                        p_a0,
                        FittedSegment::Cubic { c1: ca1, c2: a2, to: pivot },
                        left_rgb,
                        right_rgb,
                        &band_a,
                    );
                    let eb = score_segment_band(
                        img,
                        pivot,
                        FittedSegment::Cubic { c1: b1, c2: cb2, to: end_b },
                        left_rgb,
                        right_rgb,
                        &band_b,
                    );
                    (ea * wa + eb * wb) / (wa + wb)
                };
                let mut best = eval_rot(cur_a2, cur_b1);
                for &deg in &[4.0f64, 2.0f64, 1.0f64] {
                    for &sign in &[-1.0f64, 1.0f64] {
                        let rad = (deg * sign).to_radians();
                        let cand_a2 = rotate_around(cur_a2, pivot, rad);
                        let cand_b1 = rotate_around(cur_b1, pivot, rad);
                        let s = eval_rot(cand_a2, cand_b1);
                        if s + 1e-4 < best {
                            best = s;
                            cur_a2 = cand_a2;
                            cur_b1 = cand_b1;
                        }
                    }
                }
                fe.segments[si_a] = FittedSegment::Cubic { c1: ca1, c2: cur_a2, to: pivot };
                fe.segments[si_b] = FittedSegment::Cubic { c1: cur_b1, c2: cb2, to: end_b };
            }
        }
    }
}
