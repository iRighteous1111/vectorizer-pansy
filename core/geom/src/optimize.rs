use crate::palette::{composite_on_white, pixel_rgba};
use ir::{Primitive, RasterImage, Rgba8};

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
