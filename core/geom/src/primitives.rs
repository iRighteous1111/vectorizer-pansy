use ir::{Point, Primitive};
use std::f64::consts::PI;

fn polygon_area(pts: &[Point]) -> f64 {
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum.abs()
}

fn bounds(pts: &[Point]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for p in pts {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    (min_x, min_y, max_x, max_y)
}

fn try_fit_rect(pts: &[Point], tol: f64) -> Option<Primitive> {
    let (x0, y0, x1, y1) = bounds(pts);
    let w = x1 - x0;
    let h = y1 - y0;
    if w < 2.0 || h < 2.0 {
        return None;
    }
    let rect_area = w * h;
    let poly_area = polygon_area(pts);
    if (rect_area - poly_area).abs() / rect_area.max(1.0) > 0.03 {
        return None;
    }

    let mut max_err = 0.0f64;
    for p in pts {
        let dx = (p.x - x0).abs().min((x1 - p.x).abs());
        let dy = (p.y - y0).abs().min((y1 - p.y).abs());
        let d = dx.min(dy);
        max_err = max_err.max(d);
        if max_err > tol * 0.65 {
            return None;
        }
    }

    Some(Primitive::Rect {
        x: x0,
        y: y0,
        width: w,
        height: h,
        rx: 0.0,
        ry: 0.0,
    })
}

fn try_fit_circle(pts: &[Point], tol: f64) -> Option<Primitive> {
    if pts.len() < 12 {
        return None;
    }

    // Algebraic Kasa fit: x^2 + y^2 + A*x + B*y + C = 0
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.x).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.y).sum::<f64>() / n;

    let mut suu = 0.0;
    let mut suv = 0.0;
    let mut svv = 0.0;
    let mut suuu = 0.0;
    let mut svvv = 0.0;
    let mut suvv = 0.0;
    let mut svuu = 0.0;

    for p in pts {
        let u = p.x - mx;
        let v = p.y - my;
        let uu = u * u;
        let vv = v * v;
        suu += uu;
        suv += u * v;
        svv += vv;
        suuu += uu * u;
        svvv += vv * v;
        suvv += u * vv;
        svuu += v * uu;
    }

    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let rhs1 = 0.5 * (suuu + suvv);
    let rhs2 = 0.5 * (svvv + svuu);
    let uc = (rhs1 * svv - rhs2 * suv) / det;
    let vc = (suu * rhs2 - suv * rhs1) / det;

    let mut cx = mx + uc;
    let mut cy = my + vc;
    let mut r = (uc * uc + vc * vc + (suu + svv) / n).sqrt();
    if !r.is_finite() || r < 2.0 {
        return None;
    }

    // 5 Gauss-Newton geometric iterations minimizing sum (dist - r)^2
    for _ in 0..5 {
        let mut h_xx = 0.0;
        let mut h_xy = 0.0;
        let mut h_yy = 0.0;
        let mut j_x = 0.0;
        let mut j_y = 0.0;
        let mut g_x = 0.0;
        let mut g_y = 0.0;
        let mut g_r = 0.0;

        for p in pts {
            let dx = cx - p.x;
            let dy = cy - p.y;
            let d = (dx * dx + dy * dy).sqrt().max(1e-9);
            let res = d - r;
            let ux = dx / d;
            let uy = dy / d;
            h_xx += ux * ux;
            h_xy += ux * uy;
            h_yy += uy * uy;
            j_x -= ux;
            j_y -= uy;
            g_x += res * ux;
            g_y += res * uy;
            g_r += -res;
        }

        // Simple damped normal step using coordinate updates for stability
        let step_r = -g_r / n;
        r = (r + step_r).max(1.0);
        let det2 = h_xx * h_yy - h_xy * h_xy;
        if det2.abs() > 1e-6 {
            let dcx = -(h_yy * g_x - h_xy * g_y) / det2;
            let dcy = -(h_xx * g_y - h_xy * g_x) / det2;
            if dcx.abs() < 2.0 && dcy.abs() < 2.0 {
                cx += dcx;
                cy += dcy;
            }
        }
        let _ = (j_x, j_y);
    }

    let mut octants = 0u8;
    let mut max_err = 0.0f64;
    let mut sq_err = 0.0f64;
    for p in pts {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let d = (dx * dx + dy * dy).sqrt();
        let e = (d - r).abs();
        max_err = max_err.max(e);
        sq_err += e * e;

        let ang = (dy.atan2(dx) + PI) / (2.0 * PI);
        let oct = ((ang * 8.0).floor() as usize).min(7);
        octants |= 1 << oct;
    }

    let rms = (sq_err / n).sqrt();
    if octants == 0xFF && max_err <= tol * 0.78 && rms <= tol * 0.38 {
        Some(Primitive::Circle { cx, cy, r })
    } else {
        None
    }
}

fn rounded_rect_sdf(px: f64, py: f64, cx: f64, cy: f64, hw: f64, hh: f64, r: f64) -> f64 {
    let qx = (px - cx).abs() - (hw - r);
    let qy = (py - cy).abs() - (hh - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

fn try_fit_rounded_rect(pts: &[Point], tol: f64) -> Option<Primitive> {
    if pts.len() < 16 {
        return None;
    }
    let (x0, y0, x1, y1) = bounds(pts);
    let w = x1 - x0;
    let h = y1 - y0;
    if w < 6.0 || h < 6.0 {
        return None;
    }
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hw = 0.5 * w;
    let hh = 0.5 * h;
    let max_r = hw.min(hh) * 0.49;
    if max_r < 1.5 {
        return None;
    }

    // Golden-section search for corner radius r minimizing RMS SDF error
    let eval_rms = |r: f64| -> (f64, f64) {
        let mut sq = 0.0;
        let mut mx = 0.0f64;
        for p in pts {
            let e = rounded_rect_sdf(p.x, p.y, cx, cy, hw, hh, r).abs();
            sq += e * e;
            mx = mx.max(e);
        }
        ((sq / pts.len() as f64).sqrt(), mx)
    };

    let phi = (5.0f64.sqrt() - 1.0) * 0.5;
    let mut a = 1.5;
    let mut b = max_r;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = eval_rms(c).0;
    let mut fd = eval_rms(d).0;

    for _ in 0..24 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = eval_rms(c).0;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = eval_rms(d).0;
        }
    }

    let best_r = 0.5 * (a + b);
    let (rms, max_err) = eval_rms(best_r);

    // Avoid hijacking a true circle where w ≈ h ≈ 2r
    if (w - 2.0 * best_r).abs() <= 1.2 && (h - 2.0 * best_r).abs() <= 1.2 {
        return None;
    }

    if best_r >= 1.5 && max_err <= tol * 0.80 && rms <= tol * 0.40 {
        Some(Primitive::Rect {
            x: x0,
            y: y0,
            width: w,
            height: h,
            rx: best_r,
            ry: best_r,
        })
    } else {
        None
    }
}

fn ellipse_residual(
    pts: &[Point],
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    theta_rad: f64,
) -> (f64, f64) {
    let ct = theta_rad.cos();
    let st = theta_rad.sin();
    let min_r = rx.min(ry);
    let mut sq = 0.0;
    let mut mx = 0.0f64;
    for p in pts {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let u = dx * ct + dy * st;
        let v = -dx * st + dy * ct;
        let q = (u / rx).hypot(v / ry);
        // Geometric radial approximation: |q - 1| * r_eff
        let err = (q - 1.0).abs() * min_r;
        sq += err * err;
        mx = mx.max(err);
    }
    ((sq / pts.len() as f64).sqrt(), mx)
}

fn try_fit_ellipse(pts: &[Point], tol: f64) -> Option<Primitive> {
    if pts.len() < 16 {
        return None;
    }
    let n = pts.len() as f64;
    let mut cx = pts.iter().map(|p| p.x).sum::<f64>() / n;
    let mut cy = pts.iter().map(|p| p.y).sum::<f64>() / n;

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cyy = 0.0;
    for p in pts {
        let dx = p.x - cx;
        let dy = p.y - cy;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    let mut theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let ct = theta.cos();
    let st = theta.sin();

    let mut max_u = 0.0f64;
    let mut max_v = 0.0f64;
    for p in pts {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let u = (dx * ct + dy * st).abs();
        let v = (-dx * st + dy * ct).abs();
        max_u = max_u.max(u);
        max_v = max_v.max(v);
    }
    let mut rx = max_u.max(2.0);
    let mut ry = max_v.max(2.0);

    // Coordinate descent refinement over (cx, cy, rx, ry, theta)
    for step in [1.0, 0.35, 0.10, 0.03] {
        let ang_step = step * 0.03;
        for _ in 0..4 {
            let mut cur = ellipse_residual(pts, cx, cy, rx, ry, theta).0;
            for d in [-step, step] {
                let r1 = ellipse_residual(pts, cx + d, cy, rx, ry, theta).0;
                if r1 < cur {
                    cx += d;
                    cur = r1;
                }
                let r2 = ellipse_residual(pts, cx, cy + d, rx, ry, theta).0;
                if r2 < cur {
                    cy += d;
                    cur = r2;
                }
                if rx + d >= 2.0 {
                    let r3 = ellipse_residual(pts, cx, cy, rx + d, ry, theta).0;
                    if r3 < cur {
                        rx += d;
                        cur = r3;
                    }
                }
                if ry + d >= 2.0 {
                    let r4 = ellipse_residual(pts, cx, cy, rx, ry + d, theta).0;
                    if r4 < cur {
                        ry += d;
                        cur = r4;
                    }
                }
            }
            for da in [-ang_step, ang_step] {
                let r5 = ellipse_residual(pts, cx, cy, rx, ry, theta + da).0;
                if r5 < cur {
                    theta += da;
                    cur = r5;
                }
            }
        }
    }

    if ry > rx {
        std::mem::swap(&mut rx, &mut ry);
        theta += PI * 0.5;
    }
    let mut deg = theta.to_degrees() % 180.0;
    if deg > 90.0 {
        deg -= 180.0;
    } else if deg < -90.0 {
        deg += 180.0;
    }
    if deg.abs() < 0.75 {
        deg = 0.0;
    }

    let (rms, max_err) = ellipse_residual(pts, cx, cy, rx, ry, deg.to_radians());
    // Ensure all 4 quadrants around center are covered
    let mut quads = 0u8;
    for p in pts {
        let qx = if p.x >= cx { 1 } else { 0 };
        let qy = if p.y >= cy { 2 } else { 0 };
        quads |= 1 << (qx | qy);
    }

    if quads == 0x0F && rx >= 2.0 && ry >= 2.0 && max_err <= tol * 0.85 && rms <= tol * 0.42 {
        Some(Primitive::Ellipse {
            cx,
            cy,
            rx,
            ry,
            rotation_deg: deg,
        })
    } else {
        None
    }
}

fn point_segment_dist(p: Point, a: Point, b: Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-12 {
        return ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0);
    let px = a.x + t * dx;
    let py = a.y + t * dy;
    ((p.x - px).powi(2) + (p.y - py).powi(2)).sqrt()
}

fn dp_open(pts: &[Point], eps: f64, out: &mut Vec<Point>) {
    if pts.len() <= 2 {
        out.extend_from_slice(pts);
        return;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let mut max_d = -1.0;
    let mut idx = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = point_segment_dist(p, a, b);
        if d > max_d {
            max_d = d;
            idx = i;
        }
    }
    if max_d > eps {
        let mut left = Vec::new();
        let mut right = Vec::new();
        dp_open(&pts[..=idx], eps, &mut left);
        dp_open(&pts[idx..], eps, &mut right);
        out.extend_from_slice(&left[..left.len().saturating_sub(1)]);
        out.extend_from_slice(&right);
    } else {
        out.push(a);
        out.push(b);
    }
}

fn try_fit_polygon(pts: &[Point], tol: f64) -> Option<Primitive> {
    if pts.len() < 3 {
        return None;
    }
    // Pick i0 = point farthest from centroid (always a true corner on polygons/stars),
    // and i1 = point farthest from pts[i0] for clean two-half cyclic DP.
    let cx = pts.iter().map(|p| p.x).sum::<f64>() / pts.len() as f64;
    let cy = pts.iter().map(|p| p.y).sum::<f64>() / pts.len() as f64;
    let mut i0 = 0usize;
    let mut best_c2 = -1.0;
    for (i, p) in pts.iter().enumerate() {
        let d2 = (p.x - cx).powi(2) + (p.y - cy).powi(2);
        if d2 > best_c2 {
            best_c2 = d2;
            i0 = i;
        }
    }
    let mut i1 = 0usize;
    let mut best_d2 = -1.0;
    for (i, p) in pts.iter().enumerate() {
        let d2 = (p.x - pts[i0].x).powi(2) + (p.y - pts[i0].y).powi(2);
        if d2 > best_d2 {
            best_d2 = d2;
            i1 = i;
        }
    }
    if i0 == i1 {
        return None;
    }
    let mut rotated = Vec::with_capacity(pts.len());
    for k in 0..pts.len() {
        rotated.push(pts[(i0 + k) % pts.len()]);
    }
    let has_subpixel = pts
        .iter()
        .any(|p| (p.x - p.x.round()).abs() > 0.02 || (p.y - p.y.round()).abs() > 0.02);
    let eps = if has_subpixel {
        (tol * 0.55).max(0.50)
    } else {
        (tol * 0.85).max(1.05)
    };
    let max_allowed = if has_subpixel {
        (tol * 0.65).max(0.65)
    } else {
        (tol * 1.05).max(1.35)
    };
    let split = (i1 + pts.len() - i0) % pts.len();
    let mut h1 = Vec::new();
    let mut h2 = Vec::new();
    dp_open(&rotated[..=split], eps, &mut h1);
    let mut tail = rotated[split..].to_vec();
    tail.push(rotated[0]);
    dp_open(&tail, eps, &mut h2);

    let mut poly = Vec::new();
    poly.extend_from_slice(&h1[..h1.len().saturating_sub(1)]);
    poly.extend_from_slice(&h2[..h2.len().saturating_sub(1)]);

    // Greedily prune redundant vertices as long as all contour points stay within `max_allowed`.
    // Choose the vertex whose removal causes the smallest increase in max deviation from `pts`.
    let poly_max_dev = |candidate: &[Point]| -> f64 {
        let mut mx = 0.0f64;
        for &p in pts {
            let mut best = f64::MAX;
            for i in 0..candidate.len() {
                let a = candidate[i];
                let b = candidate[(i + 1) % candidate.len()];
                best = best.min(point_segment_dist(p, a, b));
            }
            mx = mx.max(best);
            if mx > max_allowed {
                return mx;
            }
        }
        mx
    };

    while poly.len() > 3 && poly.len() <= 32 {
        let mut best_idx = None;
        let mut best_dev = max_allowed;
        for i in 0..poly.len() {
            let mut cand = poly.clone();
            cand.remove(i);
            let dev = poly_max_dev(&cand);
            if dev <= best_dev {
                best_dev = dev;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            poly.remove(i);
        } else {
            break;
        }
    }

    if poly.len() < 3 || poly.len() > 16 {
        return None;
    }

    // Verify remaining edges have meaningful length
    for i in 0..poly.len() {
        let cur = poly[i];
        let next = poly[(i + 1) % poly.len()];
        if (next.x - cur.x).hypot(next.y - cur.y) < 1.5 {
            return None;
        }
    }

    // A real polygon turns sharply at every vertex. A chain of shallow turns is a sampled
    // curve (e.g. an eye or leaf shape) and must stay a smooth Bézier path, never facets.
    let mut shallow = 0usize;
    for i in 0..poly.len() {
        let a = poly[(i + poly.len() - 1) % poly.len()];
        let b = poly[i];
        let c = poly[(i + 1) % poly.len()];
        let (v1x, v1y) = (b.x - a.x, b.y - a.y);
        let (v2x, v2y) = (c.x - b.x, c.y - b.y);
        let l = v1x.hypot(v1y) * v2x.hypot(v2y);
        if l <= 1e-9 {
            return None;
        }
        let turn = ((v1x * v2x + v1y * v2y) / l).clamp(-1.0, 1.0).acos().to_degrees();
        if turn < 24.0 {
            return None;
        }
        if turn < 40.0 {
            shallow += 1;
        }
    }
    if shallow >= 2 && shallow * 3 >= poly.len() {
        return None;
    }

    let rms_allowed = if has_subpixel {
        (tol * 0.38).max(0.38)
    } else {
        (tol * 0.55).max(0.65)
    };
    let mut max_dev = 0.0f64;
    let mut sq_dev = 0.0f64;
    for &p in pts {
        let mut best = f64::MAX;
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            best = best.min(point_segment_dist(p, a, b));
        }
        max_dev = max_dev.max(best);
        sq_dev += best * best;
        if max_dev > max_allowed {
            return None;
        }
    }
    let rms = (sq_dev / pts.len() as f64).sqrt();
    if rms > rms_allowed {
        return None;
    }

    Some(Primitive::Polygon { points: poly })
}

/// Attempts whole-contour native primitive fitting in MDL simplicity order:
/// Rect -> Circle -> RoundedRect -> Ellipse -> Clean Polygon.
pub fn fit_whole_primitive(pts: &[Point], tol: f64, is_pixel_mode: bool) -> Option<Primitive> {
    if is_pixel_mode {
        return try_fit_rect(pts, 0.25);
    }
    if let Some(p) = try_fit_rect(pts, tol) {
        return Some(p);
    }
    if let Some(p) = try_fit_circle(pts, tol) {
        return Some(p);
    }
    if let Some(p) = try_fit_rounded_rect(pts, tol) {
        return Some(p);
    }
    if let Some(p) = try_fit_ellipse(pts, tol) {
        return Some(p);
    }
    try_fit_polygon(pts, tol)
}
