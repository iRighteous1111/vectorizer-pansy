use ir::{FillStyle, PathSegment, Point, Primitive, Rgba8, Shape, VectorDocument};
use std::fmt::Write;

fn true_color_i32(c: Rgba8) -> i32 {
    ((c.r as i32) << 16) | ((c.g as i32) << 8) | (c.b as i32)
}

fn shape_color(shape: &Shape) -> Rgba8 {
    if let Some(st) = &shape.stroke {
        st.color
    } else if let Some(FillStyle::Solid(c)) = shape.fill {
        c
    } else {
        Rgba8::rgb(0, 0, 0)
    }
}

fn write_polyline(out: &mut String, pts: &[Point], closed: bool, h: f64, color24: i32) {
    if pts.len() < 2 {
        return;
    }
    let flags = if closed { 1 } else { 0 };
    let _ = writeln!(out, "0\nPOLYLINE\n8\n0\n62\n7\n420\n{color24}\n66\n1\n70\n{flags}");
    for p in pts {
        let _ = writeln!(out, "0\nVERTEX\n8\n0\n10\n{}\n20\n{}\n30\n0.0", num(p.x), num(h - p.y));
    }
    out.push_str("0\nSEQEND\n8\n0\n");
}

/// DXF R12 has no curves, so they become short lines. They leave the curve by at most this much
/// (in pixels): far less than any cutter or printer shows, without points nobody needs.
const FLATNESS: f64 = 0.05;

/// Coordinates to a thousandth of a pixel. Keeps one decimal, as some readers expect a real number.
fn num(v: f64) -> String {
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0');
    let s = if s.ends_with('.') { format!("{s}0") } else { s.to_string() };
    if s == "-0.0" { "0.0".to_string() } else { s }
}

fn sample_cubic(p0: Point, c1: Point, c2: Point, p3: Point, out: &mut Vec<Point>) {
    // n equal steps stay within max|B''| / (8 n^2), and |B''| is at most 6 times the larger bend
    // of the control polygon.
    let bend = |a: Point, b: Point, c: Point| (a.x - 2.0 * b.x + c.x).hypot(a.y - 2.0 * b.y + c.y);
    let m = bend(p0, c1, c2).max(bend(c1, c2, p3));
    let steps = (6.0 * m / (8.0 * FLATNESS)).sqrt().ceil().clamp(1.0, 256.0) as usize;
    for k in 1..=steps {
        let t = k as f64 / steps as f64;
        let mt = 1.0 - t;
        let a = mt * mt * mt;
        let b = 3.0 * mt * mt * t;
        let c = 3.0 * mt * t * t;
        let d = t * t * t;
        out.push(Point::new(
            p0.x * a + c1.x * b + c2.x * c + p3.x * d,
            p0.y * a + c1.y * b + c2.y * c + p3.y * d,
        ));
    }
}

/// Steps for a part of an ellipse with the larger radius `r`.
fn arc_steps(r: f64, angle: f64) -> usize {
    if r <= FLATNESS {
        return 1;
    }
    (angle / (2.0 * (1.0 - FLATNESS / r).acos())).ceil().clamp(1.0, 1024.0) as usize
}

/// Seam underlays (`vg_N_seam`) are strokes that hide anti-aliasing gaps between neighbours on
/// screen. They repeat an outline that is already there, so a cutter would follow it twice.
fn is_seam_underlay(shape: &Shape) -> bool {
    shape.fill.is_none() && shape.id.as_deref().is_some_and(|id| id.ends_with("_seam"))
}

/// Export a `VectorDocument` as CAD-compatible ASCII R12 DXF with Y-up coordinates.
pub fn export_dxf(doc: &VectorDocument) -> String {
    let h = doc.height;
    let mut out = String::from(
        "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n",
    );

    for shape in doc.shapes.iter().filter(|s| !is_seam_underlay(s)) {
        let color24 = true_color_i32(shape_color(shape));
        match &shape.primitive {
            Primitive::Circle { cx, cy, r } => {
                let _ = writeln!(
                    out,
                    "0\nCIRCLE\n8\n0\n62\n7\n420\n{color24}\n10\n{}\n20\n{}\n30\n0.0\n40\n{}",
                    num(*cx),
                    num(h - cy),
                    num(*r)
                );
            }
            Primitive::Ellipse {
                cx,
                cy,
                rx,
                ry,
                rotation_deg,
            } => {
                let th = rotation_deg.to_radians();
                let (ct, st) = (th.cos(), th.sin());
                let steps = arc_steps(rx.max(*ry), 2.0 * std::f64::consts::PI).max(8);
                let mut pts = Vec::with_capacity(steps);
                for i in 0..steps {
                    let a = 2.0 * std::f64::consts::PI * (i as f64) / (steps as f64);
                    let lx = rx * a.cos();
                    let ly = ry * a.sin();
                    pts.push(Point::new(cx + lx * ct - ly * st, cy + lx * st + ly * ct));
                }
                write_polyline(&mut out, &pts, true, h, color24);
            }
            Primitive::Rect {
                x,
                y,
                width,
                height,
                rx,
                ry,
            } => {
                let r_x = rx.min(width * 0.5).max(0.0);
                let r_y = ry.min(height * 0.5).max(0.0);
                if r_x <= 1e-4 && r_y <= 1e-4 {
                    let pts = vec![
                        Point::new(*x, *y),
                        Point::new(x + width, *y),
                        Point::new(x + width, y + height),
                        Point::new(*x, y + height),
                    ];
                    write_polyline(&mut out, &pts, true, h, color24);
                } else {
                    let mut pts = Vec::new();
                    let corners = [
                        (x + width - r_x, y + r_y, -std::f64::consts::FRAC_PI_2, 0.0),
                        (x + width - r_x, y + height - r_y, 0.0, std::f64::consts::FRAC_PI_2),
                        (x + r_x, y + height - r_y, std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
                        (x + r_x, y + r_y, std::f64::consts::PI, 1.5 * std::f64::consts::PI),
                    ];
                    for (cx, cy, a0, a1) in corners {
                        let steps = arc_steps(r_x.max(r_y), a1 - a0);
                        for k in 0..=steps {
                            let a = a0 + (a1 - a0) * (k as f64 / steps as f64);
                            pts.push(Point::new(cx + r_x * a.cos(), cy + r_y * a.sin()));
                        }
                    }
                    write_polyline(&mut out, &pts, true, h, color24);
                }
            }
            Primitive::Polygon { points } => {
                write_polyline(&mut out, points, true, h, color24);
            }
            Primitive::Path { segments } => {
                let mut cur_pts: Vec<Point> = Vec::new();
                let mut cur = Point::new(0.0, 0.0);
                let mut closed = false;
                for seg in segments {
                    match *seg {
                        PathSegment::MoveTo { to } => {
                            if cur_pts.len() >= 2 {
                                write_polyline(&mut out, &cur_pts, closed, h, color24);
                            }
                            cur_pts.clear();
                            cur_pts.push(to);
                            cur = to;
                            closed = false;
                        }
                        PathSegment::LineTo { to } => {
                            cur_pts.push(to);
                            cur = to;
                        }
                        PathSegment::QuadTo { ctrl, to } => {
                            let third = |a: Point| Point::new(a.x + (ctrl.x - a.x) * 2.0 / 3.0, a.y + (ctrl.y - a.y) * 2.0 / 3.0);
                            sample_cubic(cur, third(cur), third(to), to, &mut cur_pts);
                            cur = to;
                        }
                        PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                            sample_cubic(cur, ctrl1, ctrl2, to, &mut cur_pts);
                            cur = to;
                        }
                        PathSegment::ArcTo { to, .. } => {
                            cur_pts.push(to);
                            cur = to;
                        }
                        PathSegment::Close => {
                            closed = true;
                        }
                    }
                }
                if cur_pts.len() >= 2 {
                    write_polyline(&mut out, &cur_pts, closed, h, color24);
                }
            }
        }
    }

    out.push_str("0\nENDSEC\n0\nEOF\n");
    out
}
