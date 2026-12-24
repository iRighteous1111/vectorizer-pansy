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
        let _ = writeln!(out, "0\nVERTEX\n8\n0\n10\n{:.4}\n20\n{:.4}\n30\n0.0", p.x, h - p.y);
    }
    out.push_str("0\nSEQEND\n8\n0\n");
}

fn sample_cubic(p0: Point, c1: Point, c2: Point, p3: Point, out: &mut Vec<Point>) {
    let chord = (p3.x - p0.x).hypot(p3.y - p0.y);
    let ctrl_len = (c1.x - p0.x).hypot(c1.y - p0.y)
        + (c2.x - c1.x).hypot(c2.y - c1.y)
        + (p3.x - c2.x).hypot(p3.y - c2.y);
    let steps = ((ctrl_len + chord) * 0.4).ceil().clamp(6.0, 48.0) as usize;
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
                    "0\nCIRCLE\n8\n0\n62\n7\n420\n{color24}\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n40\n{:.4}",
                    cx,
                    h - cy,
                    r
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
                let steps = 64usize;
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
                        for k in 0..=6 {
                            let a = a0 + (a1 - a0) * (k as f64 / 6.0);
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
                            for k in 1..=8 {
                                let t = k as f64 / 8.0;
                                let mt = 1.0 - t;
                                cur_pts.push(Point::new(
                                    mt * mt * cur.x + 2.0 * mt * t * ctrl.x + t * t * to.x,
                                    mt * mt * cur.y + 2.0 * mt * t * ctrl.y + t * t * to.y,
                                ));
                            }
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
