use ir::{FillStyle, PathSegment, Point, Primitive, Rgba8, Shape, VectorDocument};
use std::fmt::Write;

fn true_color_i32(c: Rgba8) -> i32 {
    ((c.r as i32) << 16) | ((c.g as i32) << 8) | (c.b as i32)
}

fn shape_color(shape: &Shape) -> Rgba8 {
    if let Some(st) = &shape.stroke {
        st.color
    } else {
        shape.fill.as_ref().map_or(Rgba8::rgb(0, 0, 0), FillStyle::color)
    }
}

/// Colour as the old numbers every reader knows, plus the exact one for newer programs.
fn exact_color(shape: &Shape) -> String {
    format!("7\n420\n{}", true_color_i32(shape_color(shape)))
}

/// The nearest of the nine basic colours. Cutters tell their passes apart by these.
fn basic_color(shape: &Shape) -> String {
    let c = shape_color(shape);
    let basic = [(255, 0, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255), (0, 0, 0), (128, 128, 128), (192, 192, 192)];
    let off = |b: &(i32, i32, i32)| (b.0 - c.r as i32).pow(2) + (b.1 - c.g as i32).pow(2) + (b.2 - c.b as i32).pow(2);
    (1 + (0..9).min_by_key(|&k| off(&basic[k])).unwrap()).to_string()
}

fn write_polyline(out: &mut String, pts: &[Point], closed: bool, h: f64, color: &str) {
    if pts.len() < 2 {
        return;
    }
    let flags = if closed { 1 } else { 0 };
    let _ = writeln!(out, "0\nPOLYLINE\n8\n0\n62\n{color}\n66\n1\n70\n{flags}");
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
    let steps = (6.0 * m / (8.0 * FLATNESS)).sqrt().ceil().clamp(1.0, 65_536.0) as usize;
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

/// The outlines of a shape as chains of points; `true` for closed ones.
fn outlines(shape: &Shape) -> Vec<(Vec<Point>, bool)> {
    use std::f64::consts::{FRAC_PI_2, PI};
    let ellipse = |cx: f64, cy: f64, rx: f64, ry: f64, turn: f64| {
        let (st, ct) = turn.to_radians().sin_cos();
        let steps = arc_steps(rx.max(ry), 2.0 * PI).max(8);
        let at = |i: usize| {
            let a = 2.0 * PI * (i as f64) / (steps as f64);
            let (lx, ly) = (rx * a.cos(), ry * a.sin());
            Point::new(cx + lx * ct - ly * st, cy + lx * st + ly * ct)
        };
        vec![((0..steps).map(at).collect(), true)]
    };
    match &shape.primitive {
        Primitive::Circle { cx, cy, r } => ellipse(*cx, *cy, *r, *r, 0.0),
        Primitive::Ellipse { cx, cy, rx, ry, rotation_deg } => ellipse(*cx, *cy, *rx, *ry, *rotation_deg),
        Primitive::Rect { x, y, width, height, rx, ry } => {
            let r_x = rx.min(width * 0.5).max(0.0);
            let r_y = ry.min(height * 0.5).max(0.0);
            let mut pts = Vec::new();
            if r_x <= 1e-4 && r_y <= 1e-4 {
                pts.extend([(*x, *y), (x + width, *y), (x + width, y + height), (*x, y + height)].map(|p| Point::new(p.0, p.1)));
            } else {
                let corners = [
                    (x + width - r_x, y + r_y, -FRAC_PI_2, 0.0),
                    (x + width - r_x, y + height - r_y, 0.0, FRAC_PI_2),
                    (x + r_x, y + height - r_y, FRAC_PI_2, PI),
                    (x + r_x, y + r_y, PI, 1.5 * PI),
                ];
                for (cx, cy, a0, a1) in corners {
                    let steps = arc_steps(r_x.max(r_y), a1 - a0);
                    for k in 0..=steps {
                        let a = a0 + (a1 - a0) * (k as f64 / steps as f64);
                        pts.push(Point::new(cx + r_x * a.cos(), cy + r_y * a.sin()));
                    }
                }
            }
            vec![(pts, true)]
        }
        Primitive::Polygon { points } => vec![(points.clone(), true)],
        Primitive::Path { segments } => {
            let mut all: Vec<(Vec<Point>, bool)> = Vec::new();
            let mut cur = Point::new(0.0, 0.0);
            for seg in segments {
                if let PathSegment::MoveTo { to } = *seg {
                    all.push((vec![to], false));
                    cur = to;
                    continue;
                }
                if all.is_empty() {
                    all.push((Vec::new(), false));
                }
                let (pts, closed) = all.last_mut().unwrap();
                match *seg {
                    PathSegment::LineTo { to } | PathSegment::ArcTo { to, .. } => {
                        pts.push(to);
                        cur = to;
                    }
                    PathSegment::QuadTo { ctrl, to } => {
                        let third = |a: Point| Point::new(a.x + (ctrl.x - a.x) * 2.0 / 3.0, a.y + (ctrl.y - a.y) * 2.0 / 3.0);
                        sample_cubic(cur, third(cur), third(to), to, pts);
                        cur = to;
                    }
                    PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                        sample_cubic(cur, ctrl1, ctrl2, to, pts);
                        cur = to;
                    }
                    PathSegment::Close => *closed = true,
                    PathSegment::MoveTo { .. } => {}
                }
            }
            all
        }
    }
}

fn write_circle(out: &mut String, cx: f64, cy: f64, r: f64, h: f64, color: &str) {
    let _ = writeln!(out, "0\nCIRCLE\n8\n0\n62\n{color}\n10\n{}\n20\n{}\n30\n0.0\n40\n{}", num(cx), num(h - cy), num(r));
}

const HEAD: &str = "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n";
const TAIL: &str = "0\nENDSEC\n0\nEOF\n";

/// Export a `VectorDocument` as CAD-compatible ASCII R12 DXF with Y-up coordinates.
pub fn export_dxf(doc: &VectorDocument) -> String {
    let mut out = String::from(HEAD);
    // A cutter would follow a seam underlay as a second pass along the same edge.
    for shape in doc.shapes.iter().filter(|s| !s.is_seam_underlay() && !s.is_shadow()) {
        let color = exact_color(shape);
        if let Primitive::Circle { cx, cy, r } = shape.primitive {
            write_circle(&mut out, cx, cy, r, doc.height, &color);
            continue;
        }
        for (pts, closed) in outlines(shape) {
            write_polyline(&mut out, &pts, closed, doc.height, &color);
        }
    }
    out.push_str(TAIL);
    out
}

/// Outlines closer together than this (in pixels) are one cut.
const SAME_CUT: f64 = 0.25;

/// Lines that are already in the file, in cells of one pixel.
#[derive(Default)]
struct Drawn(std::collections::HashMap<(i64, i64), Vec<(Point, Point)>>);

impl Drawn {
    fn add(&mut self, a: Point, b: Point) {
        let cell = |v: f64| v.floor() as i64;
        for x in cell(a.x.min(b.x) - SAME_CUT)..=cell(a.x.max(b.x) + SAME_CUT) {
            for y in cell(a.y.min(b.y) - SAME_CUT)..=cell(a.y.max(b.y) + SAME_CUT) {
                self.0.entry((x, y)).or_default().push((a, b));
            }
        }
    }

    /// Whether a line runs along here in the direction of `dir`, give or take 15 degrees.
    fn covers(&self, p: Point, dir: (f64, f64)) -> bool {
        let Some(lines) = self.0.get(&(p.x.floor() as i64, p.y.floor() as i64)) else { return false };
        lines.iter().any(|(a, b)| {
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let len = dx.hypot(dy).max(1e-12);
            let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / (len * len)).clamp(0.0, 1.0);
            let along = (dx * dir.0 + dy * dir.1).abs() / (len * dir.0.hypot(dir.1).max(1e-12));
            (p.x - a.x - t * dx).hypot(p.y - a.y - t * dy) <= SAME_CUT && along > 0.966
        })
    }
}

/// The same drawing for cutters and plotters: an edge shared by two shapes is written once, so
/// the blade does not follow it twice. Outlines that lose a part become open lines.
pub fn export_dxf_cut(doc: &VectorDocument) -> String {
    let mut out = String::from(HEAD);
    let mut drawn = Drawn::default();
    // True circles first; the holes around them then follow from those.
    let mut shapes: Vec<&Shape> = doc.shapes.iter().filter(|s| !s.is_seam_underlay() && !s.is_shadow()).collect();
    shapes.sort_by_key(|s| !matches!(s.primitive, Primitive::Circle { .. }));
    for shape in shapes {
        let color = basic_color(shape);
        for (mut pts, closed) in outlines(shape) {
            pts.dedup_by(|a, b| (a.x - b.x).hypot(a.y - b.y) < 1e-6);
            if pts.len() < 2 {
                continue;
            }
            if closed {
                pts.push(pts[0]);
            }
            // Pieces of up to a pixel: ends, whether the second end is a real corner of the
            // outline, and whether the piece is new.
            let mut pieces: Vec<(Point, Point, bool, bool)> = Vec::new();
            for w in pts.windows(2) {
                let (dx, dy) = (w[1].x - w[0].x, w[1].y - w[0].y);
                let n = dx.hypot(dy).ceil().clamp(1.0, 100_000.0) as usize;
                let at = |k: usize| if k == n { w[1] } else { Point::new(w[0].x + dx * k as f64 / n as f64, w[0].y + dy * k as f64 / n as f64) };
                for k in 0..n {
                    let (a, b) = (at(k), at(k + 1));
                    let middle = Point::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
                    let old = [a, middle, b].into_iter().all(|p| drawn.covers(p, (dx, dy)));
                    pieces.push((a, b, k + 1 == n, !old));
                }
            }
            let mut fresh: Vec<(Point, Point)> = Vec::new();
            if pieces.iter().all(|p| p.3) {
                fresh.extend(pieces.iter().map(|p| (p.0, p.1)));
                match shape.primitive {
                    Primitive::Circle { cx, cy, r } => write_circle(&mut out, cx, cy, r, doc.height, &color),
                    _ => write_polyline(&mut out, &pts[..pts.len() - closed as usize], closed, doc.height, &color),
                }
            } else {
                // A closed outline has no beginning; start it where something is left out.
                if closed {
                    let gap = pieces.iter().position(|p| !p.3).unwrap_or(0);
                    pieces.rotate_left(gap);
                }
                for run in pieces.chunk_by(|a, b| a.3 == b.3).filter(|r| r[0].3) {
                    let mut line = vec![run[0].0];
                    line.extend(run.iter().enumerate().filter(|(k, p)| p.2 || k + 1 == run.len()).map(|(_, p)| p.1));
                    let length: f64 = run.iter().map(|p| (p.1.x - p.0.x).hypot(p.1.y - p.0.y)).sum();
                    // Crumbs where two edges part.
                    if length > 2.0 * SAME_CUT {
                        write_polyline(&mut out, &line, false, doc.height, &color);
                        fresh.extend(run.iter().map(|p| (p.0, p.1)));
                    }
                }
            }
            fresh.into_iter().for_each(|p| drawn.add(p.0, p.1));
        }
    }
    out.push_str(TAIL);
    out
}
