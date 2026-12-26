//! Relations between contours: repeated shapes, mirror/point symmetry and whole primitives.
//!
//! The same letter drawn five times gives five noisy samples of one outline. Aligning and
//! averaging them before fitting removes most of the noise, and stamping the one clean result
//! back makes the copies identical. Symmetry works the same way with a shape and its mirror
//! image. Every relation is verified by distance first, so different shapes are never forced
//! onto each other.

use crate::contour::{contour_noise, fit_closed, fit_open_dirs, resample, ContourFit, CornerMark, FitOptions};
use crate::fit::{FittedEdge, FittedSegment};
use crate::near::SegmentGrid;
use crate::primitives::fit_whole_primitive;
use ir::{Point, Primitive};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Default)]
pub struct Switches {
    pub repeats: bool,
    pub symmetry: bool,
    pub primitives: bool,
    /// Corners the user made sharp or round.
    pub corners: Vec<(Point, bool)>,
}

#[derive(Debug, Clone, Default)]
pub struct Solved {
    pub fit: Option<ContourFit>,
    pub primitive: Option<Primitive>,
    /// Mirror axes as end point pairs.
    pub axes: Vec<(Point, Point)>,
    /// 180 degree rotational symmetry.
    pub turn_symmetric: bool,
    pub group: Option<usize>,
}

/// Runs `f` for `0..n` on all cores, keeping the order of the results.
pub fn parallel<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = ir::threads().min(n.max(1));
    let next = AtomicUsize::new(0);
    let settings = crate::style::settings();
    let mut parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    crate::style::apply(settings);
                    let mut v = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return v;
                        }
                        v.push((i, f(i)));
                    }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    let mut all: Vec<(usize, T)> = parts.drain(..).flatten().collect();
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// Rigid motion `p -> R p + t` with `R` a rotation or reflection.
#[derive(Debug, Clone, Copy)]
struct Motion {
    m: [f64; 4],
    t: Point,
}

impl Motion {
    fn apply(&self, p: Point) -> Point {
        Point::new(
            self.m[0] * p.x + self.m[1] * p.y + self.t.x,
            self.m[2] * p.x + self.m[3] * p.y + self.t.y,
        )
    }

    fn inverse(&self) -> Motion {
        // The linear part is orthogonal: its inverse is its transpose.
        let m = [self.m[0], self.m[2], self.m[1], self.m[3]];
        let t = Point::new(-(m[0] * self.t.x + m[1] * self.t.y), -(m[2] * self.t.x + m[3] * self.t.y));
        Motion { m, t }
    }
}

struct Shape {
    /// Closed polyline (first point repeated).
    s: Vec<Point>,
    grid: SegmentGrid,
    c: Point,
    area: f64,
    per: f64,
    w: f64,
    h: f64,
}

fn describe(pts: &[Point], unit: f64) -> Shape {
    let s = resample(pts, true, 0.7 * unit);
    let (mut a, mut cx, mut cy, mut per) = (0.0, 0.0, 0.0, 0.0);
    let o = s[0];
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for w in s.windows(2) {
        let (p, q) = (Point::new(w[0].x - o.x, w[0].y - o.y), Point::new(w[1].x - o.x, w[1].y - o.y));
        let k = p.x * q.y - q.x * p.y;
        a += k;
        cx += (p.x + q.x) * k;
        cy += (p.y + q.y) * k;
        per += (p.x - q.x).hypot(p.y - q.y);
        x0 = x0.min(w[0].x);
        x1 = x1.max(w[0].x);
        y0 = y0.min(w[0].y);
        y1 = y1.max(w[0].y);
    }
    let c = if a.abs() > 1e-9 {
        Point::new(o.x + cx / (3.0 * a), o.y + cy / (3.0 * a))
    } else {
        o
    };
    let grid = SegmentGrid::new(&s);
    Shape { s, grid, c, area: 0.5 * a.abs(), per, w: x1 - x0, h: y1 - y0 }
}

/// Closest point on a polyline and the normal of the hit segment.
fn closest(p: Point, poly: &[Point], grid: &SegmentGrid) -> (f64, Point, Point) {
    let hit = |k: usize| {
        let (a, b) = (poly[k], poly[k + 1]);
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-12 {
            return (f64::INFINITY, p, Point::new(1.0, 0.0));
        }
        let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / l2).clamp(0.0, 1.0);
        let q = Point::new(a.x + dx * t, a.y + dy * t);
        let l = l2.sqrt();
        ((p.x - q.x).powi(2) + (p.y - q.y).powi(2), q, Point::new(-dy / l, dx / l))
    };
    match grid.nearest(p, poly.len() - 1, |k| hit(k).0) {
        Some(k) => {
            let h = hit(k);
            (h.0.sqrt(), h.1, h.2)
        }
        None => (f64::INFINITY, p, Point::new(1.0, 0.0)),
    }
}

/// Aligns `src` (moved by the linear part `m`) onto `dst`; returns the motion when the two
/// outlines agree within the noise.
fn align(src: &Shape, dst: &Shape, m: [f64; 4], unit: f64) -> Option<Motion> {
    let rc = Point::new(m[0] * src.c.x + m[1] * src.c.y, m[2] * src.c.x + m[3] * src.c.y);
    let mut mo = Motion { m, t: Point::new(dst.c.x - rc.x, dst.c.y - rc.y) };
    let n = src.s.len() - 1;
    let stride = (n / 160).max(1);
    let diag = src.w.hypot(src.h);
    let lim = (0.55 * unit).min(0.035 * diag + 0.12 * unit);
    for round in 0..4 {
        // Point-to-line least squares for the translation.
        let (mut a, mut b, mut c, mut e, mut f) = (1e-6, 0.0, 1e-6, 0.0, 0.0);
        let mut worst: f64 = 0.0;
        for k in (0..n).step_by(stride) {
            let p = mo.apply(src.s[k]);
            let (d, q, nn) = closest(p, &dst.s, &dst.grid);
            worst = worst.max(d);
            let r = (q.x - p.x) * nn.x + (q.y - p.y) * nn.y;
            a += nn.x * nn.x;
            b += nn.x * nn.y;
            c += nn.y * nn.y;
            e += nn.x * r;
            f += nn.y * r;
        }
        if worst > 4.0 * lim && round == 0 {
            return None;
        }
        let det = a * c - b * b;
        if det.abs() > 1e-9 {
            mo.t.x += (e * c - f * b) / det;
            mo.t.y += (f * a - e * b) / det;
        }
    }
    // Both ways, so a missing spike on either side is noticed.
    let mut errs: Vec<f64> = (0..n).step_by(stride).map(|k| closest(mo.apply(src.s[k]), &dst.s, &dst.grid).0).collect();
    let inv = mo.inverse();
    let nd = dst.s.len() - 1;
    errs.extend((0..nd).step_by((nd / 160).max(1)).map(|k| closest(inv.apply(dst.s[k]), &src.s, &src.grid).0));
    errs.sort_by(f64::total_cmp);
    let p95 = errs[errs.len() * 95 / 100];
    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / errs.len() as f64).sqrt();
    (p95 < lim && rms < 0.55 * lim && errs[errs.len() - 1] < 2.2 * lim).then_some(mo)
}

/// Mean outline of `base` and the aligned copies.
fn average(base: &[Point], others: &[(&Shape, Motion)]) -> Vec<Point> {
    let moved: Vec<(Vec<Point>, SegmentGrid)> = others
        .iter()
        .map(|(s, m)| {
            let pts: Vec<Point> = s.s.iter().map(|&p| m.apply(p)).collect();
            let grid = SegmentGrid::new(&pts);
            (pts, grid)
        })
        .collect();
    let k = 1.0 / (moved.len() + 1) as f64;
    base.iter()
        .map(|&p| {
            let (mut x, mut y) = (0.0, 0.0);
            for (m, grid) in &moved {
                let q = closest(p, m, grid).1;
                x += q.x - p.x;
                y += q.y - p.y;
            }
            Point::new(p.x + x * k, p.y + y * k)
        })
        .collect()
}

const ROTATIONS: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, -1.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, -1.0],
    [0.0, 1.0, -1.0, 0.0],
];

fn move_fit(f: &ContourFit, m: &Motion) -> ContourFit {
    let segs = f.edge.segments.iter().map(|s| match *s {
        FittedSegment::Line { to } => FittedSegment::Line { to: m.apply(to) },
        FittedSegment::Cubic { c1, c2, to } => FittedSegment::Cubic {
            c1: m.apply(c1),
            c2: m.apply(c2),
            to: m.apply(to),
        },
    });
    ContourFit {
        edge: FittedEdge { start: m.apply(f.edge.start), segments: segs.collect() },
        corners: f.corners.iter().map(|c| CornerMark { p: m.apply(c.p), ..*c }).collect(),
    }
}

fn move_primitive(p: &Primitive, m: &Motion) -> Primitive {
    let quarter = m.m[0].abs() < 0.5;
    match p {
        Primitive::Circle { cx, cy, r } => {
            let c = m.apply(Point::new(*cx, *cy));
            Primitive::Circle { cx: c.x, cy: c.y, r: *r }
        }
        Primitive::Ellipse { cx, cy, rx, ry, rotation_deg } => {
            let c = m.apply(Point::new(*cx, *cy));
            let rot = rotation_deg + m.m[2].atan2(m.m[0]).to_degrees();
            // Keep axis-aligned ellipses free of a rotation attribute.
            if rotation_deg.abs() < 1e-6 && quarter {
                Primitive::Ellipse { cx: c.x, cy: c.y, rx: *ry, ry: *rx, rotation_deg: 0.0 }
            } else if rotation_deg.abs() < 1e-6 {
                Primitive::Ellipse { cx: c.x, cy: c.y, rx: *rx, ry: *ry, rotation_deg: 0.0 }
            } else {
                Primitive::Ellipse { cx: c.x, cy: c.y, rx: *rx, ry: *ry, rotation_deg: rot }
            }
        }
        Primitive::Rect { x, y, width, height, rx, ry } => {
            let a = m.apply(Point::new(*x, *y));
            let b = m.apply(Point::new(x + width, y + height));
            Primitive::Rect {
                x: a.x.min(b.x),
                y: a.y.min(b.y),
                width: (a.x - b.x).abs(),
                height: (a.y - b.y).abs(),
                rx: if quarter { *ry } else { *rx },
                ry: if quarter { *rx } else { *ry },
            }
        }
        Primitive::Polygon { points } => Primitive::Polygon { points: points.iter().map(|p| m.apply(*p)).collect() },
        // Outlines are never handed over as paths.
        Primitive::Path { .. } => p.clone(),
    }
}

/// Outline of a primitive as path segments (used when it is part of a larger path).
pub fn primitive_outline(p: &Primitive) -> Option<FittedEdge> {
    const K: f64 = 0.552_284_749_8;
    let ell = |cx: f64, cy: f64, rx: f64, ry: f64, rot: f64| {
        let (s, c) = rot.to_radians().sin_cos();
        let at = |x: f64, y: f64| Point::new(cx + x * rx * c - y * ry * s, cy + x * rx * s + y * ry * c);
        let q = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0)];
        let segments = q
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0], w[1]);
                FittedSegment::Cubic {
                    c1: at(a.0 + K * b.0, a.1 + K * b.1),
                    c2: at(b.0 + K * a.0, b.1 + K * a.1),
                    to: at(b.0, b.1),
                }
            })
            .collect();
        FittedEdge { start: at(1.0, 0.0), segments }
    };
    match p {
        Primitive::Circle { cx, cy, r } => Some(ell(*cx, *cy, *r, *r, 0.0)),
        Primitive::Ellipse { cx, cy, rx, ry, rotation_deg } => Some(ell(*cx, *cy, *rx, *ry, *rotation_deg)),
        Primitive::Rect { x, y, width: w, height: h, rx, ry } => {
            let (x1, y1) = (x + w, y + h);
            if *rx < 1e-6 {
                let l = |x: f64, y: f64| FittedSegment::Line { to: Point::new(x, y) };
                return Some(FittedEdge { start: Point::new(*x, *y), segments: vec![l(x1, *y), l(x1, y1), l(*x, y1), l(*x, *y)] });
            }
            let (a, b) = (rx * (1.0 - K), ry * (1.0 - K));
            let pt = Point::new;
            let line = |to: Point| FittedSegment::Line { to };
            let cub = |c1: Point, c2: Point, to: Point| FittedSegment::Cubic { c1, c2, to };
            Some(FittedEdge {
                start: pt(x + rx, *y),
                segments: vec![
                    line(pt(x1 - rx, *y)),
                    cub(pt(x1 - a, *y), pt(x1, y + b), pt(x1, y + ry)),
                    line(pt(x1, y1 - ry)),
                    cub(pt(x1, y1 - b), pt(x1 - a, y1), pt(x1 - rx, y1)),
                    line(pt(x + rx, y1)),
                    cub(pt(x + a, y1), pt(*x, y1 - b), pt(*x, y1 - ry)),
                    line(pt(*x, y + ry)),
                    cub(pt(*x, y + b), pt(x + a, *y), pt(x + rx, *y)),
                ],
            })
        }
        _ => None,
    }
}

/// Fits one half of a mirror-symmetric outline and reflects it, so both sides are identical.
fn fit_mirrored(s: &[Point], c: Point, axis: Point, refl: &Motion, o: &FitOptions) -> Option<ContourFit> {
    let nrm = Point::new(-axis.y, axis.x);
    let side = |p: Point| (p.x - c.x) * nrm.x + (p.y - c.y) * nrm.y;
    let n = s.len() - 1;
    let mut hits = Vec::new();
    for k in 0..n {
        let (a, b) = (side(s[k]), side(s[k + 1]));
        if (a < 0.0) != (b < 0.0) {
            let t = a / (a - b);
            hits.push((k, Point::new(s[k].x + (s[k + 1].x - s[k].x) * t, s[k].y + (s[k + 1].y - s[k].y) * t)));
        }
    }
    if hits.len() != 2 {
        return None;
    }
    let mut half = vec![hits[0].1];
    half.extend_from_slice(&s[hits[0].0 + 1..=hits[1].0]);
    half.push(hits[1].1);
    let mid = side(half[half.len() / 2]).signum();
    // Leaving the axis towards `mid`, coming back from it.
    let out_dir = Point::new(nrm.x * mid, nrm.y * mid);
    let back = Point::new(-out_dir.x, -out_dir.y);
    let f = fit_open_dirs(&half, o, Some((out_dir, back)))?;
    let r = move_fit(&f, refl);
    // Reflected copy runs from the first hit to the second as well: append it reversed.
    let rev = r.edge.reversed();
    let mut segs = f.edge.segments.clone();
    segs.extend(rev.segments);
    let mut e = FittedEdge { start: f.edge.start, segments: segs };
    let mut corners = f.corners;
    corners.extend(r.corners);
    // The outline may have a real corner on the axis (tip of a heart, peak of a roof).
    let n1 = f.edge.segments.len();
    let dir_in = seg_dirs(&e, n1 - 1).1;
    let dir_out = seg_dirs(&e, n1).0;
    let last = e.segments.len() - 1;
    let (end_in, start_out) = (seg_dirs(&e, last).1, seg_dirs(&e, 0).0);
    let bend = |a: Point, b: Point| (a.x * b.y - a.y * b.x).abs().atan2(a.x * b.x + a.y * b.y);
    let end_p = f.edge.end_point();
    if bend(dir_in, dir_out) > 0.25 {
        corners.push(CornerMark { p: end_p, sharp: true, radius: 0.0 });
    }
    if bend(end_in, start_out) > 0.25 {
        corners.push(CornerMark { p: e.start, sharp: true, radius: 0.0 });
    }
    // One straight stroke across the axis is one line, not two.
    if let (FittedSegment::Line { .. }, FittedSegment::Line { to }) = (e.segments[n1 - 1], e.segments[n1]) {
        if bend(dir_in, dir_out) < 0.02 {
            e.segments[n1 - 1] = FittedSegment::Line { to };
            e.segments.remove(n1);
        }
    }
    let last = e.segments.len() - 1;
    if let (FittedSegment::Line { .. }, FittedSegment::Line { to }) = (e.segments[last], e.segments[0]) {
        if bend(end_in, start_out) < 0.02 && last > 1 {
            e.segments[last] = FittedSegment::Line { to };
            e.segments.remove(0);
            e.start = to;
        }
    }
    Some(ContourFit { edge: e, corners })
}

fn seg_dirs(e: &FittedEdge, k: usize) -> (Point, Point) {
    let end = |s: FittedSegment| match s {
        FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
    };
    let a = if k == 0 { e.start } else { end(e.segments[k - 1]) };
    let u = |p: Point, q: Point| {
        let l = (q.x - p.x).hypot(q.y - p.y).max(1e-9);
        Point::new((q.x - p.x) / l, (q.y - p.y) / l)
    };
    match e.segments[k] {
        FittedSegment::Line { to } => (u(a, to), u(a, to)),
        FittedSegment::Cubic { c1, c2, to } => (u(a, c1), u(c2, to)),
    }
}

fn solve_one(sh: &Shape, o: &FitOptions, sw: &Switches, tol_prim: f64) -> Solved {
    let unit = o.unit;
    let mut s = sh.s.clone();
    let mut c = sh.c;
    let mut axes: Vec<(Point, Motion)> = Vec::new();
    let mut turn = None;
    if sw.symmetry && sh.per > 9.0 * unit {
        // Candidate axes: horizontal, vertical, both diagonals and the principal axis.
        let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
        for p in &sh.s {
            let (x, y) = (p.x - c.x, p.y - c.y);
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
        let pa = 0.5 * (2.0 * xy).atan2(xx - yy);
        let q = std::f64::consts::FRAC_PI_4;
        let mut cand = vec![0.0, 2.0 * q, q, 3.0 * q];
        if cand.iter().all(|&a| ((pa - a) / 1.0).sin().abs() > 0.03 && (pa - a).cos().abs() > 0.03) {
            cand.extend([pa, pa + 2.0 * q]);
        }
        for a in cand {
            let (s2, c2) = (2.0 * a).sin_cos();
            if let Some(m) = align(sh, sh, [c2, s2, s2, -c2], unit) {
                axes.push((Point::new(a.cos(), a.sin()), m));
            }
        }
        if axes.is_empty() {
            turn = align(sh, sh, ROTATIONS[2], unit);
        }
        if let Some(m) = turn {
            s = average(&s, &[(sh, m)]);
        } else if !axes.is_empty() {
            let v: Vec<(&Shape, Motion)> = axes.iter().take(2).map(|x| (sh, x.1)).collect();
            s = average(&s, &v);
        }
    }

    // A corner edit counts for the mirrored corners as well.
    let mut opts = o.clone();
    for m in axes.iter().map(|a| a.1).chain(turn) {
        let more: Vec<_> = opts.overrides.iter().map(|(p, v)| (m.apply(*p), *v)).collect();
        opts.overrides.extend(more);
    }
    let o = &opts;

    let loop_pts = &s[..s.len() - 1];
    let square = crate::square::outline(loop_pts, o);
    let right_angled = square.is_some();
    let traced = square.or_else(|| fit_closed(loop_pts, o));
    let mut primitive = None;
    if sw.primitives && !right_angled && matches!(o.mode, crate::contour::CornerMode::Auto) && o.overrides.is_empty() {
        // Four axis-parallel strokes meeting in sharp corners are a rectangle.
        if let Some(f) = &traced {
            primitive = as_rect(f);
        }
        if primitive.is_none() {
            let rel = 0.035 * sh.w.min(sh.h);
            // A hairline is within half a pixel of almost any thin shape: go by stroke width.
            let stroke = 2.0 * sh.area.abs() / sh.per.max(1e-9);
            let t = tol_prim.min(rel.max(0.18 * unit)).min((0.1 * stroke).max(0.05 * unit));
            primitive = match fit_whole_primitive(loop_pts, t, false) {
                Some(Primitive::Rect { x, y, width, height, rx, ry }) => {
                    // Blur rounds sharp corners by about a pixel; only larger radii are real.
                    let (rx, ry) = if rx < o.sharp_radius() { (0.0, 0.0) } else { (rx, ry) };
                    Some(Primitive::Rect { x, y, width, height, rx, ry })
                }
                Some(Primitive::Polygon { .. }) | Some(Primitive::Path { .. }) => None,
                p => p,
            };
        }
    }

    let mut fit = traced;
    if primitive.is_none() && !right_angled {
        // Halves meet in a fixed way on the axis, so an edited corner there needs the whole outline.
        let free = |(ax, m): &&(Point, Motion)| {
            let r = m.apply(c);
            let mid = Point::new(0.5 * (c.x + r.x), 0.5 * (c.y + r.y));
            o.overrides.iter().all(|(p, _)| ((p.x - mid.x) * ax.y - (p.y - mid.y) * ax.x).abs() > 2.5 * unit)
        };
        if let Some(&(ax, m)) = axes.iter().find(free) {
            // Axis position after alignment: a reflection maps the centroid across it.
            let r = m.apply(c);
            c = Point::new(0.5 * (c.x + r.x), 0.5 * (c.y + r.y));
            if let Some(f) = fit_mirrored(&s, c, ax, &m, o) {
                fit = Some(f);
            }
        }
    }
    let reach = 0.5 * sh.w.hypot(sh.h);
    let ends = axes
        .iter()
        .map(|(a, m)| {
            let r = m.apply(sh.c);
            let mid = Point::new(0.5 * (sh.c.x + r.x), 0.5 * (sh.c.y + r.y));
            let l = if a.x.abs() > 0.99 { 0.5 * sh.w } else if a.y.abs() > 0.99 { 0.5 * sh.h } else { reach };
            (
                Point::new(mid.x - a.x * l, mid.y - a.y * l),
                Point::new(mid.x + a.x * l, mid.y + a.y * l),
            )
        })
        .collect();
    if let Some(e) = primitive.as_ref().and_then(primitive_outline) {
        let corners = match primitive.as_ref().unwrap() {
            Primitive::Rect { x, y, width, height, rx, .. } => [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                .iter()
                .map(|(a, b)| CornerMark { p: Point::new(x + a * width, y + b * height), sharp: *rx < 1e-6, radius: *rx })
                .collect(),
            _ => Vec::new(),
        };
        fit = Some(ContourFit { edge: e, corners });
    }
    if primitive.is_none() && sw.primitives {
        primitive = fit.as_ref().and_then(as_polygon);
    }
    Solved { fit, primitive, axes: ends, turn_symmetric: turn.is_some(), group: None }
}

/// Only straight strokes and sharp corners.
fn as_polygon(f: &ContourFit) -> Option<Primitive> {
    if f.edge.segments.len() < 3 || f.corners.iter().any(|c| !c.sharp) {
        return None;
    }
    let line = |s: &FittedSegment| match s {
        FittedSegment::Line { to } => Some(*to),
        _ => None,
    };
    Some(Primitive::Polygon { points: f.edge.segments.iter().map(line).collect::<Option<_>>()? })
}

fn as_rect(f: &ContourFit) -> Option<Primitive> {
    if f.edge.segments.len() != 4 || f.corners.iter().any(|c| !c.sharp) {
        return None;
    }
    let mut p = vec![];
    for s in &f.edge.segments {
        match s {
            FittedSegment::Line { to } => p.push(*to),
            _ => return None,
        }
    }
    let ax = |a: Point, b: Point| (a.x - b.x).abs() < 1e-6 || (a.y - b.y).abs() < 1e-6;
    if !(0..4).all(|k| ax(p[k], p[(k + 1) % 4])) {
        return None;
    }
    let (x0, x1) = (p.iter().map(|q| q.x).fold(f64::MAX, f64::min), p.iter().map(|q| q.x).fold(f64::MIN, f64::max));
    let (y0, y1) = (p.iter().map(|q| q.y).fold(f64::MAX, f64::min), p.iter().map(|q| q.y).fold(f64::MIN, f64::max));
    Some(Primitive::Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 0.0, ry: 0.0 })
}

/// Noise estimate over all contours of the image.
pub fn image_noise<'a>(contours: impl Iterator<Item = (&'a [Point], bool)>, unit: f64) -> f64 {
    let mut v = Vec::new();
    for (p, closed) in contours {
        contour_noise(p, closed, unit, &mut v);
        if v.len() > 60_000 {
            break;
        }
    }
    if v.is_empty() {
        return 0.08 * unit;
    }
    let m = v.len() / 2;
    let med = *v.select_nth_unstable_by(m, f64::total_cmp).1;
    med.clamp(0.04 * unit, 0.3 * unit)
}

/// Solves all closed contours together. `switches[k]` can turn relations off per contour.
pub fn solve_closed(contours: &[&[Point]], o: &FitOptions, switches: &[Switches]) -> Vec<Solved> {
    let n = contours.len();
    let unit = o.unit;
    let shapes: Vec<Shape> = parallel(n, |k| describe(contours[k], unit));

    // Group equal outlines (translation and quarter turns).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| shapes[b].area.total_cmp(&shapes[a].area));
    let mut groups: Vec<(usize, Vec<(usize, Motion)>)> = Vec::new();
    let mut open_from = 0usize;
    for &k in &order {
        let s = &shapes[k];
        let usable = switches[k].repeats && s.per > 9.0 * unit;
        let mut hit = None;
        if usable {
            // Sorted by area: groups that are much larger can never match again.
            while open_from < groups.len() && shapes[groups[open_from].0].area > s.area + 0.35 * unit * s.per + 2.0 {
                open_from += 1;
            }
            'find: for g in open_from..groups.len() {
                let rep = groups[g].0;
                let r = &shapes[rep];
                // A shape with its own symmetry or shape setting gets its own outline.
                let same = switches[rep].symmetry == switches[k].symmetry && switches[rep].primitives == switches[k].primitives;
                if !same || !switches[rep].repeats || (r.per - s.per).abs() > 0.06 * r.per + unit {
                    continue;
                }
                for (q, rot) in ROTATIONS.iter().enumerate() {
                    let (w, h) = if q % 2 == 1 { (s.h, s.w) } else { (s.w, s.h) };
                    if (w - r.w).abs() > 1.1 * unit || (h - r.h).abs() > 1.1 * unit {
                        continue;
                    }
                    if let Some(m) = align(s, r, *rot, unit) {
                        hit = Some((g, m));
                        break 'find;
                    }
                }
            }
        }
        match hit {
            Some((g, m)) => groups[g].1.push((k, m)),
            None => groups.push((k, Vec::new())),
        }
    }

    let solved = parallel(groups.len(), |g| {
        let (rep, members) = &groups[g];
        let mut opts = FitOptions { overrides: switches[*rep].corners.clone(), ..o.clone() };
        // Corner edits on any copy apply to the shared outline.
        for (k, m) in members {
            opts.overrides.extend(switches[*k].corners.iter().map(|(p, v)| (m.apply(*p), *v)));
        }
        if members.is_empty() {
            return solve_one(&shapes[*rep], &opts, &switches[*rep], 0.45 * unit);
        }
        let others: Vec<(&Shape, Motion)> = members.iter().map(|(k, m)| (&shapes[*k], *m)).collect();
        let mean = average(&shapes[*rep].s, &others);
        solve_one(&describe(&mean[..mean.len() - 1], unit), &opts, &switches[*rep], 0.45 * unit)
    });

    let mut out: Vec<Solved> = vec![Solved::default(); n];
    let mut gid = 0usize;
    for ((rep, members), sol) in groups.iter().zip(solved) {
        let id = if members.is_empty() {
            None
        } else {
            gid += 1;
            Some(gid)
        };
        for (k, m) in members {
            let inv = m.inverse();
            out[*k] = Solved {
                fit: sol.fit.as_ref().map(|f| move_fit(f, &inv)),
                primitive: sol.primitive.as_ref().map(|p| move_primitive(p, &inv)),
                axes: sol.axes.iter().map(|(a, b)| (inv.apply(*a), inv.apply(*b))).collect(),
                turn_symmetric: sol.turn_symmetric,
                group: id,
            };
        }
        out[*rep] = Solved { group: id, ..sol };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_work_with_the_style_of_their_caller() {
        use crate::style::{self, Style};
        style::set(Style::Cartoon);
        style::set_scale(2);
        assert!(parallel(32, |_| (style::get(), style::scale())).iter().all(|s| *s == (Style::Cartoon, 2)));
        style::set(Style::Generic);
        style::set_scale(1);
    }
    use crate::contour::CornerMode;

    fn opts() -> FitOptions {
        FitOptions { px: 1.0, unit: 1.0, sigma: 0.08, blur: 0.45, mode: CornerMode::Auto, sharpness: 0.5, radius: 1.0, overrides: Vec::new(), tol: 0.0, ease: 1.0 }
    }

    fn all_on() -> Switches {
        Switches { repeats: true, symmetry: true, primitives: true, corners: Vec::new() }
    }

    /// Outline samples of a polygon whose corners were rounded by blur (radius `r`).
    fn blurred_polygon(p: &[(f64, f64)], r: f64, noise: f64, seed: u64) -> Vec<Point> {
        let mut out = Vec::new();
        let n = p.len();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for k in 0..n {
            let (a, b, c) = (p[(k + n - 1) % n], p[k], p[(k + 1) % n]);
            let u = |p: (f64, f64), q: (f64, f64)| {
                let l = (q.0 - p.0).hypot(q.1 - p.1);
                ((q.0 - p.0) / l, (q.1 - p.1) / l)
            };
            let (ub, uc) = (u(b, a), u(b, c));
            let l = (c.0 - b.0).hypot(c.1 - b.1);
            for q in 0..=4 {
                let t = q as f64 / 4.0;
                let (s1, s2) = ((1.0 - t) * (1.0 - t) * r, t * t * r);
                out.push(Point::new(b.0 + ub.0 * s1 + uc.0 * s2, b.1 + ub.1 * s1 + uc.1 * s2));
            }
            let mut d = r + 0.8;
            while d < l - r - 0.4 {
                out.push(Point::new(b.0 + uc.0 * d, b.1 + uc.1 * d));
                d += 0.8;
            }
        }
        for q in &mut out {
            for v in [&mut q.x, &mut q.y] {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *v += noise * ((state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0);
            }
        }
        out
    }

    const K: [(f64, f64); 11] = [
        (0.0, 0.0), (7.0, 0.0), (7.0, 20.0), (18.0, 10.0), (27.0, 10.0), (16.0, 20.5),
        (28.0, 38.0), (19.5, 38.0), (11.0, 25.5), (7.0, 29.5), (7.0, 38.0),
    ];

    #[test]
    fn letter_k_gets_exact_corners() {
        let mut k = K.to_vec();
        k.push((0.0, 38.0));
        let pts = blurred_polygon(&k, 1.0, 0.08, 7);
        let s = solve_closed(&[&pts], &opts(), &[all_on()]);
        let f = s[0].fit.as_ref().unwrap();
        assert_eq!(f.edge.segments.len(), 12, "{:?}", f.edge);
        assert!(f.edge.segments.iter().all(|s| matches!(s, FittedSegment::Line { .. })));
        for (x, y) in k {
            let d = f.corners.iter().map(|c| (c.p.x - x).hypot(c.p.y - y)).fold(f64::MAX, f64::min);
            assert!(d < 0.4, "corner ({x},{y}) is off by {d}");
        }
    }

    #[test]
    fn small_square_dot_is_a_rectangle() {
        for size in [6.0, 9.0, 14.0] {
            let pts = blurred_polygon(&[(3.0, 3.0), (3.0 + size, 3.0), (3.0 + size, 3.0 + size), (3.0, 3.0 + size)], 1.0, 0.06, 3);
            let s = solve_closed(&[&pts], &opts(), &[all_on()]);
            match s[0].primitive {
                Some(Primitive::Rect { x, width, rx, .. }) => {
                    assert!((x - 3.0).abs() < 0.2 && (width - size).abs() < 0.3 && rx < 1e-6);
                }
                ref p => panic!("size {size}: {p:?} {:?}", s[0].fit),
            }
        }
    }

    #[test]
    fn copies_and_quarter_turns_share_one_outline() {
        let mut k = K.to_vec();
        k.push((0.0, 38.0));
        let a = blurred_polygon(&k, 1.0, 0.1, 1);
        let moved: Vec<(f64, f64)> = k.iter().map(|p| (p.0 + 60.3, p.1 + 5.7)).collect();
        let turned: Vec<(f64, f64)> = k.iter().map(|p| (150.0 - p.1, p.0 + 20.0)).collect();
        let b = blurred_polygon(&moved, 1.0, 0.1, 2);
        let c = blurred_polygon(&turned, 1.0, 0.1, 3);
        let other = blurred_polygon(&[(0.0, 0.0), (28.0, 0.0), (28.0, 38.0), (0.0, 38.0)], 1.0, 0.1, 4);
        let s = solve_closed(&[&a, &b, &c, &other], &opts(), &vec![all_on(); 4]);
        assert!(s[0].group.is_some() && s[0].group == s[1].group && s[1].group == s[2].group);
        assert!(s[3].group.is_none());
        let n: Vec<usize> = s[..3].iter().map(|s| s.fit.as_ref().unwrap().edge.segments.len()).collect();
        assert!(n[0] == n[1] && n[1] == n[2]);
        // Every copy is drawn in its own place.
        for (s, first) in s[..3].iter().zip([k[0], moved[0], turned[0]]) {
            let Some(Primitive::Polygon { points }) = &s.primitive else { panic!("{:?}", s.primitive) };
            assert_eq!(points.len(), 12);
            assert!(points.iter().any(|p| (p.x - first.0).hypot(p.y - first.1) < 0.5));
        }
    }

    #[test]
    fn corner_overrides_round_and_sharpen() {
        let sq = blurred_polygon(&[(0.0, 0.0), (40.0, 0.0), (30.0, 25.0), (0.0, 25.0)], 1.0, 0.03, 9);
        let round = Switches { corners: vec![(Point::new(40.0, 0.0), false)], ..all_on() };
        let s = solve_closed(&[&sq], &opts(), &[round]);
        let f = s[0].fit.as_ref().unwrap();
        assert_eq!(f.corners.iter().filter(|c| !c.sharp).count(), 1);
        assert_eq!(f.edge.segments.iter().filter(|s| matches!(s, FittedSegment::Cubic { .. })).count(), 1);
    }

    #[test]
    fn edits_change_only_the_edited_shape() {
        let square = |x: f64, seed| blurred_polygon(&[(x, 0.0), (x + 30.0, 0.0), (x + 30.0, 30.0), (x, 30.0)], 1.0, 0.03, seed);
        let mut k = K.to_vec();
        k.push((0.0, 38.0));
        let letter: Vec<(f64, f64)> = k.iter().map(|p| (p.0, p.1 + 100.0)).collect();
        let (a, b, c) = (square(0.0, 1), square(60.0, 2), blurred_polygon(&letter, 1.0, 0.08, 7));
        let before = solve_closed(&[&a, &b, &c], &opts(), &vec![all_on(); 3]);
        assert!(before[0].group.is_some() && before[1].axes.len() >= 2);

        let round = Switches { corners: vec![(Point::new(7.0, 100.0), false)], ..all_on() };
        let after = solve_closed(&[&a, &b, &c], &opts(), &[all_on(), all_on(), round]);
        assert_eq!(after[2].fit.as_ref().unwrap().corners.iter().filter(|c| !c.sharp).count(), 1);
        for q in 0..2 {
            assert_eq!(format!("{:?}", before[q].fit), format!("{:?}", after[q].fit));
        }

        // Both ends of a kite's axis can be rounded too.
        let kite = blurred_polygon(&[(0.0, 20.0), (15.0, 0.0), (30.0, 20.0), (15.0, 60.0)], 1.0, 0.03, 5);
        let tip = Switches { corners: vec![(Point::new(15.0, 0.0), false)], ..all_on() };
        let s = solve_closed(&[&kite], &opts(), &[tip]);
        assert!(!s[0].axes.is_empty());
        assert_eq!(s[0].fit.as_ref().unwrap().corners.iter().filter(|c| !c.sharp).count(), 1);

        let no_symmetry = Switches { symmetry: false, ..all_on() };
        let s = solve_closed(&[&a, &b, &c], &opts(), &[all_on(), no_symmetry, all_on()]);
        assert!(s[1].axes.is_empty() && !s[0].axes.is_empty());
    }
}
