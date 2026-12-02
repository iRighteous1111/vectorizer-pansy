use crate::graph::GraphEdge;
use ir::{EngineConfig, PathSegment, Point};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FittedSegment {
    Line { to: Point },
    Cubic { c1: Point, c2: Point, to: Point },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FittedEdge {
    pub start: Point,
    pub segments: Vec<FittedSegment>,
}

impl FittedEdge {
    pub fn end_point(&self) -> Point {
        match self.segments.last() {
            Some(FittedSegment::Line { to }) => *to,
            Some(FittedSegment::Cubic { to, .. }) => *to,
            None => self.start,
        }
    }

    /// Exact geometric reversal so adjacent regions share identical boundaries with zero gap.
    pub fn reversed(&self) -> FittedEdge {
        if self.segments.is_empty() {
            return self.clone();
        }
        let mut starts = Vec::with_capacity(self.segments.len());
        let mut cur = self.start;
        for seg in &self.segments {
            starts.push(cur);
            cur = match *seg {
                FittedSegment::Line { to } => to,
                FittedSegment::Cubic { to, .. } => to,
            };
        }
        let new_start = cur;
        let mut rev_segs = Vec::with_capacity(self.segments.len());
        for i in (0..self.segments.len()).rev() {
            let prev = starts[i];
            match self.segments[i] {
                FittedSegment::Line { .. } => {
                    rev_segs.push(FittedSegment::Line { to: prev });
                }
                FittedSegment::Cubic { c1, c2, .. } => {
                    rev_segs.push(FittedSegment::Cubic {
                        c1: c2,
                        c2: c1,
                        to: prev,
                    });
                }
            }
        }
        FittedEdge {
            start: new_start,
            segments: rev_segs,
        }
    }

    pub fn append_to_path(&self, out: &mut Vec<PathSegment>, emit_move: bool) {
        if emit_move {
            out.push(PathSegment::MoveTo { to: self.start });
        }
        for seg in &self.segments {
            match *seg {
                FittedSegment::Line { to } => out.push(PathSegment::LineTo { to }),
                FittedSegment::Cubic { c1, c2, to } => out.push(PathSegment::CubicTo {
                    ctrl1: c1,
                    ctrl2: c2,
                    to,
                }),
            }
        }
    }
}

#[inline]
fn dist(a: Point, b: Point) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

#[inline]
fn add(a: Point, b: Point) -> Point {
    Point::new(a.x + b.x, a.y + b.y)
}

#[inline]
fn sub(a: Point, b: Point) -> Point {
    Point::new(a.x - b.x, a.y - b.y)
}

#[inline]
fn scale(a: Point, s: f64) -> Point {
    Point::new(a.x * s, a.y * s)
}

#[inline]
fn dot(a: Point, b: Point) -> f64 {
    a.x * b.x + a.y * b.y
}

fn normalize(v: Point) -> Point {
    let l = v.x.hypot(v.y);
    if l <= 1e-12 {
        Point::new(1.0, 0.0)
    } else {
        Point::new(v.x / l, v.y / l)
    }
}

fn point_line_dist(p: Point, a: Point, b: Point) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    if l2 <= 1e-12 {
        return dist(p, a);
    }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    dist(p, add(a, scale(ab, t)))
}

fn eval_cubic(p0: Point, p1: Point, p2: Point, p3: Point, t: f64) -> Point {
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

fn eval_cubic_d1(p0: Point, p1: Point, p2: Point, p3: Point, t: f64) -> Point {
    let mt = 1.0 - t;
    let a = 3.0 * mt * mt;
    let b = 6.0 * mt * t;
    let c = 3.0 * t * t;
    Point::new(
        (p1.x - p0.x) * a + (p2.x - p1.x) * b + (p3.x - p2.x) * c,
        (p1.y - p0.y) * a + (p2.y - p1.y) * b + (p3.y - p2.y) * c,
    )
}

fn eval_cubic_d2(p0: Point, p1: Point, p2: Point, p3: Point, t: f64) -> Point {
    let mt = 1.0 - t;
    let p01 = sub(p1, p0);
    let p12 = sub(p2, p1);
    let p23 = sub(p3, p2);
    Point::new(
        6.0 * mt * (p12.x - p01.x) + 6.0 * t * (p23.x - p12.x),
        6.0 * mt * (p12.y - p01.y) + 6.0 * t * (p23.y - p12.y),
    )
}

/// Multi-scale turning-angle corner detector that ignores 1px grid staircases.
fn detect_corners(pts: &[Point], is_closed: bool, smoothness: f32) -> Vec<usize> {
    let n = pts.len();
    if n < 7 {
        return if is_closed { vec![0] } else { vec![0, n - 1] };
    }
    let thresh_deg = 24.0 + smoothness.clamp(0.0, 1.0) as f64 * 36.0;
    let mut scores = vec![0.0f64; n];

    let start_i = if is_closed { 0 } else { 3 };
    let end_i = if is_closed { n } else { n.saturating_sub(3) };

    let angle_at = |i: usize, k: usize| -> Option<f64> {
        if !is_closed && (i < k || i + k >= n) {
            return None;
        }
        if is_closed && k * 2 >= n {
            return None;
        }
        let prev = pts[(i + n - k) % n];
        let cur = pts[i];
        let next = pts[(i + k) % n];
        let v1 = sub(cur, prev);
        let v2 = sub(next, cur);
        let l1 = v1.x.hypot(v1.y);
        let l2 = v2.x.hypot(v2.y);
        if l1 < 1.2 || l2 < 1.2 {
            return None;
        }
        let cos_a = (dot(v1, v2) / (l1 * l2)).clamp(-1.0, 1.0);
        Some(cos_a.acos().to_degrees())
    };

    for i in start_i..end_i {
        // Require consistency between medium (k=3/4) and macro (k=6/8) scales
        // so unit grid staircases on diagonal lines never trigger false corners.
        let fine = angle_at(i, 3).or_else(|| angle_at(i, 2)).unwrap_or(0.0);
        let mid = angle_at(i, 5).or_else(|| angle_at(i, 4)).unwrap_or(fine);
        let macro_s = angle_at(i, 8).or_else(|| angle_at(i, 6)).unwrap_or(mid);
        scores[i] = fine.min(mid).min(macro_s * 1.15);
    }

    // Non-maximum suppression in a 4-point window
    let mut corners = Vec::new();
    if !is_closed {
        corners.push(0);
    }
    for i in start_i..end_i {
        let s = scores[i];
        if s < thresh_deg {
            continue;
        }
        let mut is_peak = true;
        for d in 1usize..=4 {
            if is_closed {
                if scores[(i + n - d) % n] > s || scores[(i + d) % n] > s {
                    is_peak = false;
                    break;
                }
            } else {
                if i >= d && scores[i - d] > s {
                    is_peak = false;
                    break;
                }
                if i + d < n && scores[i + d] > s {
                    is_peak = false;
                    break;
                }
            }
        }
        if is_peak {
            if let Some(&last) = corners.last() {
                if i.abs_diff(last) <= 3 {
                    continue;
                }
            }
            corners.push(i);
        }
    }
    if !is_closed && corners.last().copied() != Some(n - 1) {
        corners.push(n - 1);
    }
    if is_closed && corners.is_empty() {
        corners.push(0);
    }
    corners
}

fn generate_cubic(pts: &[Point], u: &[f64], t_hat1: Point, t_hat2: Point) -> (Point, Point, Point, Point) {
    let n = pts.len();
    let p0 = pts[0];
    let p3 = pts[n - 1];

    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    let mut x0 = 0.0;
    let mut x1 = 0.0;

    for i in 0..n {
        let t = u[i];
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;

        let a1 = scale(t_hat1, b1);
        let a2 = scale(t_hat2, b2);
        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);

        let base = add(scale(p0, b0 + b1), scale(p3, b2 + b3));
        let rhs = sub(pts[i], base);
        x0 += dot(a1, rhs);
        x1 += dot(a2, rhs);
    }

    let det = c00 * c11 - c01 * c01;
    let chord = dist(p0, p3);
    let fallback = chord / 3.0;
    let (mut alpha1, mut alpha2) = if det.abs() > 1e-9 {
        let a1 = (c11 * x0 - c01 * x1) / det;
        let a2 = (c00 * x1 - c01 * x0) / det;
        (a1, a2)
    } else {
        (fallback, fallback)
    };

    let min_alpha = 1e-4 * chord;
    if alpha1 < min_alpha || alpha2 < min_alpha || alpha1 > chord * 1.5 || alpha2 > chord * 1.5 {
        alpha1 = fallback;
        alpha2 = fallback;
    }

    let c1 = add(p0, scale(t_hat1, alpha1));
    let c2 = add(p3, scale(t_hat2, alpha2));
    (p0, c1, c2, p3)
}

fn reparameterize(pts: &[Point], u: &mut [f64], bez: (Point, Point, Point, Point)) {
    let (p0, p1, p2, p3) = bez;
    for i in 1..pts.len().saturating_sub(1) {
        let q = eval_cubic(p0, p1, p2, p3, u[i]);
        let q1 = eval_cubic_d1(p0, p1, p2, p3, u[i]);
        let q2 = eval_cubic_d2(p0, p1, p2, p3, u[i]);
        let diff = sub(q, pts[i]);
        let num = dot(diff, q1);
        let den = dot(q1, q1) + dot(diff, q2);
        if den.abs() > 1e-9 {
            u[i] = (u[i] - num / den).clamp(0.0, 1.0);
        }
    }
}

fn fit_cubic_span(
    pts: &[Point],
    t_hat1: Point,
    t_hat2: Point,
    tol: f64,
    depth: usize,
    out: &mut Vec<FittedSegment>,
) {
    let n = pts.len();
    if n <= 2 {
        if n == 2 {
            out.push(FittedSegment::Line { to: pts[1] });
        }
        return;
    }

    // Check if a single straight line fits within line tolerance (strict MDL simplicity check)
    let mut max_line_err = 0.0f64;
    let mut sq_line_err = 0.0f64;
    for &p in &pts[1..(n - 1)] {
        let d = point_line_dist(p, pts[0], pts[n - 1]);
        max_line_err = max_line_err.max(d);
        sq_line_err += d * d;
    }
    let rms_line_err = (sq_line_err / (n - 2).max(1) as f64).sqrt();
    let chord_len = dist(pts[0], pts[n - 1]);
    if max_line_err <= tol * 0.65
        || (chord_len >= 12.0 && max_line_err <= 1.02 && rms_line_err <= 0.55)
    {
        out.push(FittedSegment::Line { to: pts[n - 1] });
        return;
    }

    // Chord-length parameterization
    let mut u = vec![0.0f64; n];
    for i in 1..n {
        u[i] = u[i - 1] + dist(pts[i - 1], pts[i]);
    }
    let total_len = u[n - 1].max(1e-9);
    for v in &mut u {
        *v /= total_len;
    }

    let mut bez = generate_cubic(pts, &u, t_hat1, t_hat2);
    let mut max_err = f64::MAX;
    let mut split_idx = n / 2;

    for _iter in 0..4 {
        max_err = 0.0;
        for i in 1..(n - 1) {
            let q = eval_cubic(bez.0, bez.1, bez.2, bez.3, u[i]);
            let e = dist(pts[i], q);
            if e > max_err {
                max_err = e;
                split_idx = i;
            }
        }
        if max_err <= tol {
            out.push(FittedSegment::Cubic {
                c1: bez.1,
                c2: bez.2,
                to: bez.3,
            });
            return;
        }
        if max_err > tol * 4.0 && depth < 6 {
            break;
        }
        reparameterize(pts, &mut u, bez);
        bez = generate_cubic(pts, &u, t_hat1, t_hat2);
    }

    if max_err <= tol * 1.15 || depth >= 6 || split_idx == 0 || split_idx >= n - 1 {
        out.push(FittedSegment::Cubic {
            c1: bez.1,
            c2: bez.2,
            to: bez.3,
        });
        return;
    }

    // G1 continuity: shared unit tangent at split point
    let t_center = normalize(sub(pts[split_idx + 1], pts[split_idx - 1]));
    let t_center_rev = scale(t_center, -1.0);
    fit_cubic_span(&pts[..=split_idx], t_hat1, t_center_rev, tol, depth + 1, out);
    fit_cubic_span(&pts[split_idx..], t_center, t_hat2, tol, depth + 1, out);
}

fn fit_pixel_polyline(pts: &[Point], is_closed: bool) -> FittedEdge {
    let mut simplified: Vec<Point> = Vec::with_capacity(pts.len());
    for &p in pts {
        if simplified.len() >= 2 {
            let a = simplified[simplified.len() - 2];
            let b = simplified[simplified.len() - 1];
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if cross.abs() < 1e-6 {
                simplified.pop();
            }
        }
        simplified.push(p);
    }
    if simplified.is_empty() {
        return FittedEdge {
            start: Point::new(0.0, 0.0),
            segments: Vec::new(),
        };
    }
    let start = simplified[0];
    let mut segments: Vec<FittedSegment> = simplified[1..]
        .iter()
        .map(|&to| FittedSegment::Line { to })
        .collect();
    if is_closed && dist(simplified[simplified.len() - 1], start) > 1e-6 {
        segments.push(FittedSegment::Line { to: start });
    }
    FittedEdge { start, segments }
}

/// Fits a `GraphEdge` (either an open junction-to-junction span or a closed loop)
/// into crisp lines and G1-continuous cubic Béziers.
pub fn fit_graph_edge(edge: &GraphEdge, cfg: &EngineConfig) -> FittedEdge {
    if cfg.profile == "pixel" {
        return fit_pixel_polyline(&edge.points, edge.is_closed);
    }

    let pts = &edge.points;
    if pts.len() < 2 {
        return FittedEdge {
            start: pts.first().copied().unwrap_or(Point::new(0.0, 0.0)),
            segments: Vec::new(),
        };
    }
    if pts.len() == 2 {
        return FittedEdge {
            start: pts[0],
            segments: vec![FittedSegment::Line { to: pts[1] }],
        };
    }

    let tol = (cfg.tolerance as f64 * 0.45).clamp(0.25, 2.5);
    let corners = detect_corners(pts, edge.is_closed, cfg.smoothness);
    let mut segments = Vec::new();

    if edge.is_closed {
        let n = pts.len();
        let c_len = corners.len();
        for ci in 0..c_len {
            let i0 = corners[ci];
            let i1 = corners[(ci + 1) % c_len];
            let mut span = Vec::new();
            let mut k = i0;
            loop {
                span.push(pts[k]);
                if k == i1 && span.len() > 1 {
                    break;
                }
                k = (k + 1) % n;
                if span.len() > n + 1 {
                    break;
                }
            }
            if span.len() >= 2 {
                let t1 = normalize(sub(span[1.min(span.len() - 1)], span[0]));
                let t2 = normalize(sub(span[span.len() - 2], span[span.len() - 1]));
                fit_cubic_span(&span, t1, t2, tol, 0, &mut segments);
            }
        }
        return FittedEdge {
            start: pts[corners[0]],
            segments,
        };
    }

    for w in corners.windows(2) {
        let i0 = w[0];
        let i1 = w[1];
        let span = &pts[i0..=i1];
        if span.len() >= 2 {
            let t1 = normalize(sub(span[1.min(span.len() - 1)], span[0]));
            let t2 = normalize(sub(span[span.len() - 2], span[span.len() - 1]));
            fit_cubic_span(span, t1, t2, tol, 0, &mut segments);
        }
    }

    FittedEdge {
        start: pts[0],
        segments,
    }
}
