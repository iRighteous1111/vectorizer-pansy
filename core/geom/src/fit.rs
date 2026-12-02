use crate::graph::GraphEdge;
use ir::{EngineConfig, PathSegment, Point, StructureHints};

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

/// Multi-scale turning-angle corner detector that combines sub-pixel geometry with optional AI hints.
fn detect_corners(
    pts: &[Point],
    is_closed: bool,
    smoothness: f32,
    hints: Option<&StructureHints>,
) -> Vec<usize> {
    let n = pts.len();
    if n < 5 {
        return if is_closed { vec![0] } else { vec![0, n - 1] };
    }
    let thresh_deg = 24.0 + smoothness.clamp(0.0, 1.0) as f64 * 36.0;
    let mut scores = vec![0.0f64; n];

    let start_i = if is_closed { 0 } else { 2 };
    let end_i = if is_closed { n } else { n.saturating_sub(2) };
    let k_mid = if n < 28 { 3 } else { 4 };
    let k_macro = if n < 40 { 5 } else { 6 };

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
        if l1 < 1.0 || l2 < 1.0 {
            return None;
        }
        let cos_a = (dot(v1, v2) / (l1 * l2)).clamp(-1.0, 1.0);
        Some(cos_a.acos().to_degrees())
    };

    for i in start_i..end_i {
        let fine = angle_at(i, 2).unwrap_or(0.0);
        let mid = angle_at(i, k_mid).or_else(|| angle_at(i, 3)).unwrap_or(fine);
        let macro_s = if k_macro * 2 < n / 2 {
            angle_at(i, k_macro).unwrap_or(mid) * 1.15
        } else {
            mid * 1.15
        };
        let mut score = fine.min(mid).min(macro_s);
        if let Some(h) = hints {
            let c_prob = h.sample_corner(pts[i].x, pts[i].y);
            if c_prob > 0.45 && fine >= 18.0 {
                score += (c_prob as f64 - 0.35) * 28.0;
            } else if c_prob < 0.12 {
                score *= 0.88;
            }
        }
        scores[i] = score;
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

fn mean_straight_prob(pts: &[Point], hints: Option<&StructureHints>) -> Option<f32> {
    let h = hints?;
    if pts.is_empty() {
        return None;
    }
    let idxs = [
        0,
        pts.len() / 4,
        pts.len() / 2,
        (3 * pts.len()) / 4,
        pts.len() - 1,
    ];
    let sum: f32 = idxs
        .iter()
        .map(|&i| h.sample_straight(pts[i].x, pts[i].y))
        .sum();
    Some(sum / idxs.len() as f32)
}

fn estimate_start_tangent(pts: &[Point]) -> Point {
    let base = normalize(sub(pts[1], pts[0]));
    let weights = [1.0, 0.8, 0.6, 0.4];
    let mut acc = base;
    for (idx, &wt) in weights.iter().enumerate().skip(1) {
        let k = idx + 1;
        if k >= pts.len() {
            break;
        }
        let v = sub(pts[k], pts[0]);
        let l = v.x.hypot(v.y);
        if l < 1e-6 {
            continue;
        }
        let u = Point::new(v.x / l, v.y / l);
        if dot(u, base).clamp(-1.0, 1.0).acos().to_degrees() > 25.0 {
            break;
        }
        acc = add(acc, scale(u, wt));
    }
    normalize(acc)
}

fn estimate_end_tangent(pts: &[Point]) -> Point {
    let n = pts.len();
    let base = normalize(sub(pts[n - 2], pts[n - 1]));
    let weights = [1.0, 0.8, 0.6, 0.4];
    let mut acc = base;
    for (idx, &wt) in weights.iter().enumerate().skip(1) {
        let k = idx + 1;
        if k >= n {
            break;
        }
        let v = sub(pts[n - 1 - k], pts[n - 1]);
        let l = v.x.hypot(v.y);
        if l < 1e-6 {
            continue;
        }
        let u = Point::new(v.x / l, v.y / l);
        if dot(u, base).clamp(-1.0, 1.0).acos().to_degrees() > 25.0 {
            break;
        }
        acc = add(acc, scale(u, wt));
    }
    normalize(acc)
}

fn fit_cubic_span(
    pts: &[Point],
    t_hat1: Point,
    t_hat2: Point,
    tol: f64,
    depth: usize,
    hints: Option<&StructureHints>,
    out: &mut Vec<FittedSegment>,
) {
    let n = pts.len();
    if n <= 2 {
        if n == 2 {
            out.push(FittedSegment::Line { to: pts[1] });
        }
        return;
    }

    // Check if a single straight line fits within modulated MDL tolerance
    let mut max_line_err = 0.0f64;
    for &p in &pts[1..(n - 1)] {
        max_line_err = max_line_err.max(point_line_dist(p, pts[0], pts[n - 1]));
    }
    let line_factor = match mean_straight_prob(pts, hints) {
        Some(p) if p > 0.72 => 0.78,
        Some(p) if p < 0.25 => 0.48,
        _ => 0.65,
    };
    if max_line_err <= tol * line_factor {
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
        if max_err > tol * 4.0 && depth < 8 {
            break;
        }
        reparameterize(pts, &mut u, bez);
        bez = generate_cubic(pts, &u, t_hat1, t_hat2);
    }

    if max_err <= tol * 1.15 || depth >= 8 || split_idx == 0 || split_idx >= n - 1 {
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
    fit_cubic_span(
        &pts[..=split_idx],
        t_hat1,
        t_center_rev,
        tol,
        depth + 1,
        hints,
        out,
    );
    fit_cubic_span(
        &pts[split_idx..],
        t_center,
        t_hat2,
        tol,
        depth + 1,
        hints,
        out,
    );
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

fn smooth_noisy_polyline(pts: &[Point], is_closed: bool) -> Vec<Point> {
    let n = pts.len();
    if n < 5 {
        return pts.to_vec();
    }
    let mut out = pts.to_vec();
    if is_closed {
        for i in 0..n {
            let p = pts[(i + n - 1) % n];
            let c = pts[i];
            let q = pts[(i + 1) % n];
            out[i] = Point::new(0.25 * p.x + 0.5 * c.x + 0.25 * q.x, 0.25 * p.y + 0.5 * c.y + 0.25 * q.y);
        }
    } else {
        for i in 1..(n - 1) {
            let p = pts[i - 1];
            let c = pts[i];
            let q = pts[i + 1];
            out[i] = Point::new(0.25 * p.x + 0.5 * c.x + 0.25 * q.x, 0.25 * p.y + 0.5 * c.y + 0.25 * q.y);
        }
    }
    out
}

fn seg_end(s: FittedSegment) -> Point {
    match s {
        FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
    }
}

fn sample_segment(p0: Point, seg: FittedSegment, samples: usize, out: &mut Vec<Point>) {
    match seg {
        FittedSegment::Line { to } => {
            for k in 1..=samples {
                let t = k as f64 / samples as f64;
                out.push(Point::new(p0.x + (to.x - p0.x) * t, p0.y + (to.y - p0.y) * t));
            }
        }
        FittedSegment::Cubic { c1, c2, to } => {
            for k in 1..=samples {
                let t = k as f64 / samples as f64;
                out.push(eval_cubic(p0, c1, c2, to, t));
            }
        }
    }
}

fn seg_tangents(p0: Point, seg: FittedSegment) -> (Point, Point) {
    match seg {
        FittedSegment::Line { to } => {
            let t = normalize(sub(to, p0));
            (t, t)
        }
        FittedSegment::Cubic { c1, c2, to } => {
            let t_start = if dist(p0, c1) > 1e-6 {
                normalize(sub(c1, p0))
            } else {
                normalize(sub(to, p0))
            };
            let t_end = if dist(c2, to) > 1e-6 {
                normalize(sub(to, c2))
            } else {
                normalize(sub(to, p0))
            };
            (t_start, t_end)
        }
    }
}

/// Post-fit simplification:
/// 1. Converts nearly-straight Cubics into Lines.
/// 2. Merges consecutive collinear Lines.
/// 3. Merges consecutive smooth G1 Cubic pairs when a single Cubic stays within `tol * 0.90`.
fn simplify_segments(start: Point, mut segs: Vec<FittedSegment>, tol: f64) -> Vec<FittedSegment> {
    if segs.is_empty() {
        return segs;
    }

    // 1. Nearly-straight cubics -> lines
    let mut cur = start;
    for s in &mut segs {
        if let FittedSegment::Cubic { c1, c2, to } = *s {
            if point_line_dist(c1, cur, to) <= tol * 0.5 && point_line_dist(c2, cur, to) <= tol * 0.5
            {
                *s = FittedSegment::Line { to };
            }
        }
        cur = seg_end(*s);
    }

    // 2. Iterative pairwise merging (collinear lines + smooth cubic pairs)
    loop {
        let mut merged_any = false;
        let mut next = Vec::with_capacity(segs.len());
        let mut p0 = start;
        let mut i = 0usize;

        while i < segs.len() {
            if i + 1 < segs.len() {
                let s1 = segs[i];
                let s2 = segs[i + 1];
                let p1 = seg_end(s1);
                let p2 = seg_end(s2);

                // Merge collinear consecutive lines
                if matches!(s1, FittedSegment::Line { .. })
                    && matches!(s2, FittedSegment::Line { .. })
                    && point_line_dist(p1, p0, p2) <= tol * 0.55
                {
                    next.push(FittedSegment::Line { to: p2 });
                    p0 = p2;
                    i += 2;
                    merged_any = true;
                    continue;
                }

                // Merge consecutive smooth curves when junction tangent angle < 20 deg
                let (t_in1, t_out1) = seg_tangents(p0, s1);
                let (t_in2, t_out2) = seg_tangents(p1, s2);
                let cos_j = dot(t_out1, t_in2).clamp(-1.0, 1.0);
                if cos_j.acos().to_degrees() < 20.0 && dist(p0, p2) > 1.0 {
                    let mut samples = Vec::with_capacity(13);
                    samples.push(p0);
                    sample_segment(p0, s1, 6, &mut samples);
                    sample_segment(p1, s2, 6, &mut samples);

                    let n = samples.len();
                    let mut u = vec![0.0f64; n];
                    for k in 1..n {
                        u[k] = u[k - 1] + dist(samples[k - 1], samples[k]);
                    }
                    let total_len = u[n - 1].max(1e-9);
                    for v in &mut u {
                        *v /= total_len;
                    }

                    let t2_rev = scale(t_out2, -1.0);
                    let mut bez = generate_cubic(&samples, &u, t_in1, t2_rev);
                    for _ in 0..3 {
                        reparameterize(&samples, &mut u, bez);
                        bez = generate_cubic(&samples, &u, t_in1, t2_rev);
                    }
                    let mut max_err = 0.0f64;
                    for k in 1..(n - 1) {
                        let q = eval_cubic(bez.0, bez.1, bez.2, bez.3, u[k]);
                        max_err = max_err.max(dist(samples[k], q));
                    }
                    if max_err <= tol * 0.90 {
                        next.push(FittedSegment::Cubic {
                            c1: bez.1,
                            c2: bez.2,
                            to: p2,
                        });
                        p0 = p2;
                        i += 2;
                        merged_any = true;
                        continue;
                    }
                }
            }

            next.push(segs[i]);
            p0 = seg_end(segs[i]);
            i += 1;
        }

        segs = next;
        if !merged_any {
            break;
        }
    }

    // Gentle axis-alignment snap on non-junction internal vertices
    let mut cur_a = start;
    for i in 0..segs.len().saturating_sub(1) {
        if let FittedSegment::Line { to } = segs[i] {
            let mut next_to = to;
            if dist(cur_a, to) > 6.0 {
                if (to.x - cur_a.x).abs() < 0.20 {
                    next_to.x = cur_a.x;
                } else if (to.y - cur_a.y).abs() < 0.20 {
                    next_to.y = cur_a.y;
                }
            }
            segs[i] = FittedSegment::Line { to: next_to };
            cur_a = next_to;
        } else {
            cur_a = seg_end(segs[i]);
        }
    }

    segs
}

/// Fits a `GraphEdge` (either an open junction-to-junction span or a closed loop)
/// into crisp lines and G1-continuous cubic Béziers, guided by optional AI structure hints.
pub fn fit_graph_edge(
    edge: &GraphEdge,
    cfg: &EngineConfig,
    is_noisy: bool,
    hints: Option<&StructureHints>,
) -> FittedEdge {
    if cfg.profile == "pixel" {
        return fit_pixel_polyline(&edge.points, edge.is_closed);
    }

    let raw_pts = &edge.points;
    if raw_pts.len() < 2 {
        return FittedEdge {
            start: raw_pts.first().copied().unwrap_or(Point::new(0.0, 0.0)),
            segments: Vec::new(),
        };
    }
    if raw_pts.len() == 2 {
        return FittedEdge {
            start: raw_pts[0],
            segments: vec![FittedSegment::Line { to: raw_pts[1] }],
        };
    }

    let smoothed_buf;
    let pts: &[Point] = if is_noisy && !edge.touches_border && raw_pts.len() >= 5 {
        smoothed_buf = smooth_noisy_polyline(raw_pts, edge.is_closed);
        &smoothed_buf
    } else {
        raw_pts
    };

    let mut tol = (cfg.tolerance as f64 * 0.20).clamp(0.15, 1.4);
    if is_noisy {
        tol *= 1.45;
    }

    let corners = detect_corners(pts, edge.is_closed, cfg.smoothness, hints);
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
                let t1 = estimate_start_tangent(&span);
                let t2 = estimate_end_tangent(&span);
                fit_cubic_span(&span, t1, t2, tol, 0, hints, &mut segments);
            }
        }
        let start = pts[corners[0]];
        let simplified = simplify_segments(start, segments, tol);
        return FittedEdge {
            start,
            segments: simplified,
        };
    }

    for w in corners.windows(2) {
        let i0 = w[0];
        let i1 = w[1];
        let span = &pts[i0..=i1];
        if span.len() >= 2 {
            let t1 = estimate_start_tangent(span);
            let t2 = estimate_end_tangent(span);
            fit_cubic_span(span, t1, t2, tol, 0, hints, &mut segments);
        }
    }

    let start = pts[0];
    let simplified = simplify_segments(start, segments, tol);
    FittedEdge {
        start,
        segments: simplified,
    }
}
