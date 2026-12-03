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

fn walk_arc(pts: &[Point], start: usize, dir: isize, target_dist: f64, is_closed: bool) -> Option<Point> {
    let n = pts.len();
    if n < 2 {
        return None;
    }
    let mut acc = 0.0f64;
    let mut cur_i = start;
    let max_steps = if is_closed { n / 2 } else { n };
    for _ in 0..max_steps {
        let next_i = if dir > 0 {
            if cur_i + 1 < n {
                cur_i + 1
            } else if is_closed {
                0
            } else {
                return None;
            }
        } else if cur_i > 0 {
            cur_i - 1
        } else if is_closed {
            n - 1
        } else {
            return None;
        };
        let step = dist(pts[cur_i], pts[next_i]);
        if acc + step >= target_dist && step > 1e-9 {
            let rem = (target_dist - acc) / step;
            return Some(Point::new(
                pts[cur_i].x + (pts[next_i].x - pts[cur_i].x) * rem,
                pts[cur_i].y + (pts[next_i].y - pts[cur_i].y) * rem,
            ));
        }
        acc += step;
        cur_i = next_i;
    }
    None
}

/// Curvature-excess multi-scale arc-length corner detector combining sub-pixel geometry with AI hints.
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
    let thresh_deg = 22.0 + smoothness.clamp(0.0, 1.0) as f64 * 26.0;
    let mut scores = vec![0.0f64; n];
    let mut mid_angles = vec![0.0f64; n];
    let mut raw_angs = vec![0.0f64; n];
    let mut fine_angs = vec![0.0f64; n];
    let mut cum_arc = vec![0.0f64; n];
    for i in 1..n {
        cum_arc[i] = cum_arc[i - 1] + dist(pts[i - 1], pts[i]);
    }
    let total_arc = if is_closed {
        cum_arc[n - 1] + dist(pts[n - 1], pts[0])
    } else {
        cum_arc[n - 1]
    };

    let start_i = if is_closed { 0 } else { 2 };
    let end_i = if is_closed { n } else { n.saturating_sub(2) };

    let angle_arc = |i: usize, d_arc: f64| -> Option<f64> {
        let prev = walk_arc(pts, i, -1, d_arc, is_closed)?;
        let next = walk_arc(pts, i, 1, d_arc, is_closed)?;
        let cur = pts[i];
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

    let angle_idx = |i: usize, k: usize| -> Option<f64> {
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
        let a_fine = if n < 14 {
            angle_idx(i, 2).unwrap_or(0.0)
        } else {
            angle_arc(i, 2.2).or_else(|| angle_idx(i, 2)).unwrap_or(0.0)
        };
        let a_mid = angle_arc(i, 4.5).unwrap_or(a_fine);
        let a_macro = if total_arc >= 20.0 {
            angle_arc(i, 8.0).unwrap_or(a_mid)
        } else {
            a_mid
        };
        fine_angs[i] = a_fine;
        mid_angles[i] = a_mid;
        raw_angs[i] = a_mid.max(a_macro * 0.92).min(a_fine * 1.9 + 14.0);
    }

    let arc_sep = |a: usize, b: usize| -> f64 {
        let raw = (cum_arc[a] - cum_arc[b]).abs();
        if is_closed {
            raw.min((total_arc - raw).abs())
        } else {
            raw
        }
    };

    let find_offset = |i: usize, dir: isize, target: f64| -> usize {
        let mut cur_i = i;
        for _ in 0..16 {
            let nxt = if dir > 0 {
                if cur_i + 1 < n {
                    cur_i + 1
                } else if is_closed {
                    0
                } else {
                    break;
                }
            } else if cur_i > 0 {
                cur_i - 1
            } else if is_closed {
                n - 1
            } else {
                break;
            };
            cur_i = nxt;
            if arc_sep(i, cur_i) >= target || cur_i == i {
                break;
            }
        }
        cur_i
    };

    for i in start_i..end_i {
        let back_i = find_offset(i, -1, 5.0);
        let fwd_i = find_offset(i, 1, 5.0);
        let base_curv = 0.5 * (mid_angles[back_i] + mid_angles[fwd_i]);
        let mut score = (raw_angs[i] - base_curv * 0.75).max(0.0);
        if fine_angs[i] >= 65.0 && mid_angles[i] >= 55.0 {
            score = score.max(mid_angles[i] * 0.95);
        }
        if let Some(h) = hints {
            let c_prob = h.sample_corner(pts[i].x, pts[i].y);
            if c_prob > 0.45 && raw_angs[i] >= 24.0 {
                score += (c_prob as f64 - 0.35) * 28.0;
            } else if c_prob < 0.12 {
                score *= 0.85;
            }
        }
        scores[i] = score;
    }

    // Non-maximum suppression within 3.5px arc-length window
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
        for d in 1..=(n / 2).min(12) {
            if is_closed {
                let li = (i + n - d) % n;
                let ri = (i + d) % n;
                if (arc_sep(i, li) <= 3.5 && scores[li] > s)
                    || (arc_sep(i, ri) <= 3.5 && scores[ri] > s)
                {
                    is_peak = false;
                    break;
                }
            } else {
                if i >= d && arc_sep(i, i - d) <= 3.5 && scores[i - d] > s {
                    is_peak = false;
                    break;
                }
                if i + d < n && arc_sep(i, i + d) <= 3.5 && scores[i + d] > s {
                    is_peak = false;
                    break;
                }
            }
        }
        if is_peak {
            if let Some(&last) = corners.last() {
                if arc_sep(i, last) < 3.5 {
                    continue;
                }
            }
            if is_closed && !corners.is_empty() && arc_sep(i, corners[0]) < 3.5 {
                continue;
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

/// Extrapolate sharp geometric apexes from flanking tangent legs so AA/blur corner fillets
/// become crisp razor vertices.
fn sharpen_corner_vertices(
    pts: &[Point],
    corners: &[usize],
    is_closed: bool,
    touches_border: bool,
) -> Vec<Point> {
    let mut out = pts.to_vec();
    let n = pts.len();
    if touches_border || n < 10 || (is_closed && corners.len() < 2) {
        return out;
    }

    for &c in corners {
        if !is_closed && (c == 0 || c == n - 1) {
            continue;
        }
        let (Some(p_in_a), Some(p_in_b), Some(p_out_b), Some(p_out_a)) = (
            walk_arc(pts, c, -1, 5.5, is_closed),
            walk_arc(pts, c, -1, 2.2, is_closed),
            walk_arc(pts, c, 1, 2.2, is_closed),
            walk_arc(pts, c, 1, 5.5, is_closed),
        ) else {
            continue;
        };

        let d_in = normalize(sub(p_in_b, p_in_a));
        let d_out = normalize(sub(p_out_b, p_out_a));
        let turn_deg = dot(d_in, scale(d_out, -1.0)).clamp(-1.0, 1.0).acos().to_degrees();
        let denom = d_in.x * d_out.y - d_in.y * d_out.x;
        if turn_deg < 35.0 || denom.abs() <= 0.15 {
            continue;
        }

        let rx = p_out_b.x - p_in_b.x;
        let ry = p_out_b.y - p_in_b.y;
        let s = (rx * d_out.y - ry * d_out.x) / denom;
        let u = (rx * d_in.y - ry * d_in.x) / denom;
        let max_ext = if turn_deg >= 100.0 { 3.0 } else { 1.8 };
        if s > 0.0 && u > 0.0 && s <= max_ext + 2.4 && u <= max_ext + 2.4 {
            let apex = add(p_in_b, scale(d_in, s));
            if dist(apex, pts[c]) <= max_ext {
                out[c] = apex;
                if is_closed {
                    let prev_i = (c + n - 1) % n;
                    let next_i = (c + 1) % n;
                    out[prev_i] = scale(add(p_in_b, apex), 0.5);
                    out[next_i] = scale(add(apex, p_out_b), 0.5);
                } else {
                    if c >= 1 {
                        out[c - 1] = scale(add(p_in_b, apex), 0.5);
                    }
                    if c + 1 < n {
                        out[c + 1] = scale(add(apex, p_out_b), 0.5);
                    }
                }
            }
        }
    }

    out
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

    // Check if a single straight line fits within strict modulated MDL tolerance
    // and endpoints share consistent direction (< 14 deg turn) so curves never flatten to chords.
    let mut max_line_err = 0.0f64;
    for &p in &pts[1..(n - 1)] {
        max_line_err = max_line_err.max(point_line_dist(p, pts[0], pts[n - 1]));
    }
    let span_turn = dot(t_hat1, scale(t_hat2, -1.0)).clamp(-1.0, 1.0).acos().to_degrees();
    let line_factor = match mean_straight_prob(pts, hints) {
        Some(p) if p > 0.75 => 0.58,
        Some(p) if p < 0.30 => 0.30,
        _ => 0.42,
    };
    if max_line_err <= (tol * line_factor).min(0.22) && span_turn < 14.0 {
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

    // 1. Nearly-straight cubics -> lines (strict guard so shallow arcs stay curves)
    let line_thresh = (tol * 0.32).min(0.15);
    let mut cur = start;
    for s in &mut segs {
        if let FittedSegment::Cubic { c1, c2, to } = *s {
            if point_line_dist(c1, cur, to) <= line_thresh
                && point_line_dist(c2, cur, to) <= line_thresh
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

                // Merge consecutive smooth curves when junction tangent angle < 24 deg
                let (t_in1, t_out1) = seg_tangents(p0, s1);
                let (t_in2, t_out2) = seg_tangents(p1, s2);
                let cos_j = dot(t_out1, t_in2).clamp(-1.0, 1.0);
                if cos_j.acos().to_degrees() < 24.0 && dist(p0, p2) > 1.0 {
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
                    if max_err <= tol * 0.98 {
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

/// Corner-preserving Taubin smoothing (`lambda = 0.45, mu = -0.46`, zero area shrinkage)
/// clamped strictly within `max_disp` px of the raw sub-pixel contour.
fn taubin_fair_span(pts: &[Point], cyclic: bool, max_disp: f64, iters: usize) -> Vec<Point> {
    let n = pts.len();
    if n < 6 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    let mut tmp = pts.to_vec();
    let start = if cyclic { 0 } else { 1 };
    let end = if cyclic { n } else { n - 1 };

    let step = |src: &[Point], dst: &mut [Point], orig: &[Point], wt: f64| {
        for i in start..end {
            let prev = if i == 0 { src[n - 1] } else { src[i - 1] };
            let next = if i + 1 == n { src[0] } else { src[i + 1] };
            let avg_x = 0.5 * (prev.x + next.x);
            let avg_y = 0.5 * (prev.y + next.y);
            let mut nx = src[i].x + wt * (avg_x - src[i].x);
            let mut ny = src[i].y + wt * (avg_y - src[i].y);
            let dx = nx - orig[i].x;
            let dy = ny - orig[i].y;
            let d = dx.hypot(dy);
            if d > max_disp {
                let s = max_disp / d;
                nx = orig[i].x + dx * s;
                ny = orig[i].y + dy * s;
            }
            dst[i] = Point::new(nx, ny);
        }
    };

    for _ in 0..iters {
        step(&cur, &mut tmp, pts, 0.45);
        step(&tmp, &mut cur, pts, -0.46);
    }
    cur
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

    let mut tol = (cfg.tolerance as f64 * (0.14 + 0.12 * cfg.smoothness as f64)).clamp(0.15, 1.3);
    if is_noisy {
        tol *= 1.25;
    }
    let (fair_iters, max_fair_disp) = if is_noisy { (3usize, 0.45) } else { (2usize, 0.22) };

    let corners = detect_corners(pts, edge.is_closed, cfg.smoothness, hints);
    let sharp = sharpen_corner_vertices(pts, &corners, edge.is_closed, edge.touches_border);
    let mut segments = Vec::new();

    if edge.is_closed {
        let n = sharp.len();
        let c_len = corners.len();
        if c_len == 1 && !edge.touches_border && n >= 10 {
            let faired = taubin_fair_span(&sharp, true, max_fair_disp, fair_iters);
            let mut loop_pts = Vec::with_capacity(n + 1);
            loop_pts.extend_from_slice(&faired[corners[0]..]);
            loop_pts.extend_from_slice(&faired[..corners[0]]);
            loop_pts.push(faired[corners[0]]);
            let t1 = estimate_start_tangent(&loop_pts);
            let t2 = estimate_end_tangent(&loop_pts);
            fit_cubic_span(&loop_pts, t1, t2, tol, 0, hints, &mut segments);
            let start = loop_pts[0];
            let simplified = simplify_segments(start, segments, tol);
            return FittedEdge {
                start,
                segments: simplified,
            };
        }

        for ci in 0..c_len {
            let i0 = corners[ci];
            let i1 = corners[(ci + 1) % c_len];
            let mut span = Vec::new();
            let mut k = i0;
            loop {
                span.push(sharp[k]);
                if k == i1 && span.len() > 1 {
                    break;
                }
                k = (k + 1) % n;
                if span.len() > n + 1 {
                    break;
                }
            }
            if span.len() >= 2 {
                let faired = if !edge.touches_border && span.len() >= 6 {
                    taubin_fair_span(&span, false, max_fair_disp, fair_iters)
                } else {
                    span
                };
                let t1 = estimate_start_tangent(&faired);
                let t2 = estimate_end_tangent(&faired);
                fit_cubic_span(&faired, t1, t2, tol, 0, hints, &mut segments);
            }
        }
        let start = sharp[corners[0]];
        let simplified = simplify_segments(start, segments, tol);
        return FittedEdge {
            start,
            segments: simplified,
        };
    }

    for w in corners.windows(2) {
        let i0 = w[0];
        let i1 = w[1];
        let span = &sharp[i0..=i1];
        if span.len() >= 2 {
            let faired = if !edge.touches_border && span.len() >= 6 {
                taubin_fair_span(span, false, max_fair_disp, fair_iters)
            } else {
                span.to_vec()
            };
            let t1 = estimate_start_tangent(&faired);
            let t2 = estimate_end_tangent(&faired);
            fit_cubic_span(&faired, t1, t2, tol, 0, hints, &mut segments);
        }
    }

    let start = sharp[0];
    let simplified = simplify_segments(start, segments, tol);
    FittedEdge {
        start,
        segments: simplified,
    }
}
