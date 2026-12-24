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

    /// Nodes where the outline changes direction abruptly.
    pub fn corner_points(&self, closed: bool) -> Vec<Point> {
        let n = self.segments.len();
        let mut p = self.start;
        let mut dirs = Vec::with_capacity(n);
        for &s in &self.segments {
            dirs.push(seg_tangents(p, s));
            p = seg_end(s);
        }
        let last = if closed { n } else { n.saturating_sub(1) };
        (0..last)
            .filter(|&k| n > 1 && dot(dirs[k].1, dirs[(k + 1) % n].0) < 0.9)
            .map(|k| seg_end(self.segments[k]))
            .collect()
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

pub(crate) fn eval_cubic(p0: Point, p1: Point, p2: Point, p3: Point, t: f64) -> Point {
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
    thresh_offset: f64,
) -> Vec<usize> {
    let n = pts.len();
    if n < 5 {
        return if is_closed { vec![0] } else { vec![0, n - 1] };
    }
    let thresh_deg = 22.0 + smoothness.clamp(0.0, 1.0) as f64 * 26.0 + thresh_offset;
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

/// Indices reached walking from `c` in `dir` along the contour, with cumulative arc length,
/// up to `max_arc` (exclusive of `c` itself).
fn arc_walk(pts: &[Point], c: usize, dir: isize, max_arc: f64, is_closed: bool) -> Vec<(usize, f64)> {
    let n = pts.len();
    let mut out = Vec::new();
    let mut acc = 0.0;
    let mut cur = c;
    for _ in 0..n {
        let nxt = if dir > 0 {
            if cur + 1 < n {
                cur + 1
            } else if is_closed {
                0
            } else {
                break;
            }
        } else if cur > 0 {
            cur - 1
        } else if is_closed {
            n - 1
        } else {
            break;
        };
        if nxt == c {
            break;
        }
        acc += dist(pts[cur], pts[nxt]);
        if acc > max_arc {
            break;
        }
        out.push((nxt, acc));
        cur = nxt;
    }
    out
}

/// Least-squares (PCA) line through `ps`, oriented from `ps[0]` toward `ps[last]`.
fn fit_leg(ps: &[Point]) -> Option<(Point, Point)> {
    if ps.len() < 2 {
        return None;
    }
    let n = ps.len() as f64;
    let cx = ps.iter().map(|p| p.x).sum::<f64>() / n;
    let cy = ps.iter().map(|p| p.y).sum::<f64>() / n;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in ps {
        let dx = p.x - cx;
        let dy = p.y - cy;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let mut d = Point::new(theta.cos(), theta.sin());
    let span = sub(ps[ps.len() - 1], ps[0]);
    if dot(d, span) < 0.0 {
        d = scale(d, -1.0);
    }
    if span.x.hypot(span.y) < 0.8 {
        return None;
    }
    Some((Point::new(cx, cy), d))
}

/// Robust tangent at a span end: least-squares line over the first few px of arc.
fn leg_tangent(span: &[Point], from_end: bool) -> Point {
    let n = span.len();
    let mut ps = Vec::with_capacity(12);
    let mut acc = 0.0;
    if from_end {
        ps.push(span[n - 1]);
        for i in (0..n - 1).rev() {
            acc += dist(span[i + 1], span[i]);
            if acc > 4.5 && ps.len() >= 3 {
                break;
            }
            ps.push(span[i]);
        }
    } else {
        ps.push(span[0]);
        for i in 1..n {
            acc += dist(span[i - 1], span[i]);
            if acc > 4.5 && ps.len() >= 3 {
                break;
            }
            ps.push(span[i]);
        }
    }
    let fallback = if from_end {
        estimate_end_tangent(span)
    } else {
        estimate_start_tangent(span)
    };
    match fit_leg(&ps) {
        // Keep the robust LSQ direction unless it disagrees wildly with the local chord.
        Some((_, d)) if dot(d, fallback) > 0.5 => d,
        _ => fallback,
    }
}

#[derive(Clone, Copy)]
struct CornerInfo {
    apex: Point,
    /// Unit direction leaving the corner backwards along the incoming leg.
    back: Point,
    /// Unit direction leaving the corner forwards along the outgoing leg.
    fwd: Point,
    /// Number of contour points to skip on each side (the anti-aliased fillet).
    trim_back: usize,
    trim_fwd: usize,
}

/// True when the contour around `c` is a round bend rather than a corner. A real corner has
/// all of its turning concentrated inside the AA fillet, so each leg keeps one direction: the
/// leg just outside the fillet points the same way as the leg further out. On a round bend the
/// direction keeps rotating along the leg. Scale-free, so it works at any input resolution.
fn corner_is_round_bend(pts: &[Point], c: usize, is_closed: bool, room_back: f64, room_fwd: f64) -> bool {
    let leg_dirs = |dir: isize, room: f64| -> Option<(Point, Point)> {
        let reach = (room * 0.6).min(9.0);
        if reach < 4.0 {
            return None;
        }
        let w = arc_walk(pts, c, dir, reach, is_closed);
        let split = 1.0 + (reach - 1.0) * 0.45;
        let near: Vec<Point> = w.iter().filter(|(_, a)| *a >= 1.0 && *a <= split).map(|(i, _)| pts[*i]).collect();
        let far: Vec<Point> = w.iter().filter(|(_, a)| *a >= split).map(|(i, _)| pts[*i]).collect();
        if near.len() < 2 || far.len() < 2 {
            return None;
        }
        Some((fit_leg(&near)?.1, fit_leg(&far)?.1))
    };
    let rot = |d: Option<(Point, Point)>| d.map(|(a, b)| dot(a, b).clamp(-1.0, 1.0).acos().to_degrees());
    let rb = rot(leg_dirs(-1, room_back));
    let rf = rot(leg_dirs(1, room_fwd));
    // Total turn across the candidate, to scale the allowed leg rotation.
    let (Some(rb), Some(rf)) = (rb, rf) else {
        return false;
    };
    rb.max(rf) > 11.0 && rb.min(rf) > 5.0
}

/// Model selection between "two straight legs meeting at a corner" and "one circular arc".
/// A circle that explains the neighbourhood much better than two lines means the candidate is
/// a tight smooth bend (nostril, rounded hair lock, small dot) and must not become a kink.
/// Scale-free, so it also works on tiny shapes where leg-rotation tests have no room.
fn corner_is_arc(pts: &[Point], c: usize, is_closed: bool, room_back: f64, room_fwd: f64) -> bool {
    let rb = (room_back * 0.8).min(6.0);
    let rf = (room_fwd * 0.8).min(6.0);
    if rb < 2.0 || rf < 2.0 {
        return false;
    }
    let wb = arc_walk(pts, c, -1, rb, is_closed);
    let wf = arc_walk(pts, c, 1, rf, is_closed);
    if wb.len() < 3 || wf.len() < 3 {
        return false;
    }
    let mut back: Vec<Point> = wb.iter().map(|(i, _)| pts[*i]).collect();
    back.push(pts[c]);
    let mut fwd: Vec<Point> = vec![pts[c]];
    fwd.extend(wf.iter().map(|(i, _)| pts[*i]));
    let all: Vec<Point> = back.iter().chain(fwd.iter().skip(1)).copied().collect();

    // Kasa algebraic circle fit (centred for conditioning).
    let m = all.len() as f64;
    let (mx, my) = (all.iter().map(|p| p.x).sum::<f64>() / m, all.iter().map(|p| p.y).sum::<f64>() / m);
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut suvv, mut svuu) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in &all {
        let (u, v) = (p.x - mx, p.y - my);
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return false; // collinear: a straight run, not a bend
    }
    let bu = 0.5 * (suuu + suvv);
    let bv = 0.5 * (svvv + svuu);
    let uc = (bu * svv - bv * suv) / det;
    let vc = (suu * bv - suv * bu) / det;
    let r = (uc * uc + vc * vc + (suu + svv) / m).sqrt();
    let circ_ss: f64 = all
        .iter()
        .map(|p| {
            let d = ((p.x - mx - uc).powi(2) + (p.y - my - vc).powi(2)).sqrt() - r;
            d * d
        })
        .sum();
    let circ_rms = (circ_ss / m).sqrt();

    let line_ss = |ps: &[Point]| -> f64 {
        let Some((ctr, dir)) = fit_leg(ps) else { return 0.0 };
        ps.iter()
            .map(|p| {
                let d = (p.x - ctr.x) * dir.y - (p.y - ctr.y) * dir.x;
                d * d
            })
            .sum()
    };
    let lines_rms = ((line_ss(&back) + line_ss(&fwd)) / (back.len() + fwd.len()) as f64).sqrt();
    circ_rms < 0.8 * lines_rms && lines_rms > 0.08
}

/// Reconstructs a crisp corner from its two flanking legs: each leg is fitted by least squares
/// beyond the AA fillet, the apex is their intersection, and fillet samples are discarded so
/// the Bézier fit never sees the rounded blob.
fn corner_info(
    pts: &[Point],
    c: usize,
    is_closed: bool,
    max_leg_back: f64,
    max_leg_fwd: f64,
    fillet: f64,
) -> Option<CornerInfo> {
    let extra_reach = (fillet - 1.3).max(0.0);
    let fillet_r = fillet;
    let leg_b = (max_leg_back * 0.45).clamp(1.6, 6.0);
    let leg_f = (max_leg_fwd * 0.45).clamp(1.6, 6.0);
    let wb = arc_walk(pts, c, -1, fillet_r + leg_b, is_closed);
    let wf = arc_walk(pts, c, 1, fillet_r + leg_f, is_closed);
    let leg_pts = |w: &[(usize, f64)]| -> Vec<Point> {
        let mut v: Vec<Point> = w.iter().filter(|(_, a)| *a >= fillet_r * 0.75).map(|(i, _)| pts[*i]).collect();
        if v.len() < 2 {
            v = w.iter().map(|(i, _)| pts[*i]).collect();
        }
        v
    };
    let pb = leg_pts(&wb);
    let pf = leg_pts(&wf);
    let (cb, back) = fit_leg(&pb)?;
    let (cf, fwd) = fit_leg(&pf)?;
    let turn = dot(back, fwd).clamp(-1.0, 1.0).acos().to_degrees();
    // turn here is the interior angle between legs; 180 = straight, small = spike.
    let interior = turn;
    if interior > 150.0 {
        return None;
    }
    let denom = back.x * fwd.y - back.y * fwd.x;
    if denom.abs() < 0.12 {
        return None;
    }
    let rx = cf.x - cb.x;
    let ry = cf.y - cb.y;
    let s = (rx * fwd.y - ry * fwd.x) / denom;
    let mut apex = add(cb, scale(back, s));
    // Spikes lose more of their tip to AA than right angles; allow proportionally more reach.
    let max_ext = 1.6 + extra_reach + 2.6 * ((150.0 - interior) / 150.0).powi(2);
    let reach = dist(apex, pts[c]);
    if reach > max_ext {
        // Thin curved spikes (horns, claws): leg extrapolation overshoots, but the needle tip
        // still lies in that direction. Extend only up to the AA-loss budget.
        if interior < 45.0 && reach < max_ext * 3.0 {
            apex = add(pts[c], scale(sub(apex, pts[c]), max_ext / reach));
        } else {
            return None;
        }
    }
    // The apex must lie "behind" both leg centroids (otherwise the legs cross the wrong way).
    if dot(sub(cb, apex), back) <= 0.0 || dot(sub(cf, apex), fwd) <= 0.0 {
        return None;
    }
    // Samples inside the AA fillet describe the blur, not the shape: drop them so the span
    // fit is anchored only by the apex, its leg tangent and the clean leg samples.
    let keep = if extra_reach > 0.0 || interior < 45.0 { fillet_r * 0.9 + 0.6 } else { fillet_r };
    let trim_back = wb.iter().take_while(|(_, a)| *a < keep).count();
    let trim_fwd = wf.iter().take_while(|(_, a)| *a < keep).count();
    Some(CornerInfo {
        apex,
        back,
        fwd,
        trim_back,
        trim_fwd,
    })
}

pub(crate) fn generate_cubic(pts: &[Point], u: &[f64], t_hat1: Point, t_hat2: Point) -> (Point, Point, Point, Point) {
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

pub(crate) fn reparameterize(pts: &[Point], u: &mut [f64], bez: (Point, Point, Point, Point)) {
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
    hard_edged: bool,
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
    let mut signed_sum = 0.0f64;
    let chord_dir = normalize(sub(pts[n - 1], pts[0]));
    for &p in &pts[1..(n - 1)] {
        max_line_err = max_line_err.max(point_line_dist(p, pts[0], pts[n - 1]));
        let v = sub(p, pts[0]);
        signed_sum += v.x * chord_dir.y - v.y * chord_dir.x;
    }
    // Noise scatters both sides of a straight edge; a gentle arc sits consistently on one side.
    let mean_bias = (signed_sum / (n - 2).max(1) as f64).abs();
    let span_turn = dot(t_hat1, scale(t_hat2, -1.0)).clamp(-1.0, 1.0).acos().to_degrees();
    let line_factor = match mean_straight_prob(pts, hints) {
        Some(p) if p > 0.75 => 0.58,
        Some(p) if p < 0.30 => 0.30,
        _ => 0.42,
    };
    // Straight runs must come out as true lines: a sub-0.2px threshold lets compression
    // noise turn every straight stroke into a chain of slightly bent cubics (visible wobble).
    let line_thresh = if depth == 0 && hard_edged {
        // Pixel staircases (no AA) deviate up to ~0.5px from the true straight edge.
        0.62
    } else if depth == 0 {
        (tol * line_factor * 1.6).clamp(0.22, 0.42)
    } else {
        (tol * line_factor).min(0.22)
    };
    // Below the top level both end tangents are shared with neighbouring curves (G1 joins);
    // a line is only allowed if its own direction already matches them, otherwise the join
    // becomes a visible kink.
    let chord_ok = depth == 0 || {
        let c_in = dot(chord_dir, t_hat1).clamp(-1.0, 1.0).acos().to_degrees();
        let c_out = dot(scale(chord_dir, -1.0), t_hat2).clamp(-1.0, 1.0).acos().to_degrees();
        c_in < 3.0 && c_out < 3.0
    };
    if max_line_err <= line_thresh && span_turn < 16.0 && chord_ok && (depth > 0 || mean_bias <= if hard_edged { 0.14 } else { 0.07 }) {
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

    // Noise-aware acceptance: a cubic may deviate up to `tol_loose` at isolated samples as long
    // as its RMS error stays small. Low-frequency contour ripple (JPEG / AI-cleanup artifacts)
    // then gets bridged by one smooth curve instead of being traced by a wavy chain.
    let (loose_mult, rms_frac) = (2.5f64, 0.35f64);
    let tol_loose = (tol * loose_mult).clamp(tol, 0.8);
    for _iter in 0..4 {
        max_err = 0.0;
        let mut sq = 0.0f64;
        for i in 1..(n - 1) {
            let q = eval_cubic(bez.0, bez.1, bez.2, bez.3, u[i]);
            let e = dist(pts[i], q);
            sq += e * e;
            if e > max_err {
                max_err = e;
                split_idx = i;
            }
        }
        let rms = (sq / (n - 2).max(1) as f64).sqrt();
        if max_err <= tol || (max_err <= tol_loose && rms <= tol_loose * rms_frac) {
            out.push(FittedSegment::Cubic {
                c1: bez.1,
                c2: bez.2,
                to: bez.3,
            });
            return;
        }
        if max_err > tol_loose * 4.0 && depth < 8 {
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

    // G1 continuity: shared unit tangent at split point, estimated over +-2px of arc
    // (a 2-sample difference is dominated by contour noise and tilts every join).
    let t_center = {
        let a = walk_arc(pts, split_idx, -1, 2.0, false).unwrap_or(pts[split_idx - 1]);
        let b = walk_arc(pts, split_idx, 1, 2.0, false).unwrap_or(pts[split_idx + 1]);
        normalize(sub(b, a))
    };
    let t_center_rev = scale(t_center, -1.0);
    fit_cubic_span(
        &pts[..=split_idx],
        t_hat1,
        t_center_rev,
        tol,
        depth + 1,
        hints,
        hard_edged,
        out,
    );
    fit_cubic_span(
        &pts[split_idx..],
        t_center,
        t_hat2,
        tol,
        depth + 1,
        hints,
        hard_edged,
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

/// Resamples a polyline at uniform arc-length `step`, keeping both endpoints exactly.
fn resample_uniform(pts: &[Point], step: f64) -> Vec<Point> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let mut total = 0.0;
    for i in 1..n {
        total += dist(pts[i - 1], pts[i]);
    }
    let m = (total / step).round().max(2.0) as usize;
    let st = total / m as f64;
    let mut out = Vec::with_capacity(m + 1);
    out.push(pts[0]);
    let mut seg = 1usize;
    let mut seg_start = 0.0;
    let mut seg_len = dist(pts[0], pts[1]);
    for k in 1..m {
        let target = st * k as f64;
        while seg_start + seg_len < target && seg + 1 < n {
            seg_start += seg_len;
            seg += 1;
            seg_len = dist(pts[seg - 1], pts[seg]);
        }
        let t = if seg_len > 1e-12 { ((target - seg_start) / seg_len).clamp(0.0, 1.0) } else { 0.0 };
        let a = pts[seg - 1];
        let b = pts[seg];
        out.push(Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
    }
    out.push(pts[n - 1]);
    out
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

/// Closed loop with at most one corner. If that seam point is not a genuine corner the loop is
/// smooth, so both ends share one tangent (no seam kink).
fn fit_closed_single(
    pts: &[Point],
    c0: usize,
    max_fair_disp: f64,
    fair_iters: usize,
    tol: f64,
    hints: Option<&StructureHints>,
    hard_edged: bool,
) -> FittedEdge {
    let n = pts.len();
    let faired = taubin_fair_span(pts, true, max_fair_disp, fair_iters);
    let mut loop_pts = Vec::with_capacity(n + 1);
    loop_pts.extend_from_slice(&faired[c0..]);
    loop_pts.extend_from_slice(&faired[..c0]);
    loop_pts.push(faired[c0]);
    let half = loop_pts.len() as f64 * 0.5;
    let (t1, t2) = match corner_info(&faired, c0, true, half, half, 1.3) {
        Some(ci) if dot(ci.back, ci.fwd).clamp(-1.0, 1.0).acos().to_degrees() < 140.0 => {
            (leg_tangent(&loop_pts, false), leg_tangent(&loop_pts, true))
        }
        _ => {
            let a = leg_tangent(&loop_pts, false);
            let b = scale(leg_tangent(&loop_pts, true), -1.0);
            let t = normalize(add(a, b));
            (t, scale(t, -1.0))
        }
    };
    let mut segments = Vec::new();
    fit_cubic_span(&loop_pts, t1, t2, tol, 0, hints, hard_edged, &mut segments);
    let start = loop_pts[0];
    let simplified = simplify_segments(start, segments, tol);
    FittedEdge {
        start,
        segments: simplified,
    }
}

/// Fits a `GraphEdge` (either an open junction-to-junction span or a closed loop)
/// into crisp lines and G1-continuous cubic Béziers, guided by optional AI structure hints.
pub fn fit_graph_edge(
    edge: &GraphEdge,
    cfg: &EngineConfig,
    is_noisy: bool,
    hints: Option<&StructureHints>,
    hard_edged: bool,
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
    // Spans are resampled uniformly before fairing, so these act as a real low-pass on contour
    // noise (staircase / JPEG ripple) while the displacement clamp keeps the shape.
    let (mut fair_iters, mut max_fair_disp) = if is_noisy { (14usize, 0.8) } else { (10usize, 0.6) };
    // Drawn art: contours are meant to be clean strokes; remove more ripple (scaled to the
    // internal resolution so a 2x pass smooths the same source-pixel amount).
    let px_scale = crate::style::scale() as f64;
    match crate::style::get() {
        crate::style::Style::Cartoon => {
            fair_iters = (fair_iters as f64 * 1.6) as usize;
            max_fair_disp *= 1.4 * px_scale;
        }
        crate::style::Style::Anime => {
            // Detailed drawings at 2x: smooth by the same source-pixel amount as cartoons so
            // forms read as clean strokes instead of following grain.
            let raw = crate::style::raw_scale() as f64;
            fair_iters = (fair_iters as f64 * 1.6) as usize;
            max_fair_disp *= 1.4 * raw;
        }
        _ => {
            max_fair_disp *= px_scale;
        }
    }
    // Small contours (fine print, tiny glyph counters) carry detail at the pixel scale: the
    // same low-pass that removes ripple on a big outline would melt a letter.
    let arc_len: f64 = pts.windows(2).map(|w| dist(w[0], w[1])).sum();
    if arc_len < 60.0 {
        let k = (arc_len / 60.0).max(0.3);
        max_fair_disp *= k;
        fair_iters = ((fair_iters as f64) * k).round().max(3.0) as usize;
    }

    // Weak candidates (lower threshold) catch obtuse corners beside curved edges; they are kept
    // only if the leg-based reconstruction below confirms them.
    let strong = detect_corners(pts, edge.is_closed, cfg.smoothness, hints, 0.0);
    // Cartoons: only clearly drawn corners survive; weak candidates on wobbly curves are what
    // makes outlines look bumpy.
    let weak_offset = match crate::style::get() {
        crate::style::Style::Cartoon | crate::style::Style::Anime => -4.0,
        _ => -13.0,
    };
    let corners = detect_corners(pts, edge.is_closed, cfg.smoothness, hints, weak_offset);
    let n = pts.len();
    let is_strong = |c: usize| -> bool {
        strong.iter().any(|&sc| {
            let d = sc.abs_diff(c);
            d <= 2 || (edge.is_closed && n - d <= 2)
        })
    };

    if edge.is_closed && corners.len() == 1 && !edge.touches_border && n >= 10 {
        return fit_closed_single(pts, corners[0], max_fair_disp, fair_iters, tol, hints, hard_edged);
    }

    // Arc-length bookkeeping so each corner knows how much room its legs have.
    let mut cum = vec![0.0f64; n];
    for i in 1..n {
        cum[i] = cum[i - 1] + dist(pts[i - 1], pts[i]);
    }
    let total = if edge.is_closed {
        cum[n - 1] + dist(pts[n - 1], pts[0])
    } else {
        cum[n - 1]
    };
    let arc_between = |a: usize, b: usize| -> f64 {
        if b >= a {
            cum[b] - cum[a]
        } else {
            total - cum[a] + cum[b]
        }
    };

    // A thin spike whose needle tip was lost to anti-aliasing shows up as two corners a
    // couple of px apart with a stubby cap between them. Collapse such pairs into one corner
    // (centred on the cap) whose fillet spans the cap, so the legs extrapolate to a needle.
    let mut corners = corners;
    let mut fillets: Vec<f64> = vec![1.3; corners.len()];
    if n >= 12 {
        let mut k = 0usize;
        while corners.len() >= 3 && k < corners.len() {
            let len = corners.len();
            let k1 = k + 1;
            let wraps = k1 == len;
            if wraps && !edge.is_closed {
                break;
            }
            let k1 = k1 % len;
            let is_end = |kk: usize| !edge.is_closed && (kk == 0 || kk + 1 == len);
            let a = corners[k];
            let b = corners[k1];
            let gap = arc_between(a, b);
            let prev_c = corners[(k + len - 1) % len];
            let next_c = corners[(k1 + 1) % len];
            // Only real needles: long converging legs on a contour big enough to have them.
            // The square end of a small glyph stroke is two genuine corners, not a lost tip.
            let long_legs = arc_len >= 60.0 && arc_between(prev_c, a) >= 6.0 && arc_between(b, next_c) >= 6.0;
            if !is_end(k) && !is_end(k1) && gap > 0.5 && gap <= 3.2 && long_legs {
                // middle sample of the cap
                let mut mid = a;
                let mut acc = 0.0;
                let mut j = a;
                while j != b {
                    let nj = (j + 1) % n;
                    acc += dist(pts[j], pts[nj]);
                    j = nj;
                    if acc >= gap * 0.5 {
                        mid = j;
                        break;
                    }
                }
                let f = gap * 0.5 + 1.1;
                let prev = corners[(k + len - 1) % len];
                let next = corners[(k1 + 1) % len];
                if let Some(ci) = corner_info(pts, mid, edge.is_closed, arc_between(prev, mid), arc_between(mid, next), f) {
                    // Only a genuine spike (legs converge sharply) qualifies.
                    let interior = dot(ci.back, ci.fwd).clamp(-1.0, 1.0).acos().to_degrees();
                    if interior < 75.0 {
                        if wraps {
                            // Pair (last, first) wraps around the loop start.
                            corners.remove(k);
                            fillets.remove(k);
                            corners[0] = mid;
                            fillets[0] = f;
                            let mut order: Vec<usize> = (0..corners.len()).collect();
                            order.sort_unstable_by_key(|&i| corners[i]);
                            corners = order.iter().map(|&i| corners[i]).collect();
                            fillets = order.iter().map(|&i| fillets[i]).collect();
                        } else {
                            corners[k] = mid;
                            fillets[k] = f;
                            corners.remove(k1);
                            fillets.remove(k1);
                        }
                        continue;
                    }
                }
            }
            k += 1;
        }
    }

    // Demote false corners on tight round bends: splitting there and estimating the two
    // tangents independently is exactly what produces visible kinks on smooth curves.
    if n >= 10 {
        let mut k = 0usize;
        while k < corners.len() {
            let len = corners.len();
            let is_end = !edge.is_closed && (k == 0 || k + 1 == len);
            if is_end || fillets[k] > 1.3 || (edge.is_closed && len <= 1) {
                k += 1;
                continue;
            }
            let c = corners[k];
            let prev = corners[(k + len - 1) % len];
            let next = corners[(k + 1) % len];
            let rb = if len == 1 { total * 0.5 } else { arc_between(prev, c) };
            let rf = if len == 1 { total * 0.5 } else { arc_between(c, next) };
            let info = corner_info(pts, c, edge.is_closed, rb, rf, 1.3);
            let interior = info.map(|ci| dot(ci.back, ci.fwd).clamp(-1.0, 1.0).acos().to_degrees());
            let weak_unconfirmed = !is_strong(c) && interior.map_or(true, |a| a > 140.0);
            // Legs converging to a nearby apex at a sharp angle is a spike tip, even if the legs
            // themselves curve (claws, horns, flame tips) - never round those off.
            let is_spike = interior.map_or(false, |a| a < 70.0);
            if weak_unconfirmed
                || (!is_spike
                    && (corner_is_round_bend(pts, c, edge.is_closed, rb, rf)
                        // A corner with a partner within ~3px is one end of a squared-off
                        // stroke cap (letters, stems): the U it forms is not a round bend.
                        || (rb >= 3.5 && rf >= 3.5 && corner_is_arc(pts, c, edge.is_closed, rb, rf))))
            {
                corners.remove(k);
                fillets.remove(k);
            } else {
                k += 1;
            }
        }
        if corners.is_empty() {
            corners.push(0);
            fillets.push(1.3);
        }
        if edge.is_closed && corners.len() == 1 {
            return fit_closed_single(pts, corners[0], max_fair_disp, fair_iters, tol, hints, hard_edged);
        }
    }

    let c_len = corners.len();
    let infos: Vec<Option<CornerInfo>> = (0..c_len)
        .map(|k| {
            let c = corners[k];
            let is_endpoint = !edge.is_closed && (k == 0 || k + 1 == c_len);
            if is_endpoint || n < 8 || (edge.is_closed && c_len < 2) {
                return None;
            }
            let prev = corners[(k + c_len - 1) % c_len];
            let next = corners[(k + 1) % c_len];
            let mut ci = corner_info(pts, c, edge.is_closed, arc_between(prev, c), arc_between(c, next), fillets[k])?;
            // On small contours the leg fit is short and noisy; an apex far outside the traced
            // outline becomes a fake needle. Keep it within reach of the contour.
            if arc_len < 80.0 {
                let reach = 0.5 + arc_len / 80.0;
                let d = dist(ci.apex, pts[c]);
                if d > reach {
                    let t = reach / d;
                    ci.apex = Point::new(pts[c].x + (ci.apex.x - pts[c].x) * t, pts[c].y + (ci.apex.y - pts[c].y) * t);
                }
            }
            Some(ci)
        })
        .collect();

    let n_spans = if edge.is_closed { c_len } else { c_len.saturating_sub(1) };
    let mut segments = Vec::new();
    let corner_pt = |k: usize| -> Point { infos[k].map(|ci| ci.apex).unwrap_or(pts[corners[k]]) };

    for k in 0..n_spans {
        let k1 = (k + 1) % c_len;
        let i0 = corners[k];
        let i1 = corners[k1];
        let mut idxs = Vec::new();
        let mut j = i0;
        loop {
            idxs.push(j);
            if j == i1 && idxs.len() > 1 {
                break;
            }
            j = (j + 1) % n;
            if idxs.len() > n + 1 {
                break;
            }
        }
        if idxs.len() < 2 {
            continue;
        }
        let trim_a = infos[k].map(|ci| ci.trim_fwd).unwrap_or(0);
        let trim_b = infos[k1].map(|ci| ci.trim_back).unwrap_or(0);
        let inner_len = idxs.len() - 2;
        let (trim_a, trim_b) = if trim_a + trim_b > inner_len.saturating_sub(1) {
            (0, 0)
        } else {
            (trim_a, trim_b)
        };
        let mut span = Vec::with_capacity(idxs.len());
        span.push(corner_pt(k));
        for &ix in &idxs[1 + trim_a..idxs.len() - 1 - trim_b] {
            span.push(pts[ix]);
        }
        span.push(corner_pt(k1));

        let faired = if span.len() >= 6 {
            let even = resample_uniform(&span, 0.5);
            taubin_fair_span(&even, false, max_fair_disp, fair_iters)
        } else {
            span
        };
        let t1 = infos[k].map(|ci| ci.fwd).unwrap_or_else(|| leg_tangent(&faired, false));
        let t2 = infos[k1].map(|ci| ci.back).unwrap_or_else(|| leg_tangent(&faired, true));
        fit_cubic_span(&faired, t1, t2, tol, 0, hints, hard_edged, &mut segments);
    }

    let start = corner_pt(0);
    let simplified = simplify_segments(start, segments, tol);
    FittedEdge {
        start,
        segments: simplified,
    }
}
