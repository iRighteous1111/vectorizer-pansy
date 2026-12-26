//! Corner-first contour fitting.
//!
//! Instead of following the pixel outline and smoothing it afterwards, a contour is explained
//! with as few exact primitives as possible:
//!
//! 1. an optimal split of the outline into straight lines and circular arcs is found with
//!    dynamic programming (every split has a price, so noise never buys an extra node);
//! 2. neighbouring primitives are intersected, which puts a corner exactly where two straight
//!    strokes meet - the blurred samples around a corner are never used;
//! 3. lines close to an axis or to each other are regularised;
//! 4. runs of arcs between two corners are replaced by the fewest smooth cubic curves.

use crate::fit::{eval_cubic, generate_cubic, reparameterize, FittedEdge, FittedSegment};
use crate::near::SegmentGrid;
use ir::Point;

#[derive(Debug, Clone, Copy)]
pub enum CornerMode {
    Auto,
    Sharp,
    Round,
}

#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Size of one source pixel in contour units (4.0 when the raster was upsampled 4x).
    pub px: f64,
    /// Coarseness of the fit, normally one pixel; small details are refitted with less.
    pub unit: f64,
    /// Sampling noise of the contour, in contour units.
    pub sigma: f64,
    /// Softness of the source edges (standard deviation), in contour units. Blur rounds
    /// corners, so samples that close to a corner are ignored.
    pub blur: f64,
    pub mode: CornerMode,
    /// 0..1, 0.5 = automatic: how readily a tightly rounded corner is treated as a sharp one.
    pub sharpness: f64,
    /// Multiplier for the radius of rounded corners.
    pub radius: f64,
    /// Manual corner choices: position (contour units) and whether it must be sharp.
    pub overrides: Vec<(Point, bool)>,
    /// Distance from the samples that is not visible on this outline; set by the fitter.
    pub tol: f64,
    /// How many times coarser large outlines may be drawn; more than 1 in large pictures.
    pub ease: f64,
}

impl FitOptions {
    fn trim(&self, step: f64) -> usize {
        (((0.45 * self.unit + 1.6 * self.blur) / step).round() as usize).max(1)
    }

    /// Radius below which rounding is explained by blur alone.
    pub fn sharp_radius(&self) -> f64 {
        (0.8 * self.unit + 2.2 * self.blur) * 2f64.powf((self.sharpness - 0.5) * 6.0)
    }
}

/// A corner of the fitted outline, as shown to (and editable by) the user.
#[derive(Debug, Clone, Copy)]
pub struct CornerMark {
    pub p: Point,
    pub sharp: bool,
    pub radius: f64,
}

#[derive(Debug, Clone)]
pub struct ContourFit {
    pub edge: FittedEdge,
    pub corners: Vec<CornerMark>,
}

#[derive(Debug, Clone, Copy)]
enum Prim {
    /// Point on the line and unit travel direction.
    Line { c: Point, d: Point },
    /// Centre, radius and turning sense (+1 / -1).
    Arc { c: Point, r: f64, s: f64 },
}

#[derive(Debug, Clone, Copy)]
struct Elem {
    prim: Prim,
    i: usize,
    j: usize,
}

#[derive(Debug, Clone, Copy)]
struct Joint {
    p: Point,
    sharp: bool,
    /// Travel directions just before and after the joint.
    ta: Point,
    tb: Point,
    /// Fillet radius to insert (0 = none).
    fillet: f64,
    /// Change of direction between the two pieces before they were smoothed into each other.
    bend: f64,
}

pub(crate) fn sub(a: Point, b: Point) -> Point {
    Point::new(a.x - b.x, a.y - b.y)
}
pub(crate) fn add(a: Point, b: Point) -> Point {
    Point::new(a.x + b.x, a.y + b.y)
}
pub(crate) fn mul(a: Point, k: f64) -> Point {
    Point::new(a.x * k, a.y * k)
}
pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a.x * b.x + a.y * b.y
}
pub(crate) fn cross(a: Point, b: Point) -> f64 {
    a.x * b.y - a.y * b.x
}
pub(crate) fn dist(a: Point, b: Point) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}
pub(crate) fn unit_vec(a: Point) -> Point {
    let l = a.x.hypot(a.y);
    if l < 1e-12 {
        Point::new(1.0, 0.0)
    } else {
        mul(a, 1.0 / l)
    }
}
pub(crate) fn angle_between(a: Point, b: Point) -> f64 {
    cross(a, b).abs().atan2(dot(a, b))
}

/// Uniform arc-length resampling. A closed loop gets its first point repeated at the end.
pub fn resample(pts: &[Point], closed: bool, step: f64) -> Vec<Point> {
    let mut src = pts.to_vec();
    if closed {
        src.push(pts[0]);
    }
    let total: f64 = src.windows(2).map(|w| dist(w[0], w[1])).sum();
    let m = ((total / step).round() as usize).max(4);
    resample_count(&src, m)
}

fn resample_count(src: &[Point], m: usize) -> Vec<Point> {
    let total: f64 = src.windows(2).map(|w| dist(w[0], w[1])).sum();
    let st = total / m as f64;
    let mut out = Vec::with_capacity(m + 1);
    out.push(src[0]);
    let (mut k, mut done) = (1usize, 0.0f64);
    for n in 1..m {
        let target = st * n as f64;
        while k + 1 < src.len() && done + dist(src[k - 1], src[k]) < target {
            done += dist(src[k - 1], src[k]);
            k += 1;
        }
        let l = dist(src[k - 1], src[k]);
        let t = if l > 1e-12 { ((target - done) / l).clamp(0.0, 1.0) } else { 0.0 };
        out.push(add(src[k - 1], mul(sub(src[k], src[k - 1]), t)));
    }
    out.push(src[src.len() - 1]);
    out
}

/// Noise level of a contour: residual of a local parabola over 7 samples.
pub fn contour_noise(pts: &[Point], closed: bool, unit: f64, out: &mut Vec<f64>) {
    if pts.len() < 12 {
        return;
    }
    let s = resample(pts, closed, unit);
    // Third difference: zero for any locally quadratic curve; variance is 20 sigma^2.
    for w in s.windows(4) {
        let ex = w[3].x - 3.0 * w[2].x + 3.0 * w[1].x - w[0].x;
        let ey = w[3].y - 3.0 * w[2].y + 3.0 * w[1].y - w[0].y;
        let t = unit_vec(sub(w[3], w[0]));
        out.push((ex * -t.y + ey * t.x).abs() / (0.6745 * 20f64.sqrt()));
    }
}

/// Running moments of a sample window, relative to a local origin.
#[derive(Clone, Copy, Default)]
struct Moments {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
    yy: f64,
    xz: f64,
    yz: f64,
    z: f64,
    zz: f64,
}

impl Moments {
    fn push(&mut self, p: Point) {
        let z = p.x * p.x + p.y * p.y;
        self.n += 1.0;
        self.x += p.x;
        self.y += p.y;
        self.xx += p.x * p.x;
        self.xy += p.x * p.y;
        self.yy += p.y * p.y;
        self.xz += p.x * z;
        self.yz += p.y * z;
        self.z += z;
        self.zz += z * z;
    }

    /// Total least squares line: (centroid, direction, sum of squared distances).
    fn line(&self) -> (Point, Point, f64) {
        let (mx, my) = (self.x / self.n, self.y / self.n);
        let sxx = self.xx - self.x * mx;
        let syy = self.yy - self.y * my;
        let sxy = self.xy - self.x * my;
        let half = 0.5 * (sxx - syy);
        let root = half.hypot(sxy);
        let small = (0.5 * (sxx + syy) - root).max(0.0);
        let a = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        (Point::new(mx, my), Point::new(a.cos(), a.sin()), small)
    }

    /// Kasa circle: (centre, radius, approximate sum of squared distances).
    fn circle(&self) -> Option<(Point, f64, f64)> {
        let (mx, my, mz) = (self.x / self.n, self.y / self.n, self.z / self.n);
        let sxx = self.xx - self.x * mx;
        let syy = self.yy - self.y * my;
        let sxy = self.xy - self.x * my;
        let sxz = self.xz - self.x * mz;
        let syz = self.yz - self.y * mz;
        let szz = self.zz - self.z * mz;
        let det = sxx * syy - sxy * sxy;
        if det < 1e-9 * (sxx + syy).powi(2) + 1e-12 {
            return None;
        }
        let a = (sxz * syy - syz * sxy) / det;
        let b = (syz * sxx - sxz * sxy) / det;
        let c = Point::new(0.5 * a, 0.5 * b);
        let r2 = mz - a * mx - b * my + c.x * c.x + c.y * c.y;
        if r2 <= 0.0 {
            return None;
        }
        let ss = (szz - a * sxz - b * syz).max(0.0) / (4.0 * r2);
        Some((c, r2.sqrt(), ss))
    }
}

/// Optimal split of `s` into lines and arcs.
fn split_primitives(s: &[Point], o: &FitOptions, step: f64) -> Vec<Elem> {
    let n = s.len();
    let trim = o.trim(step);
    let sig = o.sigma.max(0.07 * o.unit);
    // Resampled neighbours are correlated, so they carry less evidence than independent ones.
    let w = 0.6 * (step / (0.7 * o.unit)) / (sig * sig);
    let (pen_line, pen_arc) = (13.0, 17.0);
    let mut cost = vec![f64::INFINITY; n];
    let mut from: Vec<Option<(usize, Prim)>> = vec![None; n];
    cost[0] = 0.0;
    let max_len = (1600.0 * o.unit / step) as usize;

    for i in 0..n - 1 {
        if !cost[i].is_finite() {
            continue;
        }
        let org = s[i];
        let mut m = Moments::default();
        // First sample not yet accumulated.
        let mut head = 0usize;
        for j in (i + 1)..n.min(i + max_len) {
            let len = j - i;
            let t = trim.min(len / 4);
            let (a, b) = (i + t, j - t);
            if t < trim || head == 0 {
                m = Moments::default();
                for k in a..=b {
                    m.push(sub(s[k], org));
                }
                head = b + 1;
            } else {
                while head <= b {
                    m.push(sub(s[head], org));
                    head += 1;
                }
            }
            let chord = sub(s[b], s[a]);
            let (lc, mut ld, lss) = m.line();
            let mut best = (
                lss * w + pen_line,
                Prim::Line { c: add(lc, org), d: ld },
            );
            if dot(ld, chord) < 0.0 {
                ld = mul(ld, -1.0);
                best.1 = Prim::Line { c: add(lc, org), d: ld };
            }
            // Very short lines have no reliable direction: discourage them.
            let phys = len as f64 * step / o.unit;
            if phys < 2.0 {
                best.0 += 10.0 * (2.0 - phys);
            }
            let mut arc_ss = f64::INFINITY;
            if b - a >= 4 && phys >= 2.2 {
                if let Some((c, r, ss)) = m.circle() {
                    arc_ss = ss;
                    let ca = sub(sub(s[a], org), c);
                    let cb = sub(sub(s[b], org), c);
                    let cm = sub(sub(s[(a + b) / 2], org), c);
                    let turn = angle_between(ca, cm) + angle_between(cm, cb);
                    let sgn = cross(ca, cm) + cross(cm, cb);
                    let small_ok = r >= 1.8 * o.unit || (b - a >= 6 && turn < 2.1);
                    if r >= 1.0 * o.unit && r < 4000.0 * o.unit && turn < 2.6 && small_ok {
                        let v = ss * w + pen_arc;
                        if v < best.0 {
                            best = (v, Prim::Arc { c: add(c, org), r, s: sgn.signum() });
                        }
                    }
                }
            }
            let tot = cost[i] + best.0;
            if tot < cost[j] {
                cost[j] = tot;
                from[j] = Some((i, best.1));
            }
            // Neither model can recover once both are far off.
            if len > 4 * trim + 8 && lss * w > 260.0 && arc_ss * w > 260.0 {
                break;
            }
        }
    }

    let mut out = Vec::new();
    let mut j = n - 1;
    while j > 0 {
        let Some((i, prim)) = from[j] else { break };
        out.push(Elem { prim, i, j });
        j = i;
    }
    out.reverse();
    out
}

fn project(prim: Prim, p: Point) -> Point {
    match prim {
        Prim::Line { c, d } => add(c, mul(d, dot(sub(p, c), d))),
        Prim::Arc { c, r, .. } => add(c, mul(unit_vec(sub(p, c)), r)),
    }
}

fn tangent(prim: Prim, p: Point) -> Point {
    match prim {
        Prim::Line { d, .. } => d,
        Prim::Arc { c, s, .. } => {
            let u = unit_vec(sub(p, c));
            Point::new(-u.y * s, u.x * s)
        }
    }
}

/// Where `prim` crosses the mirror axis through `p` (axis normal = `normal`).
fn axis_hit(prim: Prim, p: Point, normal: Point) -> Point {
    let axis = Prim::Line { c: p, d: Point::new(-normal.y, normal.x) };
    match intersect(prim, axis, p) {
        Some(q) if dist(p, q) < 6.0 => q,
        _ => p,
    }
}

/// Intersection of two primitives closest to `near`.
fn intersect(a: Prim, b: Prim, near: Point) -> Option<Point> {
    match (a, b) {
        (Prim::Line { c: ca, d: da }, Prim::Line { c: cb, d: db }) => {
            let den = cross(da, db);
            if den.abs() < 0.08 {
                return None;
            }
            Some(add(ca, mul(da, cross(sub(cb, ca), db) / den)))
        }
        (Prim::Line { c, d }, Prim::Arc { c: o, r, .. }) | (Prim::Arc { c: o, r, .. }, Prim::Line { c, d }) => {
            let foot = add(c, mul(d, dot(sub(o, c), d)));
            let h = dist(foot, o);
            if h > r {
                return None;
            }
            let k = (r * r - h * h).sqrt();
            let (p, q) = (add(foot, mul(d, k)), sub(foot, mul(d, k)));
            Some(if dist(p, near) < dist(q, near) { p } else { q })
        }
        (Prim::Arc { c: a, r: ra, .. }, Prim::Arc { c: b, r: rb, .. }) => {
            let d = dist(a, b);
            if d < 1e-6 || d > ra + rb || d < (ra - rb).abs() {
                return None;
            }
            let x = (d * d + ra * ra - rb * rb) / (2.0 * d);
            let h = (ra * ra - x * x).max(0.0).sqrt();
            let u = mul(sub(b, a), 1.0 / d);
            let m = add(a, mul(u, x));
            let v = Point::new(-u.y * h, u.x * h);
            let (p, q) = (add(m, v), sub(m, v));
            Some(if dist(p, near) < dist(q, near) { p } else { q })
        }
    }
}

/// Snap nearly horizontal/vertical lines to the axis and nearly parallel lines to each other.
fn regularise_lines(el: &mut [Elem], step: f64, unit: f64) {
    let len = |e: &Elem| (e.j - e.i) as f64 * step;
    for e in el.iter_mut() {
        let l = len(e);
        if let Prim::Line { d, .. } = &mut e.prim {
            for axis in [Point::new(1.0, 0.0), Point::new(0.0, 1.0)] {
                let off = cross(axis, *d).abs();
                // The end of the stroke may move by at most a third of a pixel.
                if off < 0.035 && off * l * 0.5 < 0.34 * unit || (off < 0.09 && off * l * 0.5 < 0.16 * unit) {
                    *d = mul(axis, dot(*d, axis).signum());
                }
            }
        }
    }
    let is_axis = |d: Point| d.x == 0.0 || d.y == 0.0;
    let mut order: Vec<usize> = (0..el.len()).filter(|&k| matches!(el[k].prim, Prim::Line { .. })).collect();
    order.sort_by(|&a, &b| len(&el[b]).total_cmp(&len(&el[a])));
    for x in 0..order.len() {
        let Prim::Line { d: lead, .. } = el[order[x]].prim else { continue };
        for &k in &order[x + 1..] {
            let l = len(&el[k]);
            if let Prim::Line { d, .. } = &mut el[k].prim {
                if is_axis(*d) {
                    continue;
                }
                let off = cross(lead, *d).abs();
                if off < 0.05 && off * l * 0.5 < 0.25 * unit {
                    *d = mul(lead, dot(*d, lead).signum());
                }
            }
        }
    }
}

/// Radius of the circular fillet between two strokes meeting at `apex` that best explains the
/// samples of `bridge`, or `None` when the bridge itself is clearly better.
fn fillet_radius(s: &[Point], bridge: &[Elem], apex: Point, ta: Point, tb: Point, guess: f64, o: &FitOptions) -> Option<f64> {
    let turn = angle_between(ta, tb);
    let inward = unit_vec(sub(tb, ta));
    let half = 0.5 * (std::f64::consts::PI - turn);
    let (i0, i1) = (bridge[0].i, bridge[bridge.len() - 1].j);
    let off = |r: f64| {
        let c = add(apex, mul(inward, r / half.sin()));
        let d = r * (0.5 * turn).tan();
        (i0..=i1)
            .map(|k| {
                let q = sub(s[k], apex);
                let e = if dot(q, ta) < -d {
                    cross(ta, q)
                } else if dot(q, tb) > d {
                    cross(tb, q)
                } else {
                    dist(s[k], c) - r
                };
                e * e
            })
            .sum::<f64>()
    };
    let (mut best, mut r) = (f64::INFINITY, guess);
    for k in 0..=24 {
        let q = guess * (0.55 + 0.04 * k as f64);
        let e = off(q);
        if e < best {
            best = e;
            r = q;
        }
    }
    let own: f64 = bridge
        .iter()
        .flat_map(|b| (b.i..=b.j).map(move |k| dist(s[k], project(b.prim, s[k])).powi(2)))
        .sum();
    let sig = o.sigma.max(0.08 * o.unit) + 0.12 * o.blur;
    (best <= own + 16.0 * sig * sig && best / ((i1 - i0 + 1) as f64) < (3.0 * sig).powi(2)).then_some(r)
}

struct Seq {
    el: Vec<Elem>,
    /// `joints[k]` sits between element `k` and `k + 1` (cyclic for closed contours).
    joints: Vec<Joint>,
}

fn override_at(o: &FitOptions, p: Point, reach: f64) -> Option<bool> {
    o.overrides
        .iter()
        .map(|&(q, sharp)| (dist(p, q), sharp))
        .filter(|&(d, _)| d <= reach)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, s)| s)
}

fn build_sequence(s: &[Point], closed: bool, o: &FitOptions, step: f64) -> Seq {
    build_sequence_dirs(s, closed, o, step, None)
}

fn build_sequence_dirs(s: &[Point], closed: bool, o: &FitOptions, step: f64, dirs: Option<(Point, Point)>) -> Seq {
    let mut el = split_primitives(s, o, step);
    regularise_lines(&mut el, step, o.unit);
    if let (Some((da, db)), false) = (dirs, el.is_empty()) {
        let last = el.len() - 1;
        for (k, want, at) in [(0, da, s[0]), (last, db, s[s.len() - 1])] {
            if let Prim::Line { c, d } = &mut el[k].prim {
                if angle_between(*d, want) < 0.12 {
                    // Anchor on the axis so both halves meet in one straight line.
                    let off = dot(sub(*c, at), Point::new(-want.y, want.x));
                    *c = add(at, mul(Point::new(-want.y, want.x), off));
                    *d = want;
                }
            }
        }
    }
    let u = o.unit;
    let elen = |e: &Elem| (e.j - e.i) as f64 * step;

    // Rounded or blurred corners: a short bridge between two longer strokes. Blur alone rounds
    // a corner to about 1.5px radius, so anything tighter is a sharp corner.
    let sharp_r = o.sharp_radius();
    let mut pending: Vec<(Point, f64)> = Vec::new(); // apex -> fillet radius
    let mut k = 0usize;
    while k < el.len() {
        let n = el.len();
        if n < 3 || (!closed && (k == 0 || k + 1 == n)) {
            k += 1;
            continue;
        }
        let mut merged = false;
        // A blurred corner may have been explained with one or two little pieces.
        for span in [1usize, 2] {
            if n < span + 2 || (!closed && k + span >= n) {
                continue;
            }
            let ids: Vec<usize> = (0..span).map(|q| (k + q) % n).collect();
            let (pi, ni) = ((k + n - 1) % n, (k + span) % n);
            let l: f64 = ids.iter().map(|&q| elen(&el[q])).sum();
            let (lp, ln) = (elen(&el[pi]), elen(&el[ni]));
            let lim = if span == 1 { 24.0 * u } else { 3.6 * u };
            if l > lim || lp.min(ln) < (0.45 * l).min(1.6 * u) || pi == ni {
                continue;
            }
            if span == 1 && l > 3.0 * u && !matches!(el[k].prim, Prim::Arc { .. }) {
                continue;
            }
            let (p0, p1) = (s[el[ids[0]].i], s[el[ids[span - 1]].j]);
            let mid = s[(el[ids[0]].i + el[ids[0]].j) / 2];
            let mid = if span == 1 { mid } else { s[el[ids[0]].j] };
            let Some(apex) = intersect(el[pi].prim, el[ni].prim, mid) else { continue };
            let (ta, tb) = (tangent(el[pi].prim, apex), tangent(el[ni].prim, apex));
            let turn = angle_between(ta, tb);
            // The bridge must really cut the corner: apex ahead of the first stroke and behind
            // the second, on the outside of the bridge.
            if turn < 0.38 || dot(sub(apex, p0), ta) < -0.6 * u || dot(sub(p1, apex), tb) < -0.6 * u {
                continue;
            }
            let half = 0.5 * (std::f64::consts::PI - turn);
            let gain = (1.0 / half.sin() - 1.0).max(0.05);
            let inset = dist(apex, mid);
            let r_eq = inset / gain;
            let reach = (3.2 * u).max(1.6 * l);
            if inset > reach {
                continue;
            }
            let auto_sharp = r_eq < sharp_r;
            let lines = matches!(el[pi].prim, Prim::Line { .. }) && matches!(el[ni].prim, Prim::Line { .. });
            // A rounded corner of the drawing: a circular fillet tangent to both strokes that
            // explains the samples as well as the bridge found by the split.
            let fillet = if !auto_sharp && lines && turn > 0.5 && r_eq < 24.0 * u {
                let bridge: Vec<Elem> = ids.iter().map(|&q| el[q]).collect();
                fillet_radius(s, &bridge, apex, ta, tb, r_eq, o)
            } else {
                None
            };
            if !auto_sharp && fillet.is_none() {
                continue;
            }
            let want_sharp = override_at(o, apex, 2.0 * o.px + 0.5 * inset).unwrap_or(match o.mode {
                CornerMode::Auto => auto_sharp,
                CornerMode::Sharp => true,
                CornerMode::Round => false,
            });
            if !want_sharp {
                pending.push((apex, fillet.unwrap_or((2.4 * o.px).max(r_eq)) * o.radius));
            }
            // Drop the bridge; the neighbours now meet at the apex.
            let mut gone = ids.clone();
            gone.sort_unstable_by(|a, b| b.cmp(a));
            for g in gone {
                el.remove(g);
            }
            merged = true;
            break;
        }
        if merged {
            k = k.saturating_sub(1);
        } else {
            k += 1;
        }
    }

    let n = el.len();
    let count = if closed { n } else { n.saturating_sub(1) };
    let mut joints = Vec::with_capacity(count);
    for k in 0..count {
        let (a, b) = (el[k], el[(k + 1) % n]);
        // After dropping a bridge the two ends are apart; meet in the middle.
        let node = mul(add(s[a.j], s[b.i]), 0.5);
        let mut j = Joint { p: node, sharp: false, ta: tangent(a.prim, node), tb: tangent(b.prim, node), fillet: 0.0, bend: 0.0 };
        if n == 1 {
            // One primitive closing on itself (a circle).
            j.p = project(a.prim, node);
            joints.push(j);
            continue;
        }
        let lines = matches!((a.prim, b.prim), (Prim::Line { .. }, Prim::Line { .. }));
        let shortest = elen(&a).min(elen(&b)) / u;
        let mut limit: f64 = if lines { 0.2 } else { 0.42 };
        if shortest < 4.0 {
            limit += 0.14;
        }
        let turn = angle_between(j.ta, j.tb);
        j.bend = turn;
        if turn > limit {
            j.sharp = true;
            if let Some(x) = intersect(a.prim, b.prim, node) {
                // Sharp tips lose more to blur than right angles.
                let half = (0.5 * (std::f64::consts::PI - turn)).max(0.12);
                let reach = (1.5 * u / half.sin()).min(5.0 * u) + 0.5 * dist(s[a.j], s[b.i]);
                if dist(x, node) < reach {
                    j.p = x;
                    j.ta = tangent(a.prim, x);
                    j.tb = tangent(b.prim, x);
                }
            }
            if let Some(&(_, r)) = pending.iter().find(|(p, _)| dist(*p, j.p) < 1.0 * u) {
                j.fillet = r;
            } else {
                let want = override_at(o, j.p, 2.0 * o.px).unwrap_or(!matches!(o.mode, CornerMode::Round));
                if !want {
                    j.fillet = 2.4 * o.px * o.radius;
                }
            }
        } else {
            let (la, lb) = (matches!(a.prim, Prim::Line { .. }), matches!(b.prim, Prim::Line { .. }));
            let t = match (la, lb) {
                (true, false) => j.ta,
                (false, true) => j.tb,
                _ => unit_vec(add(j.ta, j.tb)),
            };
            j.p = match (la, lb) {
                (true, false) => project(a.prim, node),
                (false, true) => project(b.prim, node),
                _ => mul(add(project(a.prim, node), project(b.prim, node)), 0.5),
            };
            j.ta = t;
            j.tb = t;
        }
        joints.push(j);
    }
    Seq { el, joints }
}

/// Best single cubic through `pts` with fixed end tangents: (c1, c2, sum of squares, max error).
pub(crate) fn best_cubic(pts: &[Point], t0: Point, t1: Point) -> (Point, Point, f64, f64) {
    let n = pts.len();
    let mut u = vec![0.0; n];
    for i in 1..n {
        u[i] = u[i - 1] + dist(pts[i - 1], pts[i]);
    }
    let tot = u[n - 1].max(1e-9);
    u.iter_mut().for_each(|v| *v /= tot);
    let t1r = mul(t1, -1.0);
    let mut best = (pts[0], pts[n - 1], f64::INFINITY, f64::INFINITY);
    for _ in 0..7 {
        let bez = generate_cubic(pts, &u, t0, t1r);
        reparameterize(pts, &mut u, bez);
        let (mut ss, mut mx) = (0.0, 0.0f64);
        for i in 1..n - 1 {
            let e = dist(pts[i], eval_cubic(bez.0, bez.1, bez.2, bez.3, u[i]));
            ss += e * e;
            mx = mx.max(e);
        }
        // Guard against Newton reparameterization bunching `u[i]` near endpoints while the
        // cubic balloons out into empty space between samples.
        for t in [0.25, 0.5, 0.75] {
            let q = eval_cubic(bez.0, bez.1, bez.2, bez.3, t);
            let d = dist_to_polyline(q, pts).0;
            ss += d * d;
            mx = mx.max(d);
        }
        if ss < best.2 {
            best = (bez.1, bez.2, ss, mx);
        }
    }
    best
}

/// Fewest smooth cubics through a run of arcs. `nodes` are candidate split points
/// (sample index, point, travel direction); the first and last are fixed.
fn fit_curve_run(s: &[Point], nodes: &[(usize, Point, Point)], trim: (usize, usize), o: &FitOptions, step: f64, out: &mut Vec<FittedSegment>) {
    let n = nodes.len();
    let sig = o.sigma.max(0.09 * o.unit);
    let w = 0.6 * (step / (0.7 * o.unit)) / (sig * sig);
    let lim = (4.5 * o.sigma.max(0.09 * o.unit)).max(0.4 * o.unit).min(1.2 * o.tol).max(0.75 * o.tol);
    let mut cost = vec![f64::INFINITY; n];
    let mut from: Vec<Option<(usize, Point, Point)>> = vec![None; n];
    cost[0] = 0.0;
    for a in 0..n - 1 {
        for b in a + 1..n.min(a + 17) {
            let (i0, p0, t0) = nodes[a];
            let (i1, p1, t1) = nodes[b];
            let lo = i0 + if a == 0 { trim.0 } else { 1 };
            let hi = i1.saturating_sub(if b == n - 1 { trim.1 } else { 1 });
            let mut pts = vec![p0];
            if lo <= hi {
                pts.extend_from_slice(&s[lo..=hi]);
            }
            pts.push(p1);
            let (c1, c2, ss, mx) = if pts.len() >= 5 {
                best_cubic(&pts, t0, t1)
            } else {
                let d = unit_vec(sub(p1, p0));
                let t0_u = if dot(t0, d) < 0.57 { unit_vec(add(t0, d)) } else { t0 };
                let t1_u = if dot(t1, d) < 0.57 { unit_vec(add(t1, d)) } else { t1 };
                let h = dist(p0, p1) / 3.0;
                let (c1, c2) = (add(p0, mul(t0_u, h)), sub(p1, mul(t1_u, h)));
                let span = &s[i0..=i1];
                let mut ss = 0.0;
                let mut mx = 0.0f64;
                for t in [0.25, 0.5, 0.75] {
                    let q = eval_cubic(p0, c1, c2, p1, t);
                    let e = dist_to_polyline(q, span).0;
                    ss += e * e;
                    mx = mx.max(e);
                }
                (c1, c2, ss, mx)
            };
            let mut c = ss * w + 9.0;
            if mx > lim {
                c += 200.0 * (mx / lim);
            }
            if cost[a] + c < cost[b] {
                cost[b] = cost[a] + c;
                from[b] = Some((a, c1, c2));
            }
        }
    }
    let mut stack = Vec::new();
    let mut b = n - 1;
    while b > 0 {
        let Some((a, c1, c2)) = from[b] else { break };
        stack.push(FittedSegment::Cubic { c1, c2, to: nodes[b].1 });
        b = a;
    }
    stack.reverse();
    out.extend(stack);
}

fn emit(s: &[Point], closed: bool, seq: &Seq, ends: Option<(Joint, Joint)>, o: &FitOptions, step: f64) -> (FittedEdge, Vec<(usize, CornerMark, f64, f64)>) {
    let n = seq.el.len();
    let trim = o.trim(step);
    let start = if closed { seq.joints[n - 1] } else { ends.unwrap().0 };
    let end = if closed { start } else { ends.unwrap().1 };
    let before = |k: usize| if k == 0 { start } else { seq.joints[k - 1] };
    let after = |k: usize| if k + 1 == n { end } else { seq.joints[k] };
    let elen = |e: &Elem| (e.j - e.i) as f64 * step;
    // Lines that carry the shape stay lines; tiny ones inside a smooth run join the curve.
    // A stroke that leans against its smooth neighbours is a facet of a curve, unless it is long.
    let is_line = |k: usize| {
        let (a, b) = (before(k), after(k));
        let facet = |j: &Joint| !j.sharp && j.bend > 0.05;
        let need = if facet(&a) && facet(&b) {
            30.0
        } else if facet(&a) || facet(&b) {
            14.0
        } else {
            5.0
        };
        let smooth = |j: &Joint| !j.sharp;
        matches!(seq.el[k].prim, Prim::Line { .. })
            && (n == 1 || elen(&seq.el[k]) > need * o.px || !(smooth(&a) || smooth(&b)) || (a.sharp || b.sharp) && need < 6.0)
    };
    let mut segs: Vec<FittedSegment> = Vec::new();
    // (segment index whose end is the corner, mark, fillet, turn)
    let mut marks: Vec<(usize, CornerMark, f64, f64)> = Vec::new();
    let mut k = 0;
    while k < n {
        let mut e = k;
        if is_line(k) {
            segs.push(FittedSegment::Line { to: after(k).p });
        } else {
            let mut nodes = vec![(seq.el[k].i, before(k).p, before(k).tb)];
            loop {
                let el = seq.el[e];
                if let Prim::Arc { r, .. } = el.prim {
                    // Offer extra split points inside long arcs.
                    let parts = ((elen(&el) / r / 0.8).ceil() as usize).clamp(1, 8);
                    for q in 1..parts {
                        let m = el.i + (el.j - el.i) * q / parts;
                        if m > el.i + 1 && m + 1 < el.j {
                            let p = project(el.prim, s[m]);
                            nodes.push((m, p, tangent(el.prim, p)));
                        }
                    }
                }
                nodes.push((el.j, after(e).p, after(e).ta));
                if e + 1 < n && !is_line(e + 1) && !after(e).sharp {
                    e += 1;
                } else {
                    break;
                }
            }
            let tr = (
                if before(k).sharp { trim } else { 1 },
                if after(e).sharp { trim } else { 1 },
            );
            fit_curve_run(s, &nodes, tr, o, step, &mut segs);
        }
        let j = after(e);
        if j.sharp && (closed || e + 1 < n) && !segs.is_empty() {
            let turn = angle_between(j.ta, j.tb);
            marks.push((
                segs.len() - 1,
                CornerMark { p: j.p, sharp: j.fillet <= 0.0, radius: j.fillet },
                j.fillet,
                turn,
            ));
        }
        k = e + 1;
    }
    (FittedEdge { start: start.p, segments: segs }, marks)
}

fn seg_to(s: FittedSegment) -> Point {
    match s {
        FittedSegment::Line { to } | FittedSegment::Cubic { to, .. } => to,
    }
}

fn split_cubic(p: [Point; 4], t: f64) -> ([Point; 4], [Point; 4]) {
    let l = |a: Point, b: Point| add(a, mul(sub(b, a), t));
    let (a, b, c) = (l(p[0], p[1]), l(p[1], p[2]), l(p[2], p[3]));
    let (d, e) = (l(a, b), l(b, c));
    let f = l(d, e);
    ([p[0], a, d, f], [f, e, c, p[3]])
}

fn seg_len(a: Point, s: FittedSegment) -> f64 {
    match s {
        FittedSegment::Line { to } => dist(a, to),
        FittedSegment::Cubic { c1, c2, to } => {
            let mut l = 0.0;
            let mut q = a;
            for k in 1..=16 {
                let p = eval_cubic(a, c1, c2, to, k as f64 / 16.0);
                l += dist(q, p);
                q = p;
            }
            l
        }
    }
}

/// Replaces flagged corners by circular fillets.
fn apply_fillets(edge: &mut FittedEdge, marks: &[(usize, CornerMark, f64, f64)], closed: bool) {
    if marks.iter().all(|m| m.2 <= 0.0) {
        return;
    }
    let n = edge.segments.len();
    let mut starts = Vec::with_capacity(n);
    let mut c = edge.start;
    for &s in &edge.segments {
        starts.push(c);
        c = seg_to(s);
    }
    let lens: Vec<f64> = (0..n).map(|k| seg_len(starts[k], edge.segments[k])).collect();
    let mut cut_end = vec![0.0; n];
    let mut cut_start = vec![0.0; n];
    for &(k, _, r, turn) in marks {
        if r <= 0.0 || (!closed && k + 1 >= n) {
            continue;
        }
        let nx = (k + 1) % n;
        let d = (r * (0.5 * turn).tan()).min(0.45 * lens[k]).min(0.45 * lens[nx]);
        cut_end[k] = d;
        cut_start[nx] = d;
    }
    let mut out = Vec::new();
    let mut first = edge.start;
    let mut trimmed = Vec::with_capacity(n);
    for k in 0..n {
        let a = starts[k];
        let l = lens[k].max(1e-9);
        let (t0, t1) = (cut_start[k] / l, 1.0 - cut_end[k] / l);
        let (p0, seg, d0, d1) = match edge.segments[k] {
            FittedSegment::Line { to } => {
                let d = unit_vec(sub(to, a));
                let q = add(a, mul(d, cut_start[k]));
                (q, FittedSegment::Line { to: sub(to, mul(d, cut_end[k])) }, d, d)
            }
            FittedSegment::Cubic { c1, c2, to } => {
                let (_, r) = split_cubic([a, c1, c2, to], t0);
                let (m, _) = split_cubic(r, ((t1 - t0) / (1.0 - t0)).clamp(0.0, 1.0));
                (
                    m[0],
                    FittedSegment::Cubic { c1: m[1], c2: m[2], to: m[3] },
                    unit_vec(sub(m[1], m[0])),
                    unit_vec(sub(m[3], m[2])),
                )
            }
        };
        trimmed.push((p0, seg, d0, d1));
    }
    if cut_start[0] > 0.0 {
        first = trimmed[0].0;
    }
    for k in 0..n {
        out.push(trimmed[k].1);
        if cut_end[k] > 0.0 {
            let nx = (k + 1) % n;
            let (p, q) = (seg_to(trimmed[k].1), trimmed[nx].0);
            let turn = angle_between(trimmed[k].3, trimmed[nx].2).max(0.05);
            let r = 0.5 * dist(p, q) / (0.5 * turn).sin();
            let h = 4.0 / 3.0 * (0.25 * turn).tan() * r;
            out.push(FittedSegment::Cubic {
                c1: add(p, mul(trimmed[k].3, h)),
                c2: sub(q, mul(trimmed[nx].2, h)),
                to: q,
            });
        }
    }
    edge.start = first;
    edge.segments = out;
}

fn finish(mut edge: FittedEdge, marks: Vec<(usize, CornerMark, f64, f64)>, closed: bool) -> ContourFit {
    apply_fillets(&mut edge, &marks, closed);
    let corners = marks.into_iter().map(|m| m.1).collect();
    ContourFit { edge, corners }
}

/// A fit made of straight sides only; corners are rounded where the options ask for it.
pub fn from_polygon(p: &[Point], closed: bool, o: &FitOptions) -> ContourFit {
    let n = p.len();
    let mut to: Vec<Point> = p[1..].to_vec();
    if closed {
        to.push(p[0]);
    }
    let last = if closed { to.len() } else { to.len() - 1 };
    let marks = (0..last)
        .map(|k| {
            let (a, b, c) = (p[k], to[k], p[(k + 2) % n]);
            let sharp = override_at(o, b, 2.0 * o.px).unwrap_or(!matches!(o.mode, CornerMode::Round));
            let radius = if sharp { 0.0 } else { 2.4 * o.px * o.radius };
            (k, CornerMark { p: b, sharp, radius }, radius, angle_between(sub(b, a), sub(c, b)))
        })
        .collect();
    let edge = FittedEdge { start: p[0], segments: to.into_iter().map(|to| FittedSegment::Line { to }).collect() };
    finish(edge, marks, closed)
}

fn step_for(pts: &[Point], closed: bool, unit: f64) -> f64 {
    let mut total: f64 = pts.windows(2).map(|w| dist(w[0], w[1])).sum();
    if closed {
        total += dist(pts[0], pts[pts.len() - 1]);
    }
    // Small glyphs need denser sampling, very long outlines can afford a coarser one.
    let s = if total < 40.0 * unit { 0.5 } else if total > 2500.0 * unit { 1.0 } else { 0.7 };
    let m = ((total / (s * unit)).round() as usize).max(4);
    total / m as f64
}

/// Sample index with the strongest turn, used as the start of a closed contour.
fn sharpest(s: &[Point], step: f64, unit: f64) -> usize {
    let n = s.len() - 1;
    let k = ((3.0 * unit / step).round() as usize).clamp(1, (n / 4).max(1));
    (0..n)
        .max_by(|&a, &b| {
            let t = |i: usize| angle_between(sub(s[i], s[(i + n - k) % n]), sub(s[(i + k) % n], s[i]));
            t(a).total_cmp(&t(b))
        })
        .unwrap_or(0)
}

fn rotate_loop(s: &[Point], at: usize) -> Vec<Point> {
    let n = s.len() - 1;
    let mut r: Vec<Point> = (0..n).map(|k| s[(k + at) % n]).collect();
    r.push(r[0]);
    r
}

/// Outlines up to this many pixels across are drawn as in a small picture.
const SMALL: f64 = 25.0;

/// Coarseness levels tried in turn, as a share of a pixel. The first fit that stays on the
/// traced outline wins, so large shapes get the fewest nodes and small print keeps its shape.
const LEVELS: [f64; 5] = [1.0, 0.7, 0.5, 0.36, 0.26];

/// Slow wobble of an outline, a few pixels long, as compression and scaling leave it. It is
/// invisible to [`contour_noise`]. Judged by the calmer part of the outline, so that corners do
/// not count; short outlines have no calm part.
fn waviness(pts: &[Point], closed: bool, px: f64) -> f64 {
    let s = resample(pts, closed, 0.5 * px);
    let calm = |gap: usize| {
        let mut v: Vec<f64> = s
            .windows(3 * gap + 1)
            .map(|w| {
                let (a, b, c, d) = (w[0], w[gap], w[2 * gap], w[3 * gap]);
                let e = Point::new(d.x - 3.0 * c.x + 3.0 * b.x - a.x, d.y - 3.0 * c.y + 3.0 * b.y - a.y);
                cross(e, unit_vec(sub(d, a))).abs()
            })
            .collect();
        let k = v.len() * 3 / 10;
        *v.select_nth_unstable_by(k, f64::total_cmp).1 / (0.3853 * 20f64.sqrt())
    };
    if s.len() < 84 {
        return 0.0;
    }
    // The outline's own changes of curvature grow eightfold at twice the distance, wobble does not.
    let (near, far) = (calm(4), calm(8));
    let own = (far * far - near * near).max(0.0) / 63.0;
    (near * near - own).max(0.0).sqrt()
}

fn by_level(pts: &[Point], closed: bool, o: &FitOptions, f: impl Fn(&FitOptions) -> Option<(ContourFit, Vec<Point>)>) -> Option<ContourFit> {
    // In a large picture a pixel means less to the eye, except in its small print.
    let range = |v: fn(&Point) -> f64| pts.iter().map(v).fold((f64::MAX, f64::MIN), |r, v| (r.0.min(v), r.1.max(v)));
    let ((x0, x1), (y0, y1)) = (range(|p| p.x), range(|p| p.y));
    // Corners the user has chosen are looked for as closely as ever.
    let most = if o.overrides.is_empty() { o.ease } else { 1.0 };
    let ease = most.min((x1 - x0).max(y1 - y0) / (SMALL * o.px)).max(most.min(1.0));
    let mut v = Vec::new();
    contour_noise(pts, closed, 0.7 * o.px, &mut v);
    let mut own = 0.0;
    if !v.is_empty() {
        let m = v.len() / 2;
        own = *v.select_nth_unstable_by(m, f64::total_cmp).1;
    }
    let wave = waviness(pts, closed, o.px);
    let base = FitOptions { sigma: o.sigma.max(own.min(0.25 * o.px)).max(wave.min(0.3 * o.px)), ..o.clone() };
    // A third of a pixel is nothing on a large shape but a lot on a hairline: the tolerance
    // follows the stroke width (area over half the outline length).
    let mut lim = 0.2 * ease * o.px + 2.2 * base.sigma + 0.1 * o.blur;
    if closed {
        let (mut area, mut len) = (0.0, 0.0);
        for k in 0..pts.len() {
            let (a, b) = (pts[k], pts[(k + 1) % pts.len()]);
            area += cross(sub(a, pts[0]), sub(b, pts[0]));
            len += dist(a, b);
        }
        lim = lim.min((0.14 * area.abs() / len.max(1e-9)).max(0.09 * o.px));
    }
    let base = FitOptions { tol: lim, ..base };
    let mut best: Option<(f64, ContourFit)> = None;
    for l in LEVELS {
        let at = FitOptions { unit: l * ease * o.px, ..base.clone() };
        let Some((fit, s)) = f(&at) else { continue };
        let off = excess(&fit, &s, closed, &base, lim);
        if off <= 1.0 {
            return Some(fit);
        }
        if best.as_ref().is_none_or(|b| off < 0.8 * b.0) {
            best = Some((off, fit));
        }
    }
    best.filter(|b| b.0 < 4.0).map(|b| b.1)
}

/// Largest distance between a fit and the traced samples, relative to what is acceptable.
fn excess(fit: &ContourFit, s: &[Point], closed: bool, o: &FitOptions, lim: f64) -> f64 {
    if fit.edge.segments.is_empty() {
        return f64::INFINITY;
    }
    let poly = flatten(&fit.edge, 10);
    // Tips are cut short by blur, and fillets chosen by the user leave the samples on purpose.
    let all = !matches!(o.mode, CornerMode::Auto) || (o.radius - 1.0).abs() > 0.01;
    let edited = |c: &CornerMark| all || override_at(o, c.p, 4.0 * o.px).is_some();
    let slack = |p: Point| {
        let at = |c: &&CornerMark| dist(c.p, p) < 1.4 * o.px + o.blur + c.radius + if edited(c) { 6.0 * o.px } else { 0.0 };
        fit.corners.iter().filter(at).map(|c| if edited(c) { 40.0 } else { 2.2 }).fold(1.0, f64::max)
    };
    let mut worst = 0.0f64;
    let to_fit = Measure::new(&poly);
    for &p in s {
        let d = to_fit.dist(p) / lim;
        if d > 1.0 {
            worst = worst.max(d / slack(p));
        }
    }
    // The other way round: the fit must not wander off between the samples.
    let mut loop_pts = s.to_vec();
    if closed {
        loop_pts.push(s[0]);
    }
    let to_samples = Measure::new(&loop_pts);
    for w in poly.windows(2) {
        let m = mul(add(w[0], w[1]), 0.5);
        let d = to_samples.dist(m) / lim;
        if d > 1.0 {
            worst = worst.max(d / slack(m));
        }
    }
    worst
}

pub fn fit_closed(pts: &[Point], o: &FitOptions) -> Option<ContourFit> {
    by_level(pts, true, o, |o| fit_closed_at(pts, o))
}

fn fit_closed_at(pts: &[Point], o: &FitOptions) -> Option<(ContourFit, Vec<Point>)> {
    if pts.len() < 6 {
        return None;
    }
    let step = step_for(pts, true, o.unit);
    let mut s = resample(pts, true, step);
    if s.len() < 8 {
        return None;
    }
    s = rotate_loop(&s, sharpest(&s, step, o.unit));
    let mut seq = build_sequence(&s, true, o, step);
    // Smooth loops have no natural start: use a joint found by the first pass, so the
    // arbitrary first split does not survive.
    if seq.el.len() >= 3 && !seq.joints[seq.el.len() - 1].sharp {
        let k = seq
            .joints
            .iter()
            .position(|j| j.sharp)
            .unwrap_or(seq.el.len() / 2);
        s = rotate_loop(&s, seq.el[k].j % (s.len() - 1));
        seq = build_sequence(&s, true, o, step);
    }
    if seq.el.is_empty() {
        return None;
    }
    let (edge, marks) = emit(&s, true, &seq, None, o, step);
    Some((finish(edge, marks, true), s))
}

/// Open contour whose two end points are fixed (shared with other contours).
pub fn fit_open(pts: &[Point], o: &FitOptions) -> Option<ContourFit> {
    fit_open_dirs(pts, o, None)
}

/// Like [`fit_open`], for one half of a mirror-symmetric outline: where the outline crosses the
/// mirror axis smoothly it must cross at a right angle (`dirs` = travel directions there).
pub fn fit_open_dirs(pts: &[Point], o: &FitOptions, dirs: Option<(Point, Point)>) -> Option<ContourFit> {
    by_level(pts, false, o, |o| fit_open_at(pts, o, dirs))
}

fn fit_open_at(pts: &[Point], o: &FitOptions, dirs: Option<(Point, Point)>) -> Option<(ContourFit, Vec<Point>)> {
    if pts.len() < 2 {
        return None;
    }
    if dirs.is_none() && o.overrides.iter().all(|&(q, _)| dist_to_polyline(q, pts).0 >= 3.0 * o.px) {
        let p0 = pts[0];
        let p1 = pts[pts.len() - 1];
        let chord = sub(p1, p0);
        let len = chord.x.hypot(chord.y);
        if pts.len() == 2 || len < 1e-6 {
            return Some((
                ContourFit {
                    edge: FittedEdge { start: p0, segments: vec![FittedSegment::Line { to: p1 }] },
                    corners: Vec::new(),
                },
                pts.to_vec(),
            ));
        }
        let dir = mul(chord, 1.0 / len);
        let mut max_d = 0.0f64;
        let mut signed = 0.0f64;
        for &p in &pts[1..pts.len() - 1] {
            let v = sub(p, p0);
            let t = (dot(v, dir) / len).clamp(0.0, 1.0);
            let d = dist(p, add(p0, mul(chord, t)));
            max_d = max_d.max(d);
            signed += cross(v, dir);
        }
        let mean_bias = (signed / (pts.len() - 2).max(1) as f64).abs();
        if max_d <= o.tol.max(0.28 * o.px) && mean_bias <= 0.14 * o.px {
            return Some((
                ContourFit {
                    edge: FittedEdge { start: p0, segments: vec![FittedSegment::Line { to: p1 }] },
                    corners: Vec::new(),
                },
                pts.to_vec(),
            ));
        }
    }
    if pts.len() < 5 {
        return Some((
            ContourFit {
                edge: FittedEdge {
                    start: pts[0],
                    segments: pts[1..].iter().map(|&to| FittedSegment::Line { to }).collect(),
                },
                corners: Vec::new(),
            },
            pts.to_vec(),
        ));
    }
    let step = step_for(pts, false, o.unit);
    let s = resample(pts, false, step);
    if s.len() < 6 {
        return Some((
            ContourFit {
                edge: FittedEdge {
                    start: pts[0],
                    segments: pts[1..].iter().map(|&to| FittedSegment::Line { to }).collect(),
                },
                corners: Vec::new(),
            },
            pts.to_vec(),
        ));
    }
    let seq = build_sequence_dirs(&s, false, o, step, dirs);
    let n = seq.el.len();
    if n == 0 {
        return None;
    }
    let (a, b) = (s[0], s[s.len() - 1]);
    let (mut ta, mut tb) = (tangent(seq.el[0].prim, a), tangent(seq.el[n - 1].prim, b));
    if let Some((da, db)) = dirs {
        if angle_between(ta, da) < 0.3 {
            ta = da;
        }
        if angle_between(tb, db) < 0.3 {
            tb = db;
        }
    } else {
        // Guard against noisy tiny end-arcs launching backwards-tangent bulbs at junctions.
        let reach = 2.0 * o.unit;
        let mut acc = 0.0;
        let mut ks = 1;
        while ks + 1 < s.len() && acc < reach {
            acc += dist(s[ks - 1], s[ks]);
            ks += 1;
        }
        let c_start = unit_vec(sub(s[ks], a));
        if dot(ta, c_start) < 0.707 {
            ta = c_start;
        }
        let mut acc = 0.0;
        let mut ke = s.len() - 2;
        while ke > 0 && acc < reach {
            acc += dist(s[ke], s[ke + 1]);
            ke -= 1;
        }
        let c_end = unit_vec(sub(b, s[ke]));
        if dot(tb, c_end) < 0.707 {
            tb = c_end;
        }
    }
    // A shared end point is fixed; a mirror-axis end may slide along the axis.
    let slide = |k: usize, p: Point| if dirs.is_some() { axis_hit(seq.el[k].prim, p, dirs.unwrap().0) } else { p };
    let ja = Joint { p: slide(0, a), sharp: true, ta, tb: ta, fillet: 0.0, bend: 0.0 };
    let jb = Joint { p: slide(n - 1, b), sharp: true, ta: tb, tb, fillet: 0.0, bend: 0.0 };
    let (edge, marks) = emit(&s, false, &seq, Some((ja, jb)), o, step);
    Some((finish(edge, marks, false), s))
}

pub fn flatten(edge: &FittedEdge, per_seg: usize) -> Vec<Point> {
    let mut out = vec![edge.start];
    let mut a = edge.start;
    for &s in &edge.segments {
        match s {
            FittedSegment::Line { to } => out.push(to),
            FittedSegment::Cubic { c1, c2, to } => {
                for k in 1..=per_seg {
                    out.push(eval_cubic(a, c1, c2, to, k as f64 / per_seg as f64));
                }
            }
        }
        a = seg_to(s);
    }
    out
}

fn foot(p: Point, a: Point, b: Point) -> Point {
    let d = sub(b, a);
    let l2 = dot(d, d);
    let t = if l2 > 1e-12 { (dot(sub(p, a), d) / l2).clamp(0.0, 1.0) } else { 0.0 };
    add(a, mul(d, t))
}

/// Distance of many points to one polyline.
pub struct Measure<'a>(&'a [Point], SegmentGrid);

impl<'a> Measure<'a> {
    pub fn new(poly: &'a [Point]) -> Self {
        Measure(poly, SegmentGrid::new(poly))
    }
    pub fn dist(&self, p: Point) -> f64 {
        let at = |k: usize| foot(p, self.0[k], self.0[k + 1]);
        let k = self.1.nearest(p, self.0.len() - 1, |k| {
            let q = sub(p, at(k));
            dot(q, q)
        });
        k.map_or(f64::INFINITY, |k| dist(p, at(k)))
    }
}

pub fn dist_to_polyline(p: Point, poly: &[Point]) -> (f64, Point) {
    let mut best = (f64::INFINITY, p);
    for w in poly.windows(2) {
        let q = foot(p, w[0], w[1]);
        let e = dist(p, q);
        if e < best.0 {
            best = (e, q);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A large outline with a notch four pixels wide. Rounding one of its corners leaves the other
    /// sharp and has the same radius, however coarsely the picture is drawn.
    #[test]
    fn corner_edits_are_as_exact_in_large_pictures() {
        let p = [(0.0, 0.0), (60.0, 0.0), (60.0, 20.0), (64.0, 20.0), (64.0, 0.0), (130.0, 0.0), (130.0, 90.0), (0.0, 90.0), (0.0, 0.0)];
        let mut pts = Vec::new();
        for w in p.windows(2) {
            let n = ((w[1].0 - w[0].0) as f64).hypot(w[1].1 - w[0].1) as usize * 2;
            pts.extend((0..n).map(|k| k as f64 / n as f64).map(|t| Point::new(w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t)));
        }
        for ease in [1.0, 2.5] {
            let o = FitOptions {
                px: 1.0, unit: 1.0, sigma: 0.08, blur: 0.2, mode: CornerMode::Auto, sharpness: 0.5, radius: 1.0,
                overrides: vec![(Point::new(60.0, 0.0), false)], tol: 0.0, ease,
            };
            let fit = fit_closed(&pts, &o).unwrap();
            let round: Vec<f64> = fit.corners.iter().filter(|c| !c.sharp).map(|c| c.radius).collect();
            assert_eq!(round, [2.4], "{ease}");
        }
    }
}
