//! Drawings made of upright right angles: pixel figures, block letters, frames.
//!
//! A side that is a few pixels long says little about its own direction, and compression bends
//! it. All sides of such a drawing together leave no doubt: every side is level or plumb, sides
//! in line share one position, and shared corners sit where the sides cross.
use crate::contour::{from_polygon, Measure, resample, ContourFit, FitOptions};
use crate::{HashMap, HashSet};
use ir::Point;

/// Distance between outline samples, in pixels.
const STEP: f64 = 0.4;
/// Samples this close to a corner (in pixels) are rounded by blur and say nothing of the side.
const NEAR_CORNER: f64 = 1.2;

/// How far from its right angle an outline may stay, in pixels, before the corner is a round one.
const ROUND: f64 = 1.2;

/// One level or plumb side.
#[derive(Clone, Copy, Debug)]
struct Side {
    level: bool,
    /// Its y if level, its x if plumb.
    at: f64,
    len: f64,
}

/// One outline: a loop (first point not repeated) or a piece between two shared corners.
struct Piece {
    s: Vec<Point>,
    closed: bool,
    sides: Vec<Side>,
}

/// The way an outline goes, cut into level and plumb sides; `None` if a side leans or bends.
fn read(points: &[Point], closed: bool, o: &FitOptions) -> Option<Piece> {
    let px = o.px;
    let mut s = resample(points, closed, STEP * px);
    if closed {
        s.pop();
    }
    let n = s.len();
    if n < 4 {
        return None;
    }
    let at = |i: usize| s[i % n];
    // Direction over a little more than two pixels, which is blind to ripple of the edge.
    let reach = 3usize;
    let level: Vec<bool> = (0..n)
        .map(|i| {
            let (a, b) = if closed { (at(i + n - reach.min(n)), at(i + reach)) } else { (s[i.saturating_sub(reach)], s[(i + reach).min(n - 1)]) };
            (b.x - a.x).abs() >= (b.y - a.y).abs()
        })
        .collect();
    let first = if closed { (0..n).find(|&i| level[i] != level[(i + n - 1) % n])? } else { 0 };
    // (level, first sample, number of samples)
    let mut runs: Vec<(bool, usize, usize)> = Vec::new();
    for i in first..first + n {
        match runs.last_mut() {
            Some(r) if r.0 == level[i % n] => r.2 += 1,
            _ => runs.push((level[i % n], i, 1)),
        }
    }
    let length = |r: &(bool, usize, usize)| {
        let (a, b) = (at(r.1), at(r.1 + r.2 - 1));
        if r.0 { (b.x - a.x).abs() } else { (b.y - a.y).abs() }
    };
    // What is left of the ripple are sides that lead nowhere.
    while runs.len() > if closed { 4 } else { 1 } {
        let m = runs.len();
        let (i, l) = (0..m).map(|i| (i, length(&runs[i]))).min_by(|a, b| a.1.total_cmp(&b.1))?;
        if l > px {
            break;
        }
        if closed {
            runs.rotate_left((i + m - 1) % m);
            runs[0].2 += runs[1].2 + runs[2].2;
            runs.drain(1..3);
        } else if i == 0 {
            runs[1] = (runs[1].0, runs[0].1, runs[0].2 + runs[1].2);
            runs.remove(0);
        } else if i + 1 == m {
            runs[m - 2].2 += runs[m - 1].2;
            runs.pop();
        } else {
            runs[i - 1].2 += runs[i].2 + runs[i + 1].2;
            runs.drain(i..i + 2);
        }
    }
    let mut sides = Vec::with_capacity(runs.len());
    let mut weak = 0;
    for r in &runs {
        let trim = ((NEAR_CORNER / STEP) as usize).min((r.2 - 1) / 3);
        let mut v: Vec<f64> = (r.1 + trim..r.1 + r.2 - trim).map(|i| if r.0 { at(i).y } else { at(i).x }).collect();
        let len = length(r);
        // Short sides are bent by compression, long ones only by the drawing itself.
        let calm = (3.0 * o.sigma).clamp(0.2 * px, 0.35 * px);
        let slack = 0.5 * px + (calm - 0.5 * px) * ((len / px - 8.0) / 22.0).clamp(0.0, 1.0);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let third = v.len() / 3;
        if third > 0 {
            let (a, b, c) = (mean(&v[..third]), mean(&v[third..v.len() - third]), mean(&v[v.len() - third..]));
            let off = (a - c).abs().max((b - 0.5 * (a + c)).abs());
            // Among many clear sides one of a few pixels may be smeared.
            weak += usize::from(off > slack);
            if off > slack && (len > 6.0 * px || off > 1.3 * px || 8 * weak > runs.len()) {
                return None;
            }
        }
        v.sort_by(f64::total_cmp);
        sides.push(Side { level: r.0, at: v[v.len() / 2], len });
    }
    Some(Piece { s, closed, sides })
}

/// Moves sides that are in line to one shared position.
fn line_up(pieces: &mut [Piece], px: f64) {
    for level in [true, false] {
        let mut v: Vec<(f64, f64, usize, usize)> = Vec::new();
        for (k, p) in pieces.iter().enumerate() {
            v.extend(p.sides.iter().enumerate().filter(|(_, s)| s.level == level).map(|(i, s)| (s.at, s.len.max(0.1 * px), k, i)));
        }
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut i = 0;
        while i < v.len() {
            let mut j = i + 1;
            while j < v.len() && v[j].0 - v[i].0 < 0.5 * px {
                j += 1;
            }
            let (weight, sum) = v[i..j].iter().fold((0.0, 0.0), |a, x| (a.0 + x.1, a.1 + x.0 * x.1));
            for x in &v[i..j] {
                pieces[x.2].sides[x.3].at = sum / weight;
            }
            i = j;
        }
    }
}

/// Where two sides that follow each other meet.
fn crossing(a: Side, b: Side) -> Point {
    if a.level { Point::new(b.at, a.at) } else { Point::new(a.at, b.at) }
}

/// The corners of a piece; `ends` are the shared corners of an open one.
fn corners(p: &Piece, ends: Option<(Point, Point)>) -> Vec<Point> {
    let n = p.sides.len();
    let mut out: Vec<Point> = p.sides.windows(2).map(|w| crossing(w[0], w[1])).collect();
    match ends {
        None => out.push(crossing(p.sides[n - 1], p.sides[0])),
        Some((a, b)) => {
            // A side that ends beside the shared corner gets there by a small step.
            let beside = |s: Side, q: Point| if s.level { Point::new(q.x, s.at) } else { Point::new(s.at, q.y) };
            out.insert(0, beside(p.sides[0], a));
            out.insert(0, a);
            out.push(beside(p.sides[n - 1], b));
            out.push(b);
        }
    }
    out.dedup_by(|a, b| (a.x - b.x).hypot(a.y - b.y) < 1e-9);
    out
}

/// Whether the drawing explains its outlines: the samples lie on it, and its corners are cut no
/// more than blur cuts a right angle, so rounded corners stay round.
fn explains(pieces: &[&Piece], drawn: &[Vec<Point>], o: &FitOptions, least: usize) -> bool {
    let (mut all, mut far) = (0usize, 0usize);
    let mut cut = Vec::new();
    for (p, poly) in pieces.iter().zip(drawn) {
        let mut ring = poly.clone();
        if p.closed {
            ring.push(poly[0]);
        }
        let to_ring = Measure::new(&ring);
        for &q in &p.s {
            let d = to_ring.dist(q);
            if d > 1.3 * o.px {
                return false;
            }
            all += 1;
            far += usize::from(d > 0.45 * o.px);
        }
        let inner = if p.closed { &poly[..] } else { &poly[1..poly.len().max(2) - 1] };
        let mut line = p.s.clone();
        if p.closed {
            line.push(p.s[0]);
        }
        let to_line = Measure::new(&line);
        cut.extend(inner.iter().map(|&c| to_line.dist(c)));
    }
    // So many right angles are no coincidence; a single letter has to be read more carefully.
    let many = cut.len() >= 24;
    let share = if many || pieces.len() > 1 { 0.06 } else { 0.04 };
    if cut.len() < least || far as f64 > share * all as f64 {
        return false;
    }
    // One corner of the drawing may be round while all others are sharp.
    if cut.iter().any(|&c| c > ROUND * o.px) {
        return false;
    }
    let m = cut.len() / 2;
    // The gap between a right angle and the arc of radius r inside it is 0.414 r. An enlarged
    // picture has corners only as sharp as the small one could tell, so the same share of its pixels
    // counts.
    let sharp = o.sharp_radius().max(1.24 * o.px);
    *cut.select_nth_unstable_by(m, f64::total_cmp).1 < 0.414 * sharp * if many { 1.4 } else { 1.0 }
}

/// One closed outline with at least six right angles, or `None` if it is anything else.
pub fn outline(points: &[Point], o: &FitOptions) -> Option<ContourFit> {
    let mut p = [read(points, true, o)?];
    if p[0].sides.len() < 6 {
        return None;
    }
    line_up(&mut p, o.px);
    let poly = corners(&p[0], None);
    explains(&[&p[0]], std::slice::from_ref(&poly), o, 6).then(|| from_polygon(&poly, true, o))
}

/// Outlines that meet in shared corners, given from one shared corner to the next. `o[k]` holds
/// the corner choices of the user for outline `k`; corners in `fixed` cannot move. `None` where the
/// drawing is anything else.
pub fn network(outlines: &[Option<&[Point]>], fixed: &[Point], o: &[FitOptions]) -> Vec<Option<ContourFit>> {
    let key = |p: Point| ((p.x * 64.0).round() as i64, (p.y * 64.0).round() as i64);
    let n = outlines.len();
    let mut out = vec![None; n];
    let mut read: Vec<Option<Piece>> = crate::relations::parallel(n, |k| outlines[k].and_then(|p| read(p, false, &o[k])));
    // (outline, whether it starts here)
    let mut meet: HashMap<(i64, i64), Vec<(usize, bool)>> = HashMap::default();
    for (k, p) in outlines.iter().enumerate() {
        if let Some(p) = p {
            meet.entry(key(p[0])).or_default().push((k, true));
            meet.entry(key(p[p.len() - 1])).or_default().push((k, false));
        }
    }
    // A shared corner can only move if everything that meets there is right-angled.
    let stuck: HashSet<_> = fixed.iter().map(|&p| key(p)).collect();
    let loose: Vec<usize> =
        meet.iter().filter(|(at, v)| stuck.contains(at) || v.iter().any(|&(k, _)| read[k].is_none())).flat_map(|m| m.1).map(|x| x.0).collect();
    loose.into_iter().for_each(|k| read[k] = None);
    let mut seen = vec![false; n];
    for first in 0..n {
        if seen[first] || read[first].is_none() {
            continue;
        }
        let mut ids = vec![first];
        seen[first] = true;
        let mut i = 0;
        while i < ids.len() {
            let p = outlines[ids[i]].unwrap();
            for q in [p[0], p[p.len() - 1]] {
                for &(k, _) in &meet[&key(q)] {
                    if !seen[k] && read[k].is_some() {
                        seen[k] = true;
                        ids.push(k);
                    }
                }
            }
            i += 1;
        }
        let mut pieces: Vec<Piece> = ids.iter().map(|&k| read[k].take().unwrap()).collect();
        let o1 = &o[first];
        line_up(&mut pieces, o1.px);
        let slot: HashMap<usize, usize> = ids.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let place = |p: Point| {
            // The longest side in each direction knows best.
            let (mut x, mut y) = ((p.x, 0.0), (p.y, 0.0));
            for (k, starts) in &meet[&key(p)] {
                let Some(&i) = slot.get(k) else { return p };
                let s = &pieces[i].sides;
                let s = if *starts { s[0] } else { s[s.len() - 1] };
                let t = if s.level { &mut y } else { &mut x };
                if s.len > t.1 {
                    *t = (s.at, s.len);
                }
            }
            Point::new(x.0, y.0)
        };
        let drawn: Vec<Vec<Point>> = ids
            .iter()
            .zip(&pieces)
            .map(|(&k, piece)| {
                let p = outlines[k].unwrap();
                corners(piece, Some((place(p[0]), place(p[p.len() - 1]))))
            })
            .collect();
        // Two outlines that leave a shared corner side by side would leave nothing between them.
        let mut ways: HashMap<(i64, i64), Vec<(f64, f64)>> = HashMap::default();
        for d in drawn.iter().filter(|d| d.len() > 1) {
            for (a, b) in [(d[0], d[1]), (d[d.len() - 1], d[d.len() - 2])] {
                let l = (b.x - a.x).hypot(b.y - a.y);
                ways.entry(key(a)).or_default().push(((b.x - a.x) / l, (b.y - a.y) / l));
            }
        }
        let split = ways.values().all(|v| v.iter().enumerate().all(|(i, a)| v[..i].iter().all(|b| a.0 * b.0 + a.1 * b.1 < 0.9)));
        if split && drawn.iter().all(|d| d.len() > 1) && explains(&pieces.iter().collect::<Vec<_>>(), &drawn, o1, 4) {
            for (&k, d) in ids.iter().zip(&drawn) {
                out[k] = Some(from_polygon(d, false, &o[k]));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contour::CornerMode;
    use crate::fit::FittedSegment;

    fn opts() -> FitOptions {
        FitOptions { px: 1.0, unit: 1.0, sigma: 0.08, blur: 0.3, mode: CornerMode::Auto, sharpness: 0.5, radius: 1.0, overrides: Vec::new(), tol: 0.0, ease: 1.0 }
    }

    /// Samples along a line of corners, bent by ripple as compression leaves it.
    fn traced(corners: &[(f64, f64)], ripple: f64) -> Vec<Point> {
        let mut out = Vec::new();
        for w in corners.windows(2) {
            let (a, b) = (w[0], w[1]);
            let l = (b.0 - a.0).hypot(b.1 - a.1);
            let n = (l / 0.5).round() as usize;
            for k in 0..n {
                let t = k as f64 / n as f64;
                let p = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                // Shared corners are the same point for all outlines.
                let off = if out.is_empty() { 0.0 } else { ripple * (0.9 * (p.0 + 1.7 * p.1)).sin() };
                out.push(Point::new(p.0 - (b.1 - a.1) / l * off, p.1 + (b.0 - a.0) / l * off));
            }
        }
        let end = corners[corners.len() - 1];
        out.push(Point::new(end.0, end.1));
        out
    }

    /// Every side is exactly level or plumb.
    fn upright(f: &ContourFit) -> bool {
        let mut at = f.edge.start;
        f.edge.segments.iter().all(|s| match s {
            FittedSegment::Line { to } => {
                let ok = to.x == at.x || to.y == at.y;
                at = *to;
                ok
            }
            _ => false,
        })
    }

    const STAIRS: [(f64, f64); 9] = [(0.0, 0.0), (18.0, 0.0), (18.0, 6.0), (12.0, 6.0), (12.0, 12.0), (6.0, 12.0), (6.0, 18.0), (0.0, 18.0), (0.0, 0.0)];

    fn ring(corners: &[(f64, f64)], ripple: f64) -> Vec<Point> {
        let mut p = traced(corners, ripple);
        p.pop();
        p
    }

    #[test]
    fn stairs_are_level_and_plumb_despite_ripple() {
        let f = outline(&ring(&STAIRS, 0.25), &opts()).expect("right angles only");
        assert_eq!((f.edge.segments.len(), f.corners.len()), (8, 8));
        assert!(upright(&f), "{:?}", f.edge);
        for c in STAIRS {
            assert!(f.corners.iter().any(|m| (m.p.x - c.0).hypot(m.p.y - c.1) < 0.4), "{c:?} {:?}", f.corners);
        }
    }

    #[test]
    fn leaning_rounded_and_bent_outlines_are_left_alone() {
        let (s, c) = 4f64.to_radians().sin_cos();
        let big: Vec<(f64, f64)> = STAIRS.iter().map(|p| (3.0 * p.0, 3.0 * p.1)).collect();
        let leaning: Vec<_> = big.iter().map(|p| (p.0 * c - p.1 * s, p.0 * s + p.1 * c)).collect();
        assert!(outline(&ring(&big, 0.05), &opts()).is_some());
        assert!(outline(&ring(&leaning, 0.05), &opts()).is_none());
        // Each corner cut by an arc of three pixels.
        let mut round = Vec::new();
        for k in 0..8 {
            let (a, b, d) = (big[(k + 7) % 8], big[k], big[k + 1]);
            let unit = |p: (f64, f64)| ((p.0 - b.0) / (p.0 - b.0).hypot(p.1 - b.1), (p.1 - b.1) / (p.0 - b.0).hypot(p.1 - b.1));
            let (u, v) = (unit(a), unit(d));
            for q in 0..=6 {
                let t = q as f64 / 6.0 * std::f64::consts::FRAC_PI_2;
                let (i, j) = (3.0 * (1.0 - t.sin()), 3.0 * (1.0 - t.cos()));
                round.push((b.0 + u.0 * i + v.0 * j, b.1 + u.1 * i + v.1 * j));
            }
        }
        round.push(round[0]);
        assert!(outline(&ring(&round, 0.0), &opts()).is_none());
        // One long side bulges by a pixel.
        let bent: Vec<Point> = ring(&big, 0.0).into_iter().map(|p| if p.y < 0.1 { Point::new(p.x, -(p.x / 54.0 * std::f64::consts::PI).sin()) } else { p }).collect();
        assert!(outline(&bent, &opts()).is_none());
    }

    #[test]
    fn one_round_corner_among_sharp_ones_stays_round() {
        let big: Vec<(f64, f64)> = STAIRS.iter().map(|p| (3.0 * p.0, 3.0 * p.1)).collect();
        let mut one = vec![(0.0, 4.0)];
        one.extend((1..=6).map(|q| (4.0 - 4.0 * (q as f64 * 0.2618).cos(), 4.0 - 4.0 * (q as f64 * 0.2618).sin())));
        one.extend(&big[1..8]);
        one.push(one[0]);
        assert!(outline(&ring(&one, 0.0), &opts()).is_none());
    }

    #[test]
    fn a_corner_edit_rounds_one_corner() {
        let o = FitOptions { overrides: vec![(Point::new(18.0, 0.0), false)], ..opts() };
        let f = outline(&ring(&STAIRS, 0.1), &o).unwrap();
        assert_eq!(f.corners.iter().filter(|c| !c.sharp).count(), 1);
        assert_eq!(f.edge.segments.iter().filter(|s| matches!(s, FittedSegment::Cubic { .. })).count(), 1);
    }

    /// An eye: white and black side by side, with two shared corners.
    fn eye() -> [Vec<Point>; 3] {
        let (a, b) = ((12.0, 6.0), (6.0, 12.0));
        [
            traced(&[a, (12.0, 0.0), (0.0, 0.0), (0.0, 12.0), b], 0.2),
            traced(&[a, (6.0, 6.0), b], 0.2),
            traced(&[a, (12.0, 12.0), b], 0.2),
        ]
    }

    #[test]
    fn outlines_that_meet_are_solved_together() {
        let e = eye();
        let all: Vec<Option<&[Point]>> = e.iter().map(|p| Some(&p[..])).collect();
        let f: Vec<ContourFit> = network(&all, &[], &vec![opts(); 3]).into_iter().map(|f| f.expect("part of the eye")).collect();
        assert!(f.iter().all(upright), "{f:?}");
        // All three still begin and end in the same two points.
        assert!(f.iter().all(|x| x.edge.start == f[0].edge.start && x.edge.end_point() == f[0].edge.end_point()));
    }

    #[test]
    fn a_shared_corner_only_moves_with_everything_that_meets_there() {
        let e = eye();
        let all: Vec<Option<&[Point]>> = e.iter().map(|p| Some(&p[..])).collect();
        assert!(network(&all, &[e[0][0]], &vec![opts(); 3]).iter().all(Option::is_none));
        // A slanted line from the same corner.
        let slant = traced(&[(12.0, 6.0), (30.0, 17.0)], 0.0);
        let with: Vec<Option<&[Point]>> = all.iter().copied().chain([Some(&slant[..])]).collect();
        assert!(network(&with, &[], &vec![opts(); 4]).iter().all(Option::is_none));
    }
}
