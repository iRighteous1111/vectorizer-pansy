//! Thin drawn lines.
//!
//! A line about as wide as a pixel never shows its ink: every pixel of it is a blend with the
//! surroundings, and where the line gets thinner the blend gets paler. Read pixel by pixel, one
//! black hair falls apart into black, navy, grey and lilac patches. Here a line is measured as what
//! it is: a centre line found to a fraction of a pixel, one ink, and the width that darkens the
//! picture as much as it is darkened. The measured lines are taken out of the picture, so that the
//! areas beside them meet cleanly, and are drawn on top as smooth outlines of varying width.

use crate::contour::{self, add, best_cubic, cross, dist, dot, mul, sub, unit_vec, FitOptions};
use crate::fit::{FittedEdge, FittedSegment};
use crate::palette::Palette;
use crate::relations::parallel;
use ir::{Point, RasterImage, Rgba8};

type Rgba = [f32; 4];

/// How a line stops.
#[derive(Debug, Clone, Copy, PartialEq)]
enum End {
    /// Runs out into a point.
    Point,
    /// Stops at its full width.
    Round,
    /// Runs on below another line or a dark area.
    Under,
}

#[derive(Debug, Clone)]
pub struct Line {
    pub label: u16,
    ink: Rgba8,
    /// Lighter than its ground.
    light: bool,
    /// Centre line and the distances of both outlines from it (left, right of the way).
    path: Vec<(Point, f64, f64)>,
    ends: [End; 2],
}

struct Picture {
    w: usize,
    h: usize,
    px: Vec<Rgba>,
}

fn luma(c: Rgba) -> f32 {
    // See-through pixels count as the paper below them.
    let a = c[3] / 255.0;
    a * (0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]) + (1.0 - a) * 255.0
}

fn rgb(c: Rgba8) -> Rgba {
    [c.r as f32, c.g as f32, c.b as f32, 255.0]
}

fn gap(a: Rgba, b: Rgba) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    [0, 1, 2, 3].map(|k| a[k] + t * (b[k] - a[k]))
}

fn median(v: &mut [f64]) -> f64 {
    let m = v.len() / 2;
    *v.select_nth_unstable_by(m, f64::total_cmp).1
}

fn median_colour(v: &[Rgba]) -> Rgba {
    [0, 1, 2, 3].map(|k| {
        let mut c: Vec<f32> = v.iter().map(|p| p[k]).collect();
        let m = c.len() / 2;
        *c.select_nth_unstable_by(m, f32::total_cmp).1
    })
}

fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    y.copysign(x)
}

impl Picture {
    fn new(img: &RasterImage) -> Self {
        let px = img.rgba.chunks_exact(4).map(|p| [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]).collect();
        Picture { w: img.width as usize, h: img.height as usize, px }
    }

    /// Colour at a spot between pixel centres.
    fn at(&self, p: Point) -> Rgba {
        let (x, y) = ((p.x - 0.5).clamp(0.0, self.w as f64 - 1.001), (p.y - 0.5).clamp(0.0, self.h as f64 - 1.001));
        let (i, j) = (x as usize, y as usize);
        let (u, v) = ((x - i as f64) as f32, (y - j as f64) as f32);
        let q = |a: usize, b: usize| self.px[b.min(self.h - 1) * self.w + a.min(self.w - 1)];
        mix(mix(q(i, j), q(i + 1, j), u), mix(q(i, j + 1), q(i + 1, j + 1), u), v)
    }
}

/// Convolves all rows and all columns with the kernels.
fn filter(src: &[f32], w: usize, h: usize, kx: &[f32], ky: &[f32]) -> Vec<f32> {
    let r = (kx.len() / 2) as isize;
    let rows = parallel(h, |y| {
        let row = &src[y * w..(y + 1) * w];
        (0..w as isize)
            .map(|x| kx.iter().enumerate().map(|(k, g)| g * row[(x + k as isize - r).clamp(0, w as isize - 1) as usize]).sum::<f32>())
            .collect::<Vec<f32>>()
    });
    parallel(h, |y| {
        let mut out = vec![0f32; w];
        for (k, g) in ky.iter().enumerate() {
            let row = &rows[(y as isize + k as isize - r).clamp(0, h as isize - 1) as usize];
            out.iter_mut().zip(row).for_each(|(o, v)| *o += g * v);
        }
        out
    })
    .concat()
}

/// A spot on the centre line of something dark: position, direction, strength.
#[derive(Clone, Copy)]
struct Spot {
    p: Point,
    dir: Point,
    force: f32,
}

/// Valleys of brightness: strongly curved across, and the lowest point lies within the pixel.
fn spots(pic: &Picture, sigma: f32, least: f32) -> Vec<Option<Spot>> {
    let (w, h) = (pic.w, pic.h);
    let lum: Vec<f32> = pic.px.iter().map(|&c| luma(c)).collect();
    let r = (3.5 * sigma).ceil() as i32;
    let s2 = sigma * sigma;
    let mut g: Vec<f32> = (-r..=r).map(|k| (-((k * k) as f32) / (2.0 * s2)).exp()).collect();
    let sum: f32 = g.iter().sum();
    g.iter_mut().for_each(|v| *v /= sum);
    let d1: Vec<f32> = (-r..=r).zip(&g).map(|(k, v)| k as f32 / s2 * v).collect();
    let mut d2: Vec<f32> = (-r..=r).zip(&g).map(|(k, v)| ((k * k) as f32 / (s2 * s2) - 1.0 / s2) * v).collect();
    let rest: f32 = d2.iter().sum::<f32>() / d2.len() as f32;
    d2.iter_mut().for_each(|v| *v -= rest);
    let gx = filter(&lum, w, h, &d1, &g);
    let gy = filter(&lum, w, h, &g, &d1);
    let xx = filter(&lum, w, h, &d2, &g);
    let yy = filter(&lum, w, h, &g, &d2);
    let xy = filter(&lum, w, h, &d1, &d1);
    (0..w * h)
        .map(|i| {
            let (a, b, c) = (xx[i], yy[i], xy[i]);
            let disc = (0.25 * (a - b) * (a - b) + c * c).sqrt();
            let across = 0.5 * (a + b) + disc;
            let force = across * s2;
            if force < least {
                return None;
            }
            let (nx, ny) = if c.abs() > 1e-6 { (across - b, c) } else if a > b { (1.0, 0.0) } else { (0.0, 1.0) };
            let l = nx.hypot(ny).max(1e-9);
            let (nx, ny) = (nx / l, ny / l);
            let t = -(gx[i] * nx + gy[i] * ny) / across;
            if (t * nx).abs() > 0.6 || (t * ny).abs() > 0.6 {
                return None;
            }
            let p = Point::new((i % w) as f64 + 0.5 + (t * nx) as f64, (i / w) as f64 + 0.5 + (t * ny) as f64);
            Some(Spot { p, dir: Point::new(-ny as f64, nx as f64), force })
        })
        .collect()
}

/// Joins spots to lines, strongest first. A line may run on through paler spots, over a gap of a
/// pixel or two, and stops where it meets another one: there it gets that spot as its last point.
fn trace(found: &[Option<Spot>], w: usize, h: usize, s: f64, start: f32) -> Vec<(Vec<Point>, [bool; 2])> {
    let mut owner = vec![0u32; found.len()];
    let mut seeds: Vec<usize> = (0..found.len()).filter(|&i| found[i].is_some_and(|f| f.force >= start)).collect();
    seeds.sort_by(|&a, &b| found[b].unwrap().force.total_cmp(&found[a].unwrap().force).then(a.cmp(&b)));
    let mut lines = Vec::new();
    for (n, &seed) in seeds.iter().enumerate() {
        if owner[seed] != 0 {
            continue;
        }
        let id = n as u32 + 1;
        owner[seed] = id;
        let mut halves = Vec::new();
        let mut met = [false; 2];
        for (k, sign) in [1.0, -1.0].into_iter().enumerate() {
            let first = found[seed].unwrap();
            let (mut p, mut d) = (first.p, mul(first.dir, sign));
            let mut half: Vec<Point> = Vec::new();
            loop {
                let (cx, cy) = (p.x as isize, p.y as isize);
                let mut best: Option<(f64, usize, Point)> = None;
                let mut join: Option<(f64, Point)> = None;
                for reach in [1, (2.0 * s) as isize] {
                    for y in (cy - reach).max(0)..=(cy + reach).min(h as isize - 1) {
                        for x in (cx - reach).max(0)..=(cx + reach).min(w as isize - 1) {
                            let i = y as usize * w + x as usize;
                            let Some(f) = found[i] else { continue };
                            let v = sub(f.p, p);
                            let l = dist(f.p, p);
                            // Ahead, the more so the further away.
                            if l < 0.3 || dot(v, d) < l * if reach == 1 { 0.6 } else { 0.92 } {
                                continue;
                            }
                            let along = if dot(f.dir, d) < 0.0 { mul(f.dir, -1.0) } else { f.dir };
                            if owner[i] == 0 {
                                let turn = contour::angle_between(along, d);
                                let cost = l + 1.5 * turn;
                                if turn < if reach == 1 { 0.9 } else { 0.35 } && best.is_none_or(|b| cost < b.0) {
                                    best = Some((cost, i, along));
                                }
                            } else if (owner[i] != id || half.len() > 12) && join.is_none_or(|j| l < j.0) {
                                join = Some((l, f.p));
                            }
                        }
                    }
                    if best.is_some() || join.is_some() {
                        break;
                    }
                }
                let Some((_, i, along)) = best else {
                    if let Some((_, q)) = join {
                        half.push(q);
                        met[k] = true;
                    }
                    break;
                };
                let q = found[i].unwrap().p;
                owner[i] = id;
                // The twin spots beside the way belong to this line too.
                let (qx, qy) = (q.x as isize, q.y as isize);
                for y in (qy - 1).max(0)..=(qy + 1).min(h as isize - 1) {
                    for x in (qx - 1).max(0)..=(qx + 1).min(w as isize - 1) {
                        let j = y as usize * w + x as usize;
                        if owner[j] == 0 && found[j].is_some_and(|f| dot(sub(f.p, q), along).abs() < 0.55 && dist(f.p, q) < 1.2) {
                            owner[j] = id;
                        }
                    }
                }
                let step = unit_vec(sub(q, p));
                d = unit_vec(add(mul(d, 0.4), add(mul(along, 0.4), mul(step, 0.2))));
                p = q;
                half.push(q);
            }
            halves.push(half);
        }
        let mut pts: Vec<Point> = halves[1].iter().rev().copied().collect();
        pts.push(found[seed].unwrap().p);
        pts.extend(&halves[0]);
        lines.push((pts, [met[1], met[0]]));
    }
    lines
}

/// One side of a line at one spot.
#[derive(Clone, Copy)]
struct Side {
    /// Colour beside the line.
    ground: Rgba,
    /// Where that colour is reached.
    shoulder: f64,
    /// Darkness summed up from the centre line to there.
    dark: f64,
    /// How far out the picture is closer to the ink of the middle than to that colour.
    solid: f64,
}

/// Samples per source pixel across a line.
const FINE: f64 = 4.0;

fn side(pic: &Picture, p: Point, out: Point, s: f64) -> Side {
    let h = s / FINE;
    let n = (4.5 * FINE) as usize;
    let c: Vec<Rgba> = (0..=n).map(|k| pic.at(add(p, mul(out, k as f64 * h)))).collect();
    let f: Vec<f32> = c.iter().map(|&c| luma(c)).collect();
    // Uphill until the picture gets darker again: there something else begins. A low sill on the
    // way to a much brighter ground is only shading beside the line.
    let (mut top, mut last) = (f[0], n);
    for (k, &v) in f.iter().enumerate() {
        if v < top - 3.0 - 0.12 * (top - f[0]) {
            let ahead = f[k..].iter().take_while(|&&a| a > f[0] - 12.0).copied().fold(0.0, f32::max);
            if top - f[0] > 0.3 * (ahead - f[0]) {
                last = k - 1;
                break;
            }
        }
        top = top.max(v);
    }
    let level = |t: f32| f[0] + t * (top - f[0]);
    let shoulder = (0..=last).find(|&k| f[k] >= level(0.92)).unwrap_or(last);
    let to = last.min(shoulder + (1.5 * FINE) as usize);
    let beside: Vec<Rgba> = (shoulder..=to).filter(|&k| f[k] >= level(0.85)).map(|k| c[k]).collect();
    let ground = if beside.is_empty() { c[shoulder] } else { median_colour(&beside) };
    Side { ground, shoulder: shoulder as f64 * h, dark: 0.0, solid: 0.0 }
}

fn darkness(pic: &Picture, p: Point, out: Point, s: f64, side: &Side, core: f32) -> (f64, f64) {
    let h = s / FINE;
    let n = (side.shoulder / h).round() as usize;
    let g = luma(side.ground);
    let f = |k: usize| (g - luma(pic.at(add(p, mul(out, k as f64 * h))))).max(0.0) as f64;
    let half = 0.5 * (g - core).max(0.0) as f64;
    let solid = (0..n).find(|&k| f(k) < half).unwrap_or(n);
    ((0..n).map(|k| 0.5 * (f(k) + f(k + 1)) * h).sum(), solid as f64 * h)
}

struct Measured {
    p: Point,
    n: Point,
    /// Colour on the centre line.
    core: Rgba,
    sides: [Side; 2],
}

fn measure(pic: &Picture, pts: &[Point], s: f64) -> Vec<Measured> {
    let n = pts.len();
    let gauge = (1.5 * s) as usize;
    let mut m: Vec<Measured> = (0..n)
        .map(|k| {
            let d = unit_vec(sub(pts[(k + gauge).min(n - 1)], pts[k.saturating_sub(gauge)]));
            let nrm = Point::new(-d.y, d.x);
            let core = median_colour(&[-0.25, 0.0, 0.25].map(|o| pic.at(add(pts[k], mul(d, o * s)))));
            Measured { p: pts[k], n: nrm, core, sides: [side(pic, pts[k], nrm, s), side(pic, pts[k], mul(nrm, -1.0), s)] }
        })
        .collect();
    // The colour beside a line changes slowly along it; a stray value is another line close by.
    let reach = (3.0 * s) as usize;
    for q in 0..2 {
        let calm: Vec<(Rgba, f64)> = (0..n)
            .map(|k| {
                let w = &m[k.saturating_sub(reach)..(k + reach + 1).min(n)];
                let g: Vec<Rgba> = w.iter().map(|x| x.sides[q].ground).collect();
                let mut b: Vec<f64> = w.iter().map(|x| x.sides[q].shoulder).collect();
                (median_colour(&g), median(&mut b))
            })
            .collect();
        for (k, (ground, shoulder)) in calm.into_iter().enumerate() {
            m[k].sides[q].ground = ground;
            m[k].sides[q].shoulder = shoulder;
        }
    }
    for x in &mut m {
        for (q, out) in [x.n, mul(x.n, -1.0)].into_iter().enumerate() {
            (x.sides[q].dark, x.sides[q].solid) = darkness(pic, x.p, out, s, &x.sides[q], luma(x.core));
        }
    }
    m
}

/// Distances of both outlines from the centre line if the line is drawn in this ink. Shading beside
/// a line darkens the picture too, but further out than the line itself can.
fn clear_widths(x: &Measured, ink: f32, blur: f64) -> Option<[f64; 2]> {
    let w = half_widths(x, ink)?;
    let ground = 0.5 * (luma(x.sides[0].ground) + luma(x.sides[1].ground));
    let cover = ((ground - luma(x.core)) / (ground - ink).max(1.0)) as f64;
    // The width that gives this much ink on the centre line.
    let (mut lo, mut hi) = (0.0, 4.0 * blur);
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if erf(mid / (8f64.sqrt() * blur)) < cover { lo = mid } else { hi = mid }
    }
    // A line that shows its full ink is as wide as it looks.
    let most = |q: usize| if cover > 0.8 { x.sides[q].solid.max(1.28 * blur) } else { 0.6 * lo };
    Some([0, 1].map(|q| w[q].min(most(q) + 0.12 * blur)))
}

fn half_widths(x: &Measured, ink: f32) -> Option<[f64; 2]> {
    let d = x.sides.map(|s| (luma(s.ground) - ink) as f64);
    let most = d[0].max(d[1]);
    if most < 8.0 {
        return None;
    }
    let own = [0, 1].map(|q| (d[q] > 20.0f64.min(0.6 * most) && d[q] > 0.3 * most).then(|| x.sides[q].dark / d[q]));
    // Nothing to measure against a ground as dark as the ink.
    Some(match own {
        [Some(a), Some(b)] => [a, b],
        [Some(a), None] => [a, a],
        [None, Some(b)] => [b, b],
        _ => return None,
    })
}

/// How far this ink is from explaining the colour on the centre line.
fn misfit(x: &Measured, ink: Rgba, blur: f64) -> f64 {
    let Some(w) = half_widths(x, luma(ink)) else { return 200.0 };
    let cover = erf((w[0] + w[1]) / (8f64.sqrt() * blur)) as f32;
    let guess = mix(mix(x.sides[0].ground, x.sides[1].ground, 0.5), ink, cover);
    // Shading beside the line is no part of its ink: too much darkness counts less.
    gap(guess, x.core) as f64 * if luma(guess) < luma(x.core) { 0.5 } else { 1.0 }
}

/// Whether a line of this ink can never look like this: darker than the ink, or of another hue.
fn foreign(x: &Measured, ink: Rgba) -> bool {
    let ground = mix(x.sides[0].ground, x.sides[1].ground, 0.5);
    let (g, i, c) = (luma(ground), luma(ink), luma(x.core));
    if c < i - 20.0 {
        return true;
    }
    let guess = mix(ground, ink, ((g - c) / (g - i).max(1.0)).clamp(0.0, 1.0));
    gap(guess, x.core) > 42.0
}

/// The ink that explains a line best: spread over the measured width and blurred like the picture,
/// it must give the colour on the centre line. A black hair and a grey one differ in this way even
/// if both are the same grey in the middle: the black one is thinner.
fn find_ink(m: &[&Measured], palette: &Palette, solid: &[usize], blur: f64, light: bool) -> Option<(Result<usize, Rgba>, f32)> {
    let miss = |ink: Rgba| -> f32 { median(&mut m.iter().map(|x| misfit(x, ink, blur)).collect::<Vec<_>>()) as f32 };
    // Blur only makes a line paler: its ink is at least as dark as its darkest stretch.
    let mut tones: Vec<f64> = m.iter().map(|x| luma(x.core) as f64).collect();
    let k = tones.len() / 8;
    let darkest = *tones.select_nth_unstable_by(k, f64::total_cmp).1 as f32;
    let ground = m.iter().map(|x| 0.5 * (luma(x.sides[0].ground) + luma(x.sides[1].ground))).sum::<f32>() / m.len() as f32;
    // A faint dark line is a pen running dry. A faint light one is a gleam, not a hair of white.
    let most = if light { 1.6 * (ground - darkest) } else { 255.0 };
    let all: Vec<f32> = palette
        .colors
        .iter()
        .map(|&c| {
            let ink = luma(rgb(c));
            miss(rgb(c)) + 2.0 * (ink - darkest - 14.0).max(ground - ink - most).max(0.0)
        })
        .collect();
    let least = all.iter().copied().fold(f32::MAX, f32::min);
    // Among inks that do equally well the darkest, but no stray shade that only blends made.
    let common = solid.iter().sum::<usize>() / 2000;
    let close = (0.035 * (ground - darkest)).clamp(0.5, 6.0);
    let best = (0..all.len()).filter(|&k| all[k] <= least + close).min_by(|&a, &b| {
        (solid[a] < common).cmp(&(solid[b] < common)).then(luma(rgb(palette.colors[a])).total_cmp(&luma(rgb(palette.colors[b]))))
    })?;
    // A faint line differs little from its ground: the ink must be nearer to it than that.
    if least > if light { 10f32.min(0.15 * (ground - darkest)) } else { 10.0 } {
        let mut core: Vec<Rgba> = m.iter().map(|x| x.core).collect();
        core.sort_by(|a, b| luma(*a).total_cmp(&luma(*b)));
        let mut own = median_colour(&core[..(core.len() / 5).max(1)]);
        if light {
            // The ink that shows this colour through the blur, at the width the line has in it.
            let mut shown: Vec<f64> = m
                .iter()
                .filter_map(|x| half_widths(x, luma(own)))
                .map(|w| erf((w[0] + w[1]) / (8f64.sqrt() * blur)))
                .collect();
            if !shown.is_empty() {
                let grounds: Vec<Rgba> = m.iter().map(|x| mix(x.sides[0].ground, x.sides[1].ground, 0.5)).collect();
                own = mix(median_colour(&grounds), own, 1.0 / (median(&mut shown) as f32).max(0.65)).map(|v| v.clamp(0.0, 255.0));
            }
        }
        let e = miss(own);
        if e < 0.7 * least {
            return Some((Err(own), e));
        }
    }
    Some((Ok(best), all[best]))
}

/// Finds the thin lines of a picture, and gives the picture without them and the pixels where they
/// were. Their labels are not valid
/// before [`match_inks`].
pub fn take_lines(img: &RasterImage, palette: &Palette, light: bool) -> (Vec<Line>, RasterImage, Vec<bool>) {
    let s = crate::style::raw_scale() as f64;
    let (w, h) = (img.width as usize, img.height as usize);
    let mut clean = img.clone();
    if w < 12 || h < 12 {
        return (Vec::new(), clean, vec![false; w * h]);
    }
    let pic = Picture::new(img);
    let cartoon = crate::style::get() == crate::style::Style::Cartoon;
    let (start, least) = if light { (5.0, 2.5) } else if cartoon { (9.0, 3.5) } else { (18.0, 7.0) };
    let found = spots(&pic, (0.9 * s) as f32, least);
    let mut traced = trace(&found, w, h, s, start);
    traced.retain(|t| t.0.len() as f64 >= 5.0 * s);
    let measured = parallel(traced.len(), |k| measure(&pic, &traced[k].0, s));

    let inks: Vec<Rgba> = palette.colors.iter().map(|&c| rgb(c)).collect();
    let mut solid = vec![0usize; inks.len()];
    for p in pic.px.iter().step_by(3) {
        if let Some(k) = inks.iter().position(|&c| gap(c, *p) < 7.0) {
            solid[k] += 1;
        }
    }

    // How much the picture is blurred: along a line its width and its depth change together, and
    // only the right blur lets one ink explain both.
    let mut long: Vec<usize> = (0..measured.len()).collect();
    long.sort_by_key(|&k| std::cmp::Reverse(measured[k].len()));
    long.truncate(160);
    let tests: Vec<Vec<&Measured>> = long
        .iter()
        .map(|&k| {
            let all: Vec<&Measured> = measured[k]
                .iter()
                .filter(|x| half_widths(x, 0.0).is_some_and(|w| w[0] + w[1] < WIDE * s))
                .collect();
            all.iter().step_by((all.len() / 24).max(1)).copied().collect()
        })
        .filter(|t: &Vec<&Measured>| t.len() >= 12)
        .collect();
    let misses = parallel(11, |k| {
        let blur = (0.4 + 0.05 * k as f64) * s;
        let e = tests.iter().filter_map(|t| find_ink(t, palette, &solid, blur, light)).map(|(_, e)| e.min(60.0)).sum::<f32>();
        (e, blur)
    });
    let blur = if tests.len() < 3 { 0.6 * s } else { misses.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1 };

    let gate = if cartoon { 9.0 } else { 30.0 };
    let pieces = parallel(measured.len(), |k| cut(&pic, &measured[k], traced[k].1, palette, &solid, blur, s, gate, 0.0, light));
    let mut lines = Vec::new();
    let mut cover = vec![f32::MAX; w * h];
    // Share of ink at a pixel that no line accounts for.
    let mut owing = vec![f32::MAX; w * h];
    let mut back = vec![false; w * h];
    for (k, list) in pieces.into_iter().enumerate() {
        for piece in list {
            let m = &measured[k][piece.from..=piece.to];
            let ink = match piece.ink {
                Ok(l) => palette.colors[l],
                Err(c) => Rgba8::rgb(c[0] as u8, c[1] as u8, c[2] as u8),
            };
            erase(&pic, &mut clean, &mut cover, &mut owing, m, &piece, luma(rgb(ink)), blur, s);
            let m = &measured[k][piece.from - piece.spare[0]..=piece.to + piece.spare[1]];
            lines.push(finish(&pic, m, piece, ink, s));
        }
    }
    // What was taken out must come back with the lines. Where more was dark than they draw (corners,
    // joints, shading), the picture stays as it was.
    let reach = (1.6 * s).round() as isize;
    let open = |i: usize| cover[i] < f32::MAX && owing[i] > 0.4;
    let far = (2.0 * s) as usize;
    let mut seen = vec![false; w * h];
    for start in 0..w * h {
        if seen[start] || !open(start) {
            continue;
        }
        seen[start] = true;
        let mut group = vec![start];
        let (mut q, mut tied) = (0, false);
        while q < group.len() {
            let i = group[q];
            q += 1;
            let (x, y) = (i % w, i / w);
            for v in y.saturating_sub(far)..=(y + far).min(h - 1) {
                for u in x.saturating_sub(far)..=(x + far).min(w - 1) {
                    let j = v * w + u;
                    if !seen[j] && open(j) && v.abs_diff(y) < 2 && u.abs_diff(x) < 2 {
                        seen[j] = true;
                        group.push(j);
                    }
                    tied |= cover[j] == f32::MAX && luma(pic.px[j]) < luma(pic.px[i]) + 30.0;
                }
            }
        }
        // A speck in the middle of a line is noise, unless it is part of an area.
        if group.len() as f64 <= if tied { 0.4 } else { 7.0 } * s * s {
            continue;
        }
        for i in group {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            for v in (y - reach).max(0)..=(y + reach).min(h as isize - 1) {
                for u in (x - reach).max(0)..=(x + reach).min(w as isize - 1) {
                    if (u - x) * (u - x) + (v - y) * (v - y) <= reach * reach {
                        let j = v as usize * w + u as usize;
                        clean.rgba[j * 4..j * 4 + 4].copy_from_slice(&img.rgba[j * 4..j * 4 + 4]);
                        back[j] = true;
                    }
                }
            }
        }
    }
    back.iter().zip(&mut cover).filter(|b| *b.0).for_each(|(_, c)| *c = f32::MAX);
    let painted = cover.iter().map(|&c| c < f32::MAX).collect();
    (lines, clean, painted)
}

/// Dark lines, and then light ones, which are dark in the negative. The light ones come second: the
/// bright rim beside a dark line has left the picture with it. They are listed first, to be drawn
/// under the dark ones that cross them.
pub fn take_all_lines(img: &RasterImage, palette: &Palette) -> (Vec<Line>, RasterImage, Vec<bool>) {
    let (dark, clean, mut painted) = take_lines(img, palette, false);
    let turned = |c: Rgba8| Rgba8 { r: 255 - c.r, g: 255 - c.g, b: 255 - c.b, a: c.a };
    let turn = |img: &mut RasterImage| img.rgba.chunks_exact_mut(4).for_each(|p| p[..3].iter_mut().for_each(|v| *v = 255 - *v));
    let mut film = clean;
    turn(&mut film);
    let inks = Palette { colors: palette.colors.iter().map(|&c| turned(c)).collect(), ..palette.clone() };
    let (mut lines, mut clean, also) = take_lines(&film, &inks, true);
    turn(&mut clean);
    lines.iter_mut().for_each(|l| (l.ink, l.light) = (turned(l.ink), true));
    lines.extend(dark);
    painted.iter_mut().zip(also).for_each(|(p, a)| *p |= a);
    (lines, clean, painted)
}

/// Lines measured in a picture with something painted over may have an ink that is only a mixture
/// with the paint. Those get the colour they have in the real picture.
pub fn true_inks(lines: &mut [Line], real: &RasterImage) {
    let (w, h) = (real.width as usize, real.height as usize);
    for line in lines {
        let at = |p: Point| (p.y.max(0.0) as usize).min(h - 1) * w + (p.x.max(0.0) as usize).min(w - 1);
        let seen: Vec<Rgba> = line.path.iter().map(|q| rgb(crate::palette::pixel_rgba(real, at(q.0) % w, at(q.0) / w))).collect();
        if seen.is_empty() {
            continue;
        }
        let c = median_colour(&seen);
        let true_ink = Rgba8::rgb(c[0].round() as u8, c[1].round() as u8, c[2].round() as u8);
        let off = crate::palette::perceptual_dist(ir::color::srgb_to_oklab(true_ink), ir::color::srgb_to_oklab(line.ink));
        if off > 0.12 {
            line.ink = true_ink;
        }
    }
}

/// Several shades of one ink may be in use: a line takes the one of the areas it touches, or else
/// the most common one.
pub fn match_inks(lines: &mut [Line], labels: &[u16], width: usize, palette: &mut Palette) {
    let height = labels.len() / width.max(1);
    let mut used = vec![0usize; palette.colors.len()];
    for &l in labels {
        if let Some(n) = used.get_mut(l as usize) {
            *n += 1;
        }
    }
    for line in lines {
        let own = ir::color::srgb_to_oklab(line.ink);
        // Near black, shades differ in numbers only.
        let alike = if line.light {
            0.015
        } else if luma(rgb(line.ink)) < 60.0 { 0.09 } else { 0.03 };
        let near: Vec<bool> = palette.oklab.iter().map(|&c| crate::palette::perceptual_dist(c, own) < alike).collect();
        let mut touched = vec![0usize; used.len()];
        for &(p, a, b) in &line.path {
            let r = (a.max(b) + 2.0).ceil() as isize;
            for (dx, dy) in [(0, 0), (r, 0), (-r, 0), (0, r), (0, -r)] {
                let (x, y) = (p.x as isize + dx, p.y as isize + dy);
                if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
                    let l = labels[y as usize * width + x as usize] as usize;
                    if near.get(l) == Some(&true) {
                        touched[l] += 1;
                    }
                }
            }
        }
        let most = |v: &[usize]| (0..v.len()).filter(|&k| near[k] && v[k] > 0).max_by_key(|&k| (v[k], std::cmp::Reverse(k)));
        let found = most(&touched).filter(|&k| touched[k] > 3 && used[k] * 20 > most(&used).map_or(0, |k| used[k])).or_else(|| most(&used));
        line.label = found.unwrap_or_else(|| {
            palette.colors.push(line.ink);
            palette.oklab.push(own);
            // Further lines of this ink find it.
            used.push(1);
            palette.colors.len() - 1
        }) as u16;
    }
}

/// Lines wider than this many source pixels are areas like others.
const WIDE: f64 = 3.0;
/// A line this wide shows its full ink in most places: read as an area it comes out just as well,
/// and shares its edges with the areas beside it.
const THIN: f64 = 2.0;

struct Piece {
    /// Which part of the traced line leaves the picture.
    from: usize,
    to: usize,
    ink: Result<usize, Rgba>,
    ends: [End; 2],
    /// Half widths, for a little more than that part where the line goes on as an area.
    half: Vec<[f64; 2]>,
    spare: [usize; 2],
    /// What to paint over the line on either side, and how far out.
    fill: Vec<[(Rgba, f64); 2]>,
}

/// Up to 60 spots of a line that tell its ink: where it ends it may already run into another one.
fn inner(m: &[Measured], s: f64) -> Vec<&Measured> {
    let skip = ((2.5 * s) as usize).min(m.len() / 4);
    let m = &m[skip..m.len() - skip];
    m.iter().step_by((m.len() / 60).max(1)).collect()
}

/// A short stroke of a pen, such as an eyelash: on one ground, swelling once and running out thin.
/// The stem of a letter is as wide at its ends as in the middle.
#[allow(clippy::too_many_arguments)]
fn stroke(widths: &[f64], depths: &[f64], met: [bool; 2], long: f64, apart: f64, e: f32, usual: f64, s: f64) -> bool {
    let n = widths.len();
    if n < 8 || long < (5.0 * s).max(4.0 * usual) || apart > 24.0 || e > 14.0 {
        return false;
    }
    let part = |v: &[f64], a: usize, b: usize| median(&mut v[a..b.max(a + 1)].to_vec());
    // How much the depth goes up and down beyond rising once and falling once.
    let five: Vec<f64> = (0..5).map(|k| part(depths, k * n / 5, (k + 1) * n / 5)).collect();
    let most = five.iter().copied().fold(0.0, f64::max);
    let climbs = five.windows(2).map(|d| (d[1] - d[0]).abs()).sum::<f64>() - (2.0 * most - five[0] - five[4]);
    let middle = part(widths, n / 3, 2 * n / 3);
    let ends = [part(widths, 0, n / 8), part(widths, n - n / 8, n)];
    // Where it runs into another line, its width there says nothing.
    let free: Vec<f64> = (0..2).filter(|&q| !met[q]).map(|q| ends[q]).collect();
    climbs < 0.12 * most && free.iter().any(|&w| w < 0.6 * middle) && free.iter().all(|&w| w < 1.15 * middle)
}

/// Splits a traced line where it gets so wide that it is an area, or stops being a line.
fn cut(pic: &Picture, m: &[Measured], met: [bool; 2], palette: &Palette, solid: &[usize], blur: f64, s: f64, gate: f32, joined: f64, light: bool) -> Vec<Piece> {
    let Some((ink, _)) = find_ink(&inner(m, s), palette, solid, blur, light) else { return Vec::new() };
    let tone = luma(match ink {
        Ok(k) => rgb(palette.colors[k]),
        Err(c) => c,
    });
    let n = m.len();
    // One line may go on as another one: where the ink fails for a while, a new one begins.
    let colour = match ink {
        Ok(k) => rgb(palette.colors[k]),
        Err(c) => c,
    };
    let least = (8.0 * s) as usize;
    if n > 3 * least / 2 {
        let e: Vec<f64> = m.iter().map(|x| if foreign(x, colour) { 1.0 } else { 0.0 }).collect();
        let bad: Vec<bool> = (0..n)
            .map(|k| median(&mut e[k.saturating_sub(least / 4)..(k + least / 4 + 1).min(n)].to_vec()) > 0.5)
            .collect();
        let whole = joined.max(m.windows(2).map(|p| dist(p[0].p, p[1].p)).sum());
        let mut from = 0;
        for k in 1..=n {
            if k < n && bad[k] == bad[from] {
                continue;
            }
            if bad[from] && k - from >= least && k - from < n {
                let mut out = Vec::new();
                for (a, b) in [(0, from), (from, k), (k, n)] {
                    if b - a > least / 2 {
                        let part = cut(pic, &m[a..b], [a > 0 || met[0], b < n || met[1]], palette, solid, blur, s, gate, whole, light);
                        out.extend(part.into_iter().map(|p| Piece { from: p.from + a, to: p.to + a, ..p }));
                    }
                }
                return out;
            }
            from = k;
        }
    }
    let raw: Vec<Option<[f64; 2]>> = m.iter().map(|x| clear_widths(x, tone, blur)).collect();
    let reach = (1.5 * s) as usize;
    let wide: Vec<bool> = (0..n)
        .map(|k| {
            let mut v: Vec<f64> = raw[k.saturating_sub(reach)..(k + reach + 1).min(n)]
                .iter()
                .map(|w| w.map_or(9.0 * s, |w| w[0] + w[1]))
                .collect();
            // Dark on one side only: the edge of an area.
            let rise = m[k].sides.map(|q| luma(q.ground) - luma(m[k].core));
            let shallow = rise[0].min(rise[1]) < 5.0f32.max(0.2 * rise[0].max(rise[1]));
            median(&mut v) > WIDE * s || shallow
        })
        .collect();
    let widest = |a: usize, b: usize| {
        let mut v: Vec<f64> = raw[a..=b].iter().map(|w| w.map_or(9.0 * s, |w| w[0] + w[1])).collect();
        let k = v.len() * 9 / 10;
        *v.select_nth_unstable_by(k, f64::total_cmp).1
    };
    // Runs of the same kind; short ones give way to what is around them.
    let mut runs: Vec<(usize, usize, bool)> = Vec::new();
    for k in 0..n {
        match runs.last_mut() {
            Some(r) if r.2 == wide[k] => r.1 = k,
            _ => runs.push((k, k, wide[k])),
        }
    }
    // A line that is now and then a little over the limit is still one line.
    if runs.iter().any(|r| !r.2) {
        for r in runs.iter_mut().filter(|r| r.2) {
            r.2 = widest(r.0, r.1) > 1.5 * WIDE * s;
        }
    }
    for (kind, least) in [(true, 5.0 * s), (false, 8.0 * s)] {
        let mut merged: Vec<(usize, usize, bool)> = Vec::new();
        let last = runs.len() - 1;
        for (k, mut r) in runs.iter().copied().enumerate() {
            let inner = k > 0 && k < last;
            if r.2 == kind && inner && ((r.1 - r.0 + 1) as f64) < least {
                r.2 = !kind;
            }
            match merged.last_mut() {
                Some(p) if p.2 == r.2 => p.1 = r.1,
                _ => merged.push(r),
            }
        }
        runs = merged;
    }
    let mut out = Vec::new();
    for (from, to, wide) in runs {
        if wide {
            continue;
        }
        let part = &m[from..=to];
        let long: f64 = part.windows(2).map(|p| dist(p[0].p, p[1].p)).sum();
        // The ink of this part, which may be another one.
        let spots = inner(part, s);
        let Some((mut own, mut e)) = find_ink(&spots, palette, solid, blur, light) else { continue };
        // One line has one ink, as long as that explains all of it.
        let whole = median(&mut spots.iter().map(|x| misfit(x, colour, blur)).collect::<Vec<_>>()) as f32;
        if whole < e + 8.0 {
            (own, e) = (ink, whole);
        }
        let ink = own;
        let tone = luma(match ink {
            Ok(k) => rgb(palette.colors[k]),
            Err(c) => c,
        });
        let mut last = [0.25 * s; 2];
        let mut width = |x: &Measured| {
            last = clear_widths(x, tone, blur).map_or(last, |h| h.map(|v| v.min(3.0 * s)));
            last
        };
        let more = (3.5 * s) as usize;
        let spare = [from.min(more), (n - 1 - to).min(more)];
        let half: Vec<[f64; 2]> = m[from - spare[0]..=to + spare[1]].iter().map(&mut width).collect();
        let fill: Vec<[(Rgba, f64); 2]> = part
            .iter()
            .zip(&half[spare[0]..])
            .map(|(x, w)| {
                [0, 1].map(|q| {
                    let d = &x.sides[q];
                    // The ringing of sharpened pictures lies just outside the line.
                    let (far, end) = (d.shoulder + 0.8 * s, w[q] + 2.0 * blur + 0.4 * s);
                    if far <= end + 0.3 * s {
                        return (d.ground, far);
                    }
                    (pic.at(add(x.p, mul(x.n, if q == 0 { end } else { -end }))), end)
                })
            })
            .collect();
        let reach = (2.5 * s) as usize;
        let fill: Vec<[(Rgba, f64); 2]> = (0..fill.len())
            .map(|k| {
                let near = &fill[k.saturating_sub(reach)..(k + reach + 1).min(fill.len())];
                [0, 1].map(|q| (median_colour(&near.iter().map(|f| f[q].0).collect::<Vec<_>>()), fill[k][q].1))
            })
            .collect();
        let all: Vec<f64> = half[spare[0]..half.len() - spare[1]].iter().map(|h| h[0] + h[1]).collect();
        let usual = median(&mut half.iter().map(|h| h[0] + h[1]).collect::<Vec<_>>());
        let mut deep: Vec<f64> =
            part.iter().map(|x| (luma(x.sides[0].ground).min(luma(x.sides[1].ground)) - luma(x.core)) as f64).collect();
        // Letters and grain are full of short, winding, spotty valleys.
        let gauge = (1.5 * s) as usize;
        let jumps: Vec<f64> =
            (gauge..part.len()).step_by(gauge).map(|k| (luma(part[k].core) - luma(part[k - gauge].core)).abs() as f64).collect();
        let spotty = jumps.iter().sum::<f64>() / jumps.len().max(1) as f64;
        let bends: Vec<Point> = part.iter().step_by(2 * gauge).map(|x| x.p).collect();
        let turn = bends.windows(3).map(|p| contour::angle_between(sub(p[1], p[0]), sub(p[2], p[1]))).sum::<f64>() * s / long.max(1.0);
        let part_depths = deep.clone();
        let depth = median(&mut deep);
        // On one and the same ground a line shares no edges with anything.
        let mut apart: Vec<f64> = part.iter().map(|x| gap(x.sides[0].ground, x.sides[1].ground) as f64).collect();
        let most = if median(&mut apart) < 24.0 { 1.2 * WIDE } else { THIN };
        // A rule across the page may be ever so faint: nothing else is as long and even.
        let even = light && long > 40.0 * s && spotty < 0.1 * depth;
        // A light line is ruled. What swells and thins out is an area between dark ones.
        let sorted = |q: usize| *all.clone().select_nth_unstable_by(all.len() * q / 10, f64::total_cmp).1;
        let steady = sorted(9) < 1.6 * sorted(1);
        // The way along the middle rounds the corners of a frame. Read as an area it keeps them,
        // unless it is too thin for that.
        let arm = (4.0 * s) as usize;
        let sharp = usual > 1.3 * s
            && (arm..part.len().saturating_sub(arm)).any(|k| {
                contour::angle_between(sub(part[k].p, part[k - arm].p), sub(part[k + arm].p, part[k].p)) > 1.05
            });
        let ruled = steady && most != THIN && long > 28.0 * s;
        if light && (most == THIN || !steady) || sharp && ruled {
            continue;
        }
        if usual > most * s || turn > 0.13 || depth < gate as f64 && !(even && depth > 9.0) || e > 24.0 {
            continue;
        }
        // A short one must lie on open ground: not the gap inside a ring, nor a prong of an area.
        // Only a slim one may run out from another line, or have one close by.
        let open = |x: &&Measured, q: usize| {
            let far = [1.0, -1.0][q] * (x.sides[q].shoulder + 2.5 * s);
            gap(pic.at(add(x.p, mul(x.n, far))), x.sides[q].ground) < 24.0
        };
        let mostly = |f: &dyn Fn(&&Measured) -> bool| part.iter().filter(f).count() * 4 >= 3 * part.len();
        let slim = long > 8.0 * usual && !(met[0] && met[1]) && mostly(&|x| open(x, 0) || open(x, 1));
        let alone = from == 0 && to == n - 1 && (slim || !met[0] && !met[1] && mostly(&|x| open(x, 0) && open(x, 1)));
        // Light print on a dark ground is made of short lines: only what no letter is long enough for.
        let reaching = if light {
            long >= (28.0 * s).max(14.0 * usual)
        } else {
            long.max(if long > 5.0 * s { joined } else { 0.0 }) >= (9.0 * s).max(6.5 * usual)
        };
        let short = !light && alone && stroke(&all, &part_depths, met, long, median(&mut apart), e, usual, s);
        if !(reaching && spotty <= 0.21 * depth || short) {
            continue;
        }
        let end = |edge: bool, met: bool| if edge && !met { End::Point } else { End::Under };
        out.push(Piece { from, to, ink, ends: [end(from == 0, met[0]), end(to == n - 1, met[1])], half, spare, fill });
    }
    out
}

/// Paints the ground of both sides over a line, up to where the line stops showing.
#[allow(clippy::too_many_arguments)]
fn erase(
    pic: &Picture,
    img: &mut RasterImage,
    cover: &mut [f32],
    owing: &mut [f32],
    m: &[Measured],
    piece: &Piece,
    ink: f32,
    blur: f64,
    s: f64,
) {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut paint = |p: Point, n: Point, sides: &[Side; 2], fill: &[(Rgba, f64); 2], half: [f64; 2], shy: f64| {
        for (q, out) in [n, mul(n, -1.0)].into_iter().enumerate() {
            let (colour, reach) = fill[q];
            let mut o = 0.0;
            while o <= reach {
                let t = add(p, mul(out, o));
                if t.x >= 0.0 && t.y >= 0.0 && (t.x as usize) < w && (t.y as usize) < h {
                    let i = t.y as usize * w + t.x as usize;
                    let d = (o + shy) as f32;
                    let centre = Point::new(t.x.floor() + 0.5, t.y.floor() + 0.5);
                    let off = dot(sub(centre, p), out);
                    let drawn = 0.5 * (erf((half[q] - off) / (2f64.sqrt() * blur)) + erf((half[1 - q] + off) / (2f64.sqrt() * blur)));
                    let drawn = if shy > 0.5 * s { 0.0 } else { drawn };
                    let ground = luma(sides[q].ground);
                    let dark = ((ground - luma(pic.px[i])) / (ground - ink).max(1.0)).min(1.0);
                    owing[i] = owing[i].min(dark - drawn as f32);
                    if d < cover[i] {
                        // Beyond the shoulder only what is ground anyway: nothing drawn next to it.
                        let old = [0, 1, 2, 3].map(|k| img.rgba[i * 4 + k] as f32);
                        if o <= sides[q].shoulder || cover[i] < f32::MAX || gap(old, colour) < 40.0 {
                            cover[i] = d;
                            (0..4).for_each(|k| img.rgba[i * 4 + k] = colour[k].round() as u8);
                        }
                    }
                }
                o += 0.35;
            }
        }
    };
    for (at, x) in m.windows(2).enumerate() {
        let l = dist(x[0].p, x[1].p);
        let steps = (l / 0.4).ceil().max(1.0) as usize;
        for k in 0..steps {
            let t = k as f64 / steps as f64;
            let p = add(x[0].p, mul(sub(x[1].p, x[0].p), t));
            let n = unit_vec(add(mul(x[0].n, 1.0 - t), mul(x[1].n, t)));
            paint(p, n, &x[0].sides, &piece.fill[at], piece.half[piece.spare[0] + at], 0.0);
        }
    }
    // Past a free end the last of the line fades out.
    let last = m.len() - 1;
    for (x, back, end, fill, half) in [
        (&m[0], -1.0, piece.ends[0], &piece.fill[0], piece.half[piece.spare[0]]),
        (&m[last], 1.0, piece.ends[1], &piece.fill[last], piece.half[piece.spare[0] + last]),
    ] {
        if end == End::Under {
            continue;
        }
        let d = mul(Point::new(x.n.y, -x.n.x), back);
        for k in 1..=(1.8 * s / 0.4) as usize {
            let o = k as f64 * 0.4;
            paint(add(x.p, mul(d, o)), x.n, &x.sides, fill, half, o);
        }
    }
}

/// Settles how the line ends and evens out its measured course.
fn finish(pic: &Picture, m: &[Measured], piece: Piece, colour: Rgba8, s: f64) -> Line {
    let ink = rgb(colour);
    let mut path: Vec<(Point, f64, f64)> = m.iter().zip(&piece.half).map(|(x, h)| (x.p, h[0], h[1])).collect();
    let mut ends = piece.ends;
    let mut grown = [0.0; 2];
    for q in 0..2 {
        if q == 1 {
            path.reverse();
        }
        // Where a line meets another one, the other one's darkness is not its width.
        if ends[q] == End::Under && path.len() as f64 > 12.0 * s {
            let (a, b) = ((2.5 * s) as usize, (6.0 * s) as usize);
            let left = median(&mut path[a..b].iter().map(|p| p.1).collect::<Vec<_>>());
            let right = median(&mut path[a..b].iter().map(|p| p.2).collect::<Vec<_>>());
            for p in &mut path[..a] {
                (p.1, p.2) = (p.1.min(1.1 * left), p.2.min(1.1 * right));
            }
        }
        let x = &m[if q == 0 { 0 } else { m.len() - 1 }];
        let gauge = (2.0 * s) as usize;
        let d = unit_vec(sub(path[0].0, path[gauge.min(path.len() - 1)].0));
        let ground = 0.5 * (luma(x.sides[0].ground) + luma(x.sides[1].ground));
        let filled = |o: f64| (ground - luma(pic.at(add(path[0].0, mul(d, o))))) / (ground - luma(ink)).max(1.0);
        if ends[q] == End::Point {
            // Something dark straight ahead: the line runs into it.
            let near = (0..=(3.0 * FINE) as usize).map(|k| k as f64 * s / FINE).find(|&o| filled(o) > 0.72 && filled(o + 0.5 * s) > 0.72 && filled(o + s) > 0.72);
            if let Some(o) = near {
                ends[q] = End::Under;
                grown[q] = o + 0.7 * s;
            }
        } else {
            grown[q] = [0.5, 1.0, 1.5].into_iter().map(|o| o * s).take_while(|&o| filled(o) > 0.7).last().unwrap_or(0.0);
        }
        if ends[q] == End::Point {
            let wide = |p: &(Point, f64, f64)| p.1 + p.2;
            let k = ((6.0 * s) as usize).min(path.len() / 2).max(1);
            let mut near: Vec<f64> = path[k / 3..=k].iter().map(wide).collect();
            let usual = median(&mut near);
            let half = path.iter().position(|p| wide(p) >= 0.5 * usual).unwrap_or(0);
            let full = path.iter().position(|p| wide(p) >= 0.85 * usual).unwrap_or(0);
            if ((full - half.min(full)) as f64) < 1.3 * s && usual > 0.7 * s && half < path.len() / 3 {
                // Stops all at once.
                path.drain(..half);
                let keep = path[(full - half.min(full)).min(path.len() - 1)];
                path.iter_mut().take((full - half.min(full)) + 1).for_each(|p| (p.1, p.2) = (keep.1, keep.2));
                ends[q] = End::Round;
            } else {
                let slope = (usual - wide(&path[0])) / (k as f64 * 0.66).max(1.0);
                grown[q] = (wide(&path[0]) / slope.max(0.12)).min(2.5 * s);
            }
        }
        if grown[q] > 0.0 {
            let (p, a, b) = path[0];
            let tip = if ends[q] == End::Point { 0.0 } else { 1.0 };
            path.insert(0, (add(p, mul(d, grown[q])), a * tip, b * tip));
        }
        if q == 1 {
            path.reverse();
        }
    }
    Line { label: 0, ink: colour, light: false, path: even_out(&path, s), ends }
}

/// Equal steps along the line, with the noise of single pixels averaged away.
fn even_out(path: &[(Point, f64, f64)], s: f64) -> Vec<(Point, f64, f64)> {
    let mut at = vec![0.0];
    for p in path.windows(2) {
        at.push(at[at.len() - 1] + dist(p[0].0, p[1].0));
    }
    let long = at[at.len() - 1];
    let n = (long / (0.5 * s)).round().max(4.0) as usize;
    let step = long / n as f64;
    let mut k = 0;
    let even: Vec<(Point, f64, f64)> = (0..=n)
        .map(|i| {
            let l = (i as f64 * step).min(long);
            while k + 2 < at.len() && at[k + 1] < l {
                k += 1;
            }
            let t = ((l - at[k]) / (at[k + 1] - at[k]).max(1e-9)).clamp(0.0, 1.0);
            let (a, b) = (path[k], path[k + 1]);
            (add(a.0, mul(sub(b.0, a.0), t)), a.1 + t * (b.1 - a.1), a.2 + t * (b.2 - a.2))
        })
        .collect();
    let gauss = |sigma: f64| -> Vec<f64> {
        let r = (2.5 * sigma / step).ceil() as i32;
        (0..=r).map(|k| (-(k as f64 * step / sigma).powi(2) / 2.0).exp()).collect()
    };
    // Mirrored through the end point, so that the ends stay where they are.
    let smooth = |v: &dyn Fn(usize) -> f64, i: usize, g: &[f64]| -> f64 {
        let reach = g.len().min(i + 1).min(n - i + 1);
        let (mut sum, mut total) = (g[0] * v(i), g[0]);
        for (k, w) in g.iter().enumerate().take(reach).skip(1) {
            sum += w * (v(i - k) + v(i + k));
            total += 2.0 * w;
        }
        sum / total
    };
    let calm = |v: &dyn Fn(usize) -> f64, i: usize| -> f64 {
        let r = ((1.5 * s / step) as usize).min(i).min(n - i);
        median(&mut (i - r..=i + r).map(v).collect::<Vec<_>>())
    };
    let (narrow, broad) = (gauss(1.1 * s), gauss(2.2 * s));
    let left: Vec<f64> = (0..=n).map(|i| calm(&|k| even[k].1, i)).collect();
    let right: Vec<f64> = (0..=n).map(|i| calm(&|k| even[k].2, i)).collect();
    (0..=n)
        .map(|i| {
            let p = Point::new(smooth(&|k| even[k].0.x, i, &narrow), smooth(&|k| even[k].0.y, i, &narrow));
            (p, smooth(&|k| left[k], i, &broad), smooth(&|k| right[k], i, &broad))
        })
        .collect()
}

/// Fewest cubics that follow a smooth run of points.
fn follow(p: &[Point], from: Point, to: Point, tol: f64, out: &mut Vec<FittedSegment>) {
    let n = p.len();
    if n < 4 {
        out.extend(p[1..].iter().map(|&to| FittedSegment::Line { to }));
        return;
    }
    let (c1, c2, _, worst) = best_cubic(p, from, to);
    if worst <= tol || n < 8 {
        out.push(FittedSegment::Cubic { c1, c2, to: p[n - 1] });
        return;
    }
    let k = n / 2;
    let mid = unit_vec(sub(p[k + 1], p[k - 1]));
    follow(&p[..=k], from, mid, tol, out);
    follow(&p[k..], mid, to, tol, out);
}

impl Line {
    /// The closed outline of the line.
    pub fn outline(&self, o: &FitOptions) -> Option<FittedEdge> {
        let centre: Vec<Point> = {
            // Both outlines are measured: the line lies in the middle between them.
            let n = self.path.len();
            (0..n)
                .map(|k| {
                    let d = unit_vec(sub(self.path[(k + 1).min(n - 1)].0, self.path[k.saturating_sub(1)].0));
                    add(self.path[k].0, mul(Point::new(-d.y, d.x), 0.5 * (self.path[k].1 - self.path[k].2)))
                })
                .collect()
        };
        let fit = contour::fit_open(&centre, o)?;
        let least = 0.12 * o.px;
        // Runs between the corners of the centre line.
        let mut runs: Vec<Vec<Point>> = vec![vec![fit.edge.start]];
        let mut before: Option<Point> = None;
        for seg in &fit.edge.segments {
            let a = runs.last().unwrap().last().copied().unwrap();
            let pts: Vec<Point> = match *seg {
                FittedSegment::Line { to } => {
                    let n = (dist(a, to) / (0.7 * o.px)).ceil().max(3.0) as usize;
                    (1..=n).map(|k| add(a, mul(sub(to, a), k as f64 / n as f64))).collect()
                }
                FittedSegment::Cubic { c1, c2, to } => {
                    let n = (dist(a, to) / (0.7 * o.px)).ceil().max(6.0) as usize;
                    (1..=n).map(|k| crate::fit::eval_cubic(a, c1, c2, to, k as f64 / n as f64)).collect()
                }
            };
            let starts = unit_vec(sub(pts[0], a));
            if before.is_some_and(|b| contour::angle_between(b, starts) > 0.3) {
                runs.push(vec![a]);
            }
            before = Some(unit_vec(sub(pts[pts.len() - 1], if pts.len() > 1 { pts[pts.len() - 2] } else { a })));
            runs.last_mut().unwrap().extend(pts);
        }
        let long: f64 = runs.iter().flat_map(|r| r.windows(2)).map(|p| dist(p[0], p[1])).sum();
        let half = |at: f64| -> f64 {
            let x = (at / long.max(1e-9)).clamp(0.0, 1.0) * (self.path.len() - 1) as f64;
            let k = (x as usize).min(self.path.len() - 2);
            let w = |k: usize| 0.5 * (self.path[k].1 + self.path[k].2);
            w(k) + (x - k as f64) * (w(k + 1) - w(k))
        };
        let pointed = |at: f64| {
            (self.ends[0] != End::Point || at > 1.0 * o.px) && (self.ends[1] != End::Point || at < long - 1.0 * o.px)
        };
        let mut sides: [Vec<Vec<Point>>; 2] = [Vec::new(), Vec::new()];
        let mut at = 0.0;
        for r in &runs {
            let n = r.len();
            let mut both = [Vec::with_capacity(n), Vec::with_capacity(n)];
            for k in 0..n {
                if k > 0 {
                    at += dist(r[k - 1], r[k]);
                }
                let d = unit_vec(sub(r[(k + 1).min(n - 1)], r[k.saturating_sub(1)]));
                let nrm = Point::new(-d.y, d.x);
                let w = if pointed(at) { half(at).max(least) } else { half(at) };
                both[0].push(add(r[k], mul(nrm, w)));
                both[1].push(add(r[k], mul(nrm, -w)));
            }
            let [a, b] = both;
            sides[0].push(a);
            sides[1].push(b);
        }
        // At a corner both outlines meet on its bisector.
        for side in &mut sides {
            for k in 1..side.len() {
                let (a, b) = side.split_at_mut(k);
                let (a, b) = (a.last_mut().unwrap(), &mut b[0]);
                let (na, nb) = (a.len(), b.len());
                let (p, d) = (a[na - 1], sub(a[na - 1], a[na - 2]));
                let (q, e) = (b[0], sub(b[1], b[0]));
                let den = cross(d, e);
                let mut x = mul(add(p, q), 0.5);
                if den.abs() > 1e-9 {
                    let hit = add(p, mul(d, cross(sub(q, p), e) / den));
                    if dist(hit, x) < 3.0 * o.px {
                        x = hit;
                    }
                }
                // Drop what lies beyond the meeting point.
                let (d, e) = (unit_vec(d), unit_vec(e));
                while a.len() > 2 && dot(sub(x, a[a.len() - 1]), d) < 0.0 {
                    a.pop();
                }
                while b.len() > 2 && nb > 2 && dot(sub(b[0], x), e) < 0.0 {
                    b.remove(0);
                }
                a.push(x);
                b.insert(0, x);
            }
        }
        let tol = 0.07 * o.px;
        let start = sides[0][0][0];
        let mut segments = Vec::new();
        let run = |p: &[Point], out: &mut Vec<FittedSegment>| {
            let n = p.len();
            follow(p, unit_vec(sub(p[1], p[0])), unit_vec(sub(p[n - 1], p[n - 2])), tol, out);
        };
        for p in &sides[0] {
            run(p, &mut segments);
        }
        let turn = |a: Point, b: Point, end: End, out: &mut Vec<FittedSegment>| {
            if dist(a, b) < 0.02 * o.px {
                return;
            }
            if end == End::Round {
                // Half a circle in two quarters.
                let c = mul(add(a, b), 0.5);
                let u = sub(a, c);
                let v = Point::new(u.y, -u.x);
                let top = add(c, v);
                let k = 0.5523;
                out.push(FittedSegment::Cubic { c1: add(a, mul(v, k)), c2: add(top, mul(u, k)), to: top });
                out.push(FittedSegment::Cubic { c1: add(top, mul(u, -k)), c2: add(b, mul(v, k)), to: b });
            } else {
                out.push(FittedSegment::Line { to: b });
            }
        };
        let other: Vec<Vec<Point>> = sides[1].iter().rev().map(|r| r.iter().rev().copied().collect()).collect();
        turn(*sides[0].last()?.last()?, other[0][0], self.ends[1], &mut segments);
        for p in &other {
            run(p, &mut segments);
        }
        turn(*other.last()?.last()?, start, self.ends[0], &mut segments);
        Some(FittedEdge { start, segments })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a dark ground: a pale frame of one pixel, and an upright as short as a letter's.
    #[test]
    fn a_pale_frame_is_one_line_and_a_letter_is_none() {
        let (w, h) = (160usize, 120usize);
        let frame = |x: usize, y: usize| {
            (20..=120).contains(&x) && (20..=90).contains(&y) && (x == 20 || x == 120 || y == 20 || y == 90)
        };
        let (ground, ink) = ([19, 27, 46, 255], [95, 110, 146, 255]);
        let rgba: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                if frame(x, y) || (140..142).contains(&x) && (40..54).contains(&y) { ink } else { ground }
            })
            .collect();
        let img = RasterImage::new_rgba(w as u32, h as u32, rgba).unwrap();
        crate::style::set(crate::style::Style::Cartoon);
        crate::style::set_scale(1);
        let palette = crate::palette::extract_palette(&img, &ir::EngineConfig::default());
        let (lines, clean, _) = take_all_lines(&img, &palette);
        assert!(!lines.is_empty() && lines.iter().all(|l| l.light));
        let long: f64 = lines.iter().map(|l| l.path.windows(2).map(|p| dist(p[0].0, p[1].0)).sum::<f64>()).sum();
        assert!((320.0..350.0).contains(&long), "{long}");
        // The frame has left the picture, the upright has not.
        let at = |x: usize, y: usize| clean.rgba[(y * w + x) * 4];
        assert!(at(60, 20) < 40 && at(20, 60) < 40, "{} {}", at(60, 20), at(20, 60));
        assert_eq!(at(140, 47), 95);
    }

    /// Drawn along its middle a frame would lose its corners: it stays an area, a rule does not.
    #[test]
    fn a_frame_with_sharp_corners_stays_an_area() {
        let (w, h) = (320i32, 240i32);
        // At twice the size, as the engine measures: four pixels with soft edges, by the distance from the middle.
        let taken = |away: &dyn Fn(i32, i32) -> i32| {
            let (ink, ground) = ([40, 40, 60], [240, 230, 190]);
            let rgba: Vec<u8> = (0..w * h)
                .flat_map(|i| {
                    let share = [6, 6, 3, 1, 0][away(i % w, i / w).min(4) as usize];
                    let mix = |c: usize| ((ink[c] * share + ground[c] * (6 - share)) / 6) as u8;
                    [mix(0), mix(1), mix(2), 255]
                })
                .collect();
            let img = RasterImage::new_rgba(w as u32, h as u32, rgba).unwrap();
            crate::style::set(crate::style::Style::Cartoon);
            crate::style::set_scale(2);
            let palette = crate::palette::extract_palette(&img, &ir::EngineConfig::default());
            let found = take_all_lines(&img, &palette).0.len();
            crate::style::set_scale(1);
            found
        };
        assert_eq!(taken(&|x, y| if (40..=240).contains(&x) { (y - 100).abs() } else { 4 }), 1);
        assert_eq!(taken(&|x, y| ((x - 140).abs() - 100).max((y - 110).abs() - 70).abs()), 0);
    }

    #[test]
    fn a_lash_is_a_stroke_and_a_stem_is_not() {
        let along = |f: &dyn Fn(f64) -> f64| (0..=28).map(|k| f(k as f64 / 28.0)).collect::<Vec<f64>>();
        let swell = |t: f64| (std::f64::consts::PI * t).sin().max(0.0);
        let (lash, deep) = (along(&|t| 1.4 * swell(t)), along(&|t| 150.0 * swell(t)));
        let test = |widths: &[f64], depths: &[f64], long: f64, apart: f64| stroke(widths, depths, [false; 2], long, apart, 5.0, 1.0, 1.0);
        assert!(test(&lash, &deep, 7.0, 0.0));
        // As wide at the ends as in the middle; dotted; round; between two grounds.
        assert!(!test(&along(&|_| 1.4), &deep, 7.0, 0.0));
        assert!(!test(&lash, &along(&|t| 100.0 + 50.0 * (12.6 * t).cos()), 7.0, 0.0));
        assert!(!test(&lash, &deep, 3.0, 0.0));
        assert!(!test(&lash, &deep, 7.0, 60.0));
    }
}
