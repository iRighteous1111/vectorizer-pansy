//! Gradients in otherwise flat artwork.
//!
//! An area whose colour slides evenly along a line or away from a point is measured, then painted
//! over with one stand-in ink. The flat-artwork path can treat it like any other ink; the shapes
//! drawn with that ink get the measured gradient back in the end.

use crate::flat::{d2, mix, work, C3};
use ir::{Gradient, GradientKind, Point, RasterImage, Rgba8};

pub struct Flattened {
    pub image: RasterImage,
    /// Stand-in ink and what it stands for, in pixel coordinates of the image.
    pub fields: Vec<(C3, Gradient)>,
}

const FREE: u32 = u32::MAX;
/// Misfit (root mean square, in colour levels) that rounding explains in a clean picture.
/// Compression adds its own; it is judged by how restless calm areas are.
const FIT: f64 = 4.0;

struct Area {
    pixels: Vec<u32>,
    mean: C3,
    /// Largest change of a channel across the area, ignoring outliers.
    spread: f32,
}

impl Area {
    fn of(pixels: Vec<u32>, px: &[C3]) -> Self {
        let n = pixels.len() as f32;
        let mean: C3 = std::array::from_fn(|c| pixels.iter().map(|&i| px[i as usize][c]).sum::<f32>() / n);
        let spread = (0..3)
            .map(|c| {
                let mut v: Vec<f32> = pixels.iter().step_by((pixels.len() / 2000).max(1)).map(|&i| px[i as usize][c]).collect();
                v.sort_by(f32::total_cmp);
                v[(v.len() - 1) * 97 / 100] - v[(v.len() - 1) * 3 / 100]
            })
            .fold(0.0, f32::max);
        Area { pixels, mean, spread }
    }
}

/// Paints over the gradients of an opaque picture. `None` when there are none, or when parts of
/// it change in a way that is no simple gradient, like a photo.
pub fn flatten(img: &RasterImage) -> Option<Flattened> {
    let (w, h) = (img.width as usize, img.height as usize);
    let total = w * h;
    if w < 16 || h < 16 {
        return None;
    }
    let px: Vec<C3> = img.rgba.chunks_exact(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let (calm, limit) = calm_pixels(&px, w, h)?;
    let fit = FIT * (limit as f64 / 8.0).min(2.2);
    let (areas, id) = connected(&px, &calm, limit, w, h);
    let small = (total / 4000).max(24);
    let mut order: Vec<usize> = (0..areas.len()).filter(|&a| areas[a].pixels.len() >= small).collect();
    order.sort_by_key(|&a| std::cmp::Reverse(areas[a].pixels.len()));

    let mut fields: Vec<Gradient> = Vec::new();
    let mut field_of = vec![FREE; areas.len()];
    let large = (total / 400).max(120);
    // Another part of a gradient that is already known, like the inside of a letter on it.
    // Compression throws small patches along edges further off.
    let known = |fields: &[Gradient], area: &Area| {
        let patch = area.pixels.len() < total / 400;
        (0..fields.len())
            .map(|f| (misfit(&fields[f], area, &px, w), f))
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .filter(|k| k.0 < if patch { 2.5 * fit } else { fit } && (area.spread >= 5.0 || area.pixels.len() < 40 * small))
            .map(|k| k.1 as u32)
    };
    let mut rest: Vec<usize> = Vec::new();
    for &a in &order {
        let area = &areas[a];
        if let Some(f) = known(&fields, area) {
            field_of[a] = f;
            continue;
        }
        // Plain, give or take the noise.
        let g = Gradient { kind: GradientKind::Radial { center: Point::new(0.0, 0.0), radius: 1.0 }, stops: vec![(0.0, rgb(area.mean)); 2] };
        if area.spread < 12.0 || misfit(&g, area, &px, w) < fit {
            continue;
        }
        match measure(area, &px, w, fit) {
            Some(g) if area.pixels.len() >= large => {
                field_of[a] = fields.len() as u32;
                fields.push(g);
            }
            _ => rest.push(a),
        }
    }
    // The letters of a small line of text say little on their own, but share one gradient.
    rest.retain(|&a| field_of[a] == FREE);
    if rest.len() > 1 {
        let all = Area::of(rest.iter().flat_map(|&a| areas[a].pixels.iter().copied()).collect(), &px);
        if let Some(g) = Some(&all).filter(|all| all.pixels.len() >= large).and_then(|all| measure(all, &px, w, fit)) {
            fields.push(g);
            for &a in &rest {
                field_of[a] = known(&fields, &areas[a]).unwrap_or(FREE);
            }
            // What fits all of them together may fit none of them.
            if !rest.iter().any(|&a| field_of[a] as usize == fields.len() - 1) {
                fields.pop();
            }
        }
    }
    // Hundreds of gradients are no logo, and comparing them all would take forever.
    if fields.len() > 64 {
        return None;
    }
    // One gradient measured twice, on different letters, is still one.
    let mut parts = vec![Vec::new(); fields.len()];
    for (a, area) in areas.iter().enumerate().filter(|a| field_of[a.0] != FREE) {
        parts[field_of[a] as usize].extend_from_slice(&area.pixels);
    }
    let mut parts: Vec<Area> = parts.into_iter().map(|p| Area::of(p, &px)).collect();
    let mut f = 0;
    while f < fields.len() {
        let twin = (f + 1..fields.len()).find_map(|o| {
            let alike = |g: usize, part: usize| misfit(&fields[g], &parts[part], &px, w) < 8.0 * fit;
            if !alike(f, o) && !alike(o, f) {
                return None;
            }
            let all = Area::of([&parts[f].pixels[..], &parts[o].pixels[..]].concat(), &px);
            let both = measure(&all, &px, w, fit)?;
            (misfit(&both, &parts[f], &px, w) < fit && misfit(&both, &parts[o], &px, w) < fit).then_some((o, both, all))
        });
        let Some((o, both, all)) = twin else {
            f += 1;
            continue;
        };
        fields[f] = both;
        parts[f] = all;
        fields.remove(o);
        parts.remove(o);
        for k in field_of.iter_mut().filter(|k| **k != FREE) {
            *k = if *k == o as u32 { f as u32 } else { *k - (*k > o as u32) as u32 };
        }
    }
    // What is left may belong to a gradient found later, and so may dots and thin strokes.
    for (a, area) in areas.iter().enumerate().filter(|a| a.1.pixels.len() < 40 * small && a.1.pixels.len() >= 4) {
        if field_of[a] == FREE {
            // An even spot in a clean picture is plain, unless it has the very colour.
            let even = limit <= 8.0 && area.spread == 0.0;
            field_of[a] = known(&fields, area).filter(|&f| !even || misfit(&fields[f as usize], area, &px, w) < 1.5).unwrap_or(FREE);
        }
    }
    let lost: usize = rest.iter().filter(|&&a| field_of[a] == FREE).map(|&a| areas[a].pixels.len()).sum();
    if fields.is_empty() || fields.len() > 24 || lost * 50 > total {
        return None;
    }

    let mut owner = vec![FREE; total];
    for (a, area) in areas.iter().enumerate() {
        if field_of[a] != FREE {
            area.pixels.iter().for_each(|&i| owner[i as usize] = field_of[a]);
        }
    }
    // Colours the stand-ins must not be mistaken for: everything drawn besides the gradients,
    // thin strokes included, and each other.
    let often = (total / 8000).max(4);
    let common = |keep: &dyn Fn(usize) -> bool| -> Vec<C3> {
        let mut bins: crate::HashMap<[u8; 3], usize> = Default::default();
        for i in (0..total).filter(|&i| owner[i] == FREE && keep(i)) {
            *bins.entry(px[i].map(|v| v as u8 >> 4)).or_default() += 1;
        }
        let mut bins: Vec<_> = bins.into_iter().filter(|b| b.1 >= often).map(|b| b.0).collect();
        bins.sort_unstable();
        bins.into_iter().map(|b| b.map(|v| v as f32 * 16.0 + 8.0)).collect()
    };
    let drawn = common(&|_| true);
    // Pixels in between count here only if they fill an area: every gradient has some in nearly
    // its own colour around it. In a clean picture an even spot of any size is drawn on purpose.
    let on_purpose = |a: usize| areas[a].pixels.len() >= small || limit <= 8.0 && areas[a].spread == 0.0 && areas[a].pixels.len() >= 4;
    let mut plain: Vec<C3> = (0..areas.len()).filter(|&a| field_of[a] == FREE && on_purpose(a)).map(|a| areas[a].mean).collect();
    // Lines too thin for an area count as well where no gradient is near.
    if limit <= 8.0 {
        let apart = |i: usize| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(5)..=(y + 5).min(h - 1)).all(|yy| owner[yy * w + x.saturating_sub(5)..=yy * w + (x + 5).min(w - 1)].iter().all(|&o| o == FREE))
        };
        let own: Vec<C3> = fields.iter().map(|g| g.rgb_at(0.5).map(|v| v as f32)).collect();
        plain.extend(common(&|i| own.iter().any(|&c| d2(px[i], c) < 60.0 * 60.0) && apart(i)));
    }
    let mut stand_ins: Vec<C3> = Vec::new();
    for g in &fields {
        let c = stand_in(g.color_at(0.5), &plain, &drawn);
        plain.push(c);
        stand_ins.push(c);
    }

    let solid = |i: usize| id[i] != FREE && owner[i] == FREE && areas[id[i] as usize].pixels.len() >= small;
    let rows = crate::relations::parallel(h, |y| {
        let paint = |x| repaint(x, y, w, h, &px, &owner, &solid, &fields, &stand_ins, 3.0 * fit as f32);
        (0..w).map(paint).map(|c| c.map(|v| v.round().clamp(0.0, 255.0) as u8)).collect::<Vec<[u8; 3]>>()
    });
    let mut image = img.clone();
    for (p, c) in image.rgba.chunks_exact_mut(4).zip(rows.iter().flatten()) {
        p[..3].copy_from_slice(c);
    }
    Some(Flattened { image, fields: stand_ins.into_iter().zip(fields).collect() })
}

/// The pixel as it would look if the gradients were plain areas in their stand-in ink.
#[allow(clippy::too_many_arguments)]
fn repaint(x: usize, y: usize, w: usize, h: usize, px: &[C3], owner: &[u32], solid: &impl Fn(usize) -> bool, fields: &[Gradient], ink: &[C3], close: f32) -> C3 {
    let i = y * w + x;
    let p = px[i];
    let level = |f: usize, x: usize, y: usize| -> C3 {
        let g = &fields[f];
        g.rgb_at(g.position(Point::new(x as f64 + 0.5, y as f64 + 0.5))).map(|v| v as f32)
    };
    if owner[i] != FREE {
        return ink[owner[i] as usize];
    }
    if solid(i) {
        return p;
    }
    // The gradient nearby, if any.
    let around = |r: usize| {
        (y.saturating_sub(r)..=(y + r).min(h - 1)).flat_map(move |yy| (x.saturating_sub(r)..=(x + r).min(w - 1)).map(move |xx| (xx, yy)))
    };
    let gap = |q: &(usize, usize)| q.0.abs_diff(x).pow(2) + q.1.abs_diff(y).pow(2);
    let near = around(5).filter(|q| owner[q.1 * w + q.0] != FREE).min_by_key(gap).map(|q| owner[q.1 * w + q.0] as usize);
    let same = |f: usize| d2(p, level(f, x, y)) < close * close;
    let Some(f) = near else { return p };
    if same(f) {
        return ink[f];
    }
    let here = level(f, x, y);
    // What the gradient is mixed with: the pixel close by that differs most from it.
    let off = |q: &(usize, usize)| d2(px[q.1 * w + q.0], level(f, q.0, q.1));
    let Some(other) = around(3).max_by(|a, b| off(a).total_cmp(&off(b))) else { return p };
    let far = px[other.1 * w + other.0];
    let share = if off(&other) < 14.0 * 14.0 { 0.0 } else { mix(p, far, here).0 };
    let j = other.1 * w + other.0;
    let far = if owner[j] != FREE { ink[owner[j] as usize] } else { far };
    let rest: C3 = std::array::from_fn(|c| ink[f][c] + (far[c] - ink[f][c]) * share);
    rest
}

/// Pixels without an edge in their 3x3 neighbourhood, and the step up to which neighbours belong
/// together. `None` when most of the picture is restless.
fn calm_pixels(px: &[C3], w: usize, h: usize) -> Option<(Vec<bool>, f32)> {
    let range = |x: usize, y: usize| {
        let (mut lo, mut hi) = ([255f32; 3], [0f32; 3]);
        for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                for c in 0..3 {
                    lo[c] = lo[c].min(px[yy * w + xx][c]);
                    hi[c] = hi[c].max(px[yy * w + xx][c]);
                }
            }
        }
        (0..3).map(|c| hi[c] - lo[c]).fold(0.0, f32::max)
    };
    let all: Vec<f32> = crate::relations::parallel(h, |y| (0..w).map(|x| range(x, y)).collect::<Vec<f32>>()).into_iter().flatten().collect();
    let mut low: Vec<f32> = all.iter().copied().filter(|&r| r < 40.0).collect();
    if low.len() * 10 < all.len() * 4 {
        return None;
    }
    let m = low.len() / 2;
    let limit = (2.0 * *low.select_nth_unstable_by(m, f32::total_cmp).1 + 6.0).clamp(8.0, 22.0);
    let calm: Vec<bool> = all.iter().map(|&r| r <= limit).collect();
    (calm.iter().filter(|c| **c).count() * 10 >= px.len() * 4).then_some((calm, limit))
}

/// Groups calm pixels that run into each other without an edge.
fn connected(px: &[C3], calm: &[bool], limit: f32, w: usize, h: usize) -> (Vec<Area>, Vec<u32>) {
    let mut id = vec![FREE; px.len()];
    let mut areas = Vec::new();
    for s in 0..px.len() {
        if !calm[s] || id[s] != FREE {
            continue;
        }
        let a = areas.len() as u32;
        let mut pixels = vec![s as u32];
        id[s] = a;
        let mut q = 0;
        while q < pixels.len() {
            let i = pixels[q] as usize;
            q += 1;
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                if calm[j] && id[j] == FREE && (0..3).all(|c| (px[i][c] - px[j][c]).abs() <= limit) {
                    id[j] = a;
                    pixels.push(j as u32);
                }
            }
        }
        areas.push(Area::of(pixels, px));
    }
    (areas, id)
}

fn rgb(c: C3) -> Rgba8 {
    let q = c.map(|v| v.round().clamp(0.0, 255.0) as u8);
    Rgba8::rgb(q[0], q[1], q[2])
}

fn spot(i: u32, w: usize) -> Point {
    Point::new((i as usize % w) as f64 + 0.5, (i as usize / w) as f64 + 0.5)
}

fn misfit(g: &Gradient, area: &Area, px: &[C3], w: usize) -> f64 {
    let step = (area.pixels.len() / 1500).max(1);
    let (mut sum, mut n) = (0.0, 0.0);
    for &i in area.pixels.iter().step_by(step) {
        let want = g.rgb_at(g.position(spot(i, w)));
        sum += (0..3).map(|c| (want[c] - px[i as usize][c] as f64).powi(2)).sum::<f64>() / 3.0;
        n += 1.0;
    }
    (sum / n).sqrt()
}

/// The linear or radial gradient that explains an area, if one does.
fn measure(area: &Area, px: &[C3], w: usize, fit: f64) -> Option<Gradient> {
    let step = (area.pixels.len() / 6000).max(1);
    let pts: Vec<(Point, C3)> = area.pixels.iter().step_by(step).map(|&i| (spot(i, w), px[i as usize])).collect();
    // The gradient has to explain the changes, not just run through the middle of some noise.
    let from_mean = |c: &C3| d2(*c, area.mean) as f64 / 3.0;
    let changes = pts.iter().map(|p| from_mean(&p.1)).sum::<f64>() / pts.len() as f64;
    let fit = fit.min((0.2 * changes).sqrt());
    let candidates = [linear_axis(&pts), radial_centre(area, px, w)];
    let scored = candidates.into_iter().flatten().filter_map(|kind| {
        let g = with_stops(kind, &pts)?;
        let e = misfit(&g, area, px, w);
        // A radial gradient with a centre far away is as good as linear, and linear is simpler.
        let price = if matches!(g.kind, GradientKind::Linear { .. }) { 0.85 * e } else { e };
        (e < fit).then_some((price, g))
    });
    scored.min_by(|a, b| a.0.total_cmp(&b.0)).map(|s| s.1)
}

/// Direction in which the colour changes: the common slope of the best plane per channel.
fn linear_axis(pts: &[(Point, C3)]) -> Option<GradientKind> {
    let n = pts.len() as f64;
    let (mx, my) = (pts.iter().map(|p| p.0.x).sum::<f64>() / n, pts.iter().map(|p| p.0.y).sum::<f64>() / n);
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    let (mut xc, mut yc) = ([0.0; 3], [0.0; 3]);
    for (p, c) in pts {
        let (x, y) = (p.x - mx, p.y - my);
        xx += x * x;
        yy += y * y;
        xy += x * y;
        for k in 0..3 {
            xc[k] += x * c[k] as f64;
            yc[k] += y * c[k] as f64;
        }
    }
    let det = xx * yy - xy * xy;
    if det <= 1e-6 * (xx + yy).powi(2) {
        return None;
    }
    let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
    for k in 0..3 {
        let a = (xc[k] * yy - yc[k] * xy) / det;
        let b = (yc[k] * xx - xc[k] * xy) / det;
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    let mut angle = 0.5 * (2.0 * ab).atan2(aa - bb);
    // Designers mostly pick multiples of 45 degrees.
    let eighth = std::f64::consts::FRAC_PI_4;
    let neat = (angle / eighth).round() * eighth;
    if (angle - neat).abs() < 0.03 {
        angle = neat;
    }
    let (dx, dy) = (angle.cos(), angle.sin());
    let along = |p: &Point| (p.x - mx) * dx + (p.y - my) * dy;
    let lo = pts.iter().map(|p| along(&p.0)).fold(f64::MAX, f64::min);
    let hi = pts.iter().map(|p| along(&p.0)).fold(f64::MIN, f64::max);
    let at = |t: f64| Point::new(mx + dx * t, my + dy * t);
    (hi - lo > 4.0).then(|| GradientKind::Linear { from: at(lo), to: at(hi) })
}

/// Point from which the colour changes in all directions: where the local slopes meet.
fn radial_centre(area: &Area, px: &[C3], w: usize) -> Option<GradientKind> {
    let inside: crate::HashSet<u32> = area.pixels.iter().copied().collect();
    let reach = ((area.pixels.len() as f64).sqrt() / 16.0).clamp(2.0, 12.0) as u32;
    let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &i in area.pixels.iter().step_by((area.pixels.len() / 3000).max(1)) {
        let row = reach * w as u32;
        if (i % w as u32) < reach || i < row {
            continue;
        }
        let q = [i - reach, i + reach, i - row, i + row];
        if q.iter().any(|j| !inside.contains(j)) {
            continue;
        }
        let at = |j: u32, c: usize| px[j as usize][c] as f64;
        let slope = |c: usize| (at(q[1], c) - at(q[0], c), at(q[3], c) - at(q[2], c));
        let (nx, ny) = (0..3).map(slope).max_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)))?;
        if nx.hypot(ny) < 2.0 {
            continue;
        }
        // The centre lies on the line through the pixel along its slope.
        let p = spot(i, w);
        let (u, v) = (-ny, nx);
        let d = u * p.x + v * p.y;
        a11 += u * u;
        a12 += u * v;
        a22 += v * v;
        b1 += u * d;
        b2 += v * d;
    }
    let det = a11 * a22 - a12 * a12;
    if det <= 1e-3 * (a11 + a22).powi(2) {
        return None;
    }
    let center = Point::new((b1 * a22 - b2 * a12) / det, (b2 * a11 - b1 * a12) / det);
    let radius = area.pixels.iter().map(|&i| spot(i, w)).map(|p| (p.x - center.x).hypot(p.y - center.y)).fold(0.0, f64::max);
    (radius > 4.0).then_some(GradientKind::Radial { center, radius })
}

/// Reads the colours along the gradient and keeps as few stops as describe them.
fn with_stops(kind: GradientKind, pts: &[(Point, C3)]) -> Option<Gradient> {
    const BINS: usize = 48;
    let ruler = Gradient { kind, stops: vec![(0.0, Rgba8::rgb(0, 0, 0)), (1.0, Rgba8::rgb(0, 0, 0))] };
    let mut sums = vec![[0.0f64; 5]; BINS];
    for (p, c) in pts {
        let t = ruler.position(*p).clamp(0.0, 1.0);
        let s = &mut sums[((t * BINS as f64) as usize).min(BINS - 1)];
        (0..3).for_each(|k| s[k] += c[k] as f64);
        s[3] += t;
        s[4] += 1.0;
    }
    let mut line: Vec<(f64, [f64; 3])> =
        sums.iter().filter(|s| s[4] >= 3.0).map(|s| (s[3] / s[4], std::array::from_fn(|k| s[k] / s[4]))).collect();
    if line.len() < 4 {
        return None;
    }
    // The outermost averages lie a little inside; continue the line to the very ends.
    let extend = |a: (f64, [f64; 3]), b: (f64, [f64; 3]), t: f64| {
        let u = (t - a.0) / (b.0 - a.0).max(1e-9);
        (t, std::array::from_fn(|k| (a.1[k] + (b.1[k] - a.1[k]) * u).clamp(0.0, 255.0)))
    };
    let n = line.len();
    let ends = (extend(line[0], line[2], 0.0), extend(line[n - 3], line[n - 1], 1.0));
    line[0] = ends.0;
    line[n - 1] = ends.1;

    // Two plain colours side by side change all at once, a gradient little by little.
    let jump = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
    let steepest = line.windows(3).map(|v| jump(&v[0].1, &v[2].1)).fold(0.0, f64::max);
    let whole = line.iter().map(|v| jump(&line[0].1, &v.1)).fold(0.0, f64::max);
    if whole < 12.0 || steepest > 0.4 * whole {
        return None;
    }

    let mut keep = vec![0, n - 1];
    loop {
        // The point furthest from the straight blend between its neighbouring stops.
        let mut worst = (2.0, 0);
        for s in keep.windows(2) {
            for k in s[0] + 1..s[1] {
                let (_, c) = extend(line[s[0]], line[s[1]], line[k].0);
                let e = (0..3).map(|q| (c[q] - line[k].1[q]).abs()).fold(0.0, f64::max);
                if e > worst.0 {
                    worst = (e, k);
                }
            }
        }
        if worst.1 == 0 || keep.len() >= 10 {
            break;
        }
        keep.push(worst.1);
        keep.sort_unstable();
    }
    let color = |c: [f64; 3]| Rgba8::rgb(c[0].round() as u8, c[1].round() as u8, c[2].round() as u8);
    Some(Gradient { kind, stops: keep.into_iter().map(|k| (line[k].0, color(line[k].1))).collect() })
}

/// The gradient's own middle colour when no plain area looks like it. Otherwise the colour
/// nearest to it that stands clear of everything drawn.
fn stand_in(own: Rgba8, plain: &[C3], drawn: &[C3]) -> C3 {
    let own = [own.r as f32, own.g as f32, own.b as f32];
    let off = |a: C3, b: C3| d2(work(a, 1.0), work(b, 1.0)).sqrt();
    let room = |c: C3, taken: &[C3]| taken.iter().map(|&t| off(t, c)).fold(400.0, f32::min);
    if room(own, plain) > 60.0 {
        return own;
    }
    let steps = [10.0f32, 69.0, 128.0, 186.0, 245.0];
    let grid = (0..125).map(|k| [steps[k / 25], steps[k / 5 % 5], steps[k % 5]]);
    let scored = grid.map(|c| (room(c, plain).min(room(c, drawn)).min(150.0), -off(c, own), c));
    scored.max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))).unwrap().2
}
