//! Gradients in otherwise flat artwork.
//!
//! An area whose colour slides evenly along a line or away from a point is measured, then painted
//! over with one stand-in ink. The flat-artwork path can treat it like any other ink; the shapes
//! drawn with that ink get the measured gradient back in the end.

use crate::flat::{d2, mix, work, C3};
use ir::{Gradient, GradientKind, Point, RasterImage, Rgba8};

pub struct Flattened {
    pub image: RasterImage,
    /// The picture is so noisy that even plain areas may look like gentle gradients.
    pub restless: bool,
    /// The noise is everywhere, not just along the edges.
    pub noisy: bool,
    /// Part of a clean picture stayed unexplained, so there may be no gradients at all.
    pub doubtful: bool,
    /// Stand-in ink and what it stands for, in pixel coordinates of the image.
    pub fields: Vec<(C3, Gradient)>,
}

const FREE: u32 = u32::MAX;
/// Misfit (root mean square, in colour levels) that rounding explains in a clean picture.
/// Compression adds its own; it is judged by how restless calm areas are.
const FIT: f64 = 4.0;
/// How far off a gradient may be where nothing explains an area better.
const LOOSE: f64 = 9.0;
/// How far a small spot in a compressed picture may be off a gradient and still belong to it.
const SPOT: f64 = 15.0;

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
    flatten_apart(img, 150.0)
}

/// The same with stand-ins that are only `apart` from the other colours. The closer they are to
/// the gradient's own colour, the less do mixtures with them show.
pub fn flatten_apart(img: &RasterImage, apart: f32) -> Option<Flattened> {
    let (w, h) = (img.width as usize, img.height as usize);
    let total = w * h;
    if w < 16 || h < 16 {
        return None;
    }
    let px: Vec<C3> = img.rgba.chunks_exact(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let (calm, limit) = calm_pixels(&px, w, h)?;
    let fit = FIT * (limit as f64 / 8.0).min(1.6);
    let (mut areas, mut id) = connected(&px, &calm, if limit <= 10.0 { 16.0 } else { limit }, w, h);
    let small = (total / 4000).max(24);
    divide(&mut areas, &mut id, &px, w, h, limit, fit);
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
        if is_plain(area, &px, w, fit) {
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
    for &a in rest.iter().filter(|&&a| areas[a].pixels.len() >= large) {
        if field_of[a] == FREE {
            // A part of a larger area may be too gentle to pass for a gradient on its own.
            let gentle = || explain(&areas[a], &px, w, fit).map(|r| r.inside);
            if let Some(g) = measure(&areas[a], &px, w, LOOSE.max(fit)).or_else(gentle) {
                field_of[a] = fields.len() as u32;
                fields.push(g);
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
    // Some patches may stay unexplained, as long as the gradients explain far more.
    let found: usize = (0..areas.len()).filter(|&a| field_of[a] != FREE).map(|a| areas[a].pixels.len()).sum();
    if fields.is_empty() || fields.len() > 24 || lost * 16 > total || lost * 50 > total && lost * 4 > found {
        return None;
    }

    let mut owner = vec![FREE; total];
    for (a, area) in areas.iter().enumerate() {
        if field_of[a] != FREE {
            area.pixels.iter().for_each(|&i| owner[i as usize] = field_of[a]);
        }
    }
    // Compression leaves even areas alone and ripples along edges: close to the border of a
    // gradient its colours no longer change in even steps.
    let border = |i: usize| {
        let (x, y) = (i % w, i / w);
        x >= 2 && y >= 2 && x + 2 < w && y + 2 < h && [i - 2, i + 2, i - 2 * w, i + 2 * w].into_iter().any(|j| owner[j] == FREE)
    };
    let uneven = |i: usize| [1, w].into_iter().map(|d| (0..3).map(|c| (px[i - d][c] + px[i + d][c] - 2.0 * px[i][c]).powi(2)).sum::<f32>()).sum::<f32>() / 6.0;
    let (seen, bent) = (0..total).filter(|&i| owner[i] != FREE && border(i)).fold((0usize, 0usize), |m, i| (m.0 + 1, m.1 + (uneven(i) > 1.5) as usize));
    // Lines drawn on a gradient bend it as well, but only here and there.
    let rippled = limit > 8.0 || bent * 100 > 43 * seen;
    if std::env::var("VZ_DEBUG").is_ok() {
        eprintln!("gradients={} limit={limit} rippled={rippled} ({bent} of {seen})", fields.len());
    }
    // Ripples only reach as far as the block of eight pixels that holds the edge. Faint lettering
    // elsewhere is really there.
    let loud = if rippled { near_edges(&px, w, h) } else { Vec::new() };
    // Spots in nearly the colour of the gradient around them are such ripples too, even if the
    // colour happens to suit a gradient at the other end of the picture better.
    if rippled {
        let ground: Vec<u32> = (0..total).map(|i| if id[i] != FREE && areas[id[i] as usize].pixels.len() >= large { owner[i] } else { FREE }).collect();
        for (a, area) in areas.iter().enumerate().filter(|a| a.1.pixels.len() < large) {
            if area.pixels.iter().filter(|&&i| loud[i as usize]).count() * 2 < area.pixels.len() {
                continue;
            }
            let mut votes = vec![0usize; fields.len()];
            for &i in &area.pixels {
                let (x, y) = (i as usize % w, i as usize / w);
                for d in [2, 5] {
                    let beside = [(x >= d).then(|| i as usize - d), (x + d < w).then(|| i as usize + d), (y >= d).then(|| i as usize - d * w), (y + d < h).then(|| i as usize + d * w)];
                    beside.into_iter().flatten().filter(|&j| ground[j] != FREE).for_each(|j| votes[ground[j] as usize] += 1);
                }
            }
            let off = |f: usize| misfit(&fields[f], area, &px, w);
            let around = (0..fields.len()).max_by_key(|&f| (votes[f], std::cmp::Reverse(f))).filter(|&f| votes[f] > 0 && off(f) < SPOT);
            let alike = || (0..fields.len()).map(|f| (off(f), f)).min_by(|x, y| x.0.total_cmp(&y.0)).filter(|b| field_of[a] == FREE && b.0 < SPOT).map(|b| b.1);
            if let Some(f) = around.or_else(alike) {
                field_of[a] = f as u32;
                area.pixels.iter().for_each(|&i| owner[i as usize] = f as u32);
            }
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
    let on_purpose = |a: usize| areas[a].pixels.len() >= small || !rippled && areas[a].spread == 0.0 && areas[a].pixels.len() >= 4;
    let mut plain: Vec<C3> = (0..areas.len()).filter(|&a| field_of[a] == FREE && on_purpose(a)).map(|a| areas[a].mean).collect();
    // Lines too thin for an area count as well where no gradient is near.
    if !rippled {
        let apart = |i: usize| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(5)..=(y + 5).min(h - 1)).all(|yy| owner[yy * w + x.saturating_sub(5)..=yy * w + (x + 5).min(w - 1)].iter().all(|&o| o == FREE))
        };
        let own: Vec<C3> = fields.iter().map(|g| g.rgb_at(0.5).map(|v| v as f32)).collect();
        plain.extend(common(&|i| own.iter().any(|&c| d2(px[i], c) < 60.0 * 60.0) && apart(i)));
    }
    let mut stand_ins: Vec<C3> = Vec::new();
    for g in &fields {
        let c = stand_in(g.color_at(0.5), &plain, &drawn, apart);
        plain.push(c);
        stand_ins.push(c);
    }

    let solid = |i: usize| id[i] != FREE && owner[i] == FREE && areas[id[i] as usize].pixels.len() >= small;
    let close = |i: usize| if rippled && loud[i] { (3.0 * fit as f32).max(26.0) } else { 3.0 * fit as f32 };
    // Compression smears colour over blocks of eight pixels. In a small picture the next shape is
    // often closer than that.
    let reach = if rippled && w.max(h) > 800 { 9 } else { 5 };
    let rows = crate::relations::parallel(h, |y| {
        let paint = |x| repaint(x, y, w, h, &px, &owner, &solid, &fields, &stand_ins, close(y * w + x), reach);
        (0..w).map(paint).map(|c| c.map(|v| v.round().clamp(0.0, 255.0) as u8)).collect::<Vec<[u8; 3]>>()
    });
    let mut image = img.clone();
    for (p, c) in image.rgba.chunks_exact_mut(4).zip(rows.iter().flatten()) {
        p[..3].copy_from_slice(c);
    }
    Some(Flattened { restless: rippled, noisy: limit > 10.0, doubtful: limit <= 10.0 && lost * 50 > total, image, fields: stand_ins.into_iter().zip(fields).collect() })
}

/// The pixel as it would look if the gradients were plain areas in their stand-in ink.
#[allow(clippy::too_many_arguments)]
fn repaint(x: usize, y: usize, w: usize, h: usize, px: &[C3], owner: &[u32], solid: &impl Fn(usize) -> bool, fields: &[Gradient], ink: &[C3], close: f32, reach: usize) -> C3 {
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
    let near = around(reach).filter(|q| owner[q.1 * w + q.0] != FREE).min_by_key(gap).map(|q| owner[q.1 * w + q.0] as usize);
    let Some(f) = near else { return p };
    let here = level(f, x, y);
    if d2(p, here) < close * close {
        return ink[f];
    }
    // What the gradient is mixed with: the pixel close by that differs most from it, unless
    // another one explains the colour better.
    let off = |q: &(usize, usize)| d2(px[q.1 * w + q.0], level(f, q.0, q.1));
    let rest = |q: &(usize, usize)| {
        let (far, u) = (px[q.1 * w + q.0], mix(p, px[q.1 * w + q.0], here).0);
        d2(p, std::array::from_fn(|c| here[c] + (far[c] - here[c]) * u))
    };
    let Some(mut other) = around(3).max_by(|a, b| off(a).total_cmp(&off(b))) else { return p };
    let missed = rest(&other);
    if missed > 1.5 * close * close {
        // Something with a colour of its own, like a thin outline: no blend itself, and more than
        // a pixel or two.
        let top = px[other.1 * w + other.0];
        let own = |q: &(usize, usize)| {
            let c = px[q.1 * w + q.0];
            let u = mix(c, top, here).0;
            d2(c, std::array::from_fn(|k| here[k] + (top[k] - here[k]) * u)) > 0.5 * missed
                && off(q) > 60.0 * 60.0
                && rest(q) < 0.25 * missed
                && around(3).filter(|o| d2(px[o.1 * w + o.0], c) < close * close).count() >= 9
        };
        other = around(3).filter(own).min_by(|a, b| rest(a).total_cmp(&rest(b))).unwrap_or(other);
    }
    let far = px[other.1 * w + other.0];
    let share = if off(&other) < 14.0 * 14.0 { 0.0 } else { mix(p, far, here).0 };
    let j = other.1 * w + other.0;
    let far = if owner[j] != FREE { ink[owner[j] as usize] } else { far };
    let rest: C3 = std::array::from_fn(|c| ink[f][c] + (far[c] - ink[f][c]) * share);
    rest
}

/// Pixels within reach of a strong edge.
fn near_edges(px: &[C3], w: usize, h: usize) -> Vec<bool> {
    const REACH: usize = 7;
    let step = |i: usize, j: usize| (0..3).any(|c| (px[i][c] - px[j][c]).abs() > 40.0);
    let edge = |i: usize| i % w + 1 < w && step(i, i + 1) || i + w < px.len() && step(i, i + w);
    let mut near: Vec<bool> = (0..px.len()).map(edge).collect();
    // Widened along rows, then along columns.
    for (len, count, stride, next) in [(w, h, 1, w), (h, w, w, 1)] {
        for line in 0..count {
            let at = |k: usize| line * next + k * stride;
            let hits: Vec<usize> = (0..len).filter(|&k| near[at(k)]).collect();
            hits.into_iter().for_each(|k| (k.saturating_sub(REACH)..=(k + REACH).min(len - 1)).for_each(|k| near[at(k)] = true));
        }
    }
    near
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
    // How far the pixels around stray from an even slope, up to `far` pixels away. A gradient may
    // change a lot from pixel to pixel, but it does so in even steps. Edges and noise do not.
    let bend = |i: usize, far: usize| {
        let (x, y) = (i % w, i / w);
        if x < far || y < far || x + far >= w || y + far >= h {
            return f32::MAX;
        }
        let along = |d: usize| (1..=far).flat_map(move |n| (0..3).map(move |c| (n * d, c)));
        [1, w, w + 1, w - 1].into_iter().flat_map(along).map(|(d, c)| (px[i - d][c] + px[i + d][c] - 2.0 * px[i][c]).abs()).fold(0.0, f32::max)
    };
    let mut low: Vec<f32> = all.iter().copied().filter(|&r| r < 40.0).collect();
    if low.len() * 10 < all.len() * 4 {
        return None;
    }
    let m = low.len() / 2;
    let mut limit = (2.0 * *low.select_nth_unstable_by(m, f32::total_cmp).1 + 6.0).clamp(8.0, 22.0);
    // Colours that change everywhere but bend nowhere are no noise.
    if limit > 8.0 {
        let mut bends: Vec<f32> = (0..all.len()).step_by((all.len() / 50_000).max(1)).filter(|&i| all[i] < 40.0).map(|i| all[i].min(bend(i, 1))).collect();
        let m = bends.len() / 2;
        if bends.get(m).is_some() && *bends.select_nth_unstable_by(m, f32::total_cmp).1 <= 1.0 {
            limit = 8.0;
        }
    }
    let calm: Vec<bool> = all.iter().enumerate().map(|(i, &r)| r <= limit || limit <= 10.0 && r <= 32.0 && bend(i, 2) <= 3.0).collect();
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

fn is_plain(area: &Area, px: &[C3], w: usize, fit: f64) -> bool {
    let kind = GradientKind::Linear { from: Point::new(0.0, 0.0), to: Point::new(1.0, 0.0) };
    let even = |fit: f64| misfit(&Gradient { kind, stops: vec![(0.0, rgb(area.mean)); 2] }, area, px, w) < fit;
    // A gentle gradient strays no further from its mean than noise does, but a gradient explains it.
    area.spread < 12.0 || even(fit) && (area.pixels.len() < 400 || measure(area, px, w, fit).is_none())
}

/// Splits areas in which several gradients meet without a clear edge into one area for each.
fn divide(areas: &mut Vec<Area>, id: &mut [u32], px: &[C3], w: usize, h: usize, limit: f32, fit: f64) {
    let large = (px.len() / 400).max(120);
    let mixed = |a: &Area| a.pixels.len() >= 2 * large && !is_plain(a, px, w, fit) && measure(a, px, w, fit).is_none();
    let split = |a: usize| {
        if !mixed(&areas[a]) {
            return Vec::new();
        }
        let parts = pieces(&areas[a], px, w, h, limit, fit);
        // Better one or two gradients that are a few levels off than bands.
        if parts.is_empty() && measure(&areas[a], px, w, LOOSE.max(fit)).is_none() {
            Some(pieces(&areas[a], px, w, h, limit, LOOSE.max(fit))).filter(|p| p.len() <= 6).unwrap_or_default()
        } else {
            parts
        }
    };
    let found = crate::relations::parallel(areas.len(), split);
    for (a, parts) in found.into_iter().enumerate().filter(|f| f.1.len() > 1) {
        for (k, part) in parts.into_iter().enumerate() {
            let slot = if k == 0 { a } else { areas.len() };
            part.iter().for_each(|&i| id[i as usize] = slot as u32);
            let part = Area::of(part, px);
            if k == 0 {
                areas[a] = part;
            } else {
                areas.push(part);
            }
        }
    }
}

/// The parts of an area that one gradient or plain colour each explains. Empty when it takes too
/// many of them, like in a photo.
fn pieces(area: &Area, px: &[C3], w: usize, h: usize, limit: f32, fit: f64) -> Vec<Vec<u32>> {
    const MOST: usize = 12;
    const NONE: u8 = u8::MAX;
    const OUT: u8 = u8::MAX - 1;
    let (x0, x1) = area.pixels.iter().fold((w, 0), |m, &i| (m.0.min(i as usize % w), m.1.max(i as usize % w)));
    let (y0, y1) = area.pixels.iter().fold((h, 0), |m, &i| (m.0.min(i as usize / w), m.1.max(i as usize / w)));
    // A frame of one pixel around it saves all checks for the border.
    let (bw, bh) = (x1 - x0 + 3, y1 - y0 + 3);
    let inner = |i: u32| (i as usize / w - y0 + 1) * bw + (i as usize % w - x0 + 1);
    let outer = |j: usize| ((j / bw + y0 - 1) * w + (j % bw + x0 - 1)) as u32;
    let mut part = vec![OUT; bw * bh];
    area.pixels.iter().for_each(|&i| part[inner(i)] = NONE);
    let step = if limit <= 10.0 { 4.0 } else { limit };
    let least = (area.pixels.len() / 100).max(60);
    let mut covered = 0;
    let mut count = 0u8;
    let mut tried = vec![false; bw * bh];
    // Each start costs a look at the whole box. Shading without any gradient in it would go on
    // like that forever.
    let mut starts = (300_000_000 / part.len()).clamp(4, 60);
    let mut misses = 0;
    while covered * 50 < area.pixels.len() * 49 && starts > 0 && misses < 12 {
        starts -= 1;
        misses += 1;
        // Start in the middle of the widest free spot.
        let room = room_inside(&part, bw, |j, p| p == NONE && !tried[j]);
        let (seed, &wide) = room.iter().enumerate().max_by_key(|r| (r.1, std::cmp::Reverse(r.0))).unwrap();
        if wide < 4 {
            break;
        }
        // Never start here again, whatever comes of it.
        let done = (wide as usize - 1).min(6);
        for y in seed / bw - done..=seed / bw + done {
            tried[y * bw + seed % bw - done..=y * bw + seed % bw + done].fill(true);
        }
        let mut best: Option<(Vec<u32>, Reach)> = None;
        let mut r = (wide as usize - 1).min(24);
        while r >= 3 {
            let (sx, sy) = (seed % bw, seed / bw);
            let square = (sy - r..=sy + r).flat_map(|y| (sx - r..=sx + r).map(move |x| outer(y * bw + x))).collect();
            let square = Area::of(square, px);
            if let Some(g) = explain(&square, px, w, fit) {
                best = Some((square.pixels, g));
                break;
            }
            r /= 2;
        }
        let Some((mut pixels, mut model)) = best else { continue };
        // Grow as far as the colours go on like that, measuring again on the way.
        for _ in 0..24 {
            let reach = (pixels.len() as f64).sqrt() * 0.6 + 4.0;
            let next = flood(&pixels, &part, bw, NONE, reach, |j, k| {
                let (i, from) = (outer(j) as usize, outer(k) as usize);
                (0..3).all(|c| (px[i][c] - px[from][c]).abs() <= step) && model.off(i as u32, px, w) < 2.0 * fit
            }, &inner, &outer);
            if next.len() * 50 <= pixels.len() * 51 {
                break;
            }
            let next = Area::of(next, px);
            let Some(g) = explain(&next, px, w, fit) else { break };
            (pixels, model) = (next.pixels, g);
        }
        pixels.iter().for_each(|&i| tried[inner(i)] = true);
        if pixels.len() < least {
            continue;
        }
        if count as usize == MOST {
            return Vec::new();
        }
        pixels.iter().for_each(|&i| part[inner(i)] = count);
        covered += pixels.len();
        misses = 0;
        count += 1;
    }
    if count < 2 || covered * 10 < area.pixels.len() * 9 {
        return Vec::new();
    }
    // What is left goes to the part next to it, and frayed borders are straightened.
    let around = [1, bw as isize, -1, -(bw as isize)];
    let mut queue: Vec<usize> = (0..part.len()).filter(|&j| part[j] < OUT).collect();
    let mut q = 0;
    while q < queue.len() {
        let j = queue[q];
        q += 1;
        for k in around.map(|d| j.wrapping_add_signed(d)) {
            if part[k] == NONE {
                part[k] = part[j];
                queue.push(k);
            }
        }
    }
    for _ in 0..3 {
        let old = part.clone();
        for &i in &area.pixels {
            let j = inner(i);
            if part[j] >= OUT || around.iter().all(|&d| old[j.wrapping_add_signed(d)] == old[j]) {
                continue;
            }
            let mut votes = [0u8; MOST];
            for y in (j / bw).saturating_sub(2)..=(j / bw + 2).min(bh - 1) {
                for x in (j % bw).saturating_sub(2)..=(j % bw + 2).min(bw - 1) {
                    if old[y * bw + x] < OUT {
                        votes[old[y * bw + x] as usize] += 1;
                    }
                }
            }
            let most = (0..MOST).max_by_key(|&k| votes[k]).unwrap();
            if votes[most] > votes[old[j] as usize] {
                part[j] = most as u8;
            }
        }
    }
    let mut parts = vec![Vec::new(); count as usize];
    area.pixels.iter().filter(|&&i| part[inner(i)] < OUT).for_each(|&i| parts[part[inner(i)] as usize].push(i));
    parts.retain(|p| !p.is_empty());
    parts
}

/// A gradient that goes on beyond the pixels it was measured on.
struct Reach {
    inside: Gradient,
    beyond: Gradient,
}

impl Reach {
    fn off(&self, i: u32, px: &[C3], w: usize) -> f64 {
        let t = self.inside.position(spot(i, w));
        let off = |g: &Gradient| {
            let c = g.rgb_at(t);
            ((0..3).map(|k| (c[k] - px[i as usize][k] as f64).powi(2)).sum::<f64>() / 3.0).sqrt()
        };
        let near = off(&self.inside);
        if (0.0..=1.0).contains(&t) { near } else { near.min(off(&self.beyond)) }
    }
}

fn explain(area: &Area, px: &[C3], w: usize, fit: f64) -> Option<Reach> {
    let kind = GradientKind::Linear { from: Point::new(0.0, 0.0), to: Point::new(1.0, 0.0) };
    let plain = Gradient { kind, stops: vec![(0.0, rgb(area.mean)); 2] };
    let slope = area.pixels.iter().step_by((area.pixels.len() / 6000).max(1)).map(|&i| (spot(i, w), px[i as usize])).collect::<Vec<_>>();
    // A small spot of a gradient looks plain; its slope tells where the colours go from there.
    let line = linear_axis(&slope).and_then(|kind| blend(kind, &slope, 0.0)).filter(|g| misfit(g, area, px, w) < fit);
    let flat = misfit(&plain, area, px, w);
    let inside = match line {
        Some(g) if misfit(&g, area, px, w) < 0.8 * flat => g,
        _ if flat < fit => return Some(Reach { beyond: plain.clone(), inside: plain }),
        _ => measure(area, px, w, fit)?,
    };
    let stops = &inside.stops;
    let far = |a: (f64, Rgba8), t: f64| {
        // Judged by a stretch, not by two stops that may lie side by side.
        let (at, back) = (inside.rgb_at(a.0), inside.rgb_at(a.0 + if t > a.0 { -0.3 } else { 0.3 }));
        let u = (t - a.0).abs() / 0.3;
        (t, rgb(std::array::from_fn(|c| (at[c] + (at[c] - back[c]) * u) as f32)))
    };
    let mut beyond = Gradient { kind: inside.kind, stops: stops.clone() };
    beyond.stops.insert(0, far(stops[0], stops[0].0 - 0.6));
    beyond.stops.push(far(stops[stops.len() - 1], stops[stops.len() - 1].0 + 0.6));
    Some(Reach { inside, beyond })
}

/// How far each free pixel is from the nearest one that is not, in rings.
fn room_inside(part: &[u8], bw: usize, free: impl Fn(usize, u8) -> bool) -> Vec<u16> {
    let mut d: Vec<u16> = part.iter().enumerate().map(|(j, &p)| if free(j, p) { u16::MAX - 1 } else { 0 }).collect();
    for j in bw..d.len() {
        if d[j] > 0 {
            d[j] = d[j].min(d[j - 1].min(d[j - bw]).min(d[j - bw - 1]).min(d[j - bw + 1]) + 1);
        }
    }
    for j in (0..d.len() - bw).rev() {
        if d[j] > 0 {
            d[j] = d[j].min(d[j + 1].min(d[j + bw]).min(d[j + bw - 1]).min(d[j + bw + 1]) + 1);
        }
    }
    d
}

/// The free pixels that can be reached from a set of pixels in up to `reach` allowed steps.
/// Pixels of the set that are no longer allowed themselves are left out.
#[allow(clippy::too_many_arguments)]
fn flood(from: &[u32], part: &[u8], bw: usize, free: u8, reach: f64, allowed: impl Fn(usize, usize) -> bool, inner: &impl Fn(u32) -> usize, outer: &impl Fn(usize) -> u32) -> Vec<u32> {
    let mut seen = vec![false; part.len()];
    let mut queue: Vec<(usize, u32)> = from.iter().map(|&i| (inner(i), 0)).filter(|q| allowed(q.0, q.0)).collect();
    queue.iter().for_each(|q| seen[q.0] = true);
    let mut q = 0;
    while q < queue.len() {
        let (j, n) = queue[q];
        q += 1;
        for k in [j + 1, j - 1, j + bw, j - bw] {
            if part[k] == free && !seen[k] && (n as f64) < reach && allowed(k, j) {
                seen[k] = true;
                queue.push((k, n + 1));
            }
        }
    }
    queue.into_iter().map(|q| outer(q.0)).collect()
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
    // Noise takes its share, though.
    let share = if fit > FIT { 0.4 } else { 0.2 };
    let fit = fit.min((share * changes).sqrt());
    let line = linear_axis(&pts).and_then(|kind| with_stops(kind, &pts));
    let line = line.map(|g| (0.85 * misfit(&g, area, px, w), g));
    // Rings are only worth a look where a line is not good enough.
    let rings = if line.as_ref().is_some_and(|l| l.0 < 0.3 * fit) { [None, None] } else { rings(area, px, w).map(|k| k.map(|k| settle_rings(k, &pts))) };
    // A radial gradient with a centre far away is as good as linear, and linear is simpler. So
    // are circles compared to ellipses.
    let rings = rings.into_iter().flatten().filter_map(|kind| {
        let g = with_stops(kind, &pts)?;
        let round = matches!(kind, GradientKind::Radial { ratio, .. } if ratio == 1.0);
        Some((misfit(&g, area, px, w) * if round { 0.92 } else { 1.0 }, g))
    });
    let scored = line.into_iter().chain(rings).filter(|s| misfit(&s.1, area, px, w) < fit);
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

/// Circles and ellipses along which the colour stays the same, judged by the local slopes: those
/// are square to the rings.
fn rings(area: &Area, px: &[C3], w: usize) -> [Option<GradientKind>; 2] {
    let inside: crate::HashSet<u32> = area.pixels.iter().copied().collect();
    let reach = ((area.pixels.len() as f64).sqrt() / 16.0).clamp(2.0, 12.0) as u32;
    let size = (area.pixels.len() as f64).sqrt();
    let middle = spot(area.pixels[area.pixels.len() / 2], w);
    // Rows of `row * [bx, by, e, f] = right`, summed up. The rings are the level lines of a
    // quadratic form around (bx, by) with e = (xx - yy) / 2 and f = xy, where xx + yy = 2.
    let mut m = [[0.0f64; 5]; 4];
    for &i in area.pixels.iter().step_by((area.pixels.len() / 3000).max(1)) {
        let row = reach * w as u32;
        let x = i % w as u32;
        if x < reach || x + reach >= w as u32 || i < row {
            continue;
        }
        let q = [i - reach, i + reach, i - row, i + row];
        if q.iter().any(|j| !inside.contains(j)) {
            continue;
        }
        let at = |j: u32, c: usize| px[j as usize][c] as f64;
        let slope = |c: usize| (at(q[1], c) - at(q[0], c), at(q[3], c) - at(q[2], c));
        let (nx, ny) = (0..3).map(slope).max_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1))).unwrap();
        if nx.hypot(ny) < 2.0 {
            continue;
        }
        let p = spot(i, w);
        let (x, y) = ((p.x - middle.x) / size, (p.y - middle.y) / size);
        let line = [ny, -nx, -(ny * x + nx * y), nx * x - ny * y, ny * x - nx * y];
        for (r, sums) in m.iter_mut().enumerate() {
            (0..5).for_each(|c| sums[c] += line[r] * line[c]);
        }
    }
    let place = |bx: f64, by: f64, e: f64, f: f64| {
        let (xx, yy) = (1.0 + e, 1.0 - e);
        let det = xx * yy - f * f;
        // The two widths of the rings; the wider one gives the direction.
        let bend = e.hypot(f);
        if det <= 0.0 || bend >= 0.99 {
            return None;
        }
        let center = Point::new(middle.x + size * (bx * yy - by * f) / det, middle.y + size * (by * xx - bx * f) / det);
        let ratio = ((1.0 - bend) / (1.0 + bend)).sqrt();
        let angle = (0.5 * (-f).atan2(-e)).to_degrees();
        widest(GradientKind::Radial { center, radius: 1.0, ratio, angle }, area.pixels.iter().map(|&i| spot(i, w)))
    };
    let circle = solve([[m[0][0], m[0][1], m[0][4]], [m[1][0], m[1][1], m[1][4]]]).and_then(|s| place(s[0], s[1], 0.0, 0.0));
    let ellipse = solve(m).and_then(|s| place(s[0], s[1], s[2], s[3]));
    [circle, ellipse]
}

/// The same rings with a radius that reaches all points.
fn widest(kind: GradientKind, pts: impl Iterator<Item = Point>) -> Option<GradientKind> {
    let GradientKind::Radial { center, ratio, angle, .. } = kind else { return Some(kind) };
    let ruler = Gradient { kind: GradientKind::Radial { center, radius: 1.0, ratio, angle }, stops: Vec::new() };
    let radius = pts.map(|p| ruler.position(p)).fold(0.0, f64::max);
    (radius > 4.0 && radius < 1e5).then_some(GradientKind::Radial { center, radius, ratio, angle })
}

/// Moves the rings to where the colours along them are most alike.
fn settle_rings(kind: GradientKind, pts: &[(Point, C3)]) -> GradientKind {
    let few: Vec<(Point, C3)> = pts.iter().step_by((pts.len() / 1500).max(1)).copied().collect();
    let GradientKind::Radial { center, radius, ratio, angle } = kind else { return kind };
    let make = |v: [f64; 4]| {
        let ratio = if ratio == 1.0 { 1.0 } else { v[2].clamp(0.05, 1.0) };
        widest(GradientKind::Radial { center: Point::new(v[0], v[1]), radius, ratio, angle: v[3] }, few.iter().map(|p| p.0))
    };
    // How much the colours differ within narrow rings.
    let uneven = |kind: Option<GradientKind>| {
        let Some(kind) = kind else { return f64::MAX };
        const RINGS: usize = 40;
        let ruler = Gradient { kind, stops: Vec::new() };
        let mut sums = [[0.0f64; 5]; RINGS];
        let mut squares = 0.0;
        let at = |p: Point| (ruler.position(p) * RINGS as f64).min(RINGS as f64 - 1.0);
        for (p, c) in &few {
            let t = at(*p);
            let s = &mut sums[t as usize];
            (0..3).for_each(|k| s[k] += c[k] as f64);
            s[3] += 1.0;
            squares += c.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
        }
        squares - sums.iter().filter(|s| s[3] > 0.0).map(|s| (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) / s[3]).sum::<f64>()
    };
    let mut at = [center.x, center.y, ratio, angle];
    let mut e = uneven(make(at));
    let mut size = [radius * 0.08, radius * 0.08, 0.08, 6.0];
    for _ in 0..12 {
        let mut better = false;
        for k in 0..if ratio == 1.0 { 2 } else { 4 } {
            for d in [size[k], -size[k]] {
                let mut next = at;
                next[k] += d;
                let f = uneven(make(next));
                if f < e {
                    (at, e, better) = (next, f, true);
                    break;
                }
            }
        }
        if !better {
            size = size.map(|s| s * 0.5);
        }
    }
    make(at).and_then(|k| widest(k, pts.iter().map(|p| p.0))).unwrap_or(kind)
}

/// Solves a few linear equations; `None` when they do not settle the answer.
fn solve<const N: usize, const M: usize>(mut m: [[f64; M]; N]) -> Option<[f64; N]> {
    let whole = (0..N).map(|k| m[k][k]).sum::<f64>();
    for k in 0..N {
        let best = (k..N).max_by(|&a, &b| m[a][k].abs().total_cmp(&m[b][k].abs()))?;
        m.swap(k, best);
        if m[k][k].abs() <= 1e-7 * whole {
            return None;
        }
        let top = m[k];
        for (r, row) in m.iter_mut().enumerate().filter(|r| r.0 != k) {
            let _ = r;
            let u = row[k] / top[k];
            (k..M).for_each(|c| row[c] -= u * top[c]);
        }
    }
    Some(std::array::from_fn(|k| m[k][M - 1] / m[k][k]))
}

/// Reads the colours along the gradient and keeps as few stops as describe them.
fn with_stops(kind: GradientKind, pts: &[(Point, C3)]) -> Option<Gradient> {
    blend(kind, pts, 12.0)
}

/// `least` is the change of colour from which on it counts as a gradient.
fn blend(kind: GradientKind, pts: &[(Point, C3)], least: f64) -> Option<Gradient> {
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
    // Averages of a few pixels jump about.
    let least_seen = (pts.len() / (8 * BINS)).max(3) as f64;
    let mut line: Vec<(f64, [f64; 3])> =
        sums.iter().filter(|s| s[4] >= least_seen).map(|s| (s[3] / s[4], std::array::from_fn(|k| s[k] / s[4]))).collect();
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
    if whole < least || least > 0.0 && steepest > 0.4 * whole {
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
fn stand_in(own: Rgba8, plain: &[C3], drawn: &[C3], apart: f32) -> C3 {
    let own = [own.r as f32, own.g as f32, own.b as f32];
    let off = |a: C3, b: C3| d2(work(a, 1.0), work(b, 1.0)).sqrt();
    let room = |c: C3, taken: &[C3]| taken.iter().map(|&t| off(t, c)).fold(400.0, f32::min);
    if room(own, plain) > 60.0 {
        return own;
    }
    let steps = [10.0f32, 69.0, 128.0, 186.0, 245.0];
    let grid = (0..125).map(|k| [steps[k / 25], steps[k / 5 % 5], steps[k % 5]]);
    let scored = grid.map(|c| (room(c, plain).min(room(c, drawn)).min(apart), -off(c, own), c));
    scored.max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))).unwrap().2
}
