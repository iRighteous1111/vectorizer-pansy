//! Soft shadows behind a sticker or logo on plain paper.
//!
//! A shadow has no edge, so tracing it leaves shreds along the outline it belongs to, and it hides
//! where a white rim ends. It is measured first and taken out of the picture; the drawing is made
//! on clean paper, and the shadow is laid under it again as a few smooth layers.

use crate::contour::{fit_closed, CornerMode, FitOptions};
use crate::HashMap;
use ir::{FillRule, FillStyle, PathSegment, Point, Primitive, RasterImage, Rgba8, Shape};

/// Darkest shadow, as the share of the paper's light it takes.
const DARKEST: f32 = 0.55;
/// Change from one pixel to the next that a shadow may show; edges are steeper.
const STEEP: f32 = 0.12;
/// Light taken by one layer. Steps of this size between two layers are hardly visible.
const LAYER: f32 = 0.024;
/// Largest picture, in pixels, that is searched for a shadow; the search needs memory.
const MOST: usize = 30_000_000;
/// Most layers a shadow is drawn with.
const LAYERS: usize = 9;

type C3 = [f32; 3];

fn luma(c: C3) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

/// The colour nearly all of the picture's border has, if it is a light one.
fn paper(img: &RasterImage) -> Option<C3> {
    let (w, h) = (img.width as usize, img.height as usize);
    let at = |x: usize, y: usize| -> C3 { std::array::from_fn(|c| img.rgba[(y * w + x) * 4 + c] as f32) };
    let rim: Vec<C3> = (0..w).flat_map(|x| [at(x, 0), at(x, h - 1)]).chain((0..h).flat_map(|y| [at(0, y), at(w - 1, y)])).collect();
    let mid: C3 = std::array::from_fn(|c| {
        let mut v: Vec<f32> = rim.iter().map(|p| p[c]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    });
    let same = rim.iter().filter(|p| (0..3).all(|c| (p[c] - mid[c]).abs() < 7.0)).count();
    (same * 20 > rim.len() * 19 && luma(mid) > 90.0).then_some(mid)
}

/// The colour of a see-through shadow in a picture whose border is mostly empty.
fn tint(img: &RasterImage) -> Option<C3> {
    let (w, h) = (img.width as usize, img.height as usize);
    let alpha = |i: usize| img.rgba[i * 4 + 3];
    let rim = || (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1]));
    if rim().filter(|&i| alpha(i) <= 8).count() * 2 < rim().count() {
        return None;
    }
    // Where the picture fades slowly there is a shadow, or nothing worth calling one.
    let soft = |i: usize| (20..130).contains(&alpha(i)) && [i - 1, i + 1, i - w, i + w].iter().all(|&j| alpha(j).abs_diff(alpha(i)) < 14);
    let seen: Vec<usize> = (1..h - 1).flat_map(|y| (1..w - 1).map(move |x| y * w + x)).filter(|&i| soft(i)).collect();
    let mid = |c: usize| {
        let mut v: Vec<u8> = seen.iter().map(|&i| img.rgba[i * 4 + c]).collect();
        v.sort_unstable();
        v[v.len() / 2] as f32
    };
    (seen.len() > 40).then(|| std::array::from_fn(mid))
}

/// Distance of every pixel to the nearest marked one, in steps, up to `far`.
fn steps_from(mark: &[bool], w: usize, h: usize, far: u8) -> Vec<u8> {
    let mut d: Vec<u8> = mark.iter().map(|&m| if m { 0 } else { far }).collect();
    for s in 1..far {
        let before = d.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if before[i] <= s {
                    continue;
                }
                let near = |dx: isize, dy: isize| {
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    xx >= 0 && yy >= 0 && xx < w as isize && yy < h as isize && before[yy as usize * w + xx as usize] == s - 1
                };
                // Diamonds and squares in turn make circles.
                let straight = near(1, 0) || near(-1, 0) || near(0, 1) || near(0, -1);
                if straight || s % 2 == 0 && (near(1, 1) || near(-1, 1) || near(1, -1) || near(-1, -1)) {
                    d[i] = s;
                }
            }
        }
    }
    d
}

/// Fills the gaps of a field smoothly from what is known around them.
fn fill_gaps(v: &mut [f32], known: &[bool], w: usize, h: usize) {
    if w <= 2 || h <= 2 || known.iter().all(|&k| k) {
        return;
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (mut sum, mut n) = (vec![0f32; cw * ch], vec![0f32; cw * ch]);
    for y in 0..h {
        for x in (0..w).filter(|x| known[y * w + x]) {
            let i = y / 2 * cw + x / 2;
            sum[i] += v[y * w + x];
            n[i] += 1.0;
        }
    }
    let have: Vec<bool> = n.iter().map(|&n| n > 0.0).collect();
    if !have.contains(&true) {
        return;
    }
    let mut coarse: Vec<f32> = sum.iter().zip(&n).map(|(s, n)| s / n.max(1.0)).collect();
    fill_gaps(&mut coarse, &have, cw, ch);
    for y in 0..h {
        for x in (0..w).filter(|x| !known[y * w + x]) {
            let (fx, fy) = ((x as f32 - 0.5).max(0.0) / 2.0, (y as f32 - 0.5).max(0.0) / 2.0);
            let (x0, y0) = (fx as usize, fy as usize);
            let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let row = |y: usize| coarse[y * cw + x0] * (1.0 - tx) + coarse[y * cw + x1] * tx;
            v[y * w + x] = row(y0) * (1.0 - ty) + row(y1) * ty;
        }
    }
}

/// Gaussian blur by three passes of a small kernel each way.
fn soften(v: &mut Vec<f32>, w: usize, h: usize, passes: usize) {
    for _ in 0..passes {
        let mut t = v.clone();
        for y in 0..h {
            for x in 0..w {
                let (l, r) = (v[y * w + x.saturating_sub(1)], v[y * w + (x + 1).min(w - 1)]);
                t[y * w + x] = 0.25 * l + 0.5 * v[y * w + x] + 0.25 * r;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let (a, b) = (t[y.saturating_sub(1) * w + x], t[(y + 1).min(h - 1) * w + x]);
                v[y * w + x] = 0.25 * a + 0.5 * t[y * w + x] + 0.25 * b;
            }
        }
    }
}

/// Closed lines along which the field has the value `level`; outside the picture it is zero.
fn level_lines(v: &[f32], w: usize, h: usize, level: f32) -> Vec<Vec<Point>> {
    let at = |x: isize, y: isize| if x < 0 || y < 0 || x >= w as isize || y >= h as isize { 0.0 } else { v[y as usize * w + x as usize] };
    // Every crossed grid side leads to the next one, with the higher field on the left.
    let mut next: HashMap<(isize, isize, bool), (isize, isize, bool)> = HashMap::default();
    let mut order = Vec::new();
    for y in -1..h as isize {
        for x in -1..w as isize {
            let c = [at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)];
            let up = c.map(|v| v > level);
            let sides = [(x, y, true), (x + 1, y, false), (x, y + 1, true), (x, y, false)];
            let saddle = up[0] == up[2] && up[1] == up[3] && up[0] != up[1];
            let joined = saddle && c.iter().sum::<f32>() > 4.0 * level;
            for k in (0..4).filter(|&k| up[k] && !up[(k + 1) % 4]) {
                // From where the high part ends back to where it begins.
                let mut b = k;
                while up[b] {
                    b = (b + 3) % 4;
                }
                next.insert(sides[k], sides[if joined { (k + 1) % 4 } else { b }]);
                order.push(sides[k]);
            }
        }
    }
    let place = |(x, y, level_side): (isize, isize, bool)| {
        let (a, b) = (at(x, y), if level_side { at(x + 1, y) } else { at(x, y + 1) });
        let t = ((level - a) / (b - a)) as f64;
        let (x, y) = (x as f64 + 0.5, y as f64 + 0.5);
        if level_side { Point::new(x + t, y) } else { Point::new(x, y + t) }
    };
    let mut out = Vec::new();
    for s in order {
        let mut line = Vec::new();
        let mut at = s;
        while let Some(n) = next.remove(&at) {
            line.push(place(at));
            at = n;
        }
        if line.len() > 2 {
            out.push(line);
        }
    }
    out
}

/// The picture without its soft shadow, and the shadow as shapes to lay under the drawing.
pub fn lift(img: &RasterImage) -> Option<(RasterImage, Vec<Shape>)> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w < 24 || h < 24 || w * h > MOST {
        return None;
    }
    // On paper a shadow takes light away; in a cut-out picture it is a thin veil of its own colour.
    let clear = img.rgba.chunks_exact(4).any(|p| p[3] < 250);
    let bg = if clear { [255.0; 3] } else { paper(img)? };
    let veil = if clear { tint(img)? } else { [0.0; 3] };
    let near = |a: C3, b: C3, by: f32| (0..3).all(|c| (a[c] - b[c]).abs() < by);
    // The same shadow is as many pixels wider as the picture is larger.
    let size = (w.max(h) as f32 / 600.0).max(1.0);
    let px = |i: usize| -> C3 { std::array::from_fn(|c| img.rgba[i * 4 + c] as f32) };
    let light = luma(bg);
    let dim: Vec<f32> = (0..w * h).map(|i| if clear { img.rgba[i * 4 + 3] as f32 / 255.0 } else { 1.0 - luma(px(i)) / light }).collect();
    if !dim.iter().any(|d| (0.03..DARKEST).contains(d)) {
        return None;
    }
    // Paper in shade keeps its hue. Nearly empty pixels have hardly any colour.
    let shade: Vec<bool> = (0..w * h)
        .map(|i| {
            if clear {
                return dim[i] < 0.06 || dim[i] < DARKEST && near(px(i), veil, 40.0);
            }
            let hue = (0..3).map(|c| (px(i)[c] - bg[c] * (1.0 - dim[i])).abs()).fold(0.0, f32::max);
            (-0.03..DARKEST).contains(&dim[i]) && hue < 20.0
        })
        .collect();
    // The border of a drawn area changes within two pixels; a shadow goes on changing around them.
    let toned = shade.clone();
    // Beside what casts the shadow, its last pixels are mixed with something else.
    let other: Vec<bool> = shade.iter().map(|s| !s).collect();
    let apart = steps_from(&other, w, h, 4);
    let crisp: Vec<bool> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            if apart[i] < 4 {
                return false;
            }
            [(1, 0), (0, 1), (1, 1), (1, -1)].iter().any(|(dx, dy)| {
                let mut line = [0f32; 5];
                for (k, v) in line.iter_mut().enumerate() {
                    let (xx, yy) = (x + (k as isize - 2) * dx, y + (k as isize - 2) * dy);
                    if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                        return false;
                    }
                    *v = dim[yy as usize * w + xx as usize];
                }
                let (lo, hi) = line.iter().fold((f32::MAX, f32::MIN), |r, &v| (r.0.min(v), r.1.max(v)));
                hi - lo > 0.035 && (line[3] - line[1]).abs() > 0.8 * (hi - lo)
            })
        })
        .collect();
    let shade: Vec<bool> = shade.iter().zip(&crisp).map(|(s, c)| *s && !c).collect();
    let spread = |shade: &[bool]| {
        let mut open = vec![false; w * h];
        let rim = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1]));
        let mut todo: Vec<usize> = rim.filter(|&i| shade[i] && dim[i].abs() < 0.03).collect();
        todo.iter().for_each(|&i| open[i] = true);
        while let Some(i) = todo.pop() {
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                if !open[j] && shade[j] && (dim[j] - dim[i]).abs() < STEEP {
                    open[j] = true;
                    todo.push(j);
                }
            }
        }
        open
    };
    let mut open = spread(&shade);
    // A shadow never stays the same for long; an area painted grey does, and belongs to the drawing.
    let even: Vec<bool> = (0..w * h)
        .map(|i| {
            let (x, y, r) = (i % w, i / w, (2.0 * size) as usize);
            let inner = x >= r && y >= r && x + r < w && y + r < h;
            inner && open[i] && dim[i] > 0.04 && [i - r, i + r, i - r * w, i + r * w].iter().all(|&j| open[j] && (dim[j] - dim[i]).abs() < 0.008)
        })
        .collect();
    let deep = (0..w * h).filter(|&i| open[i] && dim[i] > 0.04).count();
    if even.iter().filter(|&&e| e).count() * 20 > deep {
        let painted = steps_from(&even, w, h, 5);
        open = spread(&(0..w * h).map(|i| shade[i] && painted[i] > 4).collect::<Vec<_>>());
    }
    // A pale rim may pass for paper. It is lighter than the shadow that reaches it.
    let gap = steps_from(&open.iter().map(|o| !o).collect::<Vec<_>>(), w, h, 5);
    let mut reach = dim.clone();
    fill_gaps(&mut reach, &gap.iter().map(|&g| g >= 3).collect::<Vec<_>>(), w, h);
    let open = spread(&(0..w * h).map(|i| open[i] && (gap[i] > 4 || dim[i] > reach[i].max(0.0) - 0.045)).collect::<Vec<_>>());
    let solid: Vec<bool> = open.iter().map(|o| !o).collect();
    let gap = steps_from(&solid, w, h, 6);
    // Right at the edge every picture is soft. A shadow still shows further away, and ripple left
    // by compression is as often lighter as darker than the paper.
    let share = |at: u8, dark: bool| {
        let ring = (0..w * h).filter(|&i| gap[i] == at);
        let (n, hit) = ring.fold((0usize, 0usize), |s, i| (s.0 + 1, s.1 + usize::from(if dark { dim[i] > 0.02 } else { dim[i] < -0.012 })));
        if n < 30 { 0.0 } else { hit as f64 / n as f64 }
    };
    if share(2, true) < 0.21 && share(3, true) < 0.12 || share(2, false) > 0.07 {
        return None;
    }
    // Compression spoils the hue of single spots in the shade.
    let spot = |i: usize| {
        let hue = if clear { dim[i] < 0.06 || near(px(i), veil, 80.0) } else { (0..3).all(|c| (px(i)[c] - bg[c] * (1.0 - dim[i])).abs() < 45.0) };
        (-0.03..DARKEST).contains(&dim[i]) && hue
    };
    let mut part: Vec<u16> = open.iter().map(|&o| u16::from(o)).collect();
    crate::refine::recolour_islands(&mut part, w, 80.0 * (size * size) as f64, |cells, own, _| (own == 0 && cells.iter().all(|&i| spot(i))).then_some(1));
    let open: Vec<bool> = part.iter().map(|&p| p == 1).collect();
    let solid: Vec<bool> = open.iter().map(|o| !o).collect();
    let gap = steps_from(&solid, w, h, 6);

    // The shadow alone, going on under what casts it.
    let known: Vec<bool> = gap.iter().map(|&g| g >= 2).collect();
    let mut depth: Vec<f32> = dim.iter().map(|d| d.max(0.0)).collect();
    fill_gaps(&mut depth, &known, w, h);
    // It reaches out from the drawing. Pale things that lie by themselves are no part of it.
    let mut faint = depth.clone();
    soften(&mut faint, w, h, 2);
    let mut cast: Vec<bool> = gap.iter().map(|&g| g < 3).collect();
    let mut todo: Vec<usize> = (0..w * h).filter(|&i| gap[i] == 2).collect();
    while let Some(i) = todo.pop() {
        let (x, y) = (i % w, i / w);
        for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
            if !cast[j] && faint[j] > 0.006 {
                cast[j] = true;
                todo.push(j);
            }
        }
    }
    (0..w * h).filter(|&i| !cast[i]).for_each(|i| depth[i] = 0.0);
    let raw = depth.clone();
    soften(&mut depth, w, h, (3.0 * size * size).min(16.0) as usize);

    // Clean paper, also in the share it has of the pixels along the edge.
    let inside = steps_from(&open, w, h, 6);
    let mut cover: Vec<f32> = solid.iter().map(|&s| f32::from(u8::from(s))).collect();
    let mut edge: Vec<(usize, C3, f32)> = Vec::new();
    let mut casters = 0usize;
    for i in (0..w * h).filter(|&i| gap[i] < 2 && inside[i] <= 2) {
        let (x, y) = (i % w, i / w);
        let around = (y.saturating_sub(3)..=(y + 3).min(h - 1)).flat_map(|yy| (x.saturating_sub(3)..=(x + 3).min(w - 1)).map(move |xx| yy * w + xx));
        let nearest = |deep: u8| around.clone().filter(|&j| inside[j] >= deep).min_by_key(|&j| (j % w).abs_diff(x).pow(2) + (j / w).abs_diff(y).pow(2));
        // Purer one pixel further in, if that is still the same colour.
        let own = match (nearest(2), nearest(3)) {
            (Some(a), Some(b)) if near(px(a), px(b), 40.0) => Some(b),
            (a, _) => a,
        };
        let Some(own) = own else {
            if open[i] {
                edge.push((i, bg, 0.0));
            }
            continue;
        };
        casters += usize::from(dim[own] > 0.8);
        let own = px(own);
        if clear {
            cover[i] = ((dim[i] - raw[i]) / (1.0 - raw[i])).clamp(0.0, 1.0);
            edge.push((i, own, 0.0));
            continue;
        }
        let (mut num, mut den) = (0.0, 0.0);
        for c in 0..3 {
            let below = bg[c] * (1.0 - raw[i]);
            num += (px(i)[c] - below) * (own[c] - below);
            den += (own[c] - below).powi(2);
        }
        cover[i] = if den > 1.0 { (num / den).clamp(0.0, 1.0) } else { 1.0 };
        edge.push((i, own, den.sqrt()));
    }
    // Something casts it: where the shadow ends another colour begins. A glow or a grey blot that
    // fades into the paper has no such edge.
    let sharp = if clear { casters } else { edge.iter().filter(|e| e.2 > 14.0).count() };
    if sharp * 2 < edge.len() {
        return None;
    }
    // Where rim and paper are much alike, noise shifts the edge from pixel to pixel.
    let mut calm = cover.clone();
    soften(&mut calm, w, h, 1);
    let mut rgba = img.rgba.clone();
    let mut put = |i: usize, c: C3| rgba[i * 4..i * 4 + 3].copy_from_slice(&c.map(|v| v.round().clamp(0.0, 255.0) as u8));
    (0..w * h).filter(|&i| gap[i] >= 2 && cast[i]).for_each(|i| put(i, bg));
    for (i, own, contrast) in edge {
        if clear {
            // The veil still shows in the colour of what lies half on it.
            put(i, if dim[i] > 0.9 { px(i) } else { own });
            continue;
        }
        let lit: C3 = std::array::from_fn(|c| px(i)[c] + (1.0 - cover[i]) * raw[i] * bg[c]);
        let known: C3 = std::array::from_fn(|c| cover[i] * own[c] + (1.0 - cover[i]) * bg[c]);
        // Unless a third colour lies here, the pixel is just the two, however deep the shadow.
        let plain = near(lit, known, 30.0) || toned[i];
        if contrast < 60.0 {
            cover[i] = calm[i];
        }
        put(i, if plain { std::array::from_fn(|c| cover[i] * own[c] + (1.0 - cover[i]) * bg[c]) } else { lit });
    }

    if clear {
        (0..w * h).filter(|&i| gap[i] >= 2 && cast[i] || gap[i] < 2 && inside[i] <= 2).for_each(|i| rgba[i * 4 + 3] = if gap[i] >= 2 { 0 } else { (cover[i] * 255.0).round() as u8 });
    }

    let deepest = (0..w * h).filter(|&i| known[i]).map(|i| depth[i]).fold(0.0, f32::max);
    let layers = ((deepest / LAYER).round() as usize).clamp(2, LAYERS);
    let step = deepest / layers as f32;
    let wide = 2.0 * size as f64;
    let o = FitOptions { px: wide, unit: wide, sigma: 0.2, blur: 1.0, mode: CornerMode::Auto, sharpness: 0.5, radius: 1.0, overrides: Vec::new(), tol: 0.0, ease: 1.0 };
    let outline = |field: &[f32], level: f32, o: &FitOptions| {
        let mut segments: Vec<PathSegment> = Vec::new();
        for line in level_lines(field, w, h, level) {
            let area: f64 = line.iter().zip(line.iter().cycle().skip(1)).map(|(a, b)| a.x * b.y - b.x * a.y).sum::<f64>() * 0.5;
            if area.abs() < 40.0 {
                continue;
            }
            if let Some(fit) = fit_closed(&line, o) {
                fit.edge.append_to_path(&mut segments, true);
                segments.push(PathSegment::Close);
            }
        }
        segments
    };
    let shape = |id: String, segments: Vec<PathSegment>, color: Rgba8| {
        let fill = Some(FillStyle::Solid(color));
        (!segments.is_empty()).then(|| Shape { id: Some(id), primitive: Primitive::Path { segments }, fill, fill_rule: FillRule::EvenOdd, stroke: None })
    };
    let layer = |k: usize| {
        let light = |k: usize| 1.0 - k as f32 * step;
        // See-through layers add up where they lie on each other.
        let own = ((1.0 - light(k + 1) / light(k)) * 255.0).round().max(1.0) as u8;
        let color = Rgba8::new(veil[0] as u8, veil[1] as u8, veil[2] as u8, own);
        shape(format!("shadow_{k}"), outline(&depth, (k as f32 + 0.5) * step, &o), color)
    };
    let mut shapes: Vec<Shape> = crate::relations::parallel(layers, layer).into_iter().flatten().collect();
    // A rim of the paper's own colour shows only by the shadow around it.
    if !clear {
        let mut part: Vec<u16> = solid.iter().map(|&s| u16::from(s)).collect();
        crate::refine::recolour_islands(&mut part, w, f64::INFINITY, |cells, own, _| {
            let rim = || cells.iter().filter(|&&i| (2..4).contains(&inside[i]));
            let same = rim().filter(|&&i| near(px(i), bg, 8.0)).count();
            (own == 1 && same * 7 <= rim().count()).then_some(0)
        });
        if part.contains(&1) {
            // The pixels along its edge belong to it, those of other parts do not.
            let mine = steps_from(&part.iter().map(|&p| p == 1).collect::<Vec<_>>(), w, h, 3);
            (0..w * h).filter(|&i| mine[i] > 1 || solid[i] && part[i] == 0).for_each(|i| cover[i] = 0.0);
            let o = FitOptions { px: 1.0, unit: 1.0, sigma: 0.2, blur: 0.4, ..o };
            shapes.extend(shape("rim".into(), outline(&cover, 0.5, &o), Rgba8::rgb(bg[0] as u8, bg[1] as u8, bg[2] as u8)));
        }
    }
    Some((RasterImage { width: img.width, height: img.height, rgba }, shapes))
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 120;

    /// A dark disc with a pale rim on paper, with a shadow that is a little lower, and ripple.
    fn sticker(paper: C3, rim: C3, shadow: f32, ripple: f32) -> RasterImage {
        let rgba = (0..N * N).flat_map(|i| {
            let mut sum = [0f32; 3];
            for s in 0..16 {
                let (x, y) = ((i % N) as f32 + (s % 4) as f32 / 4.0 + 0.125, (i / N) as f32 + (s / 4) as f32 / 4.0 + 0.125);
                let d = (x - 60.0).hypot(y - 60.0);
                let t = (((x - 60.0).hypot(y - 62.0) - 34.0) / 12.0).clamp(0.0, 1.0);
                let dark = shadow * (1.0 - t * t * (3.0 - 2.0 * t));
                let c = if d < 32.0 { [40.0, 90.0, 160.0] } else if d < 38.0 { rim } else { paper.map(|v| v * (1.0 - dark)) };
                (0..3).for_each(|k| sum[k] += c[k] / 16.0);
            }
            let wave = ripple * ((i % N) as f32 * 1.9).sin() * ((i / N) as f32 * 2.3).cos();
            let v = sum.map(|v| (v + wave).round().clamp(0.0, 255.0) as u8);
            [v[0], v[1], v[2], 255]
        });
        RasterImage { width: N as u32, height: N as u32, rgba: rgba.collect() }
    }

    const GREY: C3 = [238.0; 3];
    const WHITE: C3 = [255.0; 3];

    #[test]
    fn the_shadow_is_taken_out_and_comes_back_as_smooth_layers() {
        for (paper, ripple) in [(GREY, 0.0), (GREY, 3.0), ([250.0, 214.0, 120.0], 2.0)] {
            let (clean, shapes) = lift(&sticker(paper, WHITE, 0.3, ripple)).expect("a soft shadow");
            let want = sticker(paper, WHITE, 0.0, 0.0);
            let off = clean.rgba.iter().zip(&want.rgba).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / (3 * N * N) as f64;
            assert!(off < 1.2, "{paper:?} {ripple}: {off}");
            assert!((4..=LAYERS).contains(&shapes.len()) && shapes.iter().all(Shape::is_shadow), "{}", shapes.len());
            // A few smooth loops each; under the disc there may be gaps.
            let through: f64 = shapes.iter().map(|s| 1.0 - s.fill.as_ref().unwrap().color().a as f64 / 255.0).product();
            assert!((0.7..0.84).contains(&through), "{through}");
            for s in &shapes {
                let Primitive::Path { segments } = &s.primitive else { panic!() };
                assert!(segments.iter().filter(|p| matches!(p, PathSegment::Close)).count() <= 3);
                assert!(segments.len() < 24, "{}", segments.len());
            }
        }
    }

    /// The same sticker cut out, with its shadow as a thin veil.
    fn cut_out(shadow: f32) -> RasterImage {
        let mut img = sticker(GREY, WHITE, 0.0, 0.0);
        for i in 0..N * N {
            let (x, y) = ((i % N) as f32 + 0.5, (i / N) as f32 + 0.5);
            let on = (38.5 - (x - 60.0).hypot(y - 60.0)).clamp(0.0, 1.0);
            let t = (((x - 60.0).hypot(y - 62.0) - 34.0) / 12.0).clamp(0.0, 1.0);
            let veil = shadow * (1.0 - t * t * (3.0 - 2.0 * t));
            let alpha = on + (1.0 - on) * veil;
            let c = if on > 0.0 { (0..3).map(|c| if on < 1.0 { 255.0 } else { img.rgba[i * 4 + c] as f32 }).collect() } else { vec![0.0; 3] };
            (0..3).for_each(|k| img.rgba[i * 4 + k] = (c[k] * on / alpha.max(0.001)).round() as u8);
            img.rgba[i * 4 + 3] = (alpha * 255.0).round() as u8;
        }
        img
    }

    #[test]
    fn a_see_through_shadow_stays_see_through() {
        let (clean, shapes) = lift(&cut_out(0.35)).expect("a soft shadow");
        let want = cut_out(0.0);
        let off = (0..N * N).map(|i| clean.rgba[i * 4 + 3].abs_diff(want.rgba[i * 4 + 3]) as f64).sum::<f64>() / (N * N) as f64;
        assert!(off < 1.0, "{off}");
        assert!(shapes.len() > 5 && shapes.iter().all(Shape::is_shadow));
        // Laid on each other the thin layers are as dark as the shadow.
        let through: f64 = shapes.iter().map(|s| 1.0 - s.fill.as_ref().unwrap().color().a as f64 / 255.0).product();
        assert!((0.68..0.76).contains(&through), "{through}");
        assert!(lift(&cut_out(0.0)).is_none());
        // It suits any ground, so it stays when the background goes.
        let config = ir::EngineConfig { strip_background: true, ..Default::default() };
        let doc = crate::VectorGraphEngine.vectorize_with_progress(&cut_out(0.35), &config, None).unwrap();
        assert!(doc.background.is_none() && doc.shapes.iter().any(Shape::is_shadow));
    }

    #[test]
    fn a_glow_and_small_see_through_marks_stay() {
        // A cyan glow with nothing in it.
        let glow = (0..N * N).flat_map(|i| {
            let d = ((i % N) as f32 - 60.0).hypot((i / N) as f32 - 60.0);
            [25, 220, 250, (120.0 * (1.0 - ((d - 12.0) / 35.0).clamp(0.0, 1.0))).round() as u8]
        });
        assert!(lift(&RasterImage { width: N as u32, height: N as u32, rgba: glow.collect() }).is_none());
        // A thin pink dot in the shadow.
        let mut img = cut_out(0.35);
        for i in (0..N * N).filter(|i| ((i % N) as f32 - 60.0).hypot((i / N) as f32 - 103.0) < 3.1) {
            img.rgba[i * 4..i * 4 + 4].copy_from_slice(&[245, 30, 90, 80]);
        }
        let (clean, _) = lift(&img).expect("a soft shadow");
        assert_eq!(clean.rgba[(103 * N + 60) * 4..][..4], [245, 30, 90, 80]);
    }

    #[test]
    fn a_rim_of_the_papers_colour_is_drawn() {
        let (_, shapes) = lift(&sticker(WHITE, WHITE, 0.3, 0.0)).expect("a soft shadow");
        assert_eq!(shapes.last().unwrap().id.as_deref(), Some("rim"));
        let (_, shapes) = lift(&sticker(GREY, WHITE, 0.3, 0.0)).expect("a soft shadow");
        assert!(shapes.iter().all(Shape::is_shadow));
    }

    /// A small square of another colour in the lower corner, away from the shadow.
    fn beside(mut img: RasterImage, colour: [u8; 3]) -> RasterImage {
        for i in (0..N * N).filter(|i| (100..112).contains(&(i % N)) && (100..112).contains(&(i / N))) {
            img.rgba[i * 4..i * 4 + 3].copy_from_slice(&colour);
        }
        img
    }

    #[test]
    fn only_the_shadow_goes_and_nothing_beside_it() {
        // So pale that it could pass for paper in the shade.
        for pale in [[212, 236, 249], [249, 249, 249], [232, 236, 240]] {
            let (clean, shapes) = lift(&beside(sticker(WHITE, WHITE, 0.3, 0.0), pale)).expect("a soft shadow");
            assert_eq!(clean.rgba[(106 * N + 106) * 4..][..3], pale);
            for s in &shapes {
                let Primitive::Path { segments } = &s.primitive else { panic!() };
                let far = segments.iter().any(|p| matches!(p, PathSegment::MoveTo { to } if to.x > 98.0 && to.y > 98.0));
                assert!(!far, "{:?} {pale:?}", s.id);
            }
        }
        // Another part of the drawing is not the rim's.
        let (_, shapes) = lift(&beside(sticker(WHITE, WHITE, 0.3, 0.0), [10, 35, 70])).expect("a soft shadow");
        let Primitive::Path { segments } = &shapes.last().unwrap().primitive else { panic!() };
        assert_eq!(segments.iter().filter(|p| matches!(p, PathSegment::Close)).count(), 1);
    }

    #[test]
    fn another_background_keeps_the_shadow() {
        use ir::{Edit, EngineConfig, VectorDocument};
        let draw = |edits: Vec<Edit>| -> VectorDocument {
            crate::VectorGraphEngine.vectorize_with_progress(&sticker(GREY, WHITE, 0.3, 0.0), &EngineConfig { edits, ..Default::default() }, None).unwrap()
        };
        let veil = |doc: &VectorDocument| doc.shapes.iter().filter(|s| s.is_shadow()).map(|s| s.fill.as_ref().unwrap().color()).collect::<Vec<_>>();
        let plain = veil(&draw(Vec::new()));
        assert!(plain.iter().all(|c| c.a < 20 && c.to_hex_rgb() == "#000000"), "{plain:?}");
        let red = |id: &str| Edit::Region { id: id.into(), color: Some("#ff0000".into()) };
        let doc = draw(vec![red("background")]);
        assert!(doc.background.unwrap().to_hex_rgb() == "#ff0000" && veil(&doc) == plain);
        // A tinted shadow is as faint as before.
        let tinted = veil(&draw(vec![red("shadow_0")]));
        let want: Vec<_> = plain.iter().map(|p| ir::Rgba8::new(255, 0, 0, p.a)).collect();
        assert!(plain.len() > 3 && tinted == want, "{tinted:?}");
    }

    #[test]
    fn pictures_without_a_soft_shadow_are_left_alone() {
        assert!(lift(&sticker(GREY, WHITE, 0.0, 0.0)).is_none());
        assert!(lift(&sticker(GREY, WHITE, 0.0, 4.0)).is_none());
        // Drawn grey, even beside white, has an edge and stays the same inside.
        assert!(lift(&sticker(WHITE, [205.0; 3], 0.0, 0.0)).is_none());
        // Empty areas and paper that is no single colour.
        let mut clear = sticker(GREY, WHITE, 0.3, 0.0);
        clear.rgba[3] = 0;
        assert!(lift(&clear).is_none());
        let mut slope = sticker(GREY, WHITE, 0.3, 0.0);
        (0..N * N).for_each(|i| (0..3).for_each(|c| slope.rgba[i * 4 + c] = (slope.rgba[i * 4 + c] as usize * (N + i / N) / (2 * N)) as u8));
        assert!(lift(&slope).is_none());
    }

    #[test]
    fn a_shadow_goes_as_a_whole_and_with_the_paper() {
        use crate::VectorGraphEngine;
        use ir::{Edit, EngineConfig};
        let count = |config: &EngineConfig| {
            let doc = VectorGraphEngine.vectorize_with_progress(&sticker(GREY, WHITE, 0.3, 0.0), config, None).unwrap();
            (doc.shapes.iter().filter(|s| s.is_shadow()).count(), doc.shapes.iter().filter(|s| s.fill.is_some() && !s.is_shadow()).count())
        };
        let (layers, others) = count(&EngineConfig::default());
        assert!(layers > 3 && others >= 2);
        let gone = Edit::Region { id: "shadow_1".into(), color: None };
        assert_eq!(count(&EngineConfig { edits: vec![gone], ..EngineConfig::default() }), (0, others));
        assert_eq!(count(&EngineConfig { strip_background: true, ..EngineConfig::default() }).0, layers);
    }
}
