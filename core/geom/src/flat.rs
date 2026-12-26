//! Segmentation for flat artwork (logos, typography, icons, flat illustration).
//!
//! Every pixel of such an image is either one solid ink or a blend of two inks caused by
//! anti-aliasing, blur or compression. The inks are measured first, on pixels whose whole
//! neighbourhood is constant; every other pixel is then explained as a mixture of inks that
//! are really present next to it. Nothing is denoised, upsampled or morphologically cleaned,
//! so thin frames and small print survive, and the exact mixture gives the edge position to
//! a small fraction of a pixel.
//!
//! Returns `None` when the image is not flat artwork; the general pipeline handles it then.

use crate::palette::{detect_background, pixel_rgba, Palette};
use crate::segment::LabelMap;
use ir::color::{oklab_distance, srgb_to_oklab, Oklab};
use ir::{EngineConfig, Point, RasterImage, Rgba8};

pub(crate) type C3 = [f32; 3];
const NONE: u16 = u16::MAX - 2;

pub(crate) fn d2(a: C3, b: C3) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Blends of strongly different inks are reproduced less exactly (ringing, chroma smear), so
/// that part of the misfit says nothing about a missing ink.
const RINGING: f32 = 0.10;

/// Share of `a` in `p` and the misfit beyond what compression explains.
fn soft_mix(p: C3, a: C3, b: C3) -> (f32, f32) {
    let (t, e) = mix(p, a, b);
    (t, (e - RINGING * d2(a, b).sqrt()).max(0.35 * e))
}

/// Share of `a` in `p` and the distance of `p` from the segment a..b.
pub(crate) fn mix(p: C3, a: C3, b: C3) -> (f32, f32) {
    let v = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let l = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l < 1.0 {
        return (1.0, d2(p, a).sqrt());
    }
    let t = (((p[0] - b[0]) * v[0] + (p[1] - b[1]) * v[1] + (p[2] - b[2]) * v[2]) / l).clamp(0.0, 1.0);
    let q = [b[0] + t * v[0], b[1] + t * v[1], b[2] + t * v[2]];
    (t, d2(p, q).sqrt())
}

/// Share of `a` in `p` and what the mixture leaves over. Where colour is smeared further than
/// brightness (JPEG stores it at half resolution), brightness sets the share and colour may lag.
fn leftover(p: C3, a: C3, b: C3, smeared: bool) -> (f32, C3) {
    let v: C3 = std::array::from_fn(|c| a[c] - b[c]);
    let q: C3 = std::array::from_fn(|c| p[c] - b[c]);
    let l = v[1] * v[1] + v[2] * v[2];
    if !smeared || v[0].abs() < 24.0 || v[0] * v[0] < 0.25 * l {
        let (t, _) = mix(p, a, b);
        return (t, std::array::from_fn(|c| q[c] - t * v[c]));
    }
    let t = (q[0] / v[0]).clamp(0.0, 1.0);
    let s = if l < 1.0 { t } else { ((q[1] * v[1] + q[2] * v[2]) / l).clamp(0.6 * t, (t + 0.25).min(1.0)) };
    (t, [q[0] - t * v[0], q[1] - s * v[1], q[2] - s * v[2]])
}

/// The largest change of colour from each pixel to its four neighbours.
fn variation(px: &[C3], w: usize, h: usize) -> Vec<f32> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                .into_iter()
                .flatten()
                .map(|j| d2(px[i], px[j]))
                .fold(0.0, f32::max)
                .sqrt()
        })
        .collect()
}

/// Penalty for reading a pixel as a mixture with share `t` of two inks `contrast` apart. Blur only
/// mixes inks where the colour is changing; a steady patch is an ink of its own.
fn too_steady(t: f32, contrast: f32, vary: f32) -> f32 {
    let expected = 0.3 * t.min(1.0 - t) * contrast;
    if vary < expected { 1.0 - vary / expected } else { 0.0 }
}

/// How badly the ink `c`, blurred into the fills around, reproduces these pixels, and how purely
/// `top` would show it. Compression errs in both directions, so a bias common to all pixels
/// counts against the ink even when each single deviation could be noise.
fn ink_fit(pixels: impl Iterator<Item = usize>, top: &[usize], c: C3, fills: &Near, base: &[(Near, f32)], vp: &[C3], vary: &[f32], cv: &[C3], smeared: bool) -> (f32, f32) {
    let fit = |i: usize| {
        // A pixel deep inside a letter may see only the letter itself: add the stroke's fills.
        let mut nr = base[i].0;
        (0..fills.n).for_each(|k| nr.add(fills.l[k], 9.0));
        let own: C3 = std::array::from_fn(|k| vp[i][k] - c[k]);
        let mut b = (d2(own, [0.0; 3]).sqrt(), 1.0f32, own);
        for k in 0..nr.n {
            let o = cv[nr.l[k] as usize];
            let (t, r) = leftover(vp[i], c, o, smeared);
            let e = d2(r, [0.0; 3]).sqrt();
            let contrast = d2(c, o).sqrt();
            let e = (e - RINGING * contrast).max(0.35 * e) + 14.0 * too_steady(t, contrast, vary[i]);
            if e < b.0 {
                b = (e, t, r);
            }
        }
        b
    };
    let (mut e, mut n, mut bias) = (0.0f32, 0.0f32, [0f32; 3]);
    for i in pixels {
        let f = fit(i);
        e += f.0.min(80.0);
        // Pixels that show little of the ink say little about it.
        (0..3).for_each(|k| bias[k] += f.2[k] * f.1);
        n += 1.0;
    }
    let pure = if top.is_empty() { 1.0 } else { top.iter().map(|&i| fit(i).1).sum::<f32>() / top.len() as f32 };
    let bias = d2(bias, [0.0; 3]).sqrt() / (n + 8.0);
    (e / n + 1.2 * bias + 40.0 * (0.5 - pure).max(0.0), pure)
}

/// Colour space for mixing: luma counts more than chroma, because JPEG stores chroma at half
/// resolution and smears it across edges. Linear, so mixtures stay straight segments.
/// `chroma` lowers the weight of colour further where it was measured to be smeared.
pub(crate) fn work(c: C3, chroma: f32) -> C3 {
    let y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    [1.6 * y, 0.62 * chroma * (c[2] - y), 0.72 * chroma * (c[0] - y)]
}

/// For telling inks apart. Oklab is very steep next to black: it puts #010001 as far from #000000
/// as two greys nobody would mix up. Screens show no difference there, so the floor is raised.
fn lab(c: C3) -> Oklab {
    srgb_to_oklab(rgb8(c.map(|v| v.hypot(6.0))))
}

fn rgb8(c: C3) -> Rgba8 {
    let q = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    Rgba8::rgb(q(c[0]), q(c[1]), q(c[2]))
}

/// Up to eight labels seen around a pixel with their distance.
#[derive(Clone, Copy)]
struct Near {
    n: usize,
    l: [u16; 8],
    d: [f32; 8],
}

impl Near {
    fn new() -> Self {
        Near { n: 0, l: [0; 8], d: [0.0; 8] }
    }
    fn add(&mut self, l: u16, d: f32) {
        for k in 0..self.n {
            if self.l[k] == l {
                self.d[k] = self.d[k].min(d);
                return;
            }
        }
        if self.n < 8 {
            self.l[self.n] = l;
            self.d[self.n] = d;
            self.n += 1;
        }
    }
}

fn near_labels(seed: &[u16], w: usize, h: usize, x: usize, y: usize, r: isize, out: &mut Near) {
    for dy in -r..=r {
        let yy = y as isize + dy;
        if yy < 0 || yy >= h as isize {
            continue;
        }
        for dx in -r..=r {
            let xx = x as isize + dx;
            if xx < 0 || xx >= w as isize {
                continue;
            }
            let l = seed[yy as usize * w + xx as usize];
            if l != NONE {
                out.add(l, ((dx * dx + dy * dy) as f32).sqrt());
            }
        }
    }
}

/// Best explanation of `p`: (label with the larger share, its share, error).
fn explain(p: C3, near: &Near, col: &[C3]) -> (u16, f32, f32, u16) {
    explain_at(p, near, col, f32::MAX)
}

/// `vary` is how much the colour changes at the pixel. Inside a blurred edge it must change; a
/// steady colour that merely looks like a mixture of two inks is an ink of its own.
fn explain_at(p: C3, near: &Near, col: &[C3], vary: f32) -> (u16, f32, f32, u16) {
    let mut best = (NONE, 0.0, f32::MAX, NONE);
    let mut best_s = f32::MAX;
    for i in 0..near.n {
        let e = d2(p, col[near.l[i] as usize]).sqrt();
        // Nearer inks and simpler explanations win ties.
        let s = e + 1.2 * near.d[i];
        if s < best_s {
            best_s = s;
            best = (near.l[i], 1.0, e, near.l[i]);
        }
        for j in i + 1..near.n {
            if vary < f32::MAX && near.d[i].max(near.d[j]) > 4.3 {
                continue;
            }
            let (t, e) = soft_mix(p, col[near.l[i] as usize], col[near.l[j] as usize]);
            let steady = 25.0 * too_steady(t, d2(col[near.l[i] as usize], col[near.l[j] as usize]).sqrt(), vary);
            let s = e + 1.2 * near.d[i].max(near.d[j]) + 1.5 + steady;
            if s < best_s {
                best_s = s;
                best = if t >= 0.5 {
                    (near.l[i], t, e, near.l[j])
                } else {
                    (near.l[j], 1.0 - t, e, near.l[i])
                };
            }
        }
    }
    best
}

/// Colour of a transparent picture's empty areas while it is measured, as far as possible from
/// its own colours and from the blends its edges make. `None` when parts are see-through on
/// purpose (glass, soft shadows): those are no mixture of an ink and nothing.
fn matte_for(img: &RasterImage) -> Option<C3> {
    if crate::glass::has_glass(img) {
        return None;
    }
    let mut bins: crate::HashMap<u32, u32> = Default::default();
    for p in img.rgba.chunks_exact(4).filter(|p| p[3] >= 250) {
        *bins.entry(((p[0] as u32 >> 4) << 8) | ((p[1] as u32 >> 4) << 4) | (p[2] as u32 >> 4)).or_default() += 1;
    }
    let mut bins: Vec<(u32, u32)> = bins.into_iter().collect();
    bins.sort_by_key(|b| (std::cmp::Reverse(b.1), b.0));
    let inks: Vec<C3> = bins
        .iter()
        .take(32)
        .map(|&(k, _)| work([(k >> 8 & 15) as f32 * 17.0, (k >> 4 & 15) as f32 * 17.0, (k & 15) as f32 * 17.0], 1.0))
        .collect();
    // Without a single solid pixel any colour could be the one that is drawn.
    if inks.is_empty() {
        return None;
    }
    let steps = [0.0f32, 128.0, 255.0];
    let candidates = (0..27).map(|k| [steps[k / 9], steps[k / 3 % 3], steps[k % 3]]);
    let room = |c: C3| {
        let m = work(c, 1.0);
        let apart = inks.iter().map(|&a| d2(a, m).sqrt()).fold(f32::MAX, f32::min);
        // An ink halfway between another ink and the matte would look like that ink's edge.
        let mut clear = f32::MAX;
        for (i, &a) in inks.iter().enumerate() {
            for (j, &b) in inks.iter().enumerate() {
                if i != j && d2(a, b) > 24.0 * 24.0 {
                    clear = clear.min(mix(b, a, m).1);
                }
            }
        }
        apart.min(3.0 * clear + 40.0)
    };
    candidates.map(|c| (room(c), c)).max_by(|a, b| a.0.total_cmp(&b.0)).map(|c| c.1)
}

/// Compression surrounds edges with patches slightly off the true ink ("almost white" on white).
/// They pass for inks of their own, although they run into the real one without any edge. Such an
/// echo joins the ink it leans on. A gradient is different: its steps run into two neighbours.
/// Blacks a few levels apart are held to less: Oklab sees them far apart, eyes do not.
fn merge_echoes(seed: &mut [u16], col: &[C3], labs: &[Oklab], core: &[bool], w: usize, h: usize) {
    let n = labs.len();
    let black = |a: C3, b: C3| (0..3).all(|c| a[c].max(b[c]) <= 24.0 && (a[c] - b[c]).abs() <= 10.0);
    for _ in 0..n {
        let mut area = vec![0usize; n];
        let mut contact = vec![0usize; n * n];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if seed[i] == NONE {
                    continue;
                }
                area[seed[i] as usize] += 1;
                for j in [(x + 1 < w).then(|| i + 1), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                    if core[i] && core[j] && seed[j] != NONE && seed[j] != seed[i] {
                        contact[seed[i] as usize * n + seed[j] as usize] += 1;
                        contact[seed[j] as usize * n + seed[i] as usize] += 1;
                    }
                }
            }
        }
        // Smallest first, so patches of patches end up in the real ink as well.
        let echo = (0..n)
            .filter(|&k| area[k] > 0)
            .filter_map(|k| {
                let row = &contact[k * n..(k + 1) * n];
                let all: usize = row.iter().sum();
                let into = (0..n).max_by_key(|&j| (row[j], std::cmp::Reverse(j)))?;
                // An echo is a narrow fringe. A panel with a body of its own is meant to be there.
                let fringe = row[into] * 8 > area[k] && area[into] > area[k];
                let close = row[into] * 10 >= all * 9 && oklab_distance(labs[k], labs[into]) < 0.08;
                (fringe && (close || black(col[k], col[into]))).then_some((k, into))
            })
            .min_by_key(|&(k, _)| (area[k], k));
        let Some((k, into)) = echo else { return };
        seed.iter_mut().filter(|s| **s == k as u16).for_each(|s| *s = into as u16);
    }
}

/// Finds the inks and the exact layout of flat artwork. Transparent areas are filled with a
/// colour of their own first, which turns soft cut-out edges into ordinary edges between inks.
pub fn segment_flat(img: &RasterImage, cfg: &EngineConfig) -> Option<(Palette, LabelMap)> {
    if img.rgba.iter().skip(3).step_by(4).all(|&a| a >= 250) {
        return segment_painted(img, cfg);
    }
    if img.width < 16 || img.height < 16 {
        return None;
    }
    let matte = matte_for(img)?;
    let mut filled = img.clone();
    for p in filled.rgba.chunks_exact_mut(4) {
        let a = p[3] as f32 / 255.0;
        for c in 0..3 {
            p[c] = (p[c] as f32 * a + matte[c] * (1.0 - a)).round() as u8;
        }
        p[3] = 255;
    }
    let (mut palette, map) = segment_painted(&filled, cfg)?;
    let l = srgb_to_oklab(rgb8(matte));
    let k = nearest(l, &palette.oklab);
    palette.clear_idx = (oklab_distance(l, palette.oklab[k]) < 0.03).then_some(k);
    palette.background_idx = None;
    palette.has_transparency = true;
    Some((palette, map))
}

/// Whether the drawing may have gradients at all.
pub(crate) fn may_shade(cfg: &EngineConfig) -> bool {
    matches!(cfg.profile.as_str(), "auto" | "logo" | "poster") && cfg.max_colors.is_none()
}

/// Paints over the gradients, if there are any, and reads the rest as plain inks.
fn segment_painted(img: &RasterImage, cfg: &EngineConfig) -> Option<(Palette, LabelMap)> {
    let Some(painted) = may_shade(cfg).then(|| crate::gradient::flatten(img)).flatten() else {
        return segment_opaque(img, cfg, 0, None);
    };
    // Noise makes plain areas look like gentle gradients. If plain inks explain the picture and
    // do not run into each other, it has none.
    // Only the places where the gradients would be count.
    let there: Vec<bool> = img.rgba.chunks_exact(4).zip(painted.image.rgba.chunks_exact(4)).map(|p| p.0 != p.1).collect();
    let plain = if painted.doubtful {
        segment_opaque(img, cfg, 0, None)
    } else {
        painted.restless.then(|| segment_opaque(img, cfg, 0, Some((&there, if painted.noisy { FADES } else { FADES_CLEAN })))).flatten()
    };
    plain.or_else(|| read_painted(img, painted, cfg)).or_else(|| segment_opaque(img, cfg, 0, None))
}

fn read_painted(img: &RasterImage, painted: crate::gradient::Flattened, cfg: &EngineConfig) -> Option<(Palette, LabelMap)> {
    debug_assert_eq!(img.rgba.len(), painted.image.rgba.len());
    if std::env::var("VZ_DEBUG").is_ok() {
        painted.fields.iter().for_each(|f| eprintln!("gradient {:?} for {:?}", rgb8(f.0).to_hex_rgb(), f.1));
    }
    let (mut palette, map) = segment_opaque(&painted.image, cfg, painted.fields.len(), None)?;
    let scale = map.fine.as_ref().map_or(1, |f| f.scale) as f64;
    give_back(&mut palette, &map, img, &painted, scale, cfg);
    Some((palette, map))
}

/// Small spots where a stand-in was mixed with something else look like neither. They get the ink
/// that comes closest to what is really there; next to a gradient, the gradient.
pub(crate) fn correct_spots(map: &mut LabelMap, palette: &Palette, img: &RasterImage, painted: &crate::gradient::Flattened) {
    let w = map.width;
    if map.labels.len() * 4 != img.rgba.len() {
        return;
    }
    let field = |ink: u16| {
        let l = palette.oklab.get(ink as usize)?;
        painted.fields.iter().find(|f| oklab_distance(srgb_to_oklab(rgb8(f.0)), *l) < 0.03)
    };
    let real = |cells: &[usize]| -> C3 { std::array::from_fn(|c| cells.iter().map(|&i| img.rgba[i * 4 + c] as f32).sum::<f32>() / cells.len() as f32) };
    let off = |ink: u16, own: C3, at: usize| {
        let shown = match field(ink) {
            Some((_, g)) => g.rgb_at(g.position(Point::new((at % w) as f64, (at / w) as f64))).map(|v| v as f32),
            None => palette.colors.get(ink as usize).map_or([f32::MAX; 3], |c| [c.r as f32, c.g as f32, c.b as f32]),
        };
        oklab_distance(lab(shown), lab(own))
    };
    crate::refine::recolour_islands(&mut map.labels, w, 400.0, |cells, own, around| {
        // An empty area is no misread ink.
        if own as usize >= palette.colors.len() {
            return None;
        }
        let around: Vec<(u16, usize)> = around.iter().copied().filter(|a| (a.0 as usize) < palette.colors.len()).collect();
        let (real, at) = (real(cells), cells[cells.len() / 2]);
        if around.is_empty() || off(own, real, at) < 0.09 {
            return None;
        }
        let near = around.iter().map(|a| a.0).min_by(|&a, &b| off(a, real, at).total_cmp(&off(b, real, at)))?;
        let any = (0..palette.colors.len() as u16).filter(|&k| field(k).is_none()).min_by(|&a, &b| off(a, real, at).total_cmp(&off(b, real, at)));
        Some(any.filter(|&k| off(k, real, at) + 0.04 < off(near, real, at)).unwrap_or(near))
    });
}

/// Puts the gradients in the place of their stand-in inks. `scale`: cells of the map per pixel.
pub(crate) fn give_back(palette: &mut Palette, map: &LabelMap, img: &RasterImage, painted: &crate::gradient::Flattened, scale: f64, cfg: &EngineConfig) {
    for &(c, ref g) in &painted.fields {
        let mut g = g.clone();
        let l = srgb_to_oklab(rgb8(c));
        let k = nearest(l, &palette.oklab);
        if oklab_distance(l, palette.oklab[k]) < 0.03 {
            g.scale(scale);
            palette.gradients.push((k, g));
        }
    }
    recolour(palette, map, img, &painted.image);
    // The page can only be filled with one colour; a gradient behind everything is a shape.
    if !cfg.strip_background && palette.gradients.iter().any(|g| Some(g.0) == palette.background_idx) {
        palette.background_idx = None;
    }
}

/// Inks found only where gradients were painted over are mixtures with a stand-in. Their shapes
/// get the colour that is really there.
fn recolour(palette: &mut Palette, map: &LabelMap, img: &RasterImage, painted: &RasterImage) {
    let (w, h) = (img.width as usize, img.height as usize);
    let s = map.width / w.max(1);
    if s == 0 || map.labels.len() != w * s * h * s {
        return;
    }
    // One look per pixel, at its middle.
    let labels = (0..w * h).map(|i| map.labels[(i / w * s + s / 2) * map.width + i % w * s + s / 2]);
    // Pixels, those painted over, and the sum of their real colours.
    let mut seen = vec![(0usize, 0usize, [0u64; 3]); palette.colors.len()];
    for ((l, a), b) in labels.zip(img.rgba.chunks_exact(4)).zip(painted.rgba.chunks_exact(4)) {
        let Some(s) = seen.get_mut(l as usize) else { continue };
        s.0 += 1;
        if a != b {
            s.1 += 1;
            (0..3).for_each(|c| s.2[c] += a[c] as u64);
        }
    }
    for (k, (all, over, sum)) in seen.into_iter().enumerate() {
        if over * 2 > all && palette.clear_idx != Some(k) && palette.gradients.iter().all(|g| g.0 != k) {
            let c = sum.map(|v| (v as f64 / over as f64).round() as u8);
            palette.colors[k] = Rgba8::rgb(c[0], c[1], c[2]);
            palette.oklab[k] = srgb_to_oklab(palette.colors[k]);
        }
    }
}

/// The ink a small island really has, if compression made it look like another one. Colour is kept
/// at half the resolution: beside a bright fill, dark blue turns brown, and that looks like black
/// mixed with the fill. Brightness is kept, and tells them apart. `seen` is the brightness of the
/// island's pixels, `around` the inks it touches with the length of the border, `bright` the
/// brightness of every ink.
fn misread(mut seen: Vec<f32>, own: u16, around: &[(u16, usize)], bright: &[f32]) -> Option<u16> {
    seen.sort_by(f32::total_cmp);
    let a = bright[own as usize];
    let border: usize = around.iter().map(|n| n.1).sum();
    let mut near: Vec<(usize, u16, f32)> = around.iter().filter(|n| n.1 * 6 > border).map(|n| (n.1, n.0, bright[n.0 as usize])).collect();
    near.sort_by_key(|n| std::cmp::Reverse(n.0));
    // The pixels closest to the island's own ink, but for a few stray ones.
    let stray = seen.len() * 3 / 20;
    near.iter()
        .find(|&&(_, _, b)| {
            // Only an ink between the island's and that of the fill looks like a mixture of both.
            let between = near.iter().any(|f| (a - b) * (f.2 - b) < 0.0);
            let best = if a < b { seen.get(stray) } else { seen.len().checked_sub(stray + 1).map(|k| &seen[k]) };
            between && (a - b).abs() > 25.0 && best.is_some_and(|y| (y - b) / (a - b) < 0.35)
        })
        .map(|n| n.1)
}

/// Share of its own ink that the clearest pixel of a small spot must have.
const SHOWS: f32 = 0.6;
const SHARED: f32 = 0.33;

/// Share of calm neighbours that belong to different inks without an edge in between. So many are
/// just patches.
const SLIDE: f64 = 0.008;
/// What [`fading`] gives for gradients: 4 and more. Plain areas stay below 2.5.
const FADES: f64 = 3.0;
/// Without noise, plain areas give next to nothing, and a very gentle gradient has but two bands.
const FADES_CLEAN: f64 = 0.5;

/// `painted`: number of gradients that were painted over, which leaves traces along their borders.
fn segment_opaque(img: &RasterImage, cfg: &EngineConfig, painted: usize, still: Option<(&[bool], f64)>) -> Option<(Palette, LabelMap)> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w < 16 || h < 16 || !matches!(cfg.profile.as_str(), "auto" | "logo" | "poster") {
        return None;
    }
    let debug = std::env::var("VZ_DEBUG").is_ok();
    let source = img;
    let smooth = smooth_grain(img);
    let img = &smooth;
    let px: Vec<C3> = img.rgba.chunks_exact(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let total = w * h;

    // 1. Local colour range (3x3).
    let mut range = vec![0u8; total];
    let row = |y: usize| {
        let mut out = vec![0u8; w];
        for (x, o) in out.iter_mut().enumerate() {
            let (mut lo, mut hi) = ([255u8; 3], [0u8; 3]);
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let i = (yy * w + xx) * 4;
                    for c in 0..3 {
                        lo[c] = lo[c].min(img.rgba[i + c]);
                        hi[c] = hi[c].max(img.rgba[i + c]);
                    }
                }
            }
            *o = (0..3).map(|c| hi[c] - lo[c]).max().unwrap();
        }
        out
    };
    for (y, r) in crate::relations::parallel(h, row).into_iter().enumerate() {
        range[y * w..(y + 1) * w].copy_from_slice(&r);
    }
    let mut hist = [0usize; 256];
    range.iter().filter(|&&r| r < 40).for_each(|&r| hist[r as usize] += 1);
    let calm: usize = hist.iter().sum();
    // Edges take up a larger share of a small picture: half the size, twice the share. The limits
    // below are meant for pictures of about 400x400 pixels and up.
    let small = (400.0 / (total as f64).sqrt()).clamp(1.0, 4.0);
    if (calm as f64) < 0.5 / small.sqrt() * total as f64 {
        return None;
    }
    let mut acc = 0;
    let med = hist.iter().position(|&c| {
        acc += c;
        acc * 2 >= calm
    })? as f32;
    let t_core = (2.0 * med + 6.0).clamp(8.0, 28.0);
    let core: Vec<bool> = range.iter().map(|&r| r as f32 <= t_core).collect();
    let n_core = core.iter().filter(|&&c| c).count();
    if (n_core as f64) < 0.55 / small.sqrt() * total as f64 {
        return None;
    }

    // 2. Inks: clusters of the calm pixels.
    let mut bins: crate::HashMap<u32, (f64, f64, f64, u32)> = Default::default();
    for (i, p) in px.iter().enumerate() {
        if core[i] {
            let k = ((p[0] as u32 >> 2) << 12) | ((p[1] as u32 >> 2) << 6) | (p[2] as u32 >> 2);
            let b = bins.entry(k).or_default();
            b.0 += p[0] as f64;
            b.1 += p[1] as f64;
            b.2 += p[2] as f64;
            b.3 += 1;
        }
    }
    let mut bins: Vec<(C3, u32, Oklab)> = bins
        .into_values()
        .map(|b| {
            let n = b.3 as f64;
            let c = [(b.0 / n) as f32, (b.1 / n) as f32, (b.2 / n) as f32];
            (c, b.3, lab(c))
        })
        .collect();
    bins.sort_by(|a, b| b.1.cmp(&a.1).then(a.0[0].total_cmp(&b.0[0])).then(a.0[1].total_cmp(&b.0[1])).then(a.0[2].total_cmp(&b.0[2])));
    if bins.len() > 6000 {
        return None;
    }
    let radius = (0.012 + 0.0011 * t_core).clamp(0.02, 0.042);
    // The white rim of a sticker on nearly white paper: two inks that both cover a good part of a
    // picture without noise are two on purpose.
    let (broad, fine) = if cfg.crisp { ((total / 100) as u32, 0.011) } else { (u32::MAX, radius) };
    let mut centers: Vec<Oklab> = Vec::new();
    // In a crisp picture even thin lines and corners are calm, each a little different.
    let least = if cfg.crisp { (total / 80_000).max(6) } else { 1 } as u32;
    for b in bins.iter().filter(|b| b.1 >= least) {
        if centers.iter().all(|&c| oklab_distance(c, b.2) >= if b.1 >= broad { fine } else { radius }) {
            centers.push(b.2);
            if centers.len() > 160 {
                return None;
            }
        }
    }
    let mut cols: Vec<C3> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    for _ in 0..4 {
        let mut s = vec![[0f64; 4]; centers.len()];
        for b in &bins {
            let k = nearest(b.2, &centers);
            for c in 0..3 {
                s[k][c] += b.0[c] as f64 * b.1 as f64;
            }
            s[k][3] += b.1 as f64;
        }
        s.retain(|v| v[3] > 0.0);
        cols = s.iter().map(|v| [(v[0] / v[3]) as f32, (v[1] / v[3]) as f32, (v[2] / v[3]) as f32]).collect();
        counts = s.iter().map(|v| v[3] as u32).collect();
        centers = cols.iter().map(|&c| lab(c)).collect();
    }
    // Merge what drifted together, drop crumbs and plateaus that are only a blend.
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]));
    let mut keep: Vec<usize> = Vec::new();
    let min_support = if cfg.crisp { (total / 12_000).max(30) } else { (total / 60_000).max(9) } as u32;
    for &k in &order {
        if counts[k] < min_support || keep.iter().any(|&q| oklab_distance(centers[q], centers[k]) < if counts[k] >= broad { fine } else { radius }) {
            continue;
        }
        keep.push(k);
    }
    let mut col: Vec<C3> = keep.iter().map(|&k| cols[k]).collect();
    let weight: Vec<u32> = keep.iter().map(|&k| counts[k]).collect();
    if let Some(m) = cfg.max_colors {
        col.truncate(m.max(2));
    }
    if col.is_empty() || col.len() > 64 {
        return None;
    }
    let mut labs: Vec<Oklab> = col.iter().map(|&c| lab(c)).collect();

    // 3. Seeds: calm pixels that match an ink.
    let mut seed = vec![NONE; total];
    let assign = |seed: &mut [u16], labs: &[Oklab]| {
        let rows = crate::relations::parallel(h, |y| {
            (0..w)
                .map(|x| {
                    let i = y * w + x;
                    if !core[i] {
                        return NONE;
                    }
                    let l = lab(px[i]);
                    let k = nearest(l, labs);
                    if oklab_distance(l, labs[k]) < 1.7 * radius { k as u16 } else { NONE }
                })
                .collect::<Vec<u16>>()
        });
        for (y, r) in rows.into_iter().enumerate() {
            seed[y * w..(y + 1) * w].copy_from_slice(&r);
        }
    };
    assign(&mut seed, &labs);
    // A real ink has bodies at least five pixels thick somewhere; plateaus inside a blurred
    // edge do not.
    let mut thick = vec![0u32; col.len()];
    let mut all = vec![0u32; col.len()];
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let l = seed[i];
            if l != NONE {
                all[l as usize] += 1;
                if seed[i - 1] == l && seed[i + 1] == l && seed[i - w] == l && seed[i + w] == l {
                    thick[l as usize] += 1;
                }
            }
        }
    }
    let fake: Vec<bool> = (0..col.len())
        .map(|k| {
            let blend = (0..col.len()).any(|a| {
                (a + 1..col.len()).any(|b| {
                    a != k && b != k && weight[a] > 3 * weight[k] && weight[b] > weight[k] && {
                        let (t, e) = mix(col[k], col[a], col[b]);
                        (0.08..0.92).contains(&t) && e < 14.0
                    }
                })
            });
            blend && thick[k] * 12 < all[k]
        })
        .collect();
    if fake.iter().any(|&f| f) {
        let mut k = 0;
        col.retain(|_| {
            k += 1;
            !fake[k - 1]
        });
        labs = col.iter().map(|&c| lab(c)).collect();
        assign(&mut seed, &labs);
    }

    // Clean artwork is perfectly even; compression leaves a faint ripple.
    let compressed = hist[1..=8].iter().sum::<usize>() * 20 > calm;
    if compressed {
        merge_echoes(&mut seed, &col, &labs, &core, w, h);
        let known = col.len();
        for (area, c) in rippled_areas(&px, &seed, &range, t_core, w, h) {
            let near = |k: &usize| d2(work(col[*k], 1.0), work(c, 1.0)) < 40.0 * 40.0;
            // Next to an ink that is known already, it is only that ink's ripple.
            if (0..known).any(|k| near(&k)) {
                continue;
            }
            let k = (known..col.len()).find(near).unwrap_or(col.len());
            if k == col.len() {
                if k >= 48 {
                    break;
                }
                col.push(c);
                labs.push(lab(c));
            }
            area.iter().for_each(|&i| seed[i] = k as u16);
        }
    }

    // Gradients: calm neighbours that belong to different inks without an edge in between.
    let mut slides = 0usize;
    let mut seeds = 0usize;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = y * w + x;
            if core[i] {
                seeds += 1;
                for j in [i + 1, i + w] {
                    if core[j] && (seed[i] != seed[j]) {
                        slides += 1;
                    }
                }
            }
        }
    }
    let slide = slides as f64 / seeds.max(1) as f64;
    let moves = still.is_some_and(|(part, most)| fading(&core, &seed, part, w, h) > most);

    let raw_px: Vec<C3> = source.rgba.chunks_exact(4).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
    let (blur, colour_blur) = measure_blur(&raw_px, &seed, &col, w, h, compressed);
    let chroma = if colour_blur > blur + 0.2 { 0.4 } else { 1.0 };
    if debug {
        eprintln!("blur={blur:.2} colour blur={colour_blur:.2}");
    }
    let work = |c: C3| work(c, chroma);
    let wp: Vec<C3> = px.iter().map(|&c| work(c)).collect();
    // Smeared colour says little about where an edge is, but it still tells inks apart.
    let vivid = |c: C3| self::work(c, 1.0);
    let vp: Vec<C3> = px.iter().map(|&c| vivid(c)).collect();
    let smeared = chroma < 1.0;
    let vary = variation(&vp, w, h);

    // 4. Pixels that the inks around them cannot explain contain an ink of their own: strokes
    // too thin to have a calm core (frames, small print, outlines).
    let tol = 14.0 + 0.9 * t_core;
    let mut cw: Vec<C3> = col.iter().map(|&c| work(c)).collect();
    let mut cv: Vec<C3> = col.iter().map(|&c| vivid(c)).collect();
    let base: Vec<(Near, f32)> = crate::relations::parallel(h, |y| {
        (0..w)
            .map(|x| {
                let i = y * w + x;
                let mut nr = Near::new();
                if seed[i] != NONE {
                    return (nr, 0.0);
                }
                // Close print leaves no calm fill right next to a letter: look further out.
                for r in [3, 5, 8, 12] {
                    near_labels(&seed, w, h, x, y, r, &mut nr);
                    if nr.n > 0 {
                        break;
                    }
                }
                let e = explain(wp[i], &nr, &cw).2;
                (nr, e)
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    let touching = region_contacts(&seed, w, h);
    let mut err: Vec<f32> = base.iter().map(|b| b.1).collect();
    let mut ink = vec![NONE; total];
    let mut sure = vec![false; total];
    let mut unexplained0 = 0usize;
    let strong_tol = tol;
    // The last round looks for faint strokes: a weaker residue is enough where a single ink
    // surrounds the pixel, since no edge can cause it there.
    let faint_tol = 5.0 + 0.45 * t_core;
    for round in 0..4 {
        let faint = round == 3;
        let tol = if faint { faint_tol } else { strong_tol };
        let mut seen = vec![false; total];
        let mut found = false;
        // The faint round completes strokes whose strongest pixels are already known.
        let open = |j: usize, err: &[f32], ink: &[u16]| {
            if faint { base[j].1 > tol } else { err[j] > tol && ink[j] == NONE }
        };
        for s in 0..total {
            if seen[s] || !open(s, &err, &ink) {
                continue;
            }
            let mut comp = vec![s];
            seen[s] = true;
            let mut q = 0;
            while q < comp.len() {
                let i = comp[q];
                q += 1;
                let (x, y) = (i % w, i / w);
                for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let j = yy * w + xx;
                        if !seen[j] && open(j, &err, &ink) {
                            seen[j] = true;
                            comp.push(j);
                        }
                    }
                }
            }
            if round == 0 {
                unexplained0 += comp.len();
            }
            if comp.len() < 3 {
                continue;
            }
            let lone = comp.iter().filter(|&&i| base[i].0.n == 1).count() * 10 >= comp.len() * 7;
            let mut known: Vec<(u16, usize)> = Vec::new();
            if faint {
                if comp.len() < 40 || !lone {
                    continue;
                }
                for &i in comp.iter().filter(|&&i| ink[i] != NONE) {
                    match known.iter_mut().find(|k| k.0 == ink[i]) {
                        Some(k) => k.1 += 1,
                        None => known.push((ink[i], 1)),
                    }
                }
                if known.iter().map(|k| k.1).sum::<usize>() == comp.len() {
                    continue;
                }
            }
            // The strongest pixels show the ink most purely.
            let mut strong = comp.clone();
            strong.sort_by(|&a, &b| base[b].1.total_cmp(&base[a].1));
            // Where a stroke crosses one that is already known, its pixels show both inks.
            let crossed = |i: usize| {
                let (x, y) = (i % w, i / w);
                (y.saturating_sub(1)..=(y + 1).min(h - 1)).any(|yy| (x.saturating_sub(1)..=(x + 1).min(w - 1)).any(|xx| ink[yy * w + xx] != NONE))
            };
            if round > 0 && !faint && !compressed {
                let alone: Vec<usize> = strong.iter().copied().filter(|&i| !crossed(i)).collect();
                if alone.len() >= 6 {
                    strong = alone;
                }
            }
            let top = &strong[..(strong.len() / 5).clamp(1, 40)];
            let mut peak = [0f32; 3];
            for &i in top {
                for c in 0..3 {
                    peak[c] += px[i][c] / top.len() as f32;
                }
            }
            if faint && known.is_empty() && top.iter().map(|&i| base[i].1).sum::<f32>() < 2.2 * tol * top.len() as f32 {
                continue;
            }
            let stride = (comp.len() / 160).max(1);
            // Inks already used nearby are the likeliest candidates.
            let (cx, cy) = ((comp[0] % w) as isize, (comp[0] / w) as isize);
            let mut local = vec![false; col.len()];
            let r = 70isize;
            for yy in ((cy - r).max(0)..(cy + r).min(h as isize)).step_by(3) {
                for xx in ((cx - r).max(0)..(cx + r).min(w as isize)).step_by(3) {
                    let l = seed[yy as usize * w + xx as usize];
                    if l != NONE {
                        local[l as usize] = true;
                    }
                }
            }
            // Best of all: a fill that goes on behind a thin stroke, or an ink that already touches one of the fills around this stroke.
            let mut kin = 0u64;
            let mut behind = Near::new();
            for &i in comp.iter().step_by(stride) {
                let (x, y) = (i % w, i / w);
                near_labels(&seed, w, h, x, y, 7, &mut behind);
                for (dx, dy) in [(4isize, 0isize), (-4, 0), (0, 4), (0, -4), (3, 3), (-3, 3), (3, -3), (-3, -3)] {
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    if xx >= 0 && yy >= 0 && xx < w as isize && yy < h as isize {
                        kin |= touching[yy as usize * w + xx as usize];
                    }
                }
            }
            // Mean misfit of an ink, and how purely the strongest pixels would show it.
            let mut fills = Near::new();
            for &i in comp.iter().step_by(stride) {
                (0..base[i].0.n).for_each(|k| fills.add(base[i].0.l[k], 0.0));
            }
            let score = |c: C3| ink_fit(comp.iter().copied().step_by(stride), top, c, &fills, &base, &vp, &vary, &cv, smeared);
            let is_kin = |k: usize| k < 64 && kin >> k & 1 == 1;
            let scores: Vec<(f32, f32)> = cv.iter().map(|&c| score(c)).collect();
            let mut best = (f32::MAX, NONE);
            for (k, s) in scores.iter().enumerate() {
                let s = s.0 + if behind.l[..behind.n].contains(&(k as u16)) { -2.0 } else if is_kin(k) { 0.0 } else if local[k] { 4.0 } else { 8.0 };
                if s < best.0 {
                    best = (s, k as u16);
                }
            }
            // Blur dilutes thin strokes. When the winner is only a diluted version of an ink
            // that the surrounding fill already carries, take the real ink.
            let mut around = 0u64;
            for &i in comp.iter().step_by(stride) {
                for k in 0..base[i].0.n {
                    around |= 1u64.checked_shl(base[i].0.l[k] as u32).unwrap_or(0);
                }
            }
            let diluted = |c: C3, k: usize| {
                (0..cv.len().min(64)).any(|n| {
                    around >> n & 1 == 1 && n != k && {
                        let (t, e) = mix(c, cv[k], cv[n]);
                        (0.2..0.97).contains(&t) && e < 8.0 + 0.14 * d2(cv[k], cv[n]).sqrt()
                    }
                })
            };
            let purest = |c: C3, not: usize| {
                (0..cv.len())
                    .filter(|&k| k != not && is_kin(k) && scores[k].0 < tol && diluted(c, k))
                    .min_by(|&a, &b| scores[a].0.total_cmp(&scores[b].0))
            };
            if let Some(k) = purest(cv[best.1 as usize], best.1 as usize) {
                best = (scores[k].0, k as u16);
            }
            let true_ink = if lone && comp.len() >= 40 {
                let fill = base[comp[0]].0.l[0];
                stroke_ink(&comp, &seed, &raw_px, fill, peak, &col, w, h, blur)
            } else {
                None
            };
            // A new ink needs a real misfit (compression noise and corners where three inks
            // meet also leave a small residue), or a long stroke that never comes close to an
            // ink unrelated to its surroundings.
            let w_peak = vivid(peak);
            let own = score(w_peak).0 + 7.0;
            let misfit = comp.len() >= 6 && best.0 > 0.9 * strong_tol && own < 0.7 * best.0;
            let foreign = lone && comp.len() >= 60 && !is_kin(best.1 as usize) && scores[best.1 as usize].1 < 0.85;
            if (misfit || foreign) && col.len() < 64 && purest(w_peak, usize::MAX).is_none() {
                let l = lab(peak);
                let k = nearest(l, &labs);
                if oklab_distance(l, labs[k]) < radius {
                    best = (own, k as u16);
                } else {
                    col.push(peak);
                    cw.push(work(peak));
                    cv.push(w_peak);
                    labs.push(l);
                    best = (own, col.len() as u16 - 1);
                }
            }
            if let Some(c) = true_ink {
                let wc = vivid(c);
                let (k, d) = (0..cv.len()).map(|k| (k, d2(cv[k], wc).sqrt())).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                let amplitude = d2(wc, cv[base[comp[0]].0.l[0] as usize]).sqrt();
                if d < 6.0 + 0.16 * amplitude {
                    best.1 = k as u16;
                } else if col.len() < 64 {
                    col.push(c);
                    cw.push(work(c));
                    cv.push(wc);
                    labs.push(lab(c));
                    best.1 = col.len() as u16 - 1;
                }
            }
            if let Some(k) = known.iter().max_by_key(|k| k.1) {
                best.1 = k.0;
            }
            let c = cw[best.1 as usize];
            let vc = cv[best.1 as usize];
            for &i in &comp {
                if ink[i] != NONE {
                    continue;
                }
                let nr = &base[i].0;
                let mut e = d2(wp[i], c).sqrt();
                // Touching strokes of other inks must not be swallowed: the full colour has to
                // match closely too. What does not is looked at again in the next round.
                let mut same = d2(vp[i], vc).sqrt() < 14.0;
                for k in 0..nr.n {
                    let o = nr.l[k] as usize;
                    e = e.min(soft_mix(wp[i], c, cw[o]).1);
                    let (_, r) = leftover(vp[i], vc, cv[o], smeared);
                    same |= d2(r, [0.0; 3]).sqrt() < 9.0 + 0.02 * d2(vc, cv[o]).sqrt();
                }
                if !same && round < 2 {
                    continue;
                }
                if e <= strong_tol * 1.3 {
                    sure[i] = true_ink.is_some();
                    ink[i] = best.1;
                    err[i] = e;
                    found = true;
                } else {
                    err[i] = e;
                }
            }
        }
        if !found && round < 2 {
            continue;
        }
    }
    let left = err.iter().filter(|&&e| e > strong_tol * 1.3).count();
    let left_share = left as f64 / total as f64;
    let thin_share = unexplained0 as f64 / total as f64;
    // Isolated plateaus of low-contrast steps are fine; pictures full of them are paintings.
    // Print is mostly thin strokes on perfectly even paper; shaded drawings have outlines too,
    // but their fills drift.
    // Compression ruffles every edge of a small logo. As long as few inks explain the rest, it
    // is still one.
    let ruffled = if compressed && col.len() <= if painted > 0 { 17 + painted } else { 8 } { 3.0 } else { 1.0 };
    let thin_limit = small * ruffled * if slide < 0.001 { 0.16 } else { 0.06 };
    let flat = !moves && slide < SLIDE * ruffled.min(2.5) && left_share < 0.006 * small * ruffled && thin_share < thin_limit && col.len() <= 48 + painted;
    if debug {
        eprintln!(
            "flat={flat} core={:.3} t_core={t_core:.1} inks={} slide={slide:.4} thin={thin_share:.4} left={left_share:.4}",
            n_core as f64 / total as f64,
            col.len()
        );
    }
    if !flat {
        return None;
    }

    let mut support = vec![0usize; col.len()];
    seed.iter().filter(|&&s| s != NONE).for_each(|&s| support[s as usize] += 1);
    let fake = diluted_inks(&ink, &sure, &support, &base, &cv, smeared);
    if debug {
        for (k, c) in col.iter().enumerate() {
            let c = rgb8(*c);
            eprintln!("ink {k} #{:02x}{:02x}{:02x} calm={} {}", c.r, c.g, c.b, support[k], if fake[k] { "diluted" } else { "" });
        }
    }
    unify_strokes(&mut ink, &seed, &sure, &support, &fake, &touching, &base, &vp, &vary, &cv, w, h, strong_tol, smeared);

    let sigma = (blur * blur + 1.0 / 12.0).sqrt() as f32;
    let vary_w = variation(&wp, w, h);
    // 5. First guess of the layout: strokes get their ink at full width.
    let rows = crate::relations::parallel(h, |y| {
        (0..w)
            .map(|x| {
                let i = y * w + x;
                if seed[i] != NONE {
                    return seed[i];
                }
                if ink[i] != NONE {
                    return ink[i];
                }
                let mut nr = base[i].0;
                near_labels(&ink, w, h, x, y, 2, &mut nr);
                if nr.n == 0 {
                    return nearest(lab(px[i]), &labs) as u16;
                }
                // The fill may continue on the far side of a thin stroke.
                near_labels(&seed, w, h, x, y, 7, &mut nr);
                explain_at(wp[i], &nr, &cw, vary_w[i]).0
            })
            .collect::<Vec<_>>()
    });
    let mut labels: Vec<u16> = rows.into_iter().flatten().collect();

    dissolve_fringes(&mut labels, &seed, &wp, &cw, &cv, w, h, sigma, if compressed { 0.16 } else { 0.05 });

    if compressed && painted == 0 {
        if let Some(c) = rescue_tints(&mut labels, &raw_px, &col, w, h) {
            for c in c {
                col.push(c);
                cw.push(work(c));
                cv.push(vivid(c));
                labs.push(lab(c));
            }
        }
    }

    // The same speck is as many pixels more as the picture is larger.
    let size = (w.max(h) as f64 / 800.0).clamp(1.0, 3.0).powi(2);
    let luma = |c: C3| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let bright: Vec<f32> = col.iter().map(|&c| luma(c)).collect();
    if compressed {
        crate::refine::recolour_islands(&mut labels, w, 60.0 * size, |pixels, own, around| {
            misread(pixels.iter().map(|&i| luma(raw_px[i])).collect(), own, around, &bright)
        });
    }

    // 6. Exact layout on a finer grid.
    let raw: Vec<C3> = raw_px.iter().map(|&c| work(c)).collect();
    // Grain, judged away from clipped black and white where it cannot show.
    let mut grain: Vec<f32> = (0..total)
        .step_by(5)
        .filter(|&i| core[i] && raw_px[i].iter().any(|v| (6.0..249.0).contains(v)))
        .map(|i| d2(raw[i], wp[i]).sqrt())
        .collect();
    let noise = if grain.is_empty() {
        0.0
    } else {
        let m = grain.len() / 2;
        *grain.select_nth_unstable_by(m, f32::total_cmp).1
    };
    let scale = if cfg.crisp { 2 } else { crate::refine::scale_for(w, h) };
    if debug {
        eprintln!("noise={noise:.2} scale={scale}");
    }
    let task = crate::refine::Task { width: w, height: h, image: &raw, inks: &cw, guess: &labels, blur, noise };
    let clock = std::time::Instant::now();
    let mut fine = crate::refine::reconstruct(&task, scale, 150);
    let fine_w = fine.width;
    if debug {
        eprintln!("layout {:.1}s", clock.elapsed().as_secs_f32());
    }
    // Compression leaves spots along edges. A real dot shows its own ink in at least one pixel.
    let cell = (scale * scale) as f64;
    let shows = |cells: &[usize], own: u16, other: u16| {
        let (a, b) = (cw[own as usize], cw[other as usize]);
        let share = |x: usize, y: usize| if x < w && y < h { mix(raw[y * w + x], a, b).0 } else { 0.0 };
        // Between nearly equal inks a single pixel may just be noise; the whole spot has to agree.
        if d2(a, b) < 40.0 * 40.0 {
            let sum: f32 = cells.iter().map(|&c| share(c % fine_w / scale, c / fine_w / scale)).sum();
            return sum > 0.9 * cells.len() as f32;
        }
        // A dot in the corner between four pixels shares itself out among them.
        cells.iter().any(|&c| {
            let (x, y) = (c % fine_w / scale, c / fine_w / scale);
            share(x, y) > SHOWS || share(x, y).min(share(x + 1, y)).min(share(x, y + 1)).min(share(x + 1, y + 1)) > SHARED
        })
    };
    if compressed {
        fine.recolour(60.0 * cell * size, |cells, own, around| {
            let at = cells.iter().map(|&c| (c % fine_w / scale, c / fine_w / scale)).filter(|p| p.0 < w && p.1 < h);
            misread(at.map(|(x, y)| luma(raw_px[y * w + x])).collect(), own, around, &bright)
        });
    }
    fine.drop_crumbs(cell * size * (0.3 * cfg.filter_speckle as f64).max(0.8), if compressed { 12.0 * cell * size } else { 0.0 }, shows);

    // Only inks that are still used.
    let mut used = vec![0usize; col.len()];
    fine.labels.iter().for_each(|&l| used[l as usize] += 1);
    let mut remap = vec![0u16; col.len()];
    if compressed {
        undo_clipping(&mut col, &seed, &source.rgba);
    }
    let mut colors = Vec::new();
    for k in 0..col.len() {
        if used[k] > 0 {
            remap[k] = colors.len() as u16;
            colors.push(rgb8(snap_white_black(col[k])));
        }
    }
    fine.labels.iter_mut().for_each(|l| *l = remap[*l as usize]);
    fine.second.iter_mut().for_each(|l| *l = if used[*l as usize] > 0 { remap[*l as usize] } else { NONE });
    let oklab: Vec<Oklab> = colors.iter().map(|&c| srgb_to_oklab(c)).collect();
    let flat_rgb: Vec<Rgba8> = (0..total).map(|i| pixel_rgba(source, i % w, i / w)).collect();
    let mut has_transparency = false;
    let background_idx = detect_background(&flat_rgb, &vec![false; total], w, h, &oklab, &mut has_transparency);
    let palette = Palette { colors, oklab, background_idx, clear_idx: None, gradients: Vec::new(), has_transparency, interior_ratio: 1.0, exact: false };
    let map = LabelMap {
        width: fine.width,
        height: fine.height,
        labels: fine.labels.clone(),
        line_mask: Vec::new(),
        line_runs: Vec::new(),
        blur,
        fine: Some(fine),
    };
    Some((palette, map))
}

/// Inks that exist only in thin strokes and are just a real ink thinned out by blur: a mixture of
/// that ink with the fill the strokes lie on.
fn diluted_inks(
    ink: &[u16], sure: &[bool], support: &[usize], base: &[(Near, f32)], cv: &[C3], smeared: bool,
) -> Vec<bool> {
    let n = cv.len();
    let mut on = vec![0usize; n * n];
    let (mut used, mut measured) = (vec![0usize; n], vec![0usize; n]);
    for i in 0..ink.len() {
        if ink[i] == NONE {
            continue;
        }
        let k = ink[i] as usize;
        used[k] += 1;
        measured[k] += sure[i] as usize;
        for a in 0..base[i].0.n {
            on[k * n + base[i].0.l[a] as usize] += 1;
        }
    }
    (0..n)
        .map(|k| {
            if support[k] >= 30 || used[k] == 0 {
                return false;
            }
            // A colour measured from the stroke's cross-section is only good to about a quarter.
            let lowest = if measured[k] * 2 > used[k] { 0.72 } else { 0.3 };
            let fill = (0..n).max_by_key(|&f| on[k * n + f]).unwrap();
            on[k * n + fill] > 0
                && (0..n).any(|r| {
                    r != k && r != fill && support[r] >= 200 && {
                        let (t, rest) = leftover(cv[k], cv[r], cv[fill], smeared);
                        let e = d2(rest, [0.0; 3]).sqrt();
                        (lowest..0.98).contains(&t) && e < 5.0 + 0.03 * d2(cv[r], cv[fill]).sqrt()
                    }
                })
        })
        .collect()
}

/// Length of the lines along which inks meet without an edge in some part of the picture, compared
/// to the width of that part. Bands of a gradient have several across it, whatever its size.
fn fading(core: &[bool], seed: &[u16], part: &[bool], w: usize, h: usize) -> f64 {
    let (mut slides, mut seen) = (0usize, 0usize);
    for i in (0..(h - 1) * w).filter(|&i| i % w + 1 < w && core[i] && part[i]) {
        seen += 1;
        slides += [i + 1, i + w].into_iter().filter(|&j| core[j] && seed[j] != seed[i]).count();
    }
    slides as f64 / (seen.max(1) as f64).sqrt()
}

/// Smeared colour counts little when strokes get their inks, so a thin coloured part can end up
/// grey. Where the tint of the picture is clearly another one than that of the layout, the part
/// gets an ink of its tint. Returns the inks that were added, if anything changed.
fn rescue_tints(labels: &mut [u16], px: &[C3], col: &[C3], w: usize, h: usize) -> Option<Vec<C3>> {
    type Tint = [f32; 2];
    let tint = |c: C3| -> Tint { [c[0] - c[1], c[2] - c[1]] };
    let size = |t: Tint| t[0].hypot(t[1]);
    let window = |i: usize, r: usize| {
        let (x, y) = (i % w, i / w);
        (y.saturating_sub(r)..=(y + r).min(h - 1)).flat_map(move |yy| (x.saturating_sub(r)..=(x + r).min(w - 1)).map(move |xx| yy * w + xx))
    };
    let mean = |i: usize, of: &dyn Fn(usize) -> C3| {
        let (mut sum, mut n) = ([0.0f32; 3], 0.0);
        for c in window(i, 1).map(of) {
            (0..3).for_each(|k| sum[k] += c[k]);
            n += 1.0;
        }
        tint(sum.map(|v| v / n))
    };
    let mut inks: Vec<C3> = col.to_vec();
    let drawn = |labels: &[u16], inks: &[C3], i: usize| inks.get(labels[i] as usize).copied().unwrap_or(px[i]);
    let seen: Vec<Tint> = (0..px.len()).map(|i| mean(i, &|j| px[j])).collect();
    let gap = |labels: &[u16], inks: &[C3], i: usize| {
        let m = mean(i, &|j| drawn(labels, inks, j));
        size([seen[i][0] - m[0], seen[i][1] - m[1]])
    };
    let off: Vec<bool> = (0..px.len()).map(|i| gap(labels, &inks, i) > 60.0).collect();
    let mut known = vec![false; px.len()];
    let mut listed = vec![false; px.len()];
    let mut changed = false;
    for s in 0..px.len() {
        if !off[s] || known[s] {
            continue;
        }
        let mut part = vec![s];
        known[s] = true;
        let mut q = 0;
        while q < part.len() {
            for j in window(part[q], 1) {
                if off[j] && !known[j] {
                    known[j] = true;
                    part.push(j);
                }
            }
            q += 1;
        }
        if part.len() < 12 {
            continue;
        }
        // The strongest pixels show the ink best.
        let mut top = part.clone();
        top.sort_by(|&a, &b| size(tint(px[b])).total_cmp(&size(tint(px[a]))).then(a.cmp(&b)));
        top.truncate((part.len() / 4).max(4));
        let middle = |c: usize| {
            let mut v: Vec<f32> = top.iter().map(|&i| px[i][c]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let own = [middle(0), middle(1), middle(2)];
        let near = (0..inks.len()).min_by(|&a, &b| d2(inks[a], own).total_cmp(&d2(inks[b], own)))?;
        let fits = d2(inks[near], own) < 45.0 * 45.0;
        let k = if fits { near } else { inks.len() };
        if !fits {
            if inks.len() >= 48 {
                continue;
            }
            inks.push(own);
        }
        let mut around: Vec<usize> = Vec::new();
        for j in part.iter().flat_map(|&i| window(i, 1)) {
            if !std::mem::replace(&mut listed[j], true) {
                around.push(j);
            }
        }
        around.iter().for_each(|&i| listed[i] = false);
        let goal = tint(inks[k]);
        // Colour spills over the edge of vivid shapes. Then its source is right beside it.
        let source = |l: u16| {
            let t = inks.get(l as usize).map_or([0.0; 2], |&c| tint(c));
            t[0] * goal[0] + t[1] * goal[1] > 0.5 * size(t) * size(goal) && size(t) > 0.6 * size(goal)
        };
        if part.iter().flat_map(|&i| window(i, 2)).any(|j| source(labels[j])) {
            if !fits {
                inks.pop();
            }
            continue;
        }
        let before: f32 = around.iter().map(|&i| gap(labels, &inks, i)).sum();
        let old: Vec<u16> = around.iter().map(|&i| labels[i]).collect();
        for &i in &around {
            let t = tint(px[i]);
            if (t[0] * goal[0] + t[1] * goal[1]) > 0.5 * (goal[0] * goal[0] + goal[1] * goal[1]) {
                labels[i] = k as u16;
            }
        }
        if around.iter().map(|&i| gap(labels, &inks, i)).sum::<f32>() < 0.6 * before {
            changed = true;
        } else {
            around.iter().zip(old).for_each(|(&i, l)| labels[i] = l);
            if !fits {
                inks.pop();
            }
        }
    }
    changed.then(|| inks.split_off(col.len()))
}

/// A stroke is drawn with one ink. Where compression made parts of a connected thin stroke look
/// like different inks, or like a diluted one that exists nowhere else, the best supported ink
/// that still explains the whole stroke wins.
#[allow(clippy::too_many_arguments)]
fn unify_strokes(
    ink: &mut [u16], seed: &[u16], sure: &[bool], support: &[usize], fake: &[bool], touching: &[u64], base: &[(Near, f32)], vp: &[C3], vary: &[f32], cv: &[C3], w: usize, h: usize,
    tol: f32, smeared: bool,
) {
    let mut seen = vec![false; ink.len()];
    for s in 0..ink.len() {
        if ink[s] == NONE || seen[s] {
            continue;
        }
        let mut comp = vec![s];
        seen[s] = true;
        let mut used: Vec<(u16, usize)> = Vec::new();
        let mut kin = 0u64;
        let mut q = 0;
        while q < comp.len() {
            let i = comp[q];
            q += 1;
            match used.iter_mut().find(|u| u.0 == ink[i]) {
                Some(u) => u.1 += 1,
                None => used.push((ink[i], 1)),
            }
            let (x, y) = (i % w, i / w);
            if q % 4 == 1 {
                for (dx, dy) in [(4isize, 0isize), (-4, 0), (0, 4), (0, -4)] {
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    if xx >= 0 && yy >= 0 && xx < w as isize && yy < h as isize {
                        kin |= touching[yy as usize * w + xx as usize];
                    }
                }
            }
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = yy * w + xx;
                    if ink[j] != NONE && !seen[j] {
                        seen[j] = true;
                        comp.push(j);
                    }
                }
            }
        }
        // An ink measured from the stroke's cross-section is as good as one seen in a fill.
        let measured = comp.iter().filter(|&&i| sure[i]).count() * 2 > comp.len();
        let major = used.iter().max_by_key(|u| u.1).unwrap().0;
        let weak = |k: u16| support[k as usize] < 30 && (fake[k as usize] || major != k);
        let step = (comp.len() / 300).max(1);
        let mut behind = Near::new();
        for &i in comp.iter().step_by(step) {
            near_labels(seed, w, h, i % w, i / w, 7, &mut behind);
        }
        // Pixels squeezed between two fills are most likely just their messy edge.
        let mut fills = Near::new();
        let mut two_sided = 0usize;
        for &i in comp.iter().step_by(step) {
            two_sided += (base[i].0.n > 1) as usize;
            (0..base[i].0.n).for_each(|k| fills.add(base[i].0.l[k], 0.0));
        }
        // The strongest pixels: an ink they would show only faintly is not what was drawn.
        let mut top: Vec<usize> = comp.iter().copied().step_by(step).collect();
        top.sort_by(|&a, &b| base[b].1.total_cmp(&base[a].1));
        top.truncate((top.len() / 5).clamp(1, 60));
        let fit = |k: u16| ink_fit(comp.iter().copied().step_by(step), &top, cv[k as usize], &fills, base, vp, vary, cv, smeared).0;
        let mixed = used.iter().map(|u| fit(u.0)).fold(f32::MAX, f32::min);
        let thinned = used.iter().filter(|u| fake[u.0 as usize]).map(|u| u.1).sum::<usize>() * 3 > comp.len();
        let mut cand: Vec<u16> = used.iter().map(|u| u.0).filter(|&k| !fake[k as usize]).collect();
        cand.extend((0..cv.len().min(64) as u16).filter(|&k| !weak(k) && !used.iter().any(|u| u.0 == k)));
        let edge = two_sided * 2 > comp.len().div_ceil(step);
        let next_to = |k: u16| fills.l[..fills.n].contains(&k);
        if edge {
            (0..fills.n).filter(|&k| !cand.contains(&fills.l[k])).map(|k| fills.l[k]).collect::<Vec<_>>().into_iter().for_each(|k| cand.push(k));
        }
        // The fill the stroke lies on is what it is mixed with, not its ink.
        let fill = {
            let mut n = vec![0usize; cv.len()];
            comp.iter().step_by(step).for_each(|&i| (0..base[i].0.n).for_each(|k| n[base[i].0.l[k] as usize] += 1));
            (0..n.len()).max_by_key(|&k| n[k]).unwrap_or(0)
        };
        cand.retain(|&k| k as usize != fill);
        let prior = |k: u16| {
            if edge && !next_to(k) {
                1.2 * tol
            } else if support[k as usize] < 30 && !measured {
                3.0
            } else if behind.l[..behind.n].contains(&k) || kin >> k & 1 == 1 {
                0.0
            } else {
                0.6
            }
        };
        let fits: Vec<(f32, u16)> = cand.iter().map(|&k| (fit(k) + prior(k), k)).collect();
        // Among real inks that fit about equally well, the best fit counts.
        let limit = if thinned { 0.7 * tol } else { (1.6 * mixed + 1.0).max(0.5 * tol) };
        let mut good: Vec<(f32, u16)> = fits.iter().copied().filter(|f| f.0 < limit && !weak(f.1)).collect();
        if good.is_empty() {
            good = fits.iter().copied().filter(|f| f.0 < limit).collect();
        }
        if edge && good.is_empty() {
            good = fits.iter().copied().min_by(|a, b| a.0.total_cmp(&b.0)).into_iter().filter(|f| next_to(f.1)).collect();
        }
        let best = good.iter().map(|f| f.0).fold(f32::MAX, f32::min);
        // Several inks in line with the fill explain a thinned stroke equally well: the one that
        // assumes the least thinning is right.
        let pick = good
            .iter()
            .filter(|f| f.0 < best + 0.8)
            .min_by(|a, b| d2(cv[a.1 as usize], cv[fill]).total_cmp(&d2(cv[b.1 as usize], cv[fill])));
        if let Some(&(_, k)) = pick {
            // Parts that this ink cannot explain (a strip of fill beside a frame) keep their own.
            let mut own = vec![k; cv.len()];
            for &(u, n) in used.iter().filter(|u| u.0 != k && u.1 >= 40) {
                let part: Vec<usize> = comp.iter().copied().filter(|&i| ink[i] == u).step_by((n / 200).max(1)).collect();
                let f = |c: u16| ink_fit(part.iter().copied(), &[], cv[c as usize], &fills, base, vp, vary, cv, smeared).0;
                let common = f(k);
                let by_fills = (0..fills.n).map(|n| f(fills.l[n])).fold(f32::MAX, f32::min);
                if !next_to(u) && !next_to(k) && by_fills < (common + 0.7).min(tol) {
                    // Just more of the fills around.
                    own[u as usize] = NONE;
                } else if let Some(b) = fits.iter().map(|x| (f(x.1), x.1)).min_by(|a, b| a.0.total_cmp(&b.0)) {
                    if b.0 + 2.5 < common {
                        own[u as usize] = b.1;
                    }
                }
            }
            for i in comp {
                let was = ink[i];
                let k = own[was as usize];
                ink[i] = k;
                if edge && next_to(was) && was as usize != fill {
                    ink[i] = was;
                } else if edge && k != NONE && next_to(k) {
                    // Keep the thin parts of the drawing, leave the rest to the fills.
                    let other = (0..fills.n).map(|n| fills.l[n]).filter(|&f| f as usize != fill);
                    let share = |f: u16| (leftover(vp[i], cv[f as usize], cv[fill], smeared).0, f);
                    ink[i] = other.map(share).max_by(|a, b| a.0.total_cmp(&b.0)).filter(|s| s.0 >= 0.35).map_or(NONE, |s| s.1);
                }
            }
        } else if thinned && edge {
            // Nothing drawn here, only a messy edge: the fills around decide.
            for i in comp {
                if fake[ink[i] as usize] {
                    ink[i] = NONE;
                }
            }
        }
    }
}

/// Slivers between two fills whose colour is just a mixture of both are edge blur, not drawing:
/// their pixels go to whichever side they show more of. `slack` is how far, as a share of the
/// contrast, a mixture may be off: compression shifts colours, clean blur does not.
#[allow(clippy::too_many_arguments)]
fn dissolve_fringes(labels: &mut [u16], seed: &[u16], wp: &[C3], cw: &[C3], cv: &[C3], w: usize, h: usize, sigma: f32, slack: f32) {
    for _ in 0..2 {
        let old = labels.to_vec();
        let mut seen = vec![false; labels.len()];
        for s in 0..labels.len() {
            if seen[s] {
                continue;
            }
            let l = old[s];
            let mut comp = vec![s];
            seen[s] = true;
            let (mut calm, mut rim) = (0usize, 0usize);
            let mut around: Vec<(u16, usize)> = Vec::new();
            let mut q = 0;
            while q < comp.len() {
                let i = comp[q];
                q += 1;
                calm += (seed[i] == l) as usize;
                let (x, y) = (i % w, i / w);
                for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                    .into_iter()
                    .flatten()
                {
                    if old[j] == l {
                        if !seen[j] {
                            seen[j] = true;
                            comp.push(j);
                        }
                        continue;
                    }
                    rim += 1;
                    match around.iter_mut().find(|a| a.0 == old[j]) {
                        Some(a) => a.1 += 1,
                        None => around.push((old[j], 1)),
                    }
                }
            }
            // Edge blur is only so wide.
            let thick = 2.0 * comp.len() as f32 / rim.max(1) as f32;
            if calm * 10 > comp.len() || around.is_empty() || thick > 1.6 + 2.0 * sigma {
                continue;
            }
            around.sort_by_key(|a| std::cmp::Reverse(a.1));
            let a = around[0].0 as usize;
            // The other side: a second neighbour, or for the hole of a small letter the ink on
            // the far side of the thin stroke around it.
            let b = if around.len() > 1 && around[1].1 * 7 >= rim {
                around[1].0 as usize
            } else {
                if comp.len() > 40 {
                    continue;
                }
                let mut far: Vec<(u16, usize)> = Vec::new();
                for &i in &comp {
                    let (x, y) = ((i % w) as isize, (i / w) as isize);
                    for (dx, dy) in [(5isize, 0isize), (-5, 0), (0, 5), (0, -5)] {
                        let (xx, yy) = (x + dx, y + dy);
                        if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                            continue;
                        }
                        let o = old[yy as usize * w + xx as usize];
                        if o != l && o as usize != a {
                            match far.iter_mut().find(|f| f.0 == o) {
                                Some(f) => f.1 += 1,
                                None => far.push((o, 1)),
                            }
                        }
                    }
                }
                match far.iter().max_by_key(|f| f.1) {
                    Some(f) => f.0 as usize,
                    None => continue,
                }
            };
            let (_, e) = mix(cv[l as usize], cv[a], cv[b]);
            if e < 10.0 + slack * d2(cv[a], cv[b]).sqrt() {
                for i in comp {
                    labels[i] = if mix(wp[i], cw[a], cw[b]).0 >= 0.5 { a as u16 } else { b as u16 };
                }
            }
        }
    }
}

/// For every calm pixel: a bit set of the inks drawn on top of its connected region, i.e.
/// bordering it without enclosing it.
fn region_contacts(seed: &[u16], w: usize, h: usize) -> Vec<u64> {
    let total = w * h;
    let mut id = vec![u32::MAX; total];
    let mut boxes: Vec<[usize; 4]> = Vec::new();
    let mut stack = Vec::new();
    for s in 0..total {
        if seed[s] == NONE || id[s] != u32::MAX {
            continue;
        }
        let r = boxes.len() as u32;
        let mut b = [w, h, 0, 0];
        id[s] = r;
        stack.push(s);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                .into_iter()
                .flatten()
            {
                if seed[j] == seed[i] && id[j] == u32::MAX {
                    id[j] = r;
                    stack.push(j);
                }
            }
        }
        boxes.push(b);
    }
    // Regions that face each other across an edge at most seven pixels wide.
    let mut sets = vec![0u64; boxes.len()];
    let mut link = |a: usize, b: usize| {
        let (p, q) = (boxes[id[a] as usize], boxes[id[b] as usize]);
        let encloses = |p: [usize; 4], q: [usize; 4]| p[0] <= q[0] && p[1] <= q[1] && p[2] >= q[2] && p[3] >= q[3];
        let bit = |i: usize| 1u64.checked_shl(seed[i] as u32).unwrap_or(0);
        if !encloses(q, p) {
            sets[id[a] as usize] |= bit(b);
        }
        if !encloses(p, q) {
            sets[id[b] as usize] |= bit(a);
        }
    };
    for (lines, len, step, jump) in [(h, w, 1usize, w), (w, h, w, 1usize)] {
        for l in 0..lines {
            let mut last: Option<(usize, usize)> = None;
            for k in 0..len {
                let i = l * jump + k * step;
                if seed[i] == NONE {
                    continue;
                }
                if let Some((j, at)) = last {
                    if seed[j] != seed[i] && k - at <= 7 {
                        link(j, i);
                    }
                }
                last = Some((i, k));
            }
        }
    }
    id.iter().map(|&r| if r == u32::MAX { 0 } else { sets[r as usize] }).collect()
}

/// Edge softness: the standard deviation of the blur, in pixels, from how the ink shares fall
/// off across straight edges between calm areas. Returned for brightness and for colour, which
/// JPEG stores at half resolution.
fn measure_blur(px: &[C3], seed: &[u16], col: &[C3], w: usize, h: usize, compressed: bool) -> (f64, f64) {
    let split = |c: C3| {
        let y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        (y, [c[2] - y, c[0] - y, 0.0])
    };
    let (mut luma, mut chroma) = (Vec::new(), Vec::new());
    for (lines, len, jump, step) in [(h, w, w, 1usize), (w, h, 1usize, w)] {
        for l in 2..lines.saturating_sub(2) {
            let mut last: Option<usize> = None;
            for k in 0..len {
                let i = l * jump + k * step;
                let s = seed[i];
                if s == NONE {
                    continue;
                }
                if let Some(q) = last {
                    let j = l * jump + q * step;
                    let straight = || [2 * jump as isize, -2 * jump as isize].iter().all(|&o| {
                        seed[(i as isize + o) as usize] == s && seed[(j as isize + o) as usize] == seed[j]
                    });
                    if seed[j] != s && k - q <= 8 && straight() {
                        let (a, b) = (split(col[seed[j] as usize]), split(col[s as usize]));
                        let sum = |f: &dyn Fn(C3) -> f32| -> f64 {
                            (q..=k)
                                .map(|n| {
                                    let t = f(px[l * jump + n * step]) as f64;
                                    t * (1.0 - t)
                                })
                                .sum::<f64>()
                                * std::f64::consts::PI.sqrt()
                        };
                        if (a.0 - b.0).abs() > 45.0 {
                            luma.push(sum(&|c| ((split(c).0 - b.0) / (a.0 - b.0)).clamp(0.0, 1.0)));
                        }
                        if d2(a.1, b.1) > 45.0 * 45.0 {
                            chroma.push(sum(&|c| mix(split(c).1, a.1, b.1).0));
                        }
                    }
                }
                last = Some(k);
            }
        }
    }
    let mid = |v: &mut Vec<f64>| -> Option<f64> {
        if v.len() < 12 {
            return None;
        }
        let m = v.len() / 2;
        Some(*v.select_nth_unstable_by(m, f64::total_cmp).1)
    };
    let y = mid(&mut luma);
    let c = mid(&mut chroma);
    let blur = y.or(c).unwrap_or(0.45).clamp(0.29, 1.6);
    // Without a straight colour edge to measure, expect what JPEG usually does.
    (blur, c.unwrap_or(if compressed { blur + 0.8 } else { blur }))
}

/// The true ink of a thin stroke. Blur dilutes it, but also widens the cross-section by a
/// known amount: the excess width gives the real stroke width, and with it the undiluted colour.
/// `None` when the stroke is too thin or too short for a reliable answer.
fn stroke_ink(comp: &[usize], seed: &[u16], px: &[C3], fill: u16, peak: C3, col: &[C3], w: usize, h: usize, blur: f64) -> Option<C3> {
    let f = col[fill as usize];
    let dir: C3 = std::array::from_fn(|c| peak[c] - f[c]);
    if dir.iter().map(|v| v * v).sum::<f32>() < 100.0 {
        return None;
    }
    let mut on: crate::HashSet<_> = Default::default();
    on.extend(comp.iter().copied());
    // Width is measured on brightness where possible: colour may be smeared further.
    let luma: C3 = [0.299, 0.587, 0.114];
    let dy = (0..3).map(|c| dir[c] * luma[c]).sum::<f32>();
    let axis: C3 = if dy.abs() > 10.0 { luma } else { dir };
    let norm = (0..3).map(|c| axis[c] * dir[c]).sum::<f32>();
    let share = |i: usize| ((0..3).map(|c| (px[i][c] - f[c]) * axis[c]).sum::<f32>() / norm) as f64;
    let mut est = Vec::new();
    let stride = (comp.len() / 1500).max(1);
    for &i in comp.iter().step_by(stride) {
        let (x, y) = (i % w, i / w);
        let run = |step: usize, room: (usize, usize)| {
            let a = (1..=room.0.min(24)).take_while(|k| on.contains(&(i - k * step))).count();
            let b = (1..=room.1.min(24)).take_while(|k| on.contains(&(i + k * step))).count();
            (a, b)
        };
        let (hx, hy) = (run(1, (x, w - 1 - x)), run(w, (y, h - 1 - y)));
        let (lx, ly) = (hx.0 + hx.1 + 1, hy.0 + hy.1 + 1);
        let (step, (a, b), pos, end) = if ly >= 14 && lx <= 5 {
            (1usize, hx, x, w)
        } else if lx >= 14 && ly <= 5 {
            (w, hy, y, h)
        } else {
            continue;
        };
        // One sample per cross-section.
        if a != 0 || pos < 5 || pos + b + 5 >= end {
            continue;
        }
        let (mut m0, mut m1, mut m2) = (0.0, 0.0, 0.0);
        let mut mass = [0f64; 3];
        let mut clean = true;
        let (from, to) = (-3isize, b as isize + 3);
        for k in from..=to {
            let j = (i as isize + k * step as isize) as usize;
            if seed[j] != NONE && seed[j] != fill {
                clean = false;
                break;
            }
            let v = share(j);
            m0 += v;
            m1 += v * k as f64;
            m2 += v * (k * k) as f64;
            (0..3).for_each(|c| mass[c] += (px[j][c] - f[c]) as f64);
        }
        if clean && m0 > 0.2 {
            let c = m1 / m0;
            est.push([m2 / m0 - c * c, mass[0], mass[1], mass[2]]);
        }
    }
    if est.len() < 12 {
        return None;
    }
    let mid = |k: usize| {
        let mut v: Vec<f64> = est.iter().map(|e| e[k]).collect();
        let m = v.len() / 2;
        *v.select_nth_unstable_by(m, f64::total_cmp).1
    };
    let width = (12.0 * (mid(0) - blur * blur)).max(0.0).sqrt();
    if width < 1.1 {
        return None;
    }
    // The total amount of ink across the stroke survives any smearing.
    Some(std::array::from_fn(|c| {
        let true_step = (mid(c + 1) / width) as f32;
        (f[c] + true_step.clamp(-1.8 * dir[c].abs() - 4.0, 1.8 * dir[c].abs() + 4.0)).clamp(0.0, 255.0)
    }))
}

/// Outlines a few pixels wide have no calm inside in a compressed picture: the ripple of both
/// edges meets there. Still, no blurred edge stays that even over a whole area.
fn rippled_areas(px: &[C3], seed: &[u16], range: &[u8], t_core: f32, w: usize, h: usize) -> Vec<(Vec<usize>, C3)> {
    let open = |i: usize| seed[i] == NONE && range[i] as f32 <= 2.5 * t_core;
    let mut seen = vec![false; px.len()];
    let mut areas = Vec::new();
    for s in 0..px.len() {
        if seen[s] || !open(s) {
            continue;
        }
        seen[s] = true;
        let mut area = vec![s];
        let mut q = 0;
        while q < area.len() {
            let i = area[q];
            q += 1;
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                if !seen[j] && open(j) && (0..3).all(|c| (px[i][c] - px[j][c]).abs() <= 1.5 * t_core) {
                    seen[j] = true;
                    area.push(j);
                }
            }
        }
        if area.len() >= 40 {
            let n = area.len() as f32;
            let mean = std::array::from_fn(|c| area.iter().map(|&i| px[i][c]).sum::<f32>() / n);
            areas.push((area, mean));
        }
    }
    areas.sort_by_key(|a| (std::cmp::Reverse(a.0.len()), a.0[0]));
    areas
}

/// Noise around pure white cannot go above 255, so the average of white paper comes out grey, and
/// black likewise. Where a good part of an ink's pixels sit at the end of the scale, so does the ink.
fn undo_clipping(col: &mut [C3], seed: &[u16], rgba: &[u8]) {
    let mut ends = vec![[(0u32, 0u32); 3]; col.len()];
    let mut all = vec![0u32; col.len()];
    for (&k, p) in seed.iter().zip(rgba.chunks_exact(4)).filter(|s| *s.0 != NONE) {
        all[k as usize] += 1;
        for (e, &v) in ends[k as usize].iter_mut().zip(p) {
            e.0 += (v <= 1) as u32;
            e.1 += (v >= 254) as u32;
        }
    }
    for (k, c) in col.iter_mut().enumerate().filter(|c| all[c.0] >= 20) {
        for (v, e) in c.iter_mut().zip(ends[k]) {
            if *v >= 247.0 && e.1 * 5 >= all[k] * 2 {
                *v = 255.0;
            } else if *v <= 6.0 && e.0 * 5 >= all[k] {
                *v = 0.0;
            }
        }
    }
}

/// Paper white and ink black pick up a unit or two of compression drift.
fn snap_white_black(c: C3) -> C3 {
    if c.iter().all(|&v| v >= 252.5) {
        [255.0; 3]
    } else if c.iter().all(|&v| v <= 2.5) {
        [0.0; 3]
    } else {
        c
    }
}

/// One bilateral pass (5x5): evens out compression noise inside fills, leaves edges alone.
fn smooth_grain(img: &RasterImage) -> RasterImage {
    let (w, h) = (img.width as usize, img.height as usize);
    const S: f32 = 11.0;
    let rows = crate::relations::parallel(h, |y| {
        let mut out = img.rgba[y * w * 4..(y + 1) * w * 4].to_vec();
        for x in 0..w {
            let i = (y * w + x) * 4;
            let c = &img.rgba[i..i + 3];
            let (mut s, mut n) = ([0f32; 3], 0f32);
            let mut busy = false;
            for yy in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                for xx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                    let j = (yy * w + xx) * 4;
                    let q = &img.rgba[j..j + 3];
                    let d: i32 = (0..3).map(|k| (c[k] as i32 - q[k] as i32).pow(2)).sum();
                    if d == 0 {
                        n += 1.0;
                        (0..3).for_each(|k| s[k] += q[k] as f32);
                    } else if d < 1500 {
                        busy = true;
                        let g = (-(d as f32) / (2.0 * S * S)).exp();
                        n += g;
                        (0..3).for_each(|k| s[k] += g * q[k] as f32);
                    }
                }
            }
            if busy {
                (0..3).for_each(|k| out[x * 4 + k] = (s[k] / n).round() as u8);
            }
        }
        out
    });
    RasterImage { width: img.width, height: img.height, rgba: rows.concat() }
}

fn nearest(l: Oklab, labs: &[Oklab]) -> usize {
    let mut b = (f32::MAX, 0);
    for (k, &c) in labs.iter().enumerate() {
        let d = oklab_distance(l, c);
        if d < b.0 {
            b = (d, k);
        }
    }
    b.1
}

/// Sub-pixel outline for a chain of cell borders of the reconstructed layout. Borders that run
/// almost parallel to the measuring direction carry no information about the edge and are
/// skipped.
pub fn precise_points(steps: &[((usize, usize), (usize, usize))], closed: bool, f: &crate::refine::Fine) -> Vec<Point> {
    let n = steps.len();
    let gp = |v: (usize, usize)| Point::new(v.0 as f64, v.1 as f64);
    let reach = f.scale + 1;
    let mut pts = Vec::with_capacity(n + 2);
    if !closed {
        pts.push(gp(steps[0].0));
    }
    let short = n < 4 * reach;
    for k in 0..n {
        let (u, v) = steps[k];
        let horizontal = u.1 == v.1;
        if !short {
            // Local direction of the outline.
            let (i0, i1) = if closed {
                ((k + n - reach) % n, (k + reach) % n)
            } else {
                (k.saturating_sub(reach), (k + reach).min(n - 1))
            };
            let (p, q) = (steps[i0].0, steps[i1].1);
            let (ex, ey) = ((q.0 as f64 - p.0 as f64).abs(), (q.1 as f64 - p.1 as f64).abs());
            if (horizontal && ey > 1.6 * ex) || (!horizontal && ex > 1.6 * ey) {
                continue;
            }
        }
        let edge = |i: usize, j: usize| f.offset(i, j, f.labels[i], f.labels[j]);
        pts.push(if horizontal {
            let (x, y) = (u.0.min(v.0), u.1);
            let o = if y == 0 || y == f.height { 0.0 } else { edge((y - 1) * f.width + x, y * f.width + x) };
            Point::new(x as f64 + 0.5, y as f64 + o)
        } else {
            let (x, y) = (u.0, u.1.min(v.1));
            let o = if x == 0 || x == f.width { 0.0 } else { edge(y * f.width + x - 1, y * f.width + x) };
            Point::new(x as f64 + o, y as f64 + 0.5)
        });
    }
    if !closed {
        pts.push(gp(steps[n - 1].1));
    }
    pts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Black, dark blue and yellow. A patch beside yellow that is nowhere darker than the blue is
    /// blue; one with truly black pixels is black, and so is one that touches no yellow.
    #[test]
    fn brightness_tells_which_dark_ink_a_patch_has() {
        let bright = [1.0, 43.0, 186.0];
        let brown: Vec<f32> = (0..40).map(|k| 38.0 + (k % 11) as f32 * 3.0).collect();
        let black: Vec<f32> = (0..40).map(|k| if k % 3 == 0 { 4.0 } else { 45.0 }).collect();
        let both = [(1, 14), (2, 12)];
        assert_eq!(misread(brown.clone(), 0, &both, &bright), Some(1));
        assert_eq!(misread(black, 0, &both, &bright), None);
        assert_eq!(misread(brown.clone(), 0, &[(1, 26)], &bright), None);
        assert_eq!(misread(brown, 0, &[(2, 26)], &bright), None);
        assert_eq!(misread(Vec::new(), 0, &both, &bright), None);
    }

    /// A thin orange part that was taken for grey gets its orange back. Orange that spills over
    /// the edge of an orange shape stays what it was.
    #[test]
    fn lost_colour_comes_back_but_spilled_colour_does_not() {
        let (white, grey, orange) = ([255.0; 3], [140.0, 135.0, 160.0], [215.0, 155.0, 75.0]);
        let (w, h) = (30, 20);
        let strip = |x: usize| (12..15).contains(&x);
        let px: Vec<C3> = (0..w * h).map(|i| if strip(i % w) { orange } else { white }).collect();
        let mut labels: Vec<u16> = (0..w * h).map(|i| strip(i % w) as u16).collect();
        let added = rescue_tints(&mut labels, &px, &[white, grey], w, h).expect("an ink is missing");
        assert_eq!(added, [orange]);
        assert!((0..w * h).all(|i| labels[i] == if strip(i % w) { 2 } else { 0 }));

        // Columns 0..12 are orange and known to be; the strip is their spill.
        let px: Vec<C3> = (0..w * h).map(|i| if i % w < 15 { orange } else { white }).collect();
        let before: Vec<u16> = (0..w * h).map(|i| if i % w < 12 { 1 } else { 0 }).collect();
        let mut labels = before.clone();
        assert!(rescue_tints(&mut labels, &px, &[white, orange], w, h).is_none());
        assert_eq!(labels, before);
    }
}
