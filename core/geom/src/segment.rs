use crate::palette::{composite_on_white, pixel_rgba, Palette};
use ir::color::{oklab_distance, solve_srgb_coverage, srgb_linear_blend, srgb_to_oklab};
use ir::{EngineConfig, Point, RasterImage, Rgba8};
use std::collections::VecDeque;

pub const TRANSPARENT_LABEL: u16 = u16::MAX - 1;

#[derive(Debug, Clone)]
pub struct LabelMap {
    pub width: usize,
    pub height: usize,
    pub labels: Vec<u16>,
    /// Pixels of traced drawing lines; their boundaries never move inward (minimum width),
    /// so thin strokes cannot pinch to zero and break into dashes.
    pub line_mask: Vec<bool>,
    /// Centre lines of traced drawing strokes: (label, ordered points, width in px).
    pub line_runs: Vec<LineRun>,
    /// Edge softness of the image (standard deviation in pixels), when measured.
    pub blur: f64,
    /// Exact layout behind the labels (flat artwork).
    pub fine: Option<crate::refine::Fine>,
}

#[derive(Debug, Clone)]
pub struct LineRun {
    pub label: u16,
    pub points: Vec<Point>,
    pub width: f64,
}

impl LabelMap {
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u16 {
        self.labels[y * self.width + x]
    }
}

/// Squared error that a pixel of outline is worth, for an area and for a crumb.
const SPARE: f32 = 900.0;
const CRUMB: f32 = 2500.0;

#[inline]
fn srgb_dist_sq(a: Rgba8, b: Rgba8) -> i32 {
    let dr = a.r as i32 - b.r as i32;
    let dg = a.g as i32 - b.g as i32;
    let db = a.b as i32 - b.b as i32;
    dr * dr + dg * dg + db * db
}

/// Assigns pixels to Oklab palette entries (with transparent pixels mapped to `TRANSPARENT_LABEL`),
/// snaps anti-aliased edge pixels using sRGB blend hypothesis testing (anti-halo), and filters tiny speckles.
pub fn segment_image(img: &RasterImage, palette: &Palette, cfg: &EngineConfig) -> LabelMap {
    let w = img.width as usize;
    let h = img.height as usize;
    let nearest = |x: usize, y: usize| {
        let raw = pixel_rgba(img, x, y);
        if raw.a < 24 {
            return (Rgba8::rgb(0, 0, 0), TRANSPARENT_LABEL);
        }
        let c = if raw.a == 255 { raw } else { composite_on_white(raw) };
        let lab = srgb_to_oklab(c);
        let mut best_k = 0u16;
        let mut best_d = f32::MAX;
        let use_assign_dist = !palette.exact && cfg.profile != "pixel";
        for (ci, &clab) in palette.oklab.iter().enumerate() {
            let d = if use_assign_dist {
                crate::palette::assign_oklab_distance(lab, clab)
            } else {
                oklab_distance(lab, clab)
            };
            if d < best_d {
                best_d = d;
                best_k = ci as u16;
            }
        }
        (c, best_k)
    };
    let rows = crate::relations::parallel(h, |y| (0..w).map(|x| nearest(x, y)).collect::<Vec<_>>());
    let (flat_rgb, mut labels): (Vec<Rgba8>, Vec<u16>) = rows.into_iter().flatten().unzip();

    // Anti-halo pass: resolve transition pixels along the blend (including 4:2:0 chroma smear)
    // between core neighbor labels within 7x7 so stray 3rd palette colors never cut notches into edges.
    if cfg.profile != "pixel" && palette.colors.len() > 2 {
        for _pass in 0..3 {
            let mut is_core = vec![false; w * h];
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let l = labels[idx];
                    if l == TRANSPARENT_LABEL || srgb_dist_sq(flat_rgb[idx], palette.colors[l as usize]) > 22 * 22 * 3 {
                        continue;
                    }
                    let ok = (x == 0 || labels[idx - 1] == l)
                        && (x + 1 >= w || labels[idx + 1] == l)
                        && (y == 0 || labels[idx - w] == l)
                        && (y + 1 >= h || labels[idx + w] == l);
                    is_core[idx] = ok;
                }
            }
            let snapped = |x: usize, y: usize| {
                let idx = y * w + x;
                let cur = labels[idx];
                if cur == TRANSPARENT_LABEL || is_core[idx] {
                    return cur;
                }
                let px = flat_rgb[idx];
                let cur_dist_sq = srgb_dist_sq(px, palette.colors[cur as usize]);
                if cur_dist_sq <= 100 {
                    return cur;
                }

                // Collect unique opaque core labels in 7x7 neighborhood first.
                let mut nbrs: [u16; 49] = [0; 49];
                let mut ncnt = 0usize;
                let mut cur_has_core = false;
                for dy in -3isize..=3 {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= h as isize {
                        continue;
                    }
                    for dx in -3isize..=3 {
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= w as isize {
                            continue;
                        }
                        let ni = ny as usize * w + nx as usize;
                        if is_core[ni] {
                            let nl = labels[ni];
                            if nl == cur {
                                cur_has_core = true;
                            }
                            if nl != TRANSPARENT_LABEL && !nbrs[..ncnt].contains(&nl) {
                                nbrs[ncnt] = nl;
                                ncnt += 1;
                            }
                        }
                    }
                }
                if ncnt < 2 {
                    ncnt = 0;
                    for dy in -2isize..=2 {
                        let ny = y as isize + dy;
                        if ny < 0 || ny >= h as isize {
                            continue;
                        }
                        for dx in -2isize..=2 {
                            let nx = x as isize + dx;
                            if nx < 0 || nx >= w as isize {
                                continue;
                            }
                            let nl = labels[ny as usize * w + nx as usize];
                            if nl != TRANSPARENT_LABEL && !nbrs[..ncnt].contains(&nl) {
                                nbrs[ncnt] = nl;
                                ncnt += 1;
                            }
                        }
                    }
                    if ncnt < 2 {
                        return cur;
                    }
                    cur_has_core = true;
                }

                let mut best_err = if cur_has_core {
                    (cur_dist_sq as f32 / 3.0).sqrt().min(22.0)
                } else {
                    26.0
                };
                let mut best_snap = cur;

                for i in 0..ncnt {
                    for j in (i + 1)..ncnt {
                        let a = nbrs[i];
                        let b = nbrs[j];
                        let ca = palette.colors[a as usize];
                        let cb = palette.colors[b as usize];
                        let Some((t, err)) = crate::palette::edge_transition_blend(px, ca, cb) else {
                            continue;
                        };
                        let improves = if cur_has_core {
                            err * err * 3.0 + 48.0 < cur_dist_sq as f32 && err <= best_err
                        } else {
                            err <= best_err
                        };
                        if improves {
                            best_err = err;
                            // Thin features (strings, outlines, dots) are the minority ink
                            // in their neighbourhood; give them the benefit of the doubt on
                            // partially covered pixels so they stay connected.
                            let (mut na, mut nb) = (0u32, 0u32);
                            for dy in -2isize..=2 {
                                let ny = y as isize + dy;
                                if ny < 0 || ny >= h as isize {
                                    continue;
                                }
                                for dx in -2isize..=2 {
                                    let nx = x as isize + dx;
                                    if nx < 0 || nx >= w as isize {
                                        continue;
                                    }
                                    let nl = labels[ny as usize * w + nx as usize];
                                    if nl == a {
                                        na += 1;
                                    } else if nl == b {
                                        nb += 1;
                                    }
                                }
                            }
                            let high_contrast = oklab_distance(
                                palette.oklab[a as usize],
                                palette.oklab[b as usize],
                            ) > 0.25;
                            let cut = if !high_contrast {
                                0.5
                            } else if na * 2 < nb {
                                0.36
                            } else if nb * 2 < na {
                                0.64
                            } else {
                                0.5
                            };
                            best_snap = if t >= cut { a } else { b };
                        }
                    }
                }

                best_snap
            };
            let rows = crate::relations::parallel(h, |y| (0..w).map(|x| snapped(x, y)).collect::<Vec<u16>>());
            labels = rows.concat();
        }
    }

    // Remove tiny 4-connected speckle components
    let min_area = if cfg.profile == "pixel" {
        1usize
    } else if palette.interior_ratio < 0.68 {
        cfg.filter_speckle.max(6)
    } else {
        cfg.filter_speckle.max(2)
    };
    if min_area > 1 {
        let mut visited = vec![false; w * h];
        let mut queue = VecDeque::new();
        let mut comp = Vec::new();
        let mut neighbor_counts = vec![0usize; palette.colors.len()];

        for start in 0..(w * h) {
            if visited[start] {
                continue;
            }
            let target = labels[start];
            visited[start] = true;
            queue.clear();
            comp.clear();
            neighbor_counts.fill(0);
            let mut trans_nbr_cnt = 0usize;

            queue.push_back(start);
            while let Some(pos) = queue.pop_front() {
                comp.push(pos);
                let x = pos % w;
                let y = pos / w;
                let dirs = [
                    (x > 0).then(|| pos - 1),
                    (x + 1 < w).then(|| pos + 1),
                    (y > 0).then(|| pos - w),
                    (y + 1 < h).then(|| pos + w),
                ];
                for nopt in dirs.into_iter().flatten() {
                    let nl = labels[nopt];
                    if nl == target {
                        if !visited[nopt] {
                            visited[nopt] = true;
                            queue.push_back(nopt);
                        }
                    } else if nl == TRANSPARENT_LABEL {
                        trans_nbr_cnt += 1;
                    } else {
                        neighbor_counts[nl as usize] += 1;
                    }
                }
            }

            // Tiny but high-contrast blobs (pupil glints, pickup screws, dots) are detail, not
            // noise: only drop single pixels of those.
            let contrast_keep = comp.len() >= 2 && min_area > 2 && target != TRANSPARENT_LABEL && {
                let mut max_n = (0usize, 0usize);
                let mut second = (0usize, 0usize);
                for (ci, &cnt) in neighbor_counts.iter().enumerate() {
                    if cnt > max_n.1 {
                        second = max_n;
                        max_n = (ci, cnt);
                    } else if cnt > second.1 {
                        second = (ci, cnt);
                    }
                }
                // A blob whose colour is a mix of the two inks around it is an AA remnant
                // (e.g. the tip of a diagonal corner), not a dot.
                let is_blend = second.1 > 0 && {
                    let ca = palette.colors[max_n.0];
                    let cb = palette.colors[second.0];
                    let ct = palette.colors[target as usize];
                    let t = solve_srgb_coverage(ct, ca, cb);
                    srgb_dist_sq(ct, srgb_linear_blend(ca, cb, t)) <= 24 * 24 * 3
                };
                max_n.1 > 0
                    && !is_blend
                    && oklab_distance(palette.oklab[target as usize], palette.oklab[max_n.0]) > 0.3
            };
            if comp.len() < min_area && !contrast_keep {
                let mut best_label = None;
                let mut best_cnt = trans_nbr_cnt;
                if trans_nbr_cnt > 0 {
                    best_label = Some(TRANSPARENT_LABEL);
                }
                for (ci, &cnt) in neighbor_counts.iter().enumerate() {
                    if cnt > best_cnt {
                        best_cnt = cnt;
                        best_label = Some(ci as u16);
                    }
                }
                if let Some(new_l) = best_label {
                    for &pos in &comp {
                        labels[pos] = new_l;
                    }
                }
            }
        }
    }

    // Thin blend-sliver dissolution: remove 1-2px wide AA/JPEG boundary ribbons sandwiched between two dominant colors.
    if cfg.profile != "pixel" && palette.colors.len() > 2 {
        let mut visited = vec![false; w * h];
        let mut queue = VecDeque::new();
        let mut comp = Vec::new();
        let mut neighbor_counts = vec![0usize; palette.colors.len()];
        let max_sliver_area = (w * h) / 20;

        for start in 0..(w * h) {
            if visited[start] || labels[start] == TRANSPARENT_LABEL {
                continue;
            }
            let target = labels[start];
            visited[start] = true;
            queue.clear();
            comp.clear();
            neighbor_counts.fill(0);
            let mut interior_px = 0usize;

            queue.push_back(start);
            while let Some(pos) = queue.pop_front() {
                comp.push(pos);
                let x = pos % w;
                let y = pos / w;
                let mut all_same = true;
                let dirs = [
                    (x > 0).then(|| pos - 1),
                    (x + 1 < w).then(|| pos + 1),
                    (y > 0).then(|| pos - w),
                    (y + 1 < h).then(|| pos + w),
                ];
                for nopt in dirs.into_iter().flatten() {
                    let nl = labels[nopt];
                    if nl == target {
                        if !visited[nopt] {
                            visited[nopt] = true;
                            queue.push_back(nopt);
                        }
                    } else {
                        all_same = false;
                        if nl != TRANSPARENT_LABEL {
                            neighbor_counts[nl as usize] += 1;
                        }
                    }
                }
                if all_same {
                    interior_px += 1;
                }
            }

            if comp.len() >= min_area
                && comp.len() <= max_sliver_area
                && interior_px * 10 <= comp.len()
            {
                let ext_total: usize = neighbor_counts.iter().sum();
                if ext_total == 0 {
                    continue;
                }
                let mut top1 = (0usize, 0usize);
                let mut top2 = (0usize, 0usize);
                for (ci, &cnt) in neighbor_counts.iter().enumerate() {
                    if cnt > top1.1 {
                        top2 = top1;
                        top1 = (ci, cnt);
                    } else if cnt > top2.1 {
                        top2 = (ci, cnt);
                    }
                }
                if top1.1 > 0 && top2.1 > 0 && (top1.1 + top2.1) * 10 >= ext_total * 7 {
                    let ca = palette.colors[top1.0];
                    let cb = palette.colors[top2.0];
                    let ct = palette.colors[target as usize];
                    let is_fringe = crate::palette::edge_transition_blend(ct, ca, cb)
                        .is_some_and(|(_, e)| e <= 26.0)
                        || {
                            let t = solve_srgb_coverage(ct, ca, cb);
                            (0.04..=0.96).contains(&t)
                                && srgb_dist_sq(ct, srgb_linear_blend(ca, cb, t)) <= 24 * 24 * 3
                        };
                    if is_fringe {
                        let la = top1.0 as u16;
                        let lb = top2.0 as u16;
                        for &pos in &comp {
                            let lt = crate::palette::edge_transition_blend(flat_rgb[pos], ca, cb)
                                .map_or_else(|| solve_srgb_coverage(flat_rgb[pos], ca, cb), |(t, _)| t);
                            labels[pos] = if lt >= 0.5 { la } else { lb };
                        }
                    }
                }
            }
        }
    }

    let mut line_mask: Vec<bool> = Vec::new();
    let mut line_runs: Vec<LineRun> = Vec::new();
    if cfg.profile != "pixel" && !palette.exact && palette.colors.len() > 2 {
        unify_ink_lines(&mut labels, &flat_rgb, w, h, palette);
        bridge_line_ridges(&mut labels, &flat_rgb, w, h, palette);
        let (line_px, runs) = trace_line_skeletons(&mut labels, &flat_rgb, w, h, palette);
        line_runs = runs;
        merge_minor_regions(&mut labels, &flat_rgb, w, h, palette, &line_px);
        line_mask = line_px;
        // Keep only mask pixels that still carry a line label after cleanup.
        for i in 0..w * h {
            if line_mask[i] && labels[i] == TRANSPARENT_LABEL {
                line_mask[i] = false;
            }
        }
    }

    LabelMap {
        width: w,
        height: h,
        labels,
        line_mask,
        line_runs,
        blur: 0.5,
        fine: None,
    }
}

/// Perceptual distance used for region merging: hue/chroma changes count double, so a red
/// glow is never folded into black hair while two near-identical shades of a coat are.
fn merge_dist(palette: &Palette, a: u16, b: u16) -> f32 {
    crate::palette::perceptual_dist(palette.oklab[a as usize], palette.oklab[b as usize])
}

/// Thin strokes (outlines, glows, strings) are mostly anti-aliased edge pixels, so the plain
/// cluster mean drifts toward the colours around them (a magenta outline turns dull plum).
/// For labels that live mostly in thin strokes, take the ink from the stroke centre instead:
/// the pixels that differ most from the neighbouring inks.
pub fn refine_stroke_colours(img: &RasterImage, lm: &LabelMap, palette: &mut Palette) {
    let w = lm.width;
    let h = lm.height;
    let k = palette.colors.len();
    let mut samples: Vec<Vec<(f32, Rgba8)>> = vec![Vec::new(); k];
    let mut interior = vec![0usize; k];
    let mut total = vec![0usize; k];
    let r = crate::style::scale();
    for y in r..h.saturating_sub(r) {
        for x in r..w.saturating_sub(r) {
            let i = y * w + x;
            let l = lm.labels[i];
            if l == TRANSPARENT_LABEL {
                continue;
            }
            total[l as usize] += 1;
            let mut others: [u16; 8] = [u16::MAX; 8];
            let mut no = 0usize;
            for dy in 0..2 * r + 1 {
                for dx in 0..2 * r + 1 {
                    let nl = lm.labels[(y + dy - r) * w + x + dx - r];
                    if nl != l && nl != TRANSPARENT_LABEL && !others[..no].contains(&nl) && no < 8 {
                        others[no] = nl;
                        no += 1;
                    }
                }
            }
            if no == 0 {
                interior[l as usize] += 1;
                continue;
            }
            let raw = pixel_rgba(img, x, y);
            if raw.a < 250 {
                continue;
            }
            let lab = srgb_to_oklab(raw);
            let d = others[..no]
                .iter()
                .map(|&o| crate::palette::perceptual_dist(lab, palette.oklab[o as usize]))
                .fold(f32::MAX, f32::min);
            samples[l as usize].push((d, raw));
        }
    }
    for l in 0..k {
        if total[l] < 30 || interior[l] * 10 > total[l] * 4 || Some(l) == palette.background_idx {
            continue;
        }
        let s = &mut samples[l];
        if s.len() < 20 {
            continue;
        }
        s.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let take = (s.len() * 18 / 100).max(8);
        let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
        for &(_, c) in &s[..take] {
            r += c.r as u64;
            g += c.g as u64;
            b += c.b as u64;
        }
        let t = take as u64;
        let c = Rgba8::rgb((r / t) as u8, (g / t) as u8, (b / t) as u8);
        let o = palette.oklab[l];
        let nl = srgb_to_oklab(c);
        // Only sharpen the same ink: same hue, at least as saturated, modest shift. Anything
        // else (a highlight drifting to grey, white drifting pink) keeps its cluster colour.
        let co = (o.a * o.a + o.b * o.b).sqrt();
        let cn = (nl.a * nl.a + nl.b * nl.b).sqrt();
        let hue_ok = co < 0.03 && cn < 0.03 && nl.l < o.l && o.l < 0.5
            || (co >= 0.03 && cn >= co && (o.a * nl.a + o.b * nl.b) / (co * cn) > 0.94);
        if !hue_ok || crate::palette::perceptual_dist(o, nl) > 0.16 {
            continue;
        }
        palette.colors[l] = c;
        palette.oklab[l] = nl;
    }
}

/// Compares a choice of labels with the picture: inks painted as flat areas and blurred like the
/// picture is must give its pixels. Every guess of the cleanup has to pass here, so that it can
/// simplify a drawing but never paint something the picture does not show.
struct Evidence<'a> {
    w: usize,
    h: usize,
    rgb: &'a [Rgba8],
    palette: &'a Palette,
    reach: isize,
    kernel: Vec<f32>,
    stamp: Vec<u32>,
    turn: u32,
}

impl<'a> Evidence<'a> {
    fn new(w: usize, h: usize, rgb: &'a [Rgba8], palette: &'a Palette) -> Self {
        // The blur of an ordinary picture: about 0.6 pixels.
        let sigma = 0.6 * crate::style::raw_scale() as f32;
        let reach = (2.0 * sigma).ceil() as isize;
        let mut kernel = Vec::new();
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                kernel.push((-((dx * dx + dy * dy) as f32) / (2.0 * sigma * sigma)).exp());
            }
        }
        Evidence { w, h, rgb, palette, reach, kernel, stamp: vec![0; w * h], turn: 0 }
    }

    /// Squared error around the pixels of a component with its present labels and with new ones.
    fn compare(&mut self, labels: &[u16], pixels: &[u32], inside: impl Fn(usize) -> bool, new: impl Fn(usize) -> u16) -> (f32, f32) {
        self.turn += 1;
        let (w, h, r) = (self.w as isize, self.h as isize, self.reach);
        let mut sum = (0.0f32, 0.0f32);
        for &p in pixels {
            let (px, py) = (p as isize % w, p as isize / w);
            for (ox, oy) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (x, y) = (px + ox, py + oy);
                if x < 0 || y < 0 || x >= w || y >= h {
                    continue;
                }
                let i = (y * w + x) as usize;
                if self.stamp[i] == self.turn || labels[i] == TRANSPARENT_LABEL {
                    continue;
                }
                self.stamp[i] = self.turn;
                let (mut a, mut b, mut total) = ([0f32; 3], [0f32; 3], 0f32);
                let mut k = 0;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let g = self.kernel[k];
                        k += 1;
                        let j = ((y + dy).clamp(0, h - 1) * w + (x + dx).clamp(0, w - 1)) as usize;
                        let l = labels[j];
                        if l == TRANSPARENT_LABEL {
                            continue;
                        }
                        let old = rgb_f(self.palette.colors[l as usize]);
                        let now = if inside(j) { rgb_f(self.palette.colors[new(j) as usize]) } else { old };
                        total += g;
                        for c in 0..3 {
                            a[c] += g * old[c];
                            b[c] += g * now[c];
                        }
                    }
                }
                let t = rgb_f(self.rgb[i]);
                for c in 0..3 {
                    sum.0 += (a[c] / total - t[c]).powi(2);
                    sum.1 += (b[c] / total - t[c]).powi(2);
                }
            }
        }
        sum
    }
}

/// Content-aware cleanup of the label map. Flat areas end up split into small islands of
/// near-identical shades (compression blotches, film grain, gradient dithering) which read as
/// stains and "watercolour" mottling. Small, low-contrast islands are absorbed into their most
/// similar neighbour; small islands that contrast strongly with everything around them (pupils,
/// highlights, dots, rivets) are real detail and stay.
fn merge_minor_regions(
    labels: &mut [u16],
    flat_rgb: &[Rgba8],
    w: usize,
    h: usize,
    palette: &Palette,
    protected: &[bool],
) {
    let n = w * h;
    let mut comp = vec![u32::MAX; n];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut ev = Evidence::new(w, h, flat_rgb, palette);
    for _pass in 0..3 {
        comp.fill(u32::MAX);
        let mut areas: Vec<u32> = Vec::new();
        let mut interior: Vec<u32> = Vec::new();
        let mut comp_label: Vec<u16> = Vec::new();
        for start in 0..n {
            if comp[start] != u32::MAX || labels[start] == TRANSPARENT_LABEL {
                continue;
            }
            let id = areas.len() as u32;
            let lab = labels[start];
            let (mut area, mut inner) = (0u32, 0u32);
            comp[start] = id;
            queue.push_back(start);
            while let Some(pos) = queue.pop_front() {
                area += 1;
                let x = pos % w;
                let y = pos / w;
                let mut all_same = true;
                for nopt in [
                    (x > 0).then(|| pos - 1),
                    (x + 1 < w).then(|| pos + 1),
                    (y > 0).then(|| pos - w),
                    (y + 1 < h).then(|| pos + w),
                ]
                .into_iter()
                .flatten()
                {
                    if labels[nopt] == lab {
                        if comp[nopt] == u32::MAX {
                            comp[nopt] = id;
                            queue.push_back(nopt);
                        }
                    } else {
                        all_same = false;
                    }
                }
                if all_same {
                    inner += 1;
                }
            }
            areas.push(area);
            interior.push(inner);
            comp_label.push(lab);
            let _ = id;
        }
        // Same-label window counts per component. "Deep" pixels have a whole (6s+1)^2 window of
        // their own label: components with almost none are bands at most ~6 source px wide
        // (soft glows, gradient transitions). At 2x the 1px interior test also widens.
        let window_counts = |r: usize| -> Vec<u32> {
            let mut hrun = vec![false; n];
            for y in 0..h {
                for x in r..w.saturating_sub(r) {
                    let i = y * w + x;
                    let l = labels[i];
                    hrun[i] = (1..=r).all(|d| labels[i - d] == l && labels[i + d] == l);
                }
            }
            let mut cnt = vec![0u32; areas.len()];
            for y in r..h.saturating_sub(r) {
                for x in 0..w {
                    let i = y * w + x;
                    if !hrun[i] || comp[i] == u32::MAX {
                        continue;
                    }
                    let l = labels[i];
                    if (1..=r).all(|d| hrun[i - d * w] && hrun[i + d * w] && labels[i - d * w] == l && labels[i + d * w] == l) {
                        cnt[comp[i] as usize] += 1;
                    }
                }
            }
            cnt
        };
        let px_scale = crate::style::scale();
        let deep_cnt = window_counts(3 * px_scale);
        if px_scale > 1 {
            interior = window_counts(px_scale);
        }
        let band = |c: usize| deep_cnt[c] * 12 < areas[c];
        let mut prot_cnt = vec![0u32; areas.len()];
        for i in 0..n {
            if protected[i] && comp[i] != u32::MAX {
                prot_cnt[comp[i] as usize] += 1;
            }
        }
        // Border lengths between components (only for small ones, which are the candidates).
        let small_max = 3000u32;
        let mut borders: crate::HashMap<(u32, u32), u32> = Default::default();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let ci = comp[i];
                if ci == u32::MAX {
                    continue;
                }
                for j in [(x + 1 < w).then(|| i + 1), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                    let cj = comp[j];
                    if cj == u32::MAX || cj == ci {
                        continue;
                    }
                    let cand = |c: u32| areas[c as usize] <= small_max || band(c as usize);
                    if cand(ci) {
                        *borders.entry((ci, cj)).or_default() += 1;
                    }
                    if cand(cj) {
                        *borders.entry((cj, ci)).or_default() += 1;
                    }
                }
            }
        }
        let mut nbrs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); areas.len()];
        for (&(a, b), &len) in &borders {
            nbrs[a as usize].push((b, len));
        }
        // Pixels of each component, one after the other.
        let mut first = vec![0usize; areas.len() + 1];
        for (k, &a) in areas.iter().enumerate() {
            first[k + 1] = first[k] + a as usize;
        }
        let mut fill = first.clone();
        let mut pixels = vec![0u32; first[areas.len()]];
        for (i, &c) in comp.iter().enumerate() {
            if c != u32::MAX {
                pixels[fill[c as usize]] = i as u32;
                fill[c as usize] += 1;
            }
        }
        // The darkest quarter of a component's pixels: what the picture shows of its ink.
        let darkest = |c: usize| -> [f32; 3] {
            let mut px: Vec<[f32; 3]> = pixels[first[c]..first[c + 1]].iter().map(|&i| rgb_f(flat_rgb[i as usize])).collect();
            px.sort_by(|a, b| luma(*a).total_cmp(&luma(*b)));
            px.truncate((px.len() / 4).max(1));
            [0, 1, 2].map(|k| px.iter().map(|p| p[k]).sum::<f32>() / px.len() as f32)
        };
        let mut target: Vec<Option<u16>> = vec![None; areas.len()];
        // Another ink must explain the pixels at least as well as the present one. Giving in to a
        // neighbour may cost a little for every pixel of outline that it saves.
        let better = |ev: &mut Evidence, c: usize, to: u16, spare: f32| {
            let (now, then) = ev.compare(labels, &pixels[first[c]..first[c + 1]], |j| comp[j] == c as u32, |_| to);
            let edge: u32 = nbrs[c].iter().map(|e| e.1).sum();
            then <= now + spare * edge as f32
        };
        let mut dissolve: Vec<(u32, u16, u16)> = Vec::new();
        let mut changed = false;
        for c in 0..areas.len() {
            let area = areas[c];
            let area_eq = area;
            // Traced drawing lines are structure, never cleanup material.
            if prot_cnt[c] * 2 >= area {
                continue;
            }
            let thin = interior[c] * 5 < area;
            let is_band = band(c);
            if (area > small_max && !is_band) || nbrs[c].is_empty() {
                continue;
            }
            let lab = comp_label[c];
            let mut best: Option<(u16, f32, u32)> = None;
            let mut min_d = f32::MAX;
            for &(nb, len) in &nbrs[c] {
                let nl = comp_label[nb as usize];
                let d = merge_dist(palette, lab, nl);
                min_d = min_d.min(d);
                let closer = match best {
                    None => true,
                    Some((_, bd, bl)) => d < bd - 0.01 || (d <= bd + 0.01 && len > bl),
                };
                if closer {
                    best = Some((nl, d, len));
                }
            }
            let Some((nl, d, _)) = best else { continue };
            // Thin ribbon whose ink is just a mix of the two inks on either side: an
            // anti-aliasing / JPEG fringe (jagged lettering, dull halo along strokes). Dissolve
            // it pixel by pixel into the two sides.
            if (thin || is_band) && nbrs[c].len() >= 2 {
                let mut bl: Vec<(u16, u32)> = Vec::new();
                for &(nb, len) in &nbrs[c] {
                    let l = comp_label[nb as usize];
                    match bl.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += len,
                        None => bl.push((l, len)),
                    }
                }
                bl.sort_by(|a, b| b.1.cmp(&a.1));
                let total: u32 = bl.iter().map(|e| e.1).sum();
                // A fringe separates different inks (check pairs among top 3 border labels so
                // 3-way border ribbons also dissolve); a line drawn on one background stays.
                let mut matched_pair: Option<(u16, u16)> = None;
                let top_n = bl.len().min(3);
                'ribbon_pair: for i in 0..top_n {
                    for j in (i + 1)..top_n {
                        if bl[j].1 * 20 < total * 3 || (bl[i].1 + bl[j].1) * 20 < total * 11 {
                            continue;
                        }
                        let ca = palette.colors[bl[i].0 as usize];
                        let cb = palette.colors[bl[j].0 as usize];
                        let ct = palette.colors[lab as usize];
                        let lin_t = solve_srgb_coverage(ct, ca, cb);
                        let t = gamma_blend_t(ct, ca, cb)
                            .or_else(|| crate::palette::edge_transition_blend(ct, ca, cb).filter(|&(_, e)| e <= 26.0).map(|(t, _)| t))
                            .or_else(|| {
                                ((0.06..=0.94).contains(&lin_t)
                                    && srgb_dist_sq(ct, srgb_linear_blend(ca, cb, lin_t)) <= 28 * 28 * 3)
                                    .then_some(lin_t)
                            });
                        let near_side = merge_dist(palette, lab, bl[i].0).min(merge_dist(palette, lab, bl[j].0));
                        let hugs_both = bl[j].1 * 3 >= total;
                        if t.is_some() && (thin || (near_side < 0.12 && hugs_both)) {
                            matched_pair = Some((bl[i].0, bl[j].0));
                            break 'ribbon_pair;
                        }
                    }
                }
                if let Some((a, b)) = matched_pair {
                    if {
                        let side = |j: usize| {
                            let share = crate::palette::edge_transition_blend(
                                flat_rgb[j],
                                palette.colors[a as usize],
                                palette.colors[b as usize],
                            )
                            .map_or_else(
                                || gamma_project(flat_rgb[j], palette.colors[a as usize], palette.colors[b as usize]),
                                |(t, _)| t,
                            );
                            if share >= 0.5 { a } else { b }
                        };
                        let (now, then) = ev.compare(labels, &pixels[first[c]..first[c + 1]], |j| comp[j] == c as u32, side);
                        then <= now + SPARE * total as f32
                    } {
                        dissolve.push((c as u32, a, b));
                        changed = true;
                        continue;
                    }
                }
            }
            // Thin stroke of a pure ink seen at partial coverage over its background (a 1px
            // yellow line read as dull olive): give it back its real ink.
            let chroma = {
                let o = palette.oklab[lab as usize];
                (o.a * o.a + o.b * o.b).sqrt()
            };
            let crumb = area_eq < 20 && interior[c] * 6 < area;
            // Cartoons: thin white keylines (rings around stickers, skull outlines, eye glints)
            // read as cream/grey where they mix with the colour beside them. Recover the white.
            if crate::style::get() == crate::style::Style::Cartoon && interior[c] * 4 < area && area_eq <= 4000 {
                let ot = palette.oklab[lab as usize];
                let mut best: Option<(u16, f32)> = None;
                let total: u32 = nbrs[c].iter().map(|e| e.1).sum();
                for (pi, op) in palette.oklab.iter().enumerate() {
                    let pi = pi as u16;
                    let p_ch = (op.a * op.a + op.b * op.b).sqrt();
                    if pi == lab || op.l < 0.93 || p_ch > 0.03 || op.l < ot.l + 0.04 {
                        continue;
                    }
                    // Beside white already, a light line is a line, not faded white; and a crumb
                    // touching it says nothing about what it is mixed with.
                    let on_white: u32 = nbrs[c].iter().filter(|e| comp_label[e.0 as usize] == pi).map(|e| e.1).sum();
                    if on_white * 2 > total {
                        continue;
                    }
                    for &(nb, len) in &nbrs[c] {
                        let bgl = comp_label[nb as usize];
                        if len * 6 < total {
                            continue;
                        }
                        if bgl == pi || palette.oklab[bgl as usize].l > ot.l {
                            continue;
                        }
                        if let Some(t) = gamma_blend_t_tol(palette.colors[lab as usize], palette.colors[pi as usize], palette.colors[bgl as usize], 24.0) {
                            if t >= 0.45 && best.map_or(true, |(_, bt)| t > bt) {
                                best = Some((pi, t));
                            }
                        }
                    }
                }
                if let Some((pi, _)) = best.filter(|b| better(&mut ev, c, b.0, 0.0)) {
                    target[c] = Some(pi);
                    changed = true;
                    continue;
                }
            }
            // Small dark glyph/stroke seen at partial coverage (fine print, hatching): grey
            // that is really a darker ink mixed with the lighter surface around it. Give it
            // the ink so text stays legible instead of fading to grey crumbs.
            if area_eq <= 1500 && interior[c] * 3 < area {
                let mut bl: Vec<(u16, u32)> = Vec::new();
                for &(nb, len) in &nbrs[c] {
                    let l = comp_label[nb as usize];
                    match bl.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += len,
                        None => bl.push((l, len)),
                    }
                }
                bl.sort_by(|a, b| b.1.cmp(&a.1));
                let bg = bl[0].0;
                let ot = palette.oklab[lab as usize];
                let ob = palette.oklab[bg as usize];
                // Print on a light ground (paper, labels, white panels) only; photographic
                // grey strokes on mid-tone skin keep their tone.
                if ob.l > ot.l + 0.1 && ob.l > 0.85 {
                    let ct = darkest(c);
                    // A stroke wider than the blur shows its full ink somewhere; only a narrower
                    // one can be a darker ink that faded.
                    let edge: u32 = bl.iter().map(|e| e.1).sum();
                    let width = 2.0 * area as f32 / edge.max(1) as f32 / px_scale as f32;
                    let need = (0.6 * (width / 1.7).min(1.0)).max(0.3);
                    let cbg = palette.colors[bg as usize];
                    let mut ink: Option<(u16, f32)> = None;
                    // Print that is faint all over was drawn faint.
                    let visible = luma(rgb_f(cbg)) - luma(ct) >= 60.0;
                    for (pi, &cp) in palette.colors.iter().enumerate().filter(|_| visible) {
                        let pi = pi as u16;
                        if pi == lab || pi == bg || palette.oklab[pi as usize].l > ot.l - 0.1 {
                            continue;
                        }
                        let v = [cbg.r as f32 - cp.r as f32, cbg.g as f32 - cp.g as f32, cbg.b as f32 - cp.b as f32];
                        let pv = [ct[0] - cp.r as f32, ct[1] - cp.g as f32, ct[2] - cp.b as f32];
                        let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                        if vv < 1.0 {
                            continue;
                        }
                        let s_ = ((pv[0] * v[0] + pv[1] * v[1] + pv[2] * v[2]) / vv).clamp(0.0, 1.0);
                        let e = (0..3).map(|k| (pv[k] - s_ * v[k]).powi(2)).sum::<f32>().sqrt();
                        let cov = 1.0 - s_;
                        // Same ink family only: grey print on paper, or the same hue darker.
                        let op = palette.oklab[pi as usize];
                        let ct_ch = (ot.a * ot.a + ot.b * ot.b).sqrt();
                        let p_ch = (op.a * op.a + op.b * op.b).sqrt();
                        // Grey fine print only: a coloured thin line (blush swirl, glow) at the
                        // same hue is usually that colour on purpose, not a darker ink faded.
                        let hue_ok = ct_ch < 0.035 && p_ch < 0.06;
                        if hue_ok && cov >= need && e <= 22.0 * 1.732 && ink.map_or(true, |(_, be)| e < be) {
                            ink = Some((pi, e));
                        }
                    }
                    if let Some((pi, _)) = ink.filter(|b| better(&mut ev, c, b.0, 0.0)) {
                        target[c] = Some(pi);
                        changed = true;
                        continue;
                    }
                }
            }
            if thin && area_eq <= 1800 && chroma > 0.06 && !crumb && area <= small_max {
                let mut bl: Vec<(u16, u32)> = Vec::new();
                for &(nb, len) in &nbrs[c] {
                    let l = comp_label[nb as usize];
                    match bl.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += len,
                        None => bl.push((l, len)),
                    }
                }
                bl.sort_by(|a, b| b.1.cmp(&a.1));
                let edge_total: u32 = bl.iter().map(|e| e.1).sum();
                let ct = palette.colors[lab as usize];
                let mut ink: Option<(u16, f32)> = None;
                for &(bg, bg_len) in bl.iter().take(3) {
                    if bg_len * 6 < edge_total {
                        continue;
                    }
                    let cbg = palette.colors[bg as usize];
                    for (pi, &cp) in palette.colors.iter().enumerate() {
                        let pi = pi as u16;
                        if pi == bg || pi == lab {
                            continue;
                        }
                        let op = palette.oklab[pi as usize];
                        let cp_chroma = (op.a * op.a + op.b * op.b).sqrt();
                        if cp_chroma < chroma + 0.025 {
                            continue; // recovering an ink must make the stroke more vivid
                        }
                        let ot = palette.oklab[lab as usize];
                        if (ot.a * op.a + ot.b * op.b) / (chroma * cp_chroma) < 0.94 {
                            continue; // ...of the same hue
                        }
                        let t_opt = crate::palette::edge_transition_blend(ct, cp, cbg)
                            .filter(|&(_, e)| e <= 45.0)
                            .map(|(t, _)| t)
                            .or_else(|| gamma_blend_t_tol(ct, cp, cbg, 45.0));
                        if let Some(t) = t_opt {
                            if t >= 0.35 && merge_dist(palette, pi, bg) > merge_dist(palette, lab, bg) + 0.08 {
                                if ink.map_or(true, |(_, bt)| t > bt) {
                                    ink = Some((pi, t));
                                }
                            }
                        }
                    }
                }
                if let Some((pi, _)) = ink.filter(|b| {
                    let touches_pi = nbrs[c].iter().any(|&(nb, _)| comp_label[nb as usize] == b.0);
                    touches_pi || better(&mut ev, c, b.0, SPARE * 0.6)
                }) {
                    target[c] = Some(pi);
                    changed = true;
                    continue;
                }
            }
            if area_eq > 480 {
                continue;
            }
            // Low-contrast grain/brush mottling with no real drawn edge along its border.
            if d <= 0.105 && min_d <= 0.25 {
                let mut step_sum = 0.0f32;
                let mut step_cnt = 0u32;
                for &p_idx in &pixels[first[c]..first[c + 1]] {
                    let pi = p_idx as usize;
                    let c_px = rgb_f(flat_rgb[pi]);
                    for j in around(pi, w, h) {
                        if labels[j] == nl {
                            let n_px = rgb_f(flat_rgb[j]);
                            step_sum += (0..3).map(|k| (c_px[k] - n_px[k]).powi(2)).sum::<f32>().sqrt();
                            step_cnt += 1;
                        }
                    }
                }
                let border_step = if step_cnt > 0 { step_sum / step_cnt as f32 } else { 999.0 };
                if border_step < 24.0
                    && ((area_eq <= 90 && d <= 0.085 && border_step < 18.0)
                        || better(&mut ev, c, nl, SPARE * 2.2))
                {
                    target[c] = Some(nl);
                    changed = true;
                    continue;
                }
            }
            if area_eq > 400 {
                continue;
            }
            let mut tol = if area_eq < 12 {
                0.16
            } else if area_eq < 40 {
                0.11
            } else if area_eq < 120 {
                0.08
            } else {
                0.055
            };
            if thin {
                tol += 0.04;
            }
            // Tiny coreless beads along complementary chromatic borders (e.g. Red <-> Blue)
            // caused by subtractive/channel-phase darkening between the two inks.
            if area_eq < 24 && interior[c] == 0 && nbrs[c].len() >= 2 {
                let mut bl: Vec<(u16, u32)> = Vec::new();
                for &(nb, len) in &nbrs[c] {
                    let l = comp_label[nb as usize];
                    match bl.iter_mut().find(|e| e.0 == l) {
                        Some(e) => e.1 += len,
                        None => bl.push((l, len)),
                    }
                }
                bl.sort_by(|a, b| b.1.cmp(&a.1));
                let edge_sum: u32 = bl.iter().map(|e| e.1).sum();
                if bl.len() >= 2 && (bl[0].1 + bl[1].1) * 10 >= edge_sum * 7 {
                    let (la, lb) = (bl[0].0, bl[1].0);
                    let (oa, ob) = (palette.oklab[la as usize], palette.oklab[lb as usize]);
                    let (ca, cb) = (palette.colors[la as usize], palette.colors[lb as usize]);
                    let ct = palette.colors[lab as usize];
                    let ch_a = (oa.a * oa.a + oa.b * oa.b).sqrt();
                    let ch_b = (ob.a * ob.a + ob.b * ob.b).sqrt();
                    let in_box = (ct.r as i32) >= ca.r.min(cb.r) as i32 - 18
                        && (ct.r as i32) <= ca.r.max(cb.r) as i32 + 18
                        && (ct.g as i32) >= ca.g.min(cb.g) as i32 - 18
                        && (ct.g as i32) <= ca.g.max(cb.g) as i32 + 18
                        && (ct.b as i32) >= ca.b.min(cb.b) as i32 - 18
                        && (ct.b as i32) <= ca.b.max(cb.b) as i32 + 18;
                    if ch_a > 0.07 && ch_b > 0.07 && (oa.a * ob.a + oa.b * ob.b) < 0.0 && in_box {
                        dissolve.push((c as u32, la, lb));
                        changed = true;
                        continue;
                    }
                }
            }
            // Small, coreless crumbs (ringing / grain beside strong edges): only a genuinely
            // bright-on-dark or dark-on-bright dot survives.
            if area_eq < 20 && interior[c] * 6 < area {
                if min_d > 0.6 || !better(&mut ev, c, nl, CRUMB) {
                    continue;
                }
                target[c] = Some(nl);
                changed = true;
                continue;
            }
            // Strong contrast to every neighbour: deliberate detail, keep it (tiny specks need
            // more contrast: grey JPEG ringing beside dark ink is not a highlight).
            if area_eq >= 3 && min_d > if area_eq < 12 { 0.45 } else { 0.3 } {
                continue;
            }
            if d <= tol && better(&mut ev, c, nl, SPARE) {
                target[c] = Some(nl);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut dis_map: crate::HashMap<u32, (u16, u16)> = Default::default();
        for (c, a, b) in dissolve {
            dis_map.insert(c, (a, b));
        }
        for i in 0..n {
            let c = comp[i];
            if c != u32::MAX {
                if let Some(nl) = target[c as usize] {
                    labels[i] = nl;
                } else if let Some(&(a, b)) = dis_map.get(&c) {
                    let ca = palette.colors[a as usize];
                    let cb = palette.colors[b as usize];
                    let t = crate::palette::edge_transition_blend(flat_rgb[i], ca, cb)
                        .map_or_else(|| gamma_project(flat_rgb[i], ca, cb), |(t, _)| t);
                    labels[i] = if t >= 0.5 { a } else { b };
                }
            }
        }
    }
}

/// Coverage of `a` when `px` is read as a gamma-space mix of `a` and `b` (0..1).
fn gamma_project(px: Rgba8, a: Rgba8, b: Rgba8) -> f32 {
    let v = [b.r as f32 - a.r as f32, b.g as f32 - a.g as f32, b.b as f32 - a.b as f32];
    let p = [px.r as f32 - a.r as f32, px.g as f32 - a.g as f32, px.b as f32 - a.b as f32];
    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if vv < 1.0 {
        return 1.0;
    }
    let s = ((p[0] * v[0] + p[1] * v[1] + p[2] * v[2]) / vv).clamp(0.0, 1.0);
    1.0 - s
}

/// `Some(coverage)` when `px` lies (within tolerance) on the gamma-space segment a..b.
fn gamma_blend_t(px: Rgba8, a: Rgba8, b: Rgba8) -> Option<f32> {
    gamma_blend_t_tol(px, a, b, 28.0)
}

fn gamma_blend_t_tol(px: Rgba8, a: Rgba8, b: Rgba8, tol: f32) -> Option<f32> {
    let t = gamma_project(px, a, b);
    let s = 1.0 - t;
    let e = [
        a.r as f32 + s * (b.r as f32 - a.r as f32) - px.r as f32,
        a.g as f32 + s * (b.g as f32 - a.g as f32) - px.g as f32,
        a.b as f32 + s * (b.b as f32 - a.b as f32) - px.b as f32,
    ];
    if (0.03..=0.97).contains(&t) && e[0] * e[0] + e[1] * e[1] + e[2] * e[2] <= tol * tol * 3.0 {
        Some(t)
    } else {
        None
    }
}

/// Computes the 0.5-isoline sub-pixel offset in `[-0.48, +0.48]` from the grid crack
/// between pixel `(x1, y1)` (label `l1`) and pixel `(x2, y2)` (label `l2`), using
/// alpha-channel coverage against `TRANSPARENT_LABEL` or gamma-encoded sRGB linear-blend coverage.
///
/// Positive return shifts the boundary toward `(x2, y2)`; negative shifts toward `(x1, y1)`.
pub fn subpixel_crossing(
    img: &RasterImage,
    palette: &Palette,
    x1: usize,
    y1: usize,
    l1: u16,
    x2: usize,
    y2: usize,
    l2: u16,
    is_pixel_mode: bool,
) -> f64 {
    if is_pixel_mode || l1 == l2 {
        return 0.0;
    }
    let raw1 = pixel_rgba(img, x1, y1);
    let raw2 = pixel_rgba(img, x2, y2);

    if l1 == TRANSPARENT_LABEL {
        let t1 = raw1.a as f64 / 255.0;
        let t2 = 1.0 - (raw2.a as f64 / 255.0);
        return (t2 - t1).clamp(-0.48, 0.48);
    }
    if l2 == TRANSPARENT_LABEL {
        let t1 = 1.0 - (raw1.a as f64 / 255.0);
        let t2 = raw2.a as f64 / 255.0;
        return (t2 - t1).clamp(-0.48, 0.48);
    }

    let c1 = palette.colors[l1 as usize];
    let c2 = palette.colors[l2 as usize];
    let p1 = if raw1.a == 255 {
        raw1
    } else {
        composite_on_white(raw1)
    };
    let p2 = if raw2.a == 255 {
        raw2
    } else {
        composite_on_white(raw2)
    };

    let t1 = solve_srgb_coverage(p1, c2, c1);
    let t2 = solve_srgb_coverage(p2, c1, c2);

    let b1 = srgb_linear_blend(c2, c1, t1);
    let b2 = srgb_linear_blend(c1, c2, t2);
    if srgb_dist_sq(p1, b1) <= 45 * 45 * 3 && srgb_dist_sq(p2, b2) <= 45 * 45 * 3 {
        return (t2 as f64 - t1 as f64).clamp(-0.48, 0.48);
    }
    if let (Some((f1, e1)), Some((f2, e2))) = (
        crate::palette::edge_transition_blend(p1, c2, c1),
        crate::palette::edge_transition_blend(p2, c1, c2),
    ) {
        if e1 <= 34.0 && e2 <= 34.0 {
            return (f2 as f64 - f1 as f64).clamp(-0.48, 0.48);
        }
    }
    0.0
}

/// Computes the Marching-Squares 0.5-isoline crossing point `(point, is_crisp_binary)` for a
/// unit crack segment `(vx0, vy0) -> (vx1, vy1)` on the `(W+1) x (H+1)` pixel-corner grid.
pub fn crack_isoline_point(
    img: &RasterImage,
    lm: &LabelMap,
    palette: &Palette,
    vx0: usize,
    vy0: usize,
    vx1: usize,
    vy1: usize,
    is_pixel_mode: bool,
) -> (Point, bool) {
    if vy0 == vy1 {
        // Horizontal crack on y = vy0, spanning [x, x+1]
        let y = vy0;
        let x = vx0.min(vx1);
        if is_pixel_mode || y == 0 || y == lm.height {
            return (Point::new(x as f64 + 0.5, y as f64), true);
        }
        let l_up = lm.get(x, y - 1);
        let l_dn = lm.get(x, y);
        if l_up == l_dn {
            return (Point::new(x as f64 + 0.5, y as f64), true);
        }

        let (f_up, f_dn, valid) = pair_coverages(img, palette, x, y - 1, l_up, x, y, l_dn);
        if !valid {
            return (Point::new(x as f64 + 0.5, y as f64), true);
        }
        let is_crisp = f_up >= 0.96 && f_dn <= 0.04;
        let mut offset = (f_up + f_dn - 1.0).clamp(-0.48, 0.48);
        // Positive offset moves the boundary down (grows the upper pixel's region).
        offset = min_width_clamp(lm, x, y - 1, x, y, offset);
        (Point::new(x as f64 + 0.5, y as f64 + offset), is_crisp)
    } else {
        // Vertical crack on x = vx0, spanning [y, y+1]
        let x = vx0;
        let y = vy0.min(vy1);
        if is_pixel_mode || x == 0 || x == lm.width {
            return (Point::new(x as f64, y as f64 + 0.5), true);
        }
        let l_lt = lm.get(x - 1, y);
        let l_rt = lm.get(x, y);
        if l_lt == l_rt {
            return (Point::new(x as f64, y as f64 + 0.5), true);
        }

        let (f_lt, f_rt, valid) = pair_coverages(img, palette, x - 1, y, l_lt, x, y, l_rt);
        if !valid {
            return (Point::new(x as f64, y as f64 + 0.5), true);
        }
        let is_crisp = f_lt >= 0.96 && f_rt <= 0.04;
        let mut offset = (f_lt + f_rt - 1.0).clamp(-0.48, 0.48);
        offset = min_width_clamp(lm, x - 1, y, x, y, offset);
        (Point::new(x as f64 + offset, y as f64 + 0.5), is_crisp)
    }
}

/// Offset convention: positive grows the first pixel's region into the second. A traced line
/// pixel may grow but never shrink.
fn min_width_clamp(lm: &LabelMap, x1: usize, y1: usize, x2: usize, y2: usize, offset: f64) -> f64 {
    if lm.line_mask.is_empty() {
        return offset;
    }
    let a = lm.line_mask[y1 * lm.width + x1];
    let b = lm.line_mask[y2 * lm.width + x2];
    match (a, b) {
        (true, false) => offset.max(0.0),
        (false, true) => offset.min(0.0),
        _ => offset,
    }
}

/// Returns `(coverage_of_l1_at_p1, coverage_of_l1_at_p2, is_consistent)`.
fn pair_coverages(
    img: &RasterImage,
    palette: &Palette,
    x1: usize,
    y1: usize,
    l1: u16,
    x2: usize,
    y2: usize,
    l2: u16,
) -> (f64, f64, bool) {
    let raw1 = pixel_rgba(img, x1, y1);
    let raw2 = pixel_rgba(img, x2, y2);

    if l2 == TRANSPARENT_LABEL {
        return (raw1.a as f64 / 255.0, raw2.a as f64 / 255.0, true);
    }
    if l1 == TRANSPARENT_LABEL {
        return (
            1.0 - raw1.a as f64 / 255.0,
            1.0 - raw2.a as f64 / 255.0,
            true,
        );
    }

    let c1 = palette.colors[l1 as usize];
    let c2 = palette.colors[l2 as usize];
    let p1 = if raw1.a == 255 {
        raw1
    } else {
        composite_on_white(raw1)
    };
    let p2 = if raw2.a == 255 {
        raw2
    } else {
        composite_on_white(raw2)
    };

    let f1 = solve_srgb_coverage(p1, c1, c2);
    let f2 = solve_srgb_coverage(p2, c1, c2);
    let b1 = srgb_linear_blend(c1, c2, f1);
    let b2 = srgb_linear_blend(c1, c2, f2);

    let ok = srgb_dist_sq(p1, b1) <= 45 * 45 * 3 && srgb_dist_sq(p2, b2) <= 45 * 45 * 3;
    if ok {
        return (f1 as f64, f2 as f64, true);
    }
    if let (Some((y1, e1)), Some((y2, e2))) = (
        crate::palette::edge_transition_blend(p1, c1, c2),
        crate::palette::edge_transition_blend(p2, c1, c2),
    ) {
        if e1 <= 34.0 && e2 <= 34.0 {
            return (y1 as f64, y2 as f64, true);
        }
    }
    (f1 as f64, f2 as f64, false)
}

/// Majority (mode) filter for photographic / grainy inputs: smooths ragged, mottled borders
/// between neighbouring tones of the same surface (skin, cloth) so they read as clean
/// posterised shapes instead of watercolour stains. Only relabels toward similar tones, so
/// ink lines, eyes and other high-contrast edges are untouched.
pub fn smooth_tone_boundaries(lm: &mut LabelMap, palette: &Palette, iterations: usize) {
    let w = lm.width;
    let h = lm.height;
    let k = palette.colors.len();
    let mut counts = vec![0u16; k];
    for _ in 0..iterations {
        let src = lm.labels.clone();
        let mut changed = 0usize;
        for y in 2..h.saturating_sub(2) {
            for x in 2..w.saturating_sub(2) {
                let i = y * w + x;
                let cur = src[i];
                if cur == TRANSPARENT_LABEL {
                    continue;
                }
                // Skip interior pixels quickly.
                if src[i - 1] == cur && src[i + 1] == cur && src[i - w] == cur && src[i + w] == cur
                    && src[i - 2] == cur && src[i + 2] == cur && src[i - 2 * w] == cur && src[i + 2 * w] == cur
                {
                    continue;
                }
                counts.fill(0);
                let mut trans = false;
                for dy in 0..5 {
                    let row = (y + dy - 2) * w;
                    for dx in 0..5 {
                        let l = src[row + x + dx - 2];
                        if l == TRANSPARENT_LABEL {
                            trans = true;
                        } else {
                            counts[l as usize] += 1;
                        }
                    }
                }
                if trans {
                    continue;
                }
                let (best, bc) = counts
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, &c)| c)
                    .map(|(i, &c)| (i as u16, c))
                    .unwrap();
                let d_nb = merge_dist(palette, cur, best);
                let need = if d_nb < 0.11 { 13 } else { 15 };
                if best != cur && bc >= need && d_nb < 0.13 {
                    lm.labels[i] = best;
                    changed += 1;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
}

fn is_ink_colour(palette: &Palette, l: u16) -> bool {
    let o = palette.oklab[l as usize];
    o.l < 0.34 && (o.a * o.a + o.b * o.b).sqrt() < 0.045
}

/// Line-art pass. Drawn outlines are one ink, but anti-aliasing and compression split a
/// stroke into several near-black shades and break it wherever it thins out, which renders
/// as dashed, multi-coloured, spiky outlines. Here every thin dark stroke is repainted with a
/// single ink colour and small gaps along a stroke are bridged with pixels that are visibly
/// darkened by the ink, so outlines come out continuous and uniform.
fn unify_ink_lines(labels: &mut [u16], flat_rgb: &[Rgba8], w: usize, h: usize, palette: &Palette) {
    let n = w * h;
    if w < 5 || h < 5 {
        return;
    }
    // Stroke pixels: dark-ink labelled pixels within 2px of another label.
    let near_boundary = |labels: &[u16], i: usize| -> bool {
        let x = i % w;
        let y = i / w;
        let l = labels[i];
        let r = 2 * crate::style::scale();
        for ny in y.saturating_sub(r)..(y + r + 1).min(h) {
            for nx in x.saturating_sub(r)..(x + r + 1).min(w) {
                if labels[ny * w + nx] != l {
                    return true;
                }
            }
        }
        false
    };
    // Components of ink-coloured labels, classified thin (stroke) or thick (fill).
    let mut comp = vec![u32::MAX; n];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut members: Vec<usize> = Vec::new();
    let mut thin_comps: Vec<Vec<usize>> = Vec::new();
    let mut stroke_weight = vec![0u64; palette.colors.len()];
    for start in 0..n {
        let l = labels[start];
        if comp[start] != u32::MAX || l == TRANSPARENT_LABEL || !is_ink_colour(palette, l) {
            continue;
        }
        members.clear();
        comp[start] = 0;
        queue.push_back(start);
        while let Some(pos) = queue.pop_front() {
            members.push(pos);
            let x = pos % w;
            let y = pos / w;
            for nopt in [
                (x > 0).then(|| pos - 1),
                (x + 1 < w).then(|| pos + 1),
                (y > 0).then(|| pos - w),
                (y + 1 < h).then(|| pos + w),
            ]
            .into_iter()
            .flatten()
            {
                if comp[nopt] == u32::MAX && labels[nopt] == l {
                    comp[nopt] = 0;
                    queue.push_back(nopt);
                }
            }
        }
        let edge = members.iter().filter(|&&i| near_boundary(labels, i)).count();
        if edge * 4 >= members.len() * 3 {
            stroke_weight[l as usize] += members.len() as u64;
            thin_comps.push(members.clone());
        }
    }
    let Some(ink) = (0..palette.colors.len()).max_by_key(|&i| stroke_weight[i]) else { return };
    if stroke_weight[ink] == 0 {
        return;
    }
    let ink = ink as u16;
    for c in &thin_comps {
        // Only strokes whose shade is visually the same ink (photos keep their dark greys).
        if crate::palette::perceptual_dist(palette.oklab[labels[c[0]] as usize], palette.oklab[ink as usize]) > 0.12 {
            continue;
        }
        for &i in c {
            labels[i] = ink;
        }
    }

    // Bridge gaps along strokes: a pixel flanked by ink on opposite sides that is itself
    // darkened toward the ink becomes ink.
    let ci = palette.colors[ink as usize];
    let offs: [(isize, isize); 6] = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)];
    for _ in 0..2 {
        let src = labels.to_vec();
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let i = y * w + x;
                let l = src[i];
                if l == ink || l == TRANSPARENT_LABEL {
                    continue;
                }
                let at = |dx: isize, dy: isize| src[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                let flanked = offs.iter().any(|&(dx, dy)| at(dx, dy) == ink && at(-dx, -dy) == ink);
                if !flanked {
                    continue;
                }
                let cl = palette.colors[l as usize];
                let cov = gamma_project(flat_rgb[i], ci, cl);
                if cov >= 0.3 {
                    labels[i] = ink;
                }
            }
        }
    }
}

/// Structure analysis for drawn lines. A dark line (outline, string, crease, hatch) is a
/// valley in the luminance surface: across the line the intensity curves up strongly, along
/// it barely at all. The Hessian of a lightly blurred luminance finds those valleys and
/// their direction even where anti-aliasing or compression made the line too faint to win
/// its pixels in plain colour clustering. Valley pixels are then given the line's own ink
/// (the darker label continuing along the valley), so strokes come out unbroken.
fn bridge_line_ridges(labels: &mut [u16], flat_rgb: &[Rgba8], w: usize, h: usize, palette: &Palette) {
    if w < 7 || h < 7 {
        return;
    }
    let n = w * h;
    let mut lum: Vec<f32> = flat_rgb
        .iter()
        .map(|c| 0.2126 * c.r as f32 + 0.7152 * c.g as f32 + 0.0722 * c.b as f32)
        .collect();
    // Separable [1 4 6 4 1]/16 blur (sigma ~1).
    let k = [1.0f32, 4.0, 6.0, 4.0, 1.0];
    // Kernel taps and derivative steps follow the internal resolution (2x run: same
    // source-pixel scale).
    let sc = crate::style::scale() as isize;
    let su = sc as usize;
    let scf = sc as f32;
    let mut tmp = vec![0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, &kv) in k.iter().enumerate() {
                let xx = (x as isize + (j as isize - 2) * sc).clamp(0, w as isize - 1) as usize;
                acc += kv * lum[y * w + xx];
            }
            tmp[y * w + x] = acc / 16.0;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, &kv) in k.iter().enumerate() {
                let yy = (y as isize + (j as isize - 2) * sc).clamp(0, h as isize - 1) as usize;
                acc += kv * tmp[yy * w + x];
            }
            lum[y * w + x] = acc / 16.0;
        }
    }
    let src = labels.to_vec();
    let lab_l = |l: u16| palette.oklab[l as usize].l;
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let i = y * w + x;
            let cur = src[i];
            if cur == TRANSPARENT_LABEL {
                continue;
            }
            let ixx = lum[i - su] - 2.0 * lum[i] + lum[i + su];
            let iyy = lum[i - su * w] - 2.0 * lum[i] + lum[i + su * w];
            let ixy = 0.25
                * (lum[i + su * w + su] - lum[i + su * w - su] - lum[i - su * w + su] + lum[i - su * w - su]);
            let tr = 0.5 * (ixx + iyy);
            let disc = (0.25 * (ixx - iyy) * (ixx - iyy) + ixy * ixy).sqrt();
            let lmax = tr + disc;
            let lmin = tr - disc;
            // Dark valley: strong positive curvature across, weak along.
            if lmax < 7.0 || lmin.abs() > 0.5 * lmax {
                continue;
            }
            // Direction along the valley = eigenvector of lmin.
            let (mut dx, mut dy) = if ixy.abs() > 1e-4 {
                (lmin - iyy, ixy)
            } else if ixx < iyy {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            };
            let norm = (dx * dx + dy * dy).sqrt().max(1e-6);
            dx /= norm;
            dy /= norm;
            // Find the darkest label present ahead and behind along the valley (2..3 px).
            let sample = |t: f32| -> u16 {
                let sx = (x as f32 + dx * t).round() as isize;
                let sy = (y as f32 + dy * t).round() as isize;
                src[sy.clamp(0, h as isize - 1) as usize * w + sx.clamp(0, w as isize - 1) as usize]
            };
            let mut ahead: Option<u16> = None;
            let mut behind: Option<u16> = None;
            for t in [1.5f32 * scf, 2.5 * scf, 3.0 * scf] {
                let a = sample(t);
                let b = sample(-t);
                if a != TRANSPARENT_LABEL && lab_l(a) + 0.04 < lab_l(cur) {
                    ahead = Some(ahead.map_or(a, |p| if lab_l(a) < lab_l(p) { a } else { p }));
                }
                if b != TRANSPARENT_LABEL && lab_l(b) + 0.04 < lab_l(cur) {
                    behind = Some(behind.map_or(b, |p| if lab_l(b) < lab_l(p) { b } else { p }));
                }
            }
            let line = match (ahead, behind) {
                (Some(a), Some(b)) if a == b => a,
                (Some(a), Some(b)) => {
                    if merge_dist(palette, a, b) < 0.1 {
                        if lab_l(a) < lab_l(b) { a } else { b }
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            // The pixel must actually be darkened toward that ink.
            let cov = gamma_project(flat_rgb[i], palette.colors[line as usize], palette.colors[cur as usize]);
            if cov >= 0.25 {
                labels[i] = line;
            }
        }
    }
}

/// Line tracing. Finds the centre lines of drawn strokes (luminance valleys, via the Hessian
/// of a lightly blurred image, thinned by non-maximum suppression across the stroke), links
/// them into chains, and repaints each chain with a single line colour: the dominant label
/// on the chain that is darker than the surfaces on both sides. Chains are made 4-connected
/// so diagonal runs do not split into dashes. Returns the mask of traced pixels so later
/// cleanup leaves them alone.
fn trace_line_skeletons(
    labels: &mut [u16],
    flat_rgb: &[Rgba8],
    w: usize,
    h: usize,
    palette: &Palette,
) -> (Vec<bool>, Vec<LineRun>) {
    let n = w * h;
    let mut out_mask = vec![false; n];
    if w < 9 || h < 9 {
        return (out_mask, Vec::new());
    }
    let mut lum: Vec<f32> = flat_rgb
        .iter()
        .map(|c| 0.2126 * c.r as f32 + 0.7152 * c.g as f32 + 0.0722 * c.b as f32)
        .collect();
    let raw_lum = lum.clone();
    let k = [1.0f32, 4.0, 6.0, 4.0, 1.0];
    // Kernel taps and derivative steps follow the internal resolution (2x run: same
    // source-pixel scale).
    let sc = crate::style::scale() as isize;
    let su = sc as usize;
    let scf = sc as f32;
    let mut tmp = vec![0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, &kv) in k.iter().enumerate() {
                let xx = (x as isize + (j as isize - 2) * sc).clamp(0, w as isize - 1) as usize;
                acc += kv * lum[y * w + xx];
            }
            tmp[y * w + x] = acc / 16.0;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, &kv) in k.iter().enumerate() {
                let yy = (y as isize + (j as isize - 2) * sc).clamp(0, h as isize - 1) as usize;
                acc += kv * tmp[yy * w + x];
            }
            lum[y * w + x] = acc / 16.0;
        }
    }
    // Valley strength and across-direction.
    let mut strength = vec![0f32; n];
    let mut nrm = vec![(0f32, 0f32); n];
    for y in su..h - su {
        for x in su..w - su {
            let i = y * w + x;
            if labels[i] == TRANSPARENT_LABEL {
                continue;
            }
            let ixx = lum[i - su] - 2.0 * lum[i] + lum[i + su];
            let iyy = lum[i - su * w] - 2.0 * lum[i] + lum[i + su * w];
            let ixy = 0.25
                * (lum[i + su * w + su] - lum[i + su * w - su] - lum[i - su * w + su] + lum[i - su * w - su]);
            let tr = 0.5 * (ixx + iyy);
            let disc = (0.25 * (ixx - iyy) * (ixx - iyy) + ixy * ixy).sqrt();
            let lmax = tr + disc;
            let lmin = tr - disc;
            if lmax < 5.0 || lmin.abs() > 0.6 * lmax {
                continue;
            }
            // Eigenvector of lmax = across the stroke.
            let (mut nx, mut ny) = if ixy.abs() > 1e-4 {
                (lmax - iyy, ixy)
            } else if ixx > iyy {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            };
            let l = (nx * nx + ny * ny).sqrt().max(1e-6);
            nx /= l;
            ny /= l;
            strength[i] = lmax;
            nrm[i] = (nx, ny);
        }
    }
    // Non-maximum suppression across the stroke + side-contrast check.
    let at = |v: &Vec<f32>, x: f32, y: f32| -> f32 {
        let xi = (x.round() as isize).clamp(0, w as isize - 1) as usize;
        let yi = (y.round() as isize).clamp(0, h as isize - 1) as usize;
        v[yi * w + xi]
    };
    let mut skel = vec![false; n];
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let s0 = strength[i];
            if s0 <= 0.0 {
                continue;
            }
            let (nx, ny) = nrm[i];
            let (xf, yf) = (x as f32, y as f32);
            if at(&strength, xf + nx, yf + ny) > s0 || at(&strength, xf - nx, yf - ny) > s0 {
                continue;
            }
            let side_a = at(&raw_lum, xf + 2.5 * scf * nx, yf + 2.5 * scf * ny);
            let side_b = at(&raw_lum, xf - 2.5 * scf * nx, yf - 2.5 * scf * ny);
            let side_min = if crate::style::get() == crate::style::Style::Cartoon { 10.0 } else { 18.0 };
            if side_a.min(side_b) - raw_lum[i] < side_min {
                continue;
            }
            skel[i] = true;
        }
    }
    // Per skeleton pixel: its own label if that label is darker than both sides.
    let lab_l = |l: u16| palette.oklab[l as usize].l;
    let mut qlab = vec![u16::MAX; n];
    for p in 0..n {
        if !skel[p] {
            continue;
        }
        let l = labels[p];
        if l == TRANSPARENT_LABEL {
            continue;
        }
        let (nx, ny) = nrm[p];
        let (xf, yf) = ((p % w) as f32, (p / w) as f32);
        let sx = |d: f32| (((xf + d * nx).round() as isize).clamp(0, w as isize - 1)) as usize;
        let sy = |d: f32| (((yf + d * ny).round() as isize).clamp(0, h as isize - 1)) as usize;
        let la = labels[sy(2.5 * scf) * w + sx(2.5 * scf)];
        let lb = labels[sy(-2.5 * scf) * w + sx(-2.5 * scf)];
        if la == TRANSPARENT_LABEL || lb == TRANSPARENT_LABEL {
            continue;
        }
        if lab_l(l) + 0.05 < lab_l(la).min(lab_l(lb)) {
            qlab[p] = l;
        }
    }
    // Local line colour = majority of qualifying labels on skeleton pixels within 4px, so a
    // line keeps one colour along its run while different lines keep their own colours.
    let mut choice = vec![u16::MAX; n];
    let mut counts: Vec<u16> = vec![0; palette.colors.len()];
    for p in 0..n {
        if !skel[p] {
            continue;
        }
        let x = p % w;
        let y = p / w;
        counts.fill(0);
        let (mut skel_n, mut q_n) = (0u32, 0u32);
        for yy in y.saturating_sub(4)..(y + 5).min(h) {
            for xx in x.saturating_sub(4)..(x + 5).min(w) {
                let q = yy * w + xx;
                if skel[q] {
                    skel_n += 1;
                    if qlab[q] != u16::MAX {
                        counts[qlab[q] as usize] += 1;
                        q_n += 1;
                    }
                }
            }
        }
        if q_n * 3 < skel_n {
            continue; // not a darker stroke here (shading edge)
        }
        let (best, _) = counts.iter().enumerate().max_by_key(|(_, &c)| c).unwrap();
        choice[p] = best as u16;
    }
    // Segment-level colour: split the skeleton at junctions; every junction-free run takes
    // the majority colour of its pixels, so one drawn line is one colour from end to end.
    {
        let deg = |p: usize| -> u32 {
            let x = p % w;
            let y = p / w;
            let mut d = 0;
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    let q = yy * w + xx;
                    if q != p && skel[q] {
                        d += 1;
                    }
                }
            }
            d
        };
        let mut seg_seen = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut run: Vec<usize> = Vec::new();
        for start in 0..n {
            if !skel[start] || seg_seen[start] || deg(start) >= 3 {
                continue;
            }
            run.clear();
            seg_seen[start] = true;
            stack.push(start);
            while let Some(p) = stack.pop() {
                run.push(p);
                let x = p % w;
                let y = p / w;
                for yy in y.saturating_sub(1)..(y + 2).min(h) {
                    for xx in x.saturating_sub(1)..(x + 2).min(w) {
                        let q = yy * w + xx;
                        if skel[q] && !seg_seen[q] && deg(q) < 3 {
                            seg_seen[q] = true;
                            stack.push(q);
                        }
                    }
                }
            }
            counts.fill(0);
            let mut tot = 0u32;
            for &p in &run {
                if choice[p] != u16::MAX {
                    counts[choice[p] as usize] += 1;
                    tot += 1;
                }
            }
            if run.len() >= 8 * su {
                let sides = |p: usize| {
                    let (nx, ny) = nrm[p];
                    [1.0f32, -1.0].map(|s| {
                        let x = ((p % w) as f32 + s * 3.0 * scf * nx).round().clamp(0.0, w as f32 - 1.0) as usize;
                        let y = ((p / w) as f32 + s * 3.0 * scf * ny).round().clamp(0.0, h as f32 - 1.0) as usize;
                        rgb_f(flat_rgb[y * w + x])
                    })
                };
                let m = median_rgb(run.iter().map(|&p| rgb_f(flat_rgb[p])).collect());
                let f = median_rgb(run.iter().flat_map(|&p| sides(p)).collect());
                let fit = |c: usize| line_misfit(m, f, rgb_f(palette.colors[c]));
                let (best, (e, t)) =
                    (0..palette.colors.len()).map(|c| (c, fit(c))).min_by(|a, b| a.1 .0.total_cmp(&b.1 .0)).unwrap();
                if tot as usize * 2 >= run.len() {
                    // A line drawn in an ink its pixels hardly contain: use the one they show.
                    let now = counts.iter().enumerate().max_by_key(|(_, &c)| c).unwrap().0;
                    let (e0, t0) = fit(now);
                    if (t0 < 0.3 || merge_dist(palette, now as u16, best as u16) < 0.15) && e + 3.0 < 0.7 * e0 {
                        run.iter().for_each(|&p| choice[p] = best as u16);
                        continue;
                    }
                } else if crate::style::get() == crate::style::Style::Cartoon && run.len() >= 12 * su {
                    // A faint line that lost its pixels to the surroundings.
                    let ink = rgb_f(palette.colors[best]);
                    if e < 9.0 && t > 0.4 && luma(f) - luma(m) >= 9.0 && luma(f) - luma(ink) >= 9.0 {
                        run.iter().for_each(|&p| choice[p] = best as u16);
                        continue;
                    }
                }
            }
            if tot == 0 {
                continue;
            }
            let (best, &bc) = counts.iter().enumerate().max_by_key(|(_, &c)| c).unwrap();
            if (bc as usize) * 2 < tot as usize {
                continue;
            }
            for &p in &run {
                if choice[p] != u16::MAX {
                    choice[p] = best as u16;
                }
            }
        }
    }
    // Second, wider pass: a line keeps one colour along its run (no gray/navy alternation).
    let mut choice2 = choice.clone();
    for p in 0..n {
        if choice[p] == u16::MAX {
            continue;
        }
        let x = p % w;
        let y = p / w;
        counts.fill(0);
        for yy in y.saturating_sub(7)..(y + 8).min(h) {
            for xx in x.saturating_sub(7)..(x + 8).min(w) {
                let c = choice[yy * w + xx];
                if c != u16::MAX && merge_dist(palette, c, choice[p]) < 0.25 {
                    counts[c as usize] += 1;
                }
            }
        }
        let (best, _) = counts.iter().enumerate().max_by_key(|(_, &c)| c).unwrap();
        choice2[p] = best as u16;
    }
    let choice = choice2;
    for p in 0..n {
        let line = choice[p];
        if line == u16::MAX {
            continue;
        }
        let cur = labels[p];
        if cur == TRANSPARENT_LABEL {
            continue;
        }
        if cur != line && gamma_project(flat_rgb[p], palette.colors[line as usize], palette.colors[cur as usize]) < 0.2 {
            continue;
        }
        labels[p] = line;
        out_mask[p] = true;
    }
    // 4-connect diagonal steps with the darker of the two bridging pixels.
    for p in 0..n {
        if !out_mask[p] {
            continue;
        }
        let line = labels[p];
        let x = p % w;
        let y = p / w;
        for (dx, dy) in [(1isize, 1isize), (1, -1)] {
            let qx = x as isize + dx;
            let qy = y as isize + dy;
            if qx < 0 || qy < 0 || qx >= w as isize || qy >= h as isize {
                continue;
            }
            let q = qy as usize * w + qx as usize;
            if !out_mask[q] || labels[q] != line {
                continue;
            }
            let a = y * w + qx as usize;
            let b = qy as usize * w + x;
            if labels[a] == line || labels[b] == line {
                continue;
            }
            let pick = if raw_lum[a] <= raw_lum[b] { a } else { b };
            if labels[pick] != TRANSPARENT_LABEL {
                labels[pick] = line;
                out_mask[pick] = true;
            }
        }
    }

    // Centre-line runs for stroke rendering: junction-free skeleton runs with one colour and
    // clear contrast on both sides (drawn ink, not photographic texture).
    let deg = |p: usize| -> u32 {
        let x = p % w;
        let y = p / w;
        let mut d = 0;
        for yy in y.saturating_sub(1)..(y + 2).min(h) {
            for xx in x.saturating_sub(1)..(x + 2).min(w) {
                let q = yy * w + xx;
                if q != p && skel[q] && choice[q] != u16::MAX {
                    d += 1;
                }
            }
        }
        d
    };
    let mut runs: Vec<LineRun> = Vec::new();
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut members: Vec<usize> = Vec::new();
    for start in 0..n {
        if !skel[start] || visited[start] || choice[start] == u16::MAX || deg(start) >= 3 {
            continue;
        }
        let line = choice[start];
        members.clear();
        visited[start] = true;
        stack.push(start);
        while let Some(p) = stack.pop() {
            members.push(p);
            let x = p % w;
            let y = p / w;
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    let q = yy * w + xx;
                    if skel[q] && !visited[q] && choice[q] == line && deg(q) < 3 {
                        visited[q] = true;
                        stack.push(q);
                    }
                }
            }
        }
        if members.len() < 24 * su {
            continue;
        }
        // Contrast gate.
        let mut contrast = 0f32;
        for &p in &members {
            let (nx, ny) = nrm[p];
            let (xf, yf) = ((p % w) as f32, (p / w) as f32);
            let side = at(&raw_lum, xf + 2.5 * scf * nx, yf + 2.5 * scf * ny)
                .min(at(&raw_lum, xf - 2.5 * scf * nx, yf - 2.5 * scf * ny));
            contrast += side - raw_lum[p];
        }
        contrast /= members.len() as f32;
        // Cartoons: faint but deliberate lines (light-grey sticker borders) also become strokes.
        let min_contrast = if crate::style::get() == crate::style::Style::Cartoon { 14.0 } else { 35.0 };
        if contrast < min_contrast {
            continue;
        }
        // Order the run: start from an end (one neighbour inside the run) and walk.
        let in_run: crate::HashSet<usize> = members.iter().copied().collect();
        let nbrs = |p: usize| -> Vec<usize> {
            let x = p % w;
            let y = p / w;
            let mut v = Vec::new();
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    let q = yy * w + xx;
                    if q != p && in_run.contains(&q) {
                        v.push(q);
                    }
                }
            }
            v
        };
        let first = members.iter().copied().find(|&p| nbrs(p).len() <= 1).unwrap_or(members[0]);
        let mut order = vec![first];
        let mut used: crate::HashSet<usize> = Default::default();
        used.insert(first);
        let mut cur = first;
        loop {
            let cx = (cur % w) as isize;
            let cy = (cur / w) as isize;
            let next = nbrs(cur)
                .into_iter()
                .filter(|q| !used.contains(q))
                .min_by_key(|&q| ((q % w) as isize - cx).abs() + ((q / w) as isize - cy).abs());
            match next {
                Some(q) => {
                    used.insert(q);
                    order.push(q);
                    cur = q;
                }
                None => break,
            }
        }
        if order.len() < 24 * su {
            continue;
        }
        // Width: line-labelled pixels across the stroke, measured along the normal.
        let mut wsum = 0f32;
        for &p in &order {
            let (nx, ny) = nrm[p];
            let (xf, yf) = ((p % w) as f32, (p / w) as f32);
            let mut cnt = 0f32;
            for t in [-2.0f32 * scf, -1.5 * scf, -1.0 * scf, -0.5 * scf, 0.0, 0.5 * scf, 1.0 * scf, 1.5 * scf, 2.0 * scf] {
                let xi = ((xf + t * nx).round() as isize).clamp(0, w as isize - 1) as usize;
                let yi = ((yf + t * ny).round() as isize).clamp(0, h as isize - 1) as usize;
                if labels[yi * w + xi] == line {
                    cnt += 1.0;
                }
            }
            wsum += cnt;
        }
        // Samples every half source pixel across the stroke: count/2 = width in source px,
        // times the internal scale for internal-pixel units.
        let mean_w = wsum / order.len() as f32 * 0.5 * scf;
        // Only hairlines need a stroke: they are what pinches into dashes as a filled region.
        // Thicker strokes (lettering, bold outlines) are already exact as fills, and a round-capped
        // centre line would only blunt their square ends into drips.
        let sc = crate::style::scale() as f32;
        if mean_w > 2.3 * sc {
            continue;
        }
        let width = mean_w.clamp(1.0 * sc, 2.3 * sc) as f64;
        runs.push(LineRun {
            label: line,
            points: order.iter().map(|&p| Point::new((p % w) as f64 + 0.5, (p / w) as f64 + 0.5)).collect(),
            width,
        });
    }
    (out_mask, runs)
}

/// Two kinds of small areas that nobody painted: what is left where a line was taken out, and the
/// bright rim that sharpening leaves along dark edges, a trace lighter than the colour around it.
pub fn settle_remains(lm: &mut LabelMap, palette: &Palette, img: &RasterImage, painted: &[bool]) {
    let (w, h) = (lm.width, lm.height);
    let s = crate::style::raw_scale();
    let (crumb, rim) = (36 * s * s, 576 * s * s);
    let tone = |l: u16| {
        let c = rgb_f(palette.colors[l as usize]);
        0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
    };
    let apart = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
    let mut seen = vec![false; w * h];
    let mut parts: Vec<Vec<u32>> = Vec::new();
    for start in 0..w * h {
        if seen[start] || lm.labels[start] == TRANSPARENT_LABEL {
            continue;
        }
        seen[start] = true;
        let mut comp = vec![start as u32];
        let mut q = 0;
        while q < comp.len() {
            let i = comp[q] as usize;
            q += 1;
            for j in around(i, w, h) {
                if !seen[j] && lm.labels[j] == lm.labels[start] {
                    seen[j] = true;
                    comp.push(j as u32);
                }
            }
        }
        if comp.len() < rim {
            parts.push(comp);
        }
    }
    parts.sort_by_key(|p| p.len());
    for comp in parts {
        let own = lm.labels[comp[0] as usize];
        let mut contact: Vec<(u16, usize)> = Vec::new();
        for &i in &comp {
            for j in around(i as usize, w, h) {
                let l = lm.labels[j];
                if l != own && l != TRANSPARENT_LABEL {
                    match contact.iter_mut().find(|c| c.0 == l) {
                        Some(c) => c.1 += 1,
                        None => contact.push((l, 1)),
                    }
                }
            }
        }
        let total: usize = contact.iter().map(|c| c.1).sum();
        if total == 0 {
            continue;
        }
        let near = |colour: [f32; 3], share: usize| {
            contact
                .iter()
                .filter(|c| c.1 * share >= total)
                .map(|c| (c.0, apart(rgb_f(palette.colors[c.0 as usize]), colour)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
        };
        let gone = comp.iter().filter(|&&i| painted[i as usize]).count();
        let to = if comp.len() < crumb && gone * 5 > comp.len() * 3 {
            let mut mean = [0f32; 3];
            for &i in &comp {
                (0..3).for_each(|k| mean[k] += img.rgba[i as usize * 4 + k] as f32 / comp.len() as f32);
            }
            near(mean, 6)
        } else {
            let dark: usize = contact.iter().filter(|c| tone(c.0) < tone(own) - 80.0).map(|c| c.1).sum();
            near(rgb_f(palette.colors[own as usize]), 12).filter(|n| n.1 < 24.0 && tone(n.0) < tone(own) && dark * 4 > total)
        };
        if let Some((l, _)) = to {
            comp.iter().for_each(|&i| lm.labels[i as usize] = l);
        }
    }
}

/// The up to four direct neighbours of a pixel.
fn around(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i.wrapping_sub(w)), (y + 1 < h).then(|| i + w)]
        .into_iter()
        .flatten()
}

/// A large area whose pixels clearly differ from its palette colour gets a colour of its own: a
/// dark grey coat must not turn as brown as the hat above it. Areas of one shade share the entry.
/// A small area shows its own colour only away from its edges, and must differ more.
pub fn refine_region_colours(img: &RasterImage, lm: &mut LabelMap, palette: &mut Palette) {
    let (w, h) = (lm.width, lm.height);
    let least = (w * h / 400).max(64);
    let src = |i: usize| Rgba8::rgb(img.rgba[i * 4], img.rgba[i * 4 + 1], img.rgba[i * 4 + 2]);
    let scale = crate::style::raw_scale();
    // Pixels out of reach of the blur of their area's edges.
    let mut pure: Vec<bool> = (0..w * h).map(|i| around(i, w, h).all(|j| lm.labels[j] == lm.labels[i])).collect();
    for _ in 1..(3 * scale).div_ceil(2) {
        pure = (0..w * h).map(|i| pure[i] && around(i, w, h).all(|j| pure[j])).collect();
    }
    let mut seen = vec![false; w * h];
    let mut found: Vec<(Vec<usize>, Rgba8)> = Vec::new();
    for start in 0..w * h {
        let own = lm.labels[start];
        if seen[start] || own == TRANSPARENT_LABEL {
            continue;
        }
        seen[start] = true;
        let mut comp = vec![start];
        let mut inner = Vec::new();
        let mut heart = Vec::new();
        let mut q = 0;
        while q < comp.len() {
            let i = comp[q];
            q += 1;
            if pure[i] {
                heart.push(rgb_f(src(i)));
            }
            let (x, y) = (i % w, i / w);
            let mut all = true;
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                .into_iter()
                .flatten()
            {
                if lm.labels[j] != own {
                    all = false;
                } else if !seen[j] {
                    seen[j] = true;
                    comp.push(j);
                }
            }
            if all {
                inner.push(rgb_f(src(i)));
            }
        }
        let small = inner.len() < least;
        if small && heart.len() < 5 * (scale * scale) as usize {
            continue;
        }
        let samples = if small { &heart } else { &inner };
        let m = median_rgb(samples.clone());
        let c = Rgba8::rgb(m[0] as u8, m[1] as u8, m[2] as u8);
        // Textured/grained shading patches are not flat fills; do not spawn new palette colors for them.
        if !samples.is_empty() {
            let spread: f32 = samples
                .iter()
                .map(|p| (p[0] - m[0]).abs() + (p[1] - m[1]).abs() + (p[2] - m[2]).abs())
                .sum::<f32>()
                / (samples.len() as f32 * 3.0);
            if spread > 10.0 {
                continue;
            }
        }
        // Small/thin border components whose color lies on a blend of adjacent inks are halos, not new fills.
        if small || comp.len() < 800 {
            let mut nb_cnt: Vec<(u16, usize)> = Vec::new();
            for &i in &comp {
                for j in around(i, w, h) {
                    let nl = lm.labels[j];
                    if nl != own && nl != TRANSPARENT_LABEL {
                        match nb_cnt.iter_mut().find(|e| e.0 == nl) {
                            Some(e) => e.1 += 1,
                            None => nb_cnt.push((nl, 1)),
                        }
                    }
                }
            }
            nb_cnt.sort_by_key(|e| std::cmp::Reverse(e.1));
            let top_n = nb_cnt.len().min(3);
            let mut is_halo = false;
            for i in 0..top_n {
                for j in (i + 1)..top_n {
                    let ca = palette.colors[nb_cnt[i].0 as usize];
                    let cb = palette.colors[nb_cnt[j].0 as usize];
                    if crate::palette::edge_transition_blend(c, ca, cb).is_some_and(|(_, e)| e <= 22.0) {
                        is_halo = true;
                    }
                }
            }
            if is_halo {
                continue;
            }
        }
        // Compression lets the colours beside a black outline run into it.
        let old = rgb_f(palette.colors[own as usize]);
        let tint = |c: [f32; 3]| c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
        if small && luma(m).max(luma(old)) < 60.0 && tint(m) > tint(old) + 8.0 {
            continue;
        }
        if crate::palette::perceptual_dist(srgb_to_oklab(c), palette.oklab[own as usize]) > if small { 0.05 } else { 0.035 } {
            found.push((comp, c));
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0.len()));
    for (comp, c) in found {
        let lab = srgb_to_oklab(c);
        let near = (0..palette.oklab.len())
            .map(|k| (k, crate::palette::perceptual_dist(lab, palette.oklab[k])))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let to = match near {
            Some((k, d)) if d < 0.028 => k,
            _ if palette.colors.len() < 48 => {
                palette.colors.push(c);
                palette.oklab.push(lab);
                palette.colors.len() - 1
            }
            _ => continue,
        };
        for i in comp {
            lm.labels[i] = to as u16;
        }
    }
}

fn rgb_f(c: Rgba8) -> [f32; 3] {
    [c.r as f32, c.g as f32, c.b as f32]
}

fn luma(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn median_rgb(mut px: Vec<[f32; 3]>) -> [f32; 3] {
    let mid = px.len() / 2;
    [0, 1, 2].map(|k| {
        px.sort_by(|a, b| a[k].total_cmp(&b[k]));
        px[mid][k]
    })
}

/// How badly ink `c`, blurred into the surroundings `f`, explains the pixels `m` along the centre
/// of a line, and the share of the ink that this takes.
fn line_misfit(m: [f32; 3], f: [f32; 3], c: [f32; 3]) -> (f32, f32) {
    let d: f32 = (0..3).map(|k| (c[k] - f[k]).powi(2)).sum();
    let t = ((0..3).map(|k| (m[k] - f[k]) * (c[k] - f[k])).sum::<f32>() / d.max(1.0)).clamp(0.0, 1.0);
    let e = (0..3).map(|k| (m[k] - f[k] - t * (c[k] - f[k])).powi(2)).sum::<f32>().sqrt();
    (e + 14.0 * (0.8 - t).max(0.0), t)
}

/// Checks thin regions and strokes against the picture. Cleanup and line tracing can leave a sliver
/// in a colour the source does not show there: the bright rim that sharpening or JPEG draws along
/// a dark line, or a faint grey line continued in black. Such slivers get the colour that is there.
pub fn verify_slivers(img: &RasterImage, lm: &mut LabelMap, palette: &Palette) {
    let (w, h) = (lm.width, lm.height);
    let scale = crate::style::raw_scale() as f32;
    let col: Vec<[f32; 3]> = palette.colors.iter().map(|c| [c.r as f32, c.g as f32, c.b as f32]).collect();
    let src = |i: usize| [img.rgba[i * 4] as f32, img.rgba[i * 4 + 1] as f32, img.rgba[i * 4 + 2] as f32];
    let gap = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
    let nearest = |m: [f32; 3]| (0..col.len()).min_by(|&a, &b| gap(m, col[a]).total_cmp(&gap(m, col[b]))).unwrap_or(0);

    // Two passes: a sliver may only touch its true neighbour once another sliver is gone.
    for _ in 0..2 {
        let mut seen = vec![false; w * h];
        let mut changes: Vec<(Vec<usize>, u16)> = Vec::new();
        for start in 0..w * h {
            let own = lm.labels[start];
            if seen[start] || own == TRANSPARENT_LABEL {
                continue;
            }
            seen[start] = true;
            let mut comp = vec![start];
            let mut border: std::collections::BTreeMap<u16, usize> = Default::default();
            let mut inner = 0usize;
            let mut q = 0;
            while q < comp.len() {
                let (x, y) = (comp[q] % w, comp[q] / w);
                q += 1;
                let mut all = true;
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let i = ny as usize * w + nx as usize;
                    let l = lm.labels[i];
                    if l == own {
                        if !seen[i] {
                            seen[i] = true;
                            comp.push(i);
                        }
                    } else {
                        all = false;
                        if l != TRANSPARENT_LABEL {
                            *border.entry(l).or_default() += 1;
                        }
                    }
                }
                inner += all as usize;
            }
            let edge: usize = border.values().sum();
            // Average width of about two source pixels at most.
            let width = 2.0 * comp.len() as f32 / edge.max(1) as f32;
            if edge == 0 || width > 2.4 * scale || inner as f32 > 0.45 * comp.len() as f32 {
                continue;
            }
            // The strongest third shows the ink best; the rest is blurred into the surroundings.
            let ink = col[own as usize];
            let mut px: Vec<[f32; 3]> = comp.iter().map(|&i| src(i)).collect();
            px.sort_by(|a, b| gap(*a, ink).total_cmp(&gap(*b, ink)));
            px.truncate((px.len() / 3).max(1));
            let m = [0, 1, 2].map(|k| px.iter().map(|p| p[k]).sum::<f32>() / px.len() as f32);
            let m_rgba = Rgba8::rgb(
                m[0].round().clamp(0.0, 255.0) as u8,
                m[1].round().clamp(0.0, 255.0) as u8,
                m[2].round().clamp(0.0, 255.0) as u8,
            );
            let own_ch = (palette.oklab[own as usize].a.powi(2) + palette.oklab[own as usize].b.powi(2)).sqrt();
            let explained_as_own_stroke = own_ch > 0.08
                && border
                    .iter()
                    .filter(|&(_, &cnt)| cnt * 8 >= edge)
                    .any(|(&n, _)| {
                        crate::palette::edge_transition_blend(
                            m_rgba,
                            palette.colors[own as usize],
                            palette.colors[n as usize],
                        )
                        .is_some_and(|(t, e)| t >= 0.32 && e <= 26.0)
                    });
            if explained_as_own_stroke {
                continue;
            }
            let off = gap(m, ink);
            // Of two similar light inks, such as grey and a tinted grey, the one that is there.
            let best = nearest(m);
            if off < 40.0 && off > 6.0 && gap(m, col[best]) < 0.5 * off && merge_dist(palette, own, best as u16) < 0.15 {
                changes.push((comp, best as u16));
                continue;
            }
            if off < 18.0 {
                continue;
            }
            // Share of the ink over each neighbour in the strongest pixels.
            let share = |n: u16| {
                let f = col[n as usize];
                let d: f32 = (0..3).map(|k| (ink[k] - f[k]).powi(2)).sum();
                (0..3).map(|k| (m[k] - f[k]) * (ink[k] - f[k])).sum::<f32>() / d.max(1.0)
            };
            let darkest = border.keys().map(|&n| luma(col[n as usize])).fold(f32::MAX, f32::min);
            let real: Vec<(u16, usize)> = border.iter().map(|(&n, &c)| (n, c)).filter(|x| x.1 * 8 >= edge).collect();
            let Some(&(fill, _)) = real.iter().min_by(|a, b| gap(m, col[a.0 as usize]).total_cmp(&gap(m, col[b.0 as usize]))) else {
                continue;
            };
            let f = col[fill as usize];
            // Overshoot: brighter than the fill, right beside something much darker.
            let halo = luma(ink) > luma(f) && darkest < luma(f) - 60.0;
            let limit = if halo {
                0.62
            } else if gap(m, col[best]) < 0.35 * off {
                0.34
            } else {
                0.24
            };
            if share(fill) >= limit {
                continue;
            }
            let to = if halo || gap(m, f) < 1.3 * gap(m, col[best]) + 4.0 { fill } else { best as u16 };
            if to != own && gap(m, col[to as usize]) < 0.8 * off {
                changes.push((comp, to));
            }
        }
        if changes.is_empty() {
            break;
        }
        for (comp, to) in changes {
            for i in comp {
                lm.labels[i] = to;
            }
        }
    }

    // Strokes: the ink that, blurred into the surroundings, gives the pixels along the centre line.
    let at = |x: f64, y: f64| src((y.max(0.0) as usize).min(h - 1) * w + (x.max(0.0) as usize).min(w - 1));
    for run in &mut lm.line_runs {
        if run.points.len() < 3 {
            continue;
        }
        let m = median_rgb(run.points.iter().map(|p| at(p.x, p.y)).collect());
        let away = run.width + 2.0 * scale as f64;
        let beside = run
            .points
            .windows(3)
            .flat_map(|p| {
                let (dx, dy) = (p[2].x - p[0].x, p[2].y - p[0].y);
                let l = dx.hypot(dy).max(1e-6);
                [1.0, -1.0].map(|s| at(p[1].x - s * dy / l * away, p[1].y + s * dx / l * away))
            })
            .collect();
        let f = median_rgb(beside);
        let misfit = |c: [f32; 3]| line_misfit(m, f, c).0;
        let now = misfit(col[run.label as usize]);
        let (best, e) = (0..col.len()).map(|k| (k, misfit(col[k]))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        if e + 3.0 < 0.7 * now {
            run.label = best as u16;
        }
        // As wide as it takes to darken the pixels across the line this much.
        let ink = col[run.label as usize];
        let depth = luma(f) - luma(ink);
        if depth > 12.0 {
            let reach = away * 1.25;
            let mut widths: Vec<f64> = run
                .points
                .windows(3)
                .map(|p| {
                    let (dx, dy) = (p[2].x - p[0].x, p[2].y - p[0].y);
                    let l = dx.hypot(dy).max(1e-6);
                    let steps = (4.0 * reach) as i32;
                    (-steps..=steps)
                        .map(|q| {
                            let o = q as f64 * reach / steps as f64;
                            ((luma(f) - luma(at(p[1].x - dy / l * o, p[1].y + dx / l * o))) / depth).clamp(0.0, 1.0) as f64
                        })
                        .sum::<f64>()
                        * reach
                        / steps as f64
                })
                .collect();
            widths.sort_by(f64::total_cmp);
            let wide = widths[widths.len() / 2];
            if wide < 2.3 * scale as f64 {
                run.width = run.width.max(wide.max(0.8 * scale as f64));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_area_gets_the_colour_it_has() {
        crate::style::set_scale(1);
        let inks = [Rgba8::rgb(250, 250, 250), Rgba8::rgb(77, 72, 95), Rgba8::rgb(30, 31, 32)];
        let mut palette = Palette {
            colors: inks.to_vec(),
            oklab: inks.iter().map(|&c| srgb_to_oklab(c)).collect(),
            background_idx: None,
            clear_idx: None,
            gradients: Vec::new(),
            has_transparency: false,
            interior_ratio: 1.0,
            exact: false,
        };
        // A grey strap read as navy, and a black bar that the green beside it has run into.
        let (w, h) = (120, 60);
        let label = |x: usize, y: usize| match (x, y) {
            (10..=23, 10..=14) => 1,
            (60..=73, 10..=14) => 2,
            _ => 0u16,
        };
        let shown = [inks[0], Rgba8::rgb(72, 75, 72), Rgba8::rgb(24, 46, 16)];
        let labels: Vec<u16> = (0..w * h).map(|i| label(i % w, i / w)).collect();
        let rgba = labels.iter().flat_map(|&l| [shown[l as usize].r, shown[l as usize].g, shown[l as usize].b, 255]).collect();
        let img = RasterImage::new_rgba(w as u32, h as u32, rgba).unwrap();
        let mut lm = LabelMap { width: w, height: h, labels, line_mask: Vec::new(), line_runs: Vec::new(), blur: 0.0, fine: None };
        refine_region_colours(&img, &mut lm, &mut palette);
        assert_eq!(palette.colors[lm.get(15, 12) as usize], shown[1]);
        assert_eq!(lm.get(65, 12), 2);
        assert_eq!(lm.get(0, 0), 0);
    }
}
