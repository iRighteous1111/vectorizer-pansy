use ir::color::{oklab_distance, solve_srgb_coverage, srgb_linear_blend, srgb_to_oklab, Oklab};
use ir::{EngineConfig, RasterImage, Rgba8};

#[derive(Debug, Clone)]
pub struct Palette {
    pub colors: Vec<Rgba8>,
    pub oklab: Vec<Oklab>,
    pub background_idx: Option<usize>,
    /// Stand-in ink for transparent areas of flat artwork: it takes part in the measuring like
    /// any ink, but its regions are holes, never shapes.
    pub clear_idx: Option<usize>,
    /// Inks that stand for a gradient, with the gradient in the coordinates of the graph.
    pub gradients: Vec<(usize, ir::Gradient)>,
    pub has_transparency: bool,
    pub interior_ratio: f32,
    /// Exact-palette input (hard edges, no AA): boundaries are pixel staircases.
    pub exact: bool,
}

#[derive(Debug, Clone, Copy)]
struct QuantBin {
    r_sum: u64,
    g_sum: u64,
    b_sum: u64,
    count: u64,
    lab: Oklab,
}

#[inline]
pub fn pixel_rgba(img: &RasterImage, x: usize, y: usize) -> Rgba8 {
    let i = (y * img.width as usize + x) * 4;
    Rgba8::new(img.rgba[i], img.rgba[i + 1], img.rgba[i + 2], img.rgba[i + 3])
}

#[inline]
pub fn composite_on_white(c: Rgba8) -> Rgba8 {
    if c.a == 255 {
        return c;
    }
    let a = c.a as f32 / 255.0;
    let inv = 1.0 - a;
    Rgba8::rgb(
        (c.r as f32 * a + 255.0 * inv).round().clamp(0.0, 255.0) as u8,
        (c.g as f32 * a + 255.0 * inv).round().clamp(0.0, 255.0) as u8,
        (c.b as f32 * a + 255.0 * inv).round().clamp(0.0, 255.0) as u8,
    )
}

#[inline]
fn srgb_linf(a: Rgba8, b: Rgba8) -> u8 {
    a.r.abs_diff(b.r).max(a.g.abs_diff(b.g)).max(a.b.abs_diff(b.b))
}

/// Robust noise floor: 90th percentile of Oklab distances between 4-adjacent opaque pixels
/// inside flat areas (pairs closer than 0.08, i.e. not straddling a real colour edge).
fn estimate_noise_oklab(flat: &[Rgba8], trans: &[bool], w: usize, h: usize) -> f32 {
    if w < 2 || h < 2 {
        return 0.0;
    }
    let labs: Vec<Oklab> = flat.iter().map(|&c| srgb_to_oklab(c)).collect();
    let mut hist = [0u32; 81];
    let mut total = 0u32;
    let mut add = |a: usize, b: usize| {
        if trans[a] || trans[b] {
            return;
        }
        let d = oklab_distance(labs[a], labs[b]);
        if d < 0.08 {
            let bin = ((d * 1000.0) as usize).min(80);
            hist[bin] += 1;
            total += 1;
        }
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x + 1 < w {
                add(i, i + 1);
            }
            if y + 1 < h {
                add(i, i + w);
            }
        }
    }
    if total == 0 {
        return 0.0;
    }
    let target = (total as f64 * 0.9) as u32;
    let mut acc = 0u32;
    for (bin, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= target {
            return bin as f32 / 1000.0;
        }
    }
    0.08
}

/// Extracts a clean color palette strictly from opaque interior pixels using Oklab clustering.
/// Transparent pixels (`a < 24`) are tracked separately so opaque white shapes inside transparent
/// PNGs are never mistaken for a solid white canvas background.
pub fn extract_palette(img: &RasterImage, cfg: &EngineConfig) -> Palette {
    let w = img.width as usize;
    let h = img.height as usize;

    let mut flat_rgb = Vec::with_capacity(w * h);
    let mut is_transparent = vec![false; w * h];
    let mut opaque_total = 0usize;
    let mut has_transparency = false;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let raw = pixel_rgba(img, x, y);
            if raw.a < 24 {
                is_transparent[idx] = true;
                has_transparency = true;
                flat_rgb.push(Rgba8::rgb(0, 0, 0));
            } else {
                opaque_total += 1;
                // Only composite semi-transparent edge pixels (24 <= a < 255) over white if needed;
                // interior pixels have a == 255 anyway.
                flat_rgb.push(if raw.a == 255 { raw } else { composite_on_white(raw) });
            }
        }
    }

    if cfg.profile == "bw" {
        let black = Rgba8::rgb(0, 0, 0);
        let white = Rgba8::rgb(255, 255, 255);
        return Palette {
            colors: vec![white, black],
            oklab: vec![srgb_to_oklab(white), srgb_to_oklab(black)],
            background_idx: if has_transparency { None } else { Some(0) },
            clear_idx: None,
            gradients: Vec::new(),
            has_transparency,
            interior_ratio: 1.0,
            exact: false,
        };
    }

    if opaque_total == 0 {
        let white = Rgba8::rgb(255, 255, 255);
        return Palette {
            colors: vec![white],
            oklab: vec![srgb_to_oklab(white)],
            background_idx: None,
            clear_idx: None,
            gradients: Vec::new(),
            has_transparency: true,
            interior_ratio: 1.0,
            exact: false,
        };
    }

    // Collect 6-bit quantized bins from opaque interior pixels (4-neighbors also opaque & within 14 sRGB units).
    const BINS: usize = 64 * 64 * 64;
    let mut r_sums = vec![0u64; BINS];
    let mut g_sums = vec![0u64; BINS];
    let mut b_sums = vec![0u64; BINS];
    let mut counts = vec![0u64; BINS];
    let mut interior_total = 0usize;
    let mut smooth_total = 0usize;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if is_transparent[idx] {
                continue;
            }
            let c = flat_rgb[idx];
            let mut max_diff = 0u8;
            let mut max_diff2 = 0u8;
            let mut touches_trans = false;
            if x > 0 {
                if is_transparent[idx - 1] {
                    touches_trans = true;
                } else {
                    max_diff = max_diff.max(srgb_linf(c, flat_rgb[idx - 1]));
                }
            }
            if x + 1 < w {
                if is_transparent[idx + 1] {
                    touches_trans = true;
                } else {
                    max_diff = max_diff.max(srgb_linf(c, flat_rgb[idx + 1]));
                }
            }
            if y > 0 {
                if is_transparent[idx - w] {
                    touches_trans = true;
                } else {
                    max_diff = max_diff.max(srgb_linf(c, flat_rgb[idx - w]));
                }
            }
            if y + 1 < h {
                if is_transparent[idx + w] {
                    touches_trans = true;
                } else {
                    max_diff = max_diff.max(srgb_linf(c, flat_rgb[idx + w]));
                }
            }
            if x >= 2 && !is_transparent[idx - 2] {
                max_diff2 = max_diff2.max(srgb_linf(c, flat_rgb[idx - 2]));
            }
            if x + 2 < w && !is_transparent[idx + 2] {
                max_diff2 = max_diff2.max(srgb_linf(c, flat_rgb[idx + 2]));
            }
            if y >= 2 && !is_transparent[idx - 2 * w] {
                max_diff2 = max_diff2.max(srgb_linf(c, flat_rgb[idx - 2 * w]));
            }
            if y + 2 < h && !is_transparent[idx + 2 * w] {
                max_diff2 = max_diff2.max(srgb_linf(c, flat_rgb[idx + 2 * w]));
            }
            if !touches_trans && max_diff <= 14 {
                smooth_total += 1;
            }
            if !touches_trans && max_diff <= 10 && max_diff2 <= 14 {
                let bi = (((c.r >> 2) as usize) << 12)
                    | (((c.g >> 2) as usize) << 6)
                    | ((c.b >> 2) as usize);
                r_sums[bi] += c.r as u64;
                g_sums[bi] += c.g as u64;
                b_sums[bi] += c.b as u64;
                counts[bi] += 1;
                interior_total += 1;
            }
        }
    }

    let interior_ratio = smooth_total as f32 / opaque_total.max(1) as f32;

    // Exact-palette rasters: every colour is intentional (no AA blends, no compression noise),
    // so keep them all verbatim instead of clustering subtle shades together.
    let exact_limit = cfg.max_colors.unwrap_or(64).clamp(2, 64);
    if cfg.profile != "photo" {
        if let Some(_k) = img.exact_palette_size(exact_limit) {
            let mut counts: crate::HashMap<(u8, u8, u8), u64> = Default::default();
            for (idx, c) in flat_rgb.iter().enumerate() {
                if !is_transparent[idx] {
                    *counts.entry((c.r, c.g, c.b)).or_default() += 1;
                }
            }
            let mut cols: Vec<((u8, u8, u8), u64)> = counts.into_iter().collect();
            cols.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            // Drop only imperceptible variants (1-2 RGB units, render quantisation); their
            // pixels snap to the dominant twin during segmentation.
            let mut final_colors: Vec<Rgba8> = Vec::new();
            let mut final_labs: Vec<Oklab> = Vec::new();
            for ((r, g, b), _) in &cols {
                let c = Rgba8::rgb(*r, *g, *b);
                let lab = srgb_to_oklab(c);
                if final_labs.iter().all(|&e| oklab_distance(e, lab) >= 0.008) {
                    final_colors.push(c);
                    final_labs.push(lab);
                }
            }
            let background_idx =
                detect_background(&flat_rgb, &is_transparent, w, h, &final_labs, &mut has_transparency);
            return Palette {
                colors: final_colors,
                oklab: final_labs,
                background_idx,
                clear_idx: None,
            gradients: Vec::new(),
                has_transparency,
                // Hard edges, not noise: keep the clean-input fitting path.
                interior_ratio: 1.0,
                exact: true,
            };
        }
    }
    let noise_level = estimate_noise_oklab(&flat_rgb, &is_transparent, w, h);

    // Fallback to all opaque pixels if image has very thin 1px strokes with few interior pixels.
    if interior_total * 100 < opaque_total.max(1) {
        r_sums.fill(0);
        g_sums.fill(0);
        b_sums.fill(0);
        counts.fill(0);
        for (idx, &c) in flat_rgb.iter().enumerate() {
            if is_transparent[idx] {
                continue;
            }
            let bi = (((c.r >> 2) as usize) << 12)
                | (((c.g >> 2) as usize) << 6)
                | ((c.b >> 2) as usize);
            r_sums[bi] += c.r as u64;
            g_sums[bi] += c.g as u64;
            b_sums[bi] += c.b as u64;
            counts[bi] += 1;
        }
    }

    let mut bins: Vec<QuantBin> = Vec::new();
    for bi in 0..BINS {
        let cnt = counts[bi];
        if cnt == 0 {
            continue;
        }
        let mean_rgb = Rgba8::rgb(
            (r_sums[bi] / cnt) as u8,
            (g_sums[bi] / cnt) as u8,
            (b_sums[bi] / cnt) as u8,
        );
        bins.push(QuantBin {
            r_sum: r_sums[bi],
            g_sum: g_sums[bi],
            b_sum: b_sums[bi],
            count: cnt,
            lab: srgb_to_oklab(mean_rgb),
        });
    }

    bins.sort_by(|a, b| b.count.cmp(&a.count));

    let is_noisy_jpeg = interior_ratio < 0.68 && cfg.profile != "pixel";
    let max_colors = cfg
        .max_colors
        .unwrap_or(if is_noisy_jpeg { 12 } else { 24 })
        .clamp(2, 64);
    // Compression/scan noise splits flat fills into near-identical clusters (e.g. two reds
    // 0.014 apart), which fragments regions and produces bumpy, wobbly boundaries. Colours
    // closer than the measured noise floor are treated as the same ink.
    let noise_merge = if cfg.profile == "pixel" || cfg.profile == "photo" {
        0.0
    } else {
        (noise_level * 1.05).min(0.06)
    };
    let base_min_dist: f32 = if cfg.profile == "pixel" {
        0.012
    } else if is_noisy_jpeg {
        0.048
    } else if matches!(cfg.profile.as_str(), "poster" | "photo") {
        0.020
    } else {
        0.025
    };
    let min_oklab_dist = base_min_dist.max(noise_merge);
    let final_merge_dist = if cfg.profile == "pixel" || cfg.profile == "photo" {
        0.014f32
    } else {
        // ~1.5 JND in Oklab: two flat inks this close are the same ink split by
        // compression / AI-cleanup patches, never an intended design distinction.
        0.03f32.max(noise_merge)
    };
    // Near-black splits are a compression artefact; on clean inputs dark shades are intentional.
    let noisy_darks = noise_merge > 0.02 && cfg.profile != "pixel" && cfg.profile != "photo";
    let (dark_max, dark_merge_linf): (u8, u8) = if noisy_darks { (48, 26) } else { (32, 10) };

    let mut centroids_lab: Vec<Oklab> = Vec::new();
    for b in &bins {
        if centroids_lab.len() >= max_colors {
            break;
        }
        if centroids_lab
            .iter()
            .all(|&c| oklab_distance(c, b.lab) >= min_oklab_dist)
        {
            centroids_lab.push(b.lab);
        }
    }
    if centroids_lab.is_empty() {
        centroids_lab.push(bins[0].lab);
    }

    let k = centroids_lab.len();
    let mut assign = vec![0usize; bins.len()];

    for _iter in 0..12 {
        let mut changed = false;
        let mut l_acc = vec![0.0f64; k];
        let mut a_acc = vec![0.0f64; k];
        let mut b_acc = vec![0.0f64; k];
        let mut w_acc = vec![0u64; k];

        for (bi, bin) in bins.iter().enumerate() {
            let mut best_k = 0usize;
            let mut best_d = f32::MAX;
            for (ci, &clab) in centroids_lab.iter().enumerate() {
                let d = oklab_distance(bin.lab, clab);
                if d < best_d {
                    best_d = d;
                    best_k = ci;
                }
            }
            if assign[bi] != best_k {
                assign[bi] = best_k;
                changed = true;
            }
            let wt = bin.count;
            l_acc[best_k] += bin.lab.l as f64 * wt as f64;
            a_acc[best_k] += bin.lab.a as f64 * wt as f64;
            b_acc[best_k] += bin.lab.b as f64 * wt as f64;
            w_acc[best_k] += wt;
        }

        for ci in 0..k {
            if w_acc[ci] > 0 {
                let wt = w_acc[ci] as f64;
                centroids_lab[ci] = Oklab {
                    l: (l_acc[ci] / wt) as f32,
                    a: (a_acc[ci] / wt) as f32,
                    b: (b_acc[ci] / wt) as f32,
                };
            }
        }
        if !changed {
            break;
        }
    }

    // Compute exact sRGB color per cluster from assigned interior bins.
    let mut r_tot = vec![0u64; k];
    let mut g_tot = vec![0u64; k];
    let mut b_tot = vec![0u64; k];
    let mut c_tot = vec![0u64; k];
    for (bi, bin) in bins.iter().enumerate() {
        let ci = assign[bi];
        r_tot[ci] += bin.r_sum;
        g_tot[ci] += bin.g_sum;
        b_tot[ci] += bin.b_sum;
        c_tot[ci] += bin.count;
    }

    let total_bin_weight: u64 = c_tot.iter().sum::<u64>().max(1);
    let min_cluster_frac = if is_noisy_jpeg { 0.0025 } else { 0.0003 };
    let mut candidates: Vec<(u64, Rgba8, Oklab)> = Vec::new();
    for ci in 0..k {
        if c_tot[ci] == 0 {
            continue;
        }
        let col = Rgba8::rgb(
            (r_tot[ci] / c_tot[ci]) as u8,
            (g_tot[ci] / c_tot[ci]) as u8,
            (b_tot[ci] / c_tot[ci]) as u8,
        );
        candidates.push((c_tot[ci], col, srgb_to_oklab(col)));
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0));

    let nc = candidates.len();
    let raw_s = crate::style::raw_scale();
    let core_r = 2 * raw_s;
    let mut total_px = vec![0usize; nc];
    let mut core_px = vec![0usize; nc];
    if nc >= 3 && cfg.profile != "pixel" && cfg.profile != "photo" {
        let mut pix_assign = vec![usize::MAX; w * h];
        for idx in 0..(w * h) {
            if is_transparent[idx] {
                continue;
            }
            let px = flat_rgb[idx];
            let mut best_i = 0usize;
            let mut best_d = i32::MAX;
            for (ci, &(_, col, _)) in candidates.iter().enumerate() {
                let dr = px.r as i32 - col.r as i32;
                let dg = px.g as i32 - col.g as i32;
                let db = px.b as i32 - col.b as i32;
                let d = dr * dr + dg * dg + db * db;
                if d < best_d {
                    best_d = d;
                    best_i = ci;
                }
            }
            pix_assign[idx] = best_i;
            total_px[best_i] += 1;
        }
        for y in core_r..h.saturating_sub(core_r) {
            for x in core_r..w.saturating_sub(core_r) {
                let idx = y * w + x;
                let ci = pix_assign[idx];
                if ci < nc
                    && pix_assign[idx - core_r] == ci
                    && pix_assign[idx + core_r] == ci
                    && pix_assign[idx - core_r * w] == ci
                    && pix_assign[idx + core_r * w] == ci
                {
                    core_px[ci] += 1;
                }
            }
        }
    }

    let mut final_colors: Vec<Rgba8> = Vec::new();
    let mut final_labs: Vec<Oklab> = Vec::new();
    let mut accepted_counts: Vec<u64> = Vec::new();
    for (ci, (cnt, col, lab)) in candidates.iter().enumerate() {
        let frac = *cnt as f64 / total_bin_weight as f64;
        if final_colors.len() >= 2 && frac < min_cluster_frac {
            continue;
        }

        // Prune minor transition/halo colors that lie along the linear sRGB blend of two dominant colors
        // and lack a coherent spatial interior core (<= 3px boundary ribbons).
        if final_colors.len() >= 2
            && frac < 0.05
            && total_px[ci] > 0
            && (core_px[ci] as f64 / total_px[ci] as f64) < 0.25
        {
            let mut is_blend_fringe = false;
            'blend_check: for i in 0..final_colors.len() {
                if accepted_counts[i] < 3 * (*cnt) {
                    continue;
                }
                for j in (i + 1)..final_colors.len() {
                    if accepted_counts[j] < 3 * (*cnt) {
                        continue;
                    }
                    let ca = final_colors[i];
                    let cb = final_colors[j];
                    if edge_transition_blend(*col, ca, cb).is_some_and(|(_, e)| e <= 22.0) {
                        is_blend_fringe = true;
                        break 'blend_check;
                    }
                }
            }
            if is_blend_fringe {
                continue;
            }
        }

        let is_distinct = final_colors
            .iter()
            .zip(final_labs.iter())
            .all(|(&existing_col, &existing_lab)| {
                let dark_both = col.r.max(col.g).max(col.b) <= dark_max
                    && existing_col.r.max(existing_col.g).max(existing_col.b) <= dark_max;
                if dark_both && srgb_linf(*col, existing_col) <= dark_merge_linf {
                    return false;
                }
                oklab_distance(existing_lab, *lab) >= final_merge_dist
            });
        if is_distinct {
            final_colors.push(*col);
            final_labs.push(*lab);
            accepted_counts.push(*cnt);
        }
    }
    if final_colors.is_empty() {
        final_colors.push(candidates[0].1);
        final_labs.push(candidates[0].2);
    }
    if cfg.profile != "pixel" {
        let cap = cfg.max_colors.map(|m| m.clamp(2, 64)).unwrap_or(40);
        augment_palette(&flat_rgb, &is_transparent, w, h, &mut final_colors, &mut final_labs, cap);
        // Perceptual dedupe: two entries a viewer cannot tell apart (typically two near-blacks)
        // only create a bumpy border inside what is one flat area.
        // Visit colours by how many pixels they would win, so the dominant shade survives.
        let mut usage = vec![0u32; final_labs.len()];
        for (idx, c) in flat_rgb.iter().enumerate().step_by(3) {
            if is_transparent[idx] {
                continue;
            }
            let lab = srgb_to_oklab(*c);
            let mut best = (f32::MAX, 0usize);
            for (ci, &cl) in final_labs.iter().enumerate() {
                let d = oklab_distance(lab, cl);
                if d < best.0 {
                    best = (d, ci);
                }
            }
            usage[best.1] += 1;
        }
        let mut order: Vec<usize> = (0..final_labs.len()).collect();
        order.sort_by(|&a, &b| usage[b].cmp(&usage[a]));
        let mut keep_c: Vec<Rgba8> = Vec::new();
        let mut keep_l: Vec<Oklab> = Vec::new();
        for (c, l) in order.iter().map(|&i| (&final_colors[i], &final_labs[i])) {
            // Near-blacks only: light flat designs use tiny steps (#f4f4f4 on #fff) on purpose.
            let anime = crate::style::get() == crate::style::Style::Anime && crate::style::monotone();
            let same = |k: Oklab| {
                if anime {
                    // Posterised illustration: neighbouring shades a step apart are one tone
                    // band; keeping both only produces mottled borders.
                    let thr = if k.l + l.l < 0.6 { 0.085 } else { 0.05 };
                    return perceptual_dist(k, *l) < thr;
                }
                let thr = if k.l + l.l < 0.5 { 0.055 } else { 0.035 };
                perceptual_dist(k, *l) < thr && k.l + l.l <= 0.7
            };
            if !keep_l.iter().any(|&k| same(k)) {
                keep_c.push(*c);
                keep_l.push(*l);
            }
        }
        final_colors = keep_c;
        final_labs = keep_l;
        if crate::style::get() == crate::style::Style::Cartoon {
            prune_edge_blends(&flat_rgb, &is_transparent, w, h, &mut final_colors, &mut final_labs, true);
            add_line_inks(&flat_rgb, &is_transparent, w, h, &mut final_colors, &mut final_labs, cap);
        } else {
            prune_edge_blends(&flat_rgb, &is_transparent, w, h, &mut final_colors, &mut final_labs, false);
        }
        if cfg.profile != "photo" {
            split_flat_twins(&flat_rgb, &is_transparent, w, h, &mut final_colors, &mut final_labs, cap);
        }
    }

    let background_idx =
        detect_background(&flat_rgb, &is_transparent, w, h, &final_labs, &mut has_transparency);

    Palette {
        colors: final_colors,
        oklab: final_labs,
        background_idx,
        clear_idx: None,
            gradients: Vec::new(),
        has_transparency,
        interior_ratio,
        exact: false,
    }
}

/// Oklab distance tuned for flat artwork: hue/chroma shifts count double on mid and light
/// tones (a grey outline repainted beige is glaring), but fade out on near-blacks, where a
/// slight tint between two inks is invisible.
pub fn perceptual_dist(x: Oklab, y: Oklab) -> f32 {
    // Oklab's cube root stretches the deepest shadows: #000 vs #0c0c0c is 0.14 apart yet
    // indistinguishable on screen. Compress lightness steps among near-blacks.
    let lavg = 0.5 * (x.l + y.l);
    let dl = (x.l - y.l) * (lavg / 0.3).clamp(0.35, 1.0);
    let da = x.a - y.a;
    let db = x.b - y.b;
    let lm = 0.5 * (x.l + y.l);
    let k = 4.0 * ((lm / 0.45) * (lm / 0.45)).clamp(0.15, 1.0);
    (dl * dl + k * (da * da + db * db)).sqrt()
}

/// Pixel-to-palette Oklab distance: keeps lightness steps symmetric (`1x`, no black-pull bias)
/// while weighting hue/chroma up to ~1.8x on mid/light pixels (fading to `1x` on near-blacks so
/// dark compression noise does not tint shadows). Prevents chromatic shading pixels (e.g. mid-blue)
/// from snapping to achromatic grey entries of similar lightness.
#[inline]
pub fn assign_oklab_distance(px: Oklab, pal: Oklab) -> f32 {
    let dl = px.l - pal.l;
    let da = px.a - pal.a;
    let db = px.b - pal.b;
    let t = (px.l / 0.42).clamp(0.0, 1.0);
    let k = 1.0 + 2.2 * t * t;
    (dl * dl + k * (da * da + db * db)).sqrt()
}

/// Inks of thin, faint lines. Such a line is too narrow to form a flat area and lies between the shades
/// beside it, so clustering takes it for a blurred edge; painted in the nearest other ink, a faint
/// grey line turns pink. The middle of a line, lighter on both sides, shows its true colour.
fn add_line_inks(
    flat: &[Rgba8],
    trans: &[bool],
    w: usize,
    h: usize,
    colors: &mut Vec<Rgba8>,
    labs: &mut Vec<Oklab>,
    cap: usize,
) {
    let reach = 8usize;
    if w <= 2 * reach || h <= 2 * reach {
        return;
    }
    let lum: Vec<i32> = flat.iter().map(|c| (30 * c.r as i32 + 59 * c.g as i32 + 11 * c.b as i32) / 100).collect();
    let mut middle: Vec<(Rgba8, Oklab)> = Vec::new();
    for y in reach..h - reach {
        for x in reach..w - reach {
            let i = y * w + x;
            if trans[i] || lum[i] < 128 {
                continue;
            }
            let valley = [1usize, w].iter().any(|&s| {
                let side = |f: &dyn Fn(usize) -> usize| (3..=reach).map(|d| f(d)).map(|j| if trans[j] { 0 } else { lum[j] }).max().unwrap_or(0);
                let lowest = (1..=2).all(|d| lum[i - d * s] >= lum[i] && lum[i + d * s] >= lum[i]);
                // Faint lines only: the grey middle of a fine black line is not an ink.
                lowest && (14..=60).contains(&(side(&|d| i - d * s).min(side(&|d| i + d * s)) - lum[i]))
            });
            if valley {
                middle.push((flat[i], srgb_to_oklab(flat[i])));
            }
        }
    }
    let least = ((w + h) / 4).max(100);
    for _ in 0..4 {
        middle.retain(|m| labs.iter().all(|&l| perceptual_dist(l, m.1) > 0.045));
        if middle.len() < least || colors.len() >= cap {
            return;
        }
        // The most common shade among them.
        let mut hist: std::collections::BTreeMap<[u8; 3], u32> = Default::default();
        middle.iter().for_each(|(c, _)| *hist.entry([c.r >> 3, c.g >> 3, c.b >> 3]).or_default() += 1);
        let Some((k, _)) = hist.iter().max_by_key(|e| *e.1) else { return };
        let mut c = Rgba8::rgb(k[0] << 3 | 4, k[1] << 3 | 4, k[2] << 3 | 4);
        let mut members = 0;
        for _ in 0..3 {
            let lab = srgb_to_oklab(c);
            let near: Vec<Rgba8> = middle.iter().filter(|m| perceptual_dist(m.1, lab) < 0.04).map(|m| m.0).collect();
            members = near.len();
            if members == 0 {
                return;
            }
            let mean = |f: fn(&Rgba8) -> u8| (near.iter().map(|c| f(c) as usize).sum::<usize>() / members) as u8;
            c = Rgba8::rgb(mean(|c| c.r), mean(|c| c.g), mean(|c| c.b));
        }
        let lab = srgb_to_oklab(c);
        if members < least || labs.iter().any(|&l| perceptual_dist(l, lab) < 0.03) {
            return;
        }
        colors.push(c);
        labs.push(lab);
    }
}

/// Two large flat areas a hair apart, such as a white sticker on an off-white page, are two inks.
/// Unlike noise or a gradient they give two narrow peaks with next to nothing in between.
fn split_flat_twins(
    flat: &[Rgba8],
    trans: &[bool],
    w: usize,
    h: usize,
    colors: &mut Vec<Rgba8>,
    labs: &mut Vec<Oklab>,
    cap: usize,
) {
    let level = |c: Rgba8| (c.r as usize + c.g as usize + c.b as usize + 1) / 3;
    let mut hist = vec![[0u32; 256]; colors.len()];
    let mut own = vec![u16::MAX; flat.len()];
    for y in 2..h.saturating_sub(2) {
        for x in 2..w.saturating_sub(2) {
            let i = y * w + x;
            let near = [i - 2, i + 2, i - 2 * w, i + 2 * w];
            if trans[i] || near.iter().any(|&q| trans[q] || srgb_linf(flat[q], flat[i]) > 2) {
                continue;
            }
            let lab = srgb_to_oklab(flat[i]);
            let k = (0..labs.len()).min_by(|&a, &b| oklab_distance(lab, labs[a]).total_cmp(&oklab_distance(lab, labs[b])));
            let Some(k) = k else { return };
            own[i] = k as u16;
            hist[k][level(flat[i])] += 1;
        }
    }
    let least = (w * h / 200) as u32;
    for k in 0..hist.len() {
        if colors.len() >= cap {
            break;
        }
        let hk = &hist[k];
        let peak = |l: usize| hk[l.saturating_sub(1)..(l + 2).min(256)].iter().sum::<u32>();
        let a = (0..256).max_by_key(|&l| (peak(l), hk[l])).unwrap_or(0);
        let Some(b) = (0..256usize).filter(|l| l.abs_diff(a) >= 5).max_by_key(|&l| (peak(l), hk[l])) else { continue };
        let (lo, hi) = (a.min(b), a.max(b));
        let small = peak(a).min(peak(b));
        let between: u32 = hk[(lo + 2).min(hi)..hi.saturating_sub(1).max(lo + 2).min(256)].iter().sum();
        if small < least || between * 5 > small {
            continue;
        }
        let mean = |l: usize| {
            let (mut s, mut n) = ([0u64; 3], 0u64);
            for (i, c) in flat.iter().enumerate() {
                if own[i] as usize == k && level(*c).abs_diff(l) <= 1 {
                    s = [s[0] + c.r as u64, s[1] + c.g as u64, s[2] + c.b as u64];
                    n += 1;
                }
            }
            let v = s.map(|v| ((v + n / 2) / n.max(1)) as u8);
            Rgba8::rgb(v[0], v[1], v[2])
        };
        let (ca, cb) = (mean(a), mean(b));
        colors[k] = ca;
        labs[k] = srgb_to_oklab(ca);
        colors.push(cb);
        labs.push(srgb_to_oklab(cb));
    }
}

/// Tests whether `px` is an anti-aliased or JPEG 4:2:0 chroma-smeared transition between
/// inks `ca` and `cb`. Returns `Some((share_of_a, effective_rgb_err))`.
///
/// Standard 1D RGB blending assumes luma and chroma share one transition weight `t_y == t_c`.
/// JPEG 4:2:0 and resampled high-chroma edges (e.g. red over dark blue) smear `Cb, Cr` ~2x wider
/// than `Y`, creating bogus brown/maroon pixels well off the 1D RGB segment. Decoupling `t_y`
/// and `t_c` (with a small parsimony penalty) recognizes those fringes cleanly.
pub fn edge_transition_blend(px: Rgba8, ca: Rgba8, cb: Rgba8) -> Option<(f32, f32)> {
    let dr_ab = ca.r as i32 - cb.r as i32;
    let dg_ab = ca.g as i32 - cb.g as i32;
    let db_ab = ca.b as i32 - cb.b as i32;
    let ab2 = dr_ab * dr_ab + dg_ab * dg_ab + db_ab * db_ab;
    if ab2 < 16 {
        return None;
    }

    let dist_rgb = |p: Rgba8, q: Rgba8| -> f32 {
        let dr = p.r as f32 - q.r as f32;
        let dg = p.g as f32 - q.g as f32;
        let db = p.b as f32 - q.b as f32;
        (dr * dr + dg * dg + db * db).sqrt()
    };

    // 1D linear-sRGB blend
    let t_lin = solve_srgb_coverage(px, ca, cb);
    let e_lin = dist_rgb(px, srgb_linear_blend(ca, cb, t_lin));

    // 1D gamma-sRGB projection (`t = 1` means pure `ca`, `t = 0` means pure `cb`)
    let v = [cb.r as f32 - ca.r as f32, cb.g as f32 - ca.g as f32, cb.b as f32 - ca.b as f32];
    let p = [px.r as f32 - ca.r as f32, px.g as f32 - ca.g as f32, px.b as f32 - ca.b as f32];
    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let s = ((p[0] * v[0] + p[1] * v[1] + p[2] * v[2]) / vv).clamp(0.0, 1.0);
    let t_gam = 1.0 - s;
    let e_gam = (0..3).map(|q| (p[q] - s * v[q]).powi(2)).sum::<f32>().sqrt();

    let mut best = if e_lin <= e_gam { (t_lin, e_lin) } else { (t_gam, e_gam) };
    let mut valid_range = (0.03..=0.97).contains(&best.0);

    // Decoupled YCbCr 4:2:0 transition model on moderate/high-contrast edges.
    if ab2 >= 28 * 28 {
        let to_ycc = |c: Rgba8| -> (f32, f32, f32) {
            let (r, g, b) = (c.r as f32, c.g as f32, c.b as f32);
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            (y, b - y, r - y)
        };
        let (ya, cba, cra) = to_ycc(ca);
        let (yb, cbb, crb) = to_ycc(cb);
        let (yp, cbp, crp) = to_ycc(px);
        let dy = ya - yb;
        let dcb = cba - cbb;
        let dcr = cra - crb;
        let dc2 = dcb * dcb + dcr * dcr;
        let mut t_y = if dy.abs() >= 16.0 { ((yp - yb) / dy).clamp(0.0, 1.0) } else { -1.0 };
        let t_c = if dc2 >= 16.0 * 16.0 {
            (((cbp - cbb) * dcb + (crp - crb) * dcr) / dc2).clamp(0.0, 1.0)
        } else {
            t_y.max(0.0)
        };
        if t_y < 0.0 {
            t_y = t_c;
        }
        if (t_y - t_c).abs() <= 0.62 {
            let yh = yb + t_y * dy;
            let cbh = cbb + t_c * dcb;
            let crh = crb + t_c * dcr;
            let rh = (yh + crh).clamp(0.0, 255.0);
            let gh = (yh - 0.50937 * crh - 0.19421 * cbh).clamp(0.0, 255.0);
            let bh = (yh + cbh).clamp(0.0, 255.0);
            let e_yc = ((px.r as f32 - rh).powi(2)
                + (px.g as f32 - gh).powi(2)
                + (px.b as f32 - bh).powi(2))
            .sqrt()
                + 3.0;
            if e_yc < best.1 && ((0.03..=0.97).contains(&t_y) || (0.03..=0.97).contains(&t_c)) {
                best = (t_y, e_yc);
                valid_range = true;
            }
        }
        // High-chroma JPEG 4:2:0 edges can shift Cb and Cr slightly differently across DCT planes.
        if dc2 >= 45.0 * 45.0 {
            let t_cb = if dcb.abs() >= 24.0 {
                ((cbp - cbb) / dcb).clamp(0.0, 1.0)
            } else {
                t_c
            };
            let t_cr = if dcr.abs() >= 24.0 {
                ((crp - crb) / dcr).clamp(0.0, 1.0)
            } else {
                t_c
            };
            if (t_cb - t_cr).abs() <= 0.48 && (t_y - 0.5 * (t_cb + t_cr)).abs() <= 0.62 {
                let yh = yb + t_y * dy;
                let cbh = cbb + t_cb * dcb;
                let crh = crb + t_cr * dcr;
                let rh = (yh + crh).clamp(0.0, 255.0);
                let gh = (yh - 0.50937 * crh - 0.19421 * cbh).clamp(0.0, 255.0);
                let bh = (yh + cbh).clamp(0.0, 255.0);
                let e_yc2 = ((px.r as f32 - rh).powi(2)
                    + (px.g as f32 - gh).powi(2)
                    + (px.b as f32 - bh).powi(2))
                .sqrt()
                    + 5.0;
                if e_yc2 < best.1
                    && ((0.03..=0.97).contains(&t_y)
                        || (0.03..=0.97).contains(&t_cb)
                        || (0.03..=0.97).contains(&t_cr))
                {
                    best = (t_y, e_yc2);
                    valid_range = true;
                }
            }
        }
    }

    valid_range.then_some(best)
}

/// Prunes palette colours that own almost no solid interior and lie on an AA or JPEG 4:2:0
/// chroma-smear transition between two neighbouring inks. Runs up to 3 passes so multi-layer
/// fringes (e.g. maroon + brown between red and dark blue) peel off cleanly.
fn prune_edge_blends(
    flat_rgb: &[Rgba8],
    is_transparent: &[bool],
    w: usize,
    h: usize,
    colors: &mut Vec<Rgba8>,
    labs: &mut Vec<Oklab>,
    cartoon: bool,
) {
    let k = colors.len();
    if k < 4 {
        return;
    }
    let core_r = 2 * crate::style::raw_scale();
    let mut remove = vec![false; k];
    let share_limit = if cartoon { 0.06 } else { 0.08 };
    let core_limit = if cartoon { 0.30 } else { 0.25 };
    let yc_err_limit = if cartoon { 32.0 } else { 25.0 };
    let mut assign = vec![usize::MAX; w * h];
    let mut total = vec![0usize; k];
    let mut core = vec![0usize; k];
    let mut adj = vec![vec![0u32; k]; k];

    for _pass in 0..3 {
        let active = remove.iter().filter(|&&r| !r).count();
        if active < 4 {
            break;
        }
        total.fill(0);
        core.fill(0);
        for row in &mut adj {
            row.fill(0);
        }
        for idx in 0..w * h {
            if is_transparent[idx] {
                assign[idx] = usize::MAX;
                continue;
            }
            let lab = srgb_to_oklab(flat_rgb[idx]);
            let mut best = (f32::MAX, 0usize);
            for (ci, &cl) in labs.iter().enumerate() {
                if remove[ci] {
                    continue;
                }
                let d = assign_oklab_distance(lab, cl);
                if d < best.0 {
                    best = (d, ci);
                }
            }
            assign[idx] = best.1;
            total[best.1] += 1;
        }
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let c = assign[i];
                if c == usize::MAX {
                    continue;
                }
                if x + 1 < w {
                    let o = assign[i + 1];
                    if o != usize::MAX && o != c {
                        adj[c][o] += 1;
                        adj[o][c] += 1;
                    }
                }
                if y + 1 < h {
                    let o = assign[i + w];
                    if o != usize::MAX && o != c {
                        adj[c][o] += 1;
                        adj[o][c] += 1;
                    }
                }
                if x >= core_r && y >= core_r && x + core_r < w && y + core_r < h
                    && assign[i - core_r] == c
                    && assign[i + core_r] == c
                    && assign[i - core_r * w] == c
                    && assign[i + core_r * w] == c
                {
                    core[c] += 1;
                }
            }
        }
        let opaque: usize = total.iter().sum();
        let mut removed_any = false;
        let mut order: Vec<usize> = (0..k).filter(|&c| !remove[c]).collect();
        order.sort_by_key(|&c| total[c]);
        for &c in &order {
            if total[c] == 0 {
                remove[c] = true;
                removed_any = true;
                continue;
            }
            let share = total[c] as f64 / opaque.max(1) as f64;
            let core_ratio = core[c] as f64 / total[c] as f64;
            if share > share_limit || core_ratio > core_limit {
                continue;
            }
            // The inks this colour actually sits between (check pairs among top 3 neighbors so
            // 3-way border fringes like yellow/red/dark-blue are also caught).
            let mut nb: Vec<(usize, u32)> = (0..k).filter(|&o| o != c && !remove[o]).map(|o| (o, adj[c][o])).collect();
            nb.sort_by(|x, y| y.1.cmp(&x.1));
            if nb.len() < 2 || nb[1].1 == 0 {
                continue;
            }
            let sum_all: u32 = nb.iter().map(|e| e.1).sum();
            let top_n = nb.len().min(5);
            let ct = colors[c];
            let mut participating = [false; 5];
            for i in 0..top_n {
                if nb[i].1 * 25 < sum_all {
                    continue;
                }
                for j in (i + 1)..top_n {
                    if nb[j].1 * 25 < sum_all {
                        continue;
                    }
                    let (ca, cb) = (colors[nb[i].0], colors[nb[j].0]);
                    let v = [cb.r as f32 - ca.r as f32, cb.g as f32 - ca.g as f32, cb.b as f32 - ca.b as f32];
                    let p = [ct.r as f32 - ca.r as f32, ct.g as f32 - ca.g as f32, ct.b as f32 - ca.b as f32];
                    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    if vv < 1.0 {
                        continue;
                    }
                    let t = (p[0] * v[0] + p[1] * v[1] + p[2] * v[2]) / vv;
                    let tc = t.clamp(0.0, 1.0);
                    let e: f32 = (0..3).map(|q| (p[q] - tc * v[q]).powi(2)).sum::<f32>().sqrt();
                    let lin_t = solve_srgb_coverage(ct, ca, cb);
                    let lb = srgb_linear_blend(ca, cb, lin_t);
                    let le = ((ct.r as f32 - lb.r as f32).powi(2)
                        + (ct.g as f32 - lb.g as f32).powi(2)
                        + (ct.b as f32 - lb.b as f32).powi(2))
                    .sqrt();
                    let yc_ok = edge_transition_blend(ct, ca, cb).is_some_and(|(_, err)| err <= yc_err_limit);
                    let line_ok = if cartoon {
                        ((0.05..=0.95).contains(&t) && e <= 32.0) || ((0.05..=0.95).contains(&lin_t) && le <= 32.0)
                    } else {
                        ((0.05..=0.95).contains(&t) && e <= 22.0) || ((0.05..=0.95).contains(&lin_t) && le <= 22.0)
                    };
                    if line_ok || yc_ok {
                        participating[i] = true;
                        participating[j] = true;
                    }
                }
            }
            let covered: u32 = (0..top_n).filter(|&m| participating[m]).map(|m| nb[m].1).sum();
            let is_edge_blend = covered * 10 >= sum_all * 5;
            if is_edge_blend {
                remove[c] = true;
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }
    let mut i = 0;
    colors.retain(|_| {
        let keep = !remove[i];
        i += 1;
        keep
    });
    let mut j = 0;
    labs.retain(|_| {
        let keep = !remove[j];
        j += 1;
        keep
    });
}

/// Residual-driven palette completion. Clustering only trusts perfectly flat pixels and drops
/// small clusters, so smooth shading (mid-tones of a face), thin coloured glows and small
/// highlights end up painted with a wrong neighbouring ink. Any sizeable group of pixels that
/// is neither close to a palette colour nor explainable as an anti-aliased blend of two palette
/// colours gets its own colour.
fn augment_palette(
    flat_rgb: &[Rgba8],
    is_transparent: &[bool],
    w: usize,
    h: usize,
    colors: &mut Vec<Rgba8>,
    labs: &mut Vec<Oklab>,
    cap: usize,
) {
    const TAU_FLAT: f32 = 0.06;
    const TAU_EDGE: f32 = 0.085;
    // Hue shifts are far more visible than lightness steps (a grey outline repainted beige,
    // a teal highlight turned grey), so chroma differences count double here.
    let dist = perceptual_dist;
    let n = w * h;
    let pix_lab: Vec<Oklab> = flat_rgb.iter().map(|&c| srgb_to_oklab(c)).collect();
    let opaque = is_transparent.iter().filter(|t| !**t).count();
    let min_px = ((opaque as f64 * 0.0003) as usize).max(24);

    // Unexplained candidates: (index, is_flat).
    let mut pending: Vec<(usize, bool)> = Vec::new();
    for idx in 0..n {
        if is_transparent[idx] {
            continue;
        }
        let x = idx % w;
        let y = idx / w;
        let l = pix_lab[idx];
        let mut flat = true;
        for (dx, dy) in [
            (-2isize, 0isize),
            (-1, 0),
            (1, 0),
            (2, 0),
            (0, -2),
            (0, -1),
            (0, 1),
            (0, 2),
        ] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                let j = ny as usize * w + nx as usize;
                if !is_transparent[j] && oklab_distance(l, pix_lab[j]) > 0.032 {
                    flat = false;
                }
            }
        }
        pending.push((idx, flat));
    }

    // Nearest palette entry per pixel, updated incrementally as colours are added.
    let mut nearest: Vec<(u16, f32)> = vec![(u16::MAX, f32::MAX); n];
    let mut known = 0usize;
    let explained = |idx: usize, flat: bool, colors: &[Rgba8], nearest: &[(u16, f32)]| -> bool {
        let best_d = nearest[idx].1;
        if best_d <= TAU_FLAT {
            return true;
        }
        if flat {
            return false;
        }
        if best_d <= TAU_EDGE {
            return true;
        }
        // An anti-aliased or JPEG chroma-smeared pixel mixes inks present within +-3px.
        let x = idx % w;
        let y = idx / w;
        let mut cand: [u16; 49] = [u16::MAX; 49];
        let mut nc = 0usize;
        for ny in y.saturating_sub(3)..(y + 4).min(h) {
            for nx in x.saturating_sub(3)..(x + 4).min(w) {
                let j = ny * w + nx;
                if is_transparent[j] || nearest[j].1 > TAU_FLAT {
                    continue;
                }
                let l = nearest[j].0;
                if !cand[..nc].contains(&l) {
                    cand[nc] = l;
                    nc += 1;
                }
            }
        }
        let px = flat_rgb[idx];
        for i in 0..nc {
            for j in (i + 1)..nc {
                let ca = colors[cand[i] as usize];
                let cb = colors[cand[j] as usize];
                if edge_transition_blend(px, ca, cb).is_some_and(|(_, e)| e <= 20.0) {
                    return true;
                }
            }
        }
        false
    };

    while colors.len() < cap {
        for ci in known..labs.len() {
            let cl = labs[ci];
            for idx in 0..n {
                if !is_transparent[idx] {
                    let d = dist(pix_lab[idx], cl);
                    if d < nearest[idx].1 {
                        nearest[idx] = (ci as u16, d);
                    }
                }
            }
        }
        known = labs.len();
        pending.retain(|&(idx, flat)| !explained(idx, flat, colors, &nearest));
        if pending.len() < (min_px / 6).max(16) {
            break;
        }
        // Mode of the unexplained pixels on a 5-bit RGB histogram (flat pixels weigh more:
        // they are true fills, edge pixels may still be partial blends).
        let mut hist = vec![0u32; 1 << 15];
        let key = |c: Rgba8| ((c.r as usize >> 3) << 10) | ((c.g as usize >> 3) << 5) | (c.b as usize >> 3);
        for &(idx, flat) in &pending {
            hist[key(flat_rgb[idx])] += if flat { 3 } else { 1 };
        }
        let mut attempts = 0;
        let mut found: Option<(Rgba8, Oklab)> = None;
        while attempts < 24 && found.is_none() {
            attempts += 1;
            let mode = (0..hist.len()).max_by_key(|&k| hist[k]).unwrap();
            if hist[mode] == 0 {
                break;
            }
            let mode_c = Rgba8::rgb(
                (((mode >> 10) & 31) << 3 | 4) as u8,
                (((mode >> 5) & 31) << 3 | 4) as u8,
                ((mode & 31) << 3 | 4) as u8,
            );
            // Mean-shift the seed twice over the unexplained pixels within TAU_FLAT.
            let mut seed = srgb_to_oklab(mode_c);
            let mut members = 0usize;
            let mut mean = mode_c;
            for _ in 0..3 {
                let (mut r, mut g, mut b, mut cnt) = (0u64, 0u64, 0u64, 0u64);
                for &(idx, _) in &pending {
                    if dist(pix_lab[idx], seed) <= TAU_FLAT * 0.75 {
                        let c = flat_rgb[idx];
                        r += c.r as u64;
                        g += c.g as u64;
                        b += c.b as u64;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    break;
                }
                mean = Rgba8::rgb((r / cnt) as u8, (g / cnt) as u8, (b / cnt) as u8);
                seed = srgb_to_oklab(mean);
                members = cnt as usize;
            }
            // Clearly new colours (indicator lights, buttons, small accessories) qualify with
            // fewer pixels; near-duplicates of existing inks need a real area and a 2D interior.
            let novelty = labs.iter().map(|&l| dist(l, seed)).fold(f32::MAX, f32::min);
            let need = if novelty > 0.2 { (min_px / 6).max(16) } else if novelty > 0.15 { (min_px / 3).max(24) } else { min_px };
            let (core_members, flat_members) = if members >= need {
                let mut cm = 0usize;
                let mut fm = 0usize;
                for &(idx, is_flat) in &pending {
                    if dist(pix_lab[idx], seed) > TAU_FLAT * 0.75 {
                        continue;
                    }
                    if is_flat {
                        fm += 1;
                    }
                    let x = idx % w;
                    let y = idx / w;
                    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
                        continue;
                    }
                    let nbrs = [idx - 1, idx + 1, idx - w, idx + w];
                    if nbrs.iter().all(|&j| !is_transparent[j] && dist(pix_lab[j], seed) <= TAU_FLAT) {
                        cm += 1;
                    }
                }
                (cm, fm)
            } else {
                (members, members)
            };
            let coreless_fringe =
                w.min(h) >= 128 && members >= 32 && core_members * 12 < members && flat_members * 12 < members;
            if members < need || (novelty < 0.28 && core_members * 8 < members) || coreless_fringe {
                // Too small a group: suppress this histogram neighbourhood and try the next mode.
                for k in 0..hist.len() {
                    if hist[k] > 0 {
                        let c = Rgba8::rgb(
                            (((k >> 10) & 31) << 3 | 4) as u8,
                            (((k >> 5) & 31) << 3 | 4) as u8,
                            ((k & 31) << 3 | 4) as u8,
                        );
                        if dist(srgb_to_oklab(c), seed) <= TAU_FLAT * 1.2 {
                            hist[k] = 0;
                        }
                    }
                }
                hist[mode] = 0;
                continue;
            }
            found = Some((mean, seed));
        }
        let Some((mean, seed)) = found else { break };
        colors.push(mean);
        labs.push(seed);
    }
}

pub(crate) fn detect_background(
    flat_rgb: &[Rgba8],
    is_transparent: &[bool],
    w: usize,
    h: usize,
    final_labs: &[Oklab],
    has_transparency: &mut bool,
) -> Option<usize> {
    // A picture with transparent parts has no paper: the colour along its border is a shape,
    // like a card with cut corners, and has to be drawn.
    if *has_transparency {
        return None;
    }
    // Border background detection: transparent border beats any opaque border color.
    let mut border_counts = vec![0usize; final_labs.len()];
    let mut border_trans = 0usize;
    let mut border_total = 0usize;

    let mut count_border = |x: usize, y: usize| {
        let idx = y * w + x;
        border_total += 1;
        if is_transparent[idx] {
            border_trans += 1;
            return;
        }
        let lab = srgb_to_oklab(flat_rgb[idx]);
        let mut best_k = 0usize;
        let mut best_d = f32::MAX;
        for (ci, &clab) in final_labs.iter().enumerate() {
            let d = oklab_distance(lab, clab);
            if d < best_d {
                best_d = d;
                best_k = ci;
            }
        }
        border_counts[best_k] += 1;
    };

    for x in 0..w {
        count_border(x, 0);
        if h > 1 {
            count_border(x, h - 1);
        }
    }
    for y in 1..h.saturating_sub(1) {
        count_border(0, y);
        if w > 1 {
            count_border(w - 1, y);
        }
    }

    if border_total > 0 && border_trans * 10 >= border_total * 4 {
        *has_transparency = true;
        None
    } else if border_total > 0 {
        border_counts
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| *c)
            .and_then(|(best_i, &cnt)| {
                if cnt * 10 >= border_total * 4 {
                    Some(best_i)
                } else {
                    None
                }
            })
    } else {
        None
    }
}
