use ir::color::{oklab_distance, solve_srgb_coverage, srgb_linear_blend, srgb_to_oklab, Oklab};
use ir::{EngineConfig, RasterImage, Rgba8};

#[derive(Debug, Clone)]
pub struct Palette {
    pub colors: Vec<Rgba8>,
    pub oklab: Vec<Oklab>,
    pub background_idx: Option<usize>,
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
            let mut counts: std::collections::HashMap<(u8, u8, u8), u64> = std::collections::HashMap::new();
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
        for y in 2..h.saturating_sub(2) {
            for x in 2..w.saturating_sub(2) {
                let idx = y * w + x;
                let ci = pix_assign[idx];
                if ci < nc
                    && pix_assign[idx - 2] == ci
                    && pix_assign[idx + 2] == ci
                    && pix_assign[idx - 2 * w] == ci
                    && pix_assign[idx + 2 * w] == ci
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
                    let t = solve_srgb_coverage(*col, ca, cb);
                    if (0.04..=0.96).contains(&t) {
                        let b = srgb_linear_blend(ca, cb, t);
                        let dr = col.r as i32 - b.r as i32;
                        let dg = col.g as i32 - b.g as i32;
                        let db = col.b as i32 - b.b as i32;
                        if dr * dr + dg * dg + db * db <= 18 * 18 * 3 {
                            is_blend_fringe = true;
                            break 'blend_check;
                        }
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

    let background_idx =
        detect_background(&flat_rgb, &is_transparent, w, h, &final_labs, &mut has_transparency);

    Palette {
        colors: final_colors,
        oklab: final_labs,
        background_idx,
        has_transparency,
        interior_ratio,
        exact: false,
    }
}

fn detect_background(
    flat_rgb: &[Rgba8],
    is_transparent: &[bool],
    w: usize,
    h: usize,
    final_labs: &[Oklab],
    has_transparency: &mut bool,
) -> Option<usize> {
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
