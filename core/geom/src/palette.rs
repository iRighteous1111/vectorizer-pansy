use ir::color::{oklab_distance, srgb_to_oklab, Oklab};
use ir::{EngineConfig, RasterImage, Rgba8};

#[derive(Debug, Clone)]
pub struct Palette {
    pub colors: Vec<Rgba8>,
    pub oklab: Vec<Oklab>,
    pub background_idx: Option<usize>,
    pub has_transparency: bool,
    pub interior_ratio: f32,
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
        };
    }

    // Collect 6-bit quantized bins from opaque interior pixels (4-neighbors also opaque & within 14 sRGB units).
    const BINS: usize = 64 * 64 * 64;
    let mut r_sums = vec![0u64; BINS];
    let mut g_sums = vec![0u64; BINS];
    let mut b_sums = vec![0u64; BINS];
    let mut counts = vec![0u64; BINS];
    let mut interior_total = 0usize;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if is_transparent[idx] {
                continue;
            }
            let c = flat_rgb[idx];
            let mut max_diff = 0u8;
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
            if !touches_trans && max_diff <= 14 {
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

    let interior_ratio = interior_total as f32 / opaque_total.max(1) as f32;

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
    let min_oklab_dist = if cfg.profile == "pixel" {
        0.012
    } else if is_noisy_jpeg {
        0.048
    } else if matches!(cfg.profile.as_str(), "poster" | "photo") {
        0.020
    } else {
        0.025
    };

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

    let mut final_colors = Vec::new();
    let mut final_labs = Vec::new();
    for (cnt, col, lab) in &candidates {
        let frac = *cnt as f64 / total_bin_weight as f64;
        if final_colors.len() >= 2 && frac < min_cluster_frac {
            continue;
        }
        if final_labs
            .iter()
            .all(|&existing| oklab_distance(existing, *lab) >= 0.012)
        {
            final_colors.push(*col);
            final_labs.push(*lab);
        }
    }
    if final_colors.is_empty() {
        final_colors.push(candidates[0].1);
        final_labs.push(candidates[0].2);
    }

    // Border background detection: transparent border beats any opaque border color.
    let mut border_counts = vec![0usize; final_colors.len()];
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

    let background_idx = if border_total > 0 && border_trans * 10 >= border_total * 4 {
        has_transparency = true;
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
    };

    Palette {
        colors: final_colors,
        oklab: final_labs,
        background_idx,
        has_transparency,
        interior_ratio,
    }
}
