//! Edge-preserving denoising for grainy / photographic inputs.
//!
//! Film grain, paper texture and JPEG mosquito noise scatter pixels across palette clusters,
//! which shatters regions into speckles and starves the palette of real mid-tones (only
//! perfectly flat pixels are trusted when building it). A light bilateral filter removes that
//! grain while keeping ink edges and shading boundaries where they are.

use ir::RasterImage;

/// Robust per-channel noise sigma (sRGB units) via the median of a Laplacian-difference
/// operator (Immerkær). Flat artwork scores ~0; grainy photos score several units.
pub fn estimate_grain_sigma(img: &RasterImage) -> f32 {
    let w = img.width as usize;
    let h = img.height as usize;
    if w < 3 || h < 3 {
        return 0.0;
    }
    let lum = |x: usize, y: usize| -> Option<i32> {
        let i = (y * w + x) * 4;
        if img.rgba[i + 3] < 250 {
            return None;
        }
        Some((img.rgba[i] as i32 * 2 + img.rgba[i + 1] as i32 * 5 + img.rgba[i + 2] as i32) / 8 * 4)
    };
    let mut hist = vec![0u64; 2048];
    let mut total = 0u64;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut acc = 0i32;
            let mut ok = true;
            'k: for dy in 0..3 {
                for dx in 0..3 {
                    let wgt = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]][dy][dx];
                    match lum(x + dx - 1, y + dy - 1) {
                        Some(v) => acc += wgt * v,
                        None => {
                            ok = false;
                            break 'k;
                        }
                    }
                }
            }
            if !ok {
                continue;
            }
            // `lum` is scaled by 4, so |acc|/4 is the true response.
            let r = ((acc.unsigned_abs() as usize) / 4).min(2047);
            hist[r] += 1;
            total += 1;
        }
    }
    // Flat fills (large backgrounds) answer exactly 0 and say nothing about grain; measure the
    // textured part only, and only when texture covers a meaningful share of the image.
    let textured = total - hist[0];
    if total < 64 || textured * 5 < total {
        return 0.0;
    }
    let mut cum = 0u64;
    let mut median = 0usize;
    for (i, &c) in hist.iter().enumerate().skip(1) {
        cum += c;
        if cum * 2 >= textured {
            median = i;
            break;
        }
    }
    median as f32 / (0.6745 * 6.0)
}

/// Bilateral smoothing (5x5, spatial sigma 1.5) with range sigma `sigma_r` in sRGB units.
/// Transparent pixels (alpha < 24) are neither smoothed nor used as support.
pub fn bilateral(img: &RasterImage, sigma_r: f32, iterations: usize) -> RasterImage {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut src = img.rgba.clone();
    let mut dst = src.clone();
    let mut spatial = [0f32; 25];
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            spatial[((dy + 2) * 5 + dx + 2) as usize] =
                (-((dx * dx + dy * dy) as f32) / (2.0 * 1.5 * 1.5)).exp();
        }
    }
    let inv = 1.0 / (2.0 * sigma_r * sigma_r);
    for _ in 0..iterations {
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                if src[i + 3] < 24 {
                    continue;
                }
                let (r0, g0, b0) = (src[i] as f32, src[i + 1] as f32, src[i + 2] as f32);
                let (mut sr, mut sg, mut sb, mut sw) = (0f32, 0f32, 0f32, 0f32);
                for dy in -2i32..=2 {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    for dx in -2i32..=2 {
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= w as i32 {
                            continue;
                        }
                        let j = (ny as usize * w + nx as usize) * 4;
                        if src[j + 3] < 24 {
                            continue;
                        }
                        let (r, g, b) = (src[j] as f32, src[j + 1] as f32, src[j + 2] as f32);
                        let d2 = (r - r0) * (r - r0) + (g - g0) * (g - g0) + (b - b0) * (b - b0);
                        let wgt = spatial[((dy + 2) * 5 + dx + 2) as usize] * (-d2 * inv).exp();
                        sr += r * wgt;
                        sg += g * wgt;
                        sb += b * wgt;
                        sw += wgt;
                    }
                }
                dst[i] = (sr / sw).round().clamp(0.0, 255.0) as u8;
                dst[i + 1] = (sg / sw).round().clamp(0.0, 255.0) as u8;
                dst[i + 2] = (sb / sw).round().clamp(0.0, 255.0) as u8;
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }
    RasterImage {
        width: img.width,
        height: img.height,
        rgba: src,
    }
}

/// Returns a denoised copy when the input carries measurable grain, else `None`.
pub fn denoise_for_vectorization(img: &RasterImage) -> Option<RasterImage> {
    let sigma = estimate_grain_sigma(img);
    if sigma < 1.2 {
        return None;
    }
    let sigma_r = (sigma * 6.0).clamp(10.0, 30.0);
    Some(bilateral(img, sigma_r, 2))
}
