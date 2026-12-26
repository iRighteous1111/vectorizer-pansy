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
    let mut p70 = 0usize;
    for (i, &c) in hist.iter().enumerate().skip(1) {
        cum += c;
        if cum * 10 >= textured * 7 {
            p70 = i;
            break;
        }
    }
    p70 as f32 / (1.0364 * 6.0)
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
    // Detailed drawings with print/film grain (posters, scans): the grain is texture, not
    // content, and turns every surface into mottled specks. Flatten it harder.
    let style = crate::style::get();
    if style == crate::style::Style::Anime && crate::style::monotone() && sigma >= 2.0 {
        return Some(bilateral(img, (sigma * 9.0).clamp(24.0, 45.0), 4));
    }
    if sigma >= 1.6 && style != crate::style::Style::Cartoon && style != crate::style::Style::Generic {
        let passes = if sigma >= 2.6 { 4 } else { 3 };
        return Some(bilateral(img, (sigma * 7.0).clamp(12.0, 32.0), passes));
    }
    Some(bilateral(img, sigma_r, 2))
}

/// 2x Catmull-Rom upsampling (RGBA). Vectorizing at twice the resolution gives fine print,
/// hairlines and small glyph counters enough pixels to survive clustering and cleanup.
pub fn upscale2x(img: &RasterImage) -> RasterImage {
    let w = img.width as usize;
    let h = img.height as usize;
    let (w2, h2) = (w * 2, h * 2);
    let cr = |t: f32| -> [f32; 4] {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            -0.5 * t3 + t2 - 0.5 * t,
            1.5 * t3 - 2.5 * t2 + 1.0,
            -1.5 * t3 + 2.0 * t2 + 0.5 * t,
            0.5 * t3 - 0.5 * t2,
        ]
    };
    // Horizontal pass into f32 buffer.
    let mut tmp = vec![0f32; w2 * h * 4];
    for y in 0..h {
        for x2 in 0..w2 {
            let sx = (x2 as f32 + 0.5) / 2.0 - 0.5;
            let x0 = sx.floor();
            let wts = cr(sx - x0);
            for c in 0..4 {
                let mut acc = 0f32;
                for k in 0..4 {
                    let xi = (x0 as isize + k as isize - 1).clamp(0, w as isize - 1) as usize;
                    acc += wts[k] * img.rgba[(y * w + xi) * 4 + c] as f32;
                }
                tmp[(y * w2 + x2) * 4 + c] = acc;
            }
        }
    }
    let mut out = vec![0u8; w2 * h2 * 4];
    for y2 in 0..h2 {
        let sy = (y2 as f32 + 0.5) / 2.0 - 0.5;
        let y0 = sy.floor();
        let wts = cr(sy - y0);
        for x2 in 0..w2 {
            for c in 0..4 {
                let mut acc = 0f32;
                for k in 0..4 {
                    let yi = (y0 as isize + k as isize - 1).clamp(0, h as isize - 1) as usize;
                    acc += wts[k] * tmp[(yi * w2 + x2) * 4 + c];
                }
                out[(y2 * w2 + x2) * 4 + c] = acc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RasterImage {
        width: w2 as u32,
        height: h2 as u32,
        rgba: out,
    }
}

/// Unsharp mask (Gaussian sigma ~1.2 at 2x scale). Upsampling softens edges; restoring their
/// contrast separates tightly packed shapes (teeth, hair strands, glyph strokes) so the
/// segmentation finds the gaps between them instead of merging them into one tone.
pub fn unsharp(img: &RasterImage, amount: f32) -> RasterImage {
    let w = img.width as usize;
    let h = img.height as usize;
    let k = [0.0702f32, 0.1311, 0.1907, 0.2160, 0.1907, 0.1311, 0.0702];
    let mut tmp = vec![0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut acc = 0.0;
                for (j, &kv) in k.iter().enumerate() {
                    let xx = (x as isize + j as isize - 3).clamp(0, w as isize - 1) as usize;
                    acc += kv * img.rgba[(y * w + xx) * 4 + c] as f32;
                }
                tmp[(y * w + x) * 3 + c] = acc;
            }
        }
    }
    let mut out = img.rgba.clone();
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            if img.rgba[i + 3] < 24 {
                continue;
            }
            for c in 0..3 {
                let mut blur = 0.0;
                for (j, &kv) in k.iter().enumerate() {
                    let yy = (y as isize + j as isize - 3).clamp(0, h as isize - 1) as usize;
                    blur += kv * tmp[(yy * w + x) * 3 + c];
                }
                let v = img.rgba[i + c] as f32;
                out[i + c] = (v + amount * (v - blur)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RasterImage {
        width: img.width,
        height: img.height,
        rgba: out,
    }
}
