pub mod gate;
pub mod net;
pub mod struct_net;

use std::borrow::Cow;

use gate::{analyze_degradation, DegradationMetrics};
use ir::{EngineConfig, RasterImage, StructureHints};
use net::VectorCleanNet;
use struct_net::StructureHintNet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreprocessMode {
    Auto,
    On,
    Off,
}

impl PreprocessMode {
    pub fn from_config(cfg: &EngineConfig) -> Self {
        match cfg.ai_preprocess.trim().to_ascii_lowercase().as_str() {
            "on" | "force" | "true" => Self::On,
            "off" | "none" | "false" => Self::Off,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessOutcome {
    pub ran_model: bool,
    pub metrics: DegradationMetrics,
}

/// Preprocess an image according to `cfg.ai_preprocess`, bypassing clean graphics automatically.
pub fn preprocess_image<'a>(
    img: &'a RasterImage,
    cfg: &EngineConfig,
) -> (Cow<'a, RasterImage>, PreprocessOutcome) {
    let mode = PreprocessMode::from_config(cfg);
    let metrics = analyze_degradation(img);

    let should_run = match mode {
        PreprocessMode::Off => false,
        PreprocessMode::On => true,
        PreprocessMode::Auto => {
            cfg.profile != "pixel" && cfg.profile != "photo" && metrics.needs_cleaning
        }
    };

    if !should_run {
        return (
            Cow::Borrowed(img),
            PreprocessOutcome {
                ran_model: false,
                metrics,
            },
        );
    }

    let cleaned = guard_color_shift(img, VectorCleanNet::global().clean_rgba_image(img));
    (
        Cow::Owned(cleaned),
        PreprocessOutcome {
            ran_model: true,
            metrics,
        },
    )
}

/// Keeps the network's denoising and edge sharpening but rejects hue/tone changes: wherever
/// the 7x7 local mean colour of the cleaned image drifts away from the original (e.g. a thin
/// magenta glow repainted red, a highlight erased), the original pixels are restored.
fn guard_color_shift(orig: &RasterImage, mut cleaned: RasterImage) -> RasterImage {
    let w = orig.width as usize;
    let h = orig.height as usize;
    if cleaned.rgba.len() != orig.rgba.len() || w == 0 || h == 0 {
        return cleaned;
    }
    // Integral images of RGB for both rasters.
    let integral = |img: &RasterImage| -> Vec<[i64; 3]> {
        let mut ii = vec![[0i64; 3]; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = [0i64; 3];
            for x in 0..w {
                let i = (y * w + x) * 4;
                for c in 0..3 {
                    row[c] += img.rgba[i + c] as i64;
                    ii[(y + 1) * (w + 1) + x + 1][c] = ii[y * (w + 1) + x + 1][c] + row[c];
                }
            }
        }
        ii
    };
    let io = integral(orig);
    let ic = integral(&cleaned);
    // Local luminance contrast (5x5 std-dev) before/after cleaning: where the original has
    // real fine structure (strings, hatching, small text) and the network flattened it, the
    // original is kept. JPEG noise is low-contrast and stays cleaned.
    let lum_int = |img: &RasterImage| -> (Vec<f64>, Vec<f64>) {
        let mut s1 = vec![0f64; (w + 1) * (h + 1)];
        let mut s2 = vec![0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let (mut r1, mut r2) = (0f64, 0f64);
            for x in 0..w {
                let i = (y * w + x) * 4;
                let l = 0.2126 * img.rgba[i] as f64 + 0.7152 * img.rgba[i + 1] as f64 + 0.0722 * img.rgba[i + 2] as f64;
                r1 += l;
                r2 += l * l;
                s1[(y + 1) * (w + 1) + x + 1] = s1[y * (w + 1) + x + 1] + r1;
                s2[(y + 1) * (w + 1) + x + 1] = s2[y * (w + 1) + x + 1] + r2;
            }
        }
        (s1, s2)
    };
    let (o1, o2) = lum_int(orig);
    let (c1, c2) = lum_int(&cleaned);
    let local_std = |s1: &Vec<f64>, s2: &Vec<f64>, x: usize, y: usize| -> f64 {
        let x0 = x.saturating_sub(2);
        let y0 = y.saturating_sub(2);
        let x1 = (x + 3).min(w);
        let y1 = (y + 3).min(h);
        let a = ((x1 - x0) * (y1 - y0)) as f64;
        let box_sum = |s: &Vec<f64>| s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0] + s[y0 * (w + 1) + x0];
        let m = box_sum(s1) / a;
        (box_sum(s2) / a - m * m).max(0.0).sqrt()
    };
    let r = 3usize;
    let mut bad = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(w);
            let area = ((y1 - y0) * (x1 - x0)) as f64;
            let mut d2 = 0f64;
            for c in 0..3 {
                let sum = |ii: &Vec<[i64; 3]>| {
                    ii[y1 * (w + 1) + x1][c] - ii[y0 * (w + 1) + x1][c] - ii[y1 * (w + 1) + x0][c]
                        + ii[y0 * (w + 1) + x0][c]
                };
                let d = (sum(&io) - sum(&ic)) as f64 / area;
                d2 += d * d;
            }
            let mut is_bad = d2 > 18.0 * 18.0;
            if !is_bad {
                let so = local_std(&o1, &o2, x, y);
                if so > 18.0 && local_std(&c1, &c2, x, y) < 0.7 * so {
                    is_bad = true;
                }
            }
            if !is_bad {
                // A cleaned colour must already exist nearby in the original (edge sharpening
                // moves inks, it never invents them).
                let i = (y * w + x) * 4;
                let c = &cleaned.rgba[i..i + 3];
                let near = |j: usize| {
                    let o = &orig.rgba[j..j + 3];
                    let mut e = 0i32;
                    for k in 0..3 {
                        let d = c[k] as i32 - o[k] as i32;
                        e += d * d;
                    }
                    e <= 28 * 28
                };
                if !near(i) {
                    let mut found = false;
                    'f: for ny in y0.max(y.saturating_sub(2))..(y + 3).min(h) {
                        for nx in x.saturating_sub(2)..(x + 3).min(w) {
                            if near((ny * w + nx) * 4) {
                                found = true;
                                break 'f;
                            }
                        }
                    }
                    is_bad = !found;
                }
            }
            bad[y * w + x] = is_bad;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut hit = false;
            'n: for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h && bad[ny as usize * w + nx as usize] {
                        hit = true;
                        break 'n;
                    }
                }
            }
            if hit {
                let i = (y * w + x) * 4;
                cleaned.rgba[i..i + 4].copy_from_slice(&orig.rgba[i..i + 4]);
            }
        }
    }
    limit_tint(orig, &mut cleaned);
    cleaned
}

/// Cleaning may move a tint but not invent one: the colour differences of every pixel stay within
/// what the original shows around it. A grey line must not come back lilac.
fn limit_tint(orig: &RasterImage, cleaned: &mut RasterImage) {
    let (w, h) = (orig.width as usize, orig.height as usize);
    let tint = |p: &[u8]| [p[0] as i16 - p[1] as i16, p[2] as i16 - p[1] as i16];
    let mut lo: Vec<[i16; 2]> = orig.rgba.chunks_exact(4).map(tint).collect();
    let mut hi = lo.clone();
    // Range over a 5x5 window, rows first, then columns.
    for (dx, dy) in [(1usize, 0usize), (0, 1)] {
        let (l0, h0) = (lo.clone(), hi.clone());
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                for ny in y.saturating_sub(2 * dy)..=(y + 2 * dy).min(h - 1) {
                    for nx in x.saturating_sub(2 * dx)..=(x + 2 * dx).min(w - 1) {
                        let j = ny * w + nx;
                        for k in 0..2 {
                            lo[i][k] = lo[i][k].min(l0[j][k]);
                            hi[i][k] = hi[i][k].max(h0[j][k]);
                        }
                    }
                }
            }
        }
    }
    for (i, p) in cleaned.rgba.chunks_exact_mut(4).enumerate() {
        let t = tint(p);
        let u = [t[0].clamp(lo[i][0], hi[i][0]), t[1].clamp(lo[i][1], hi[i][1])];
        if u == t {
            continue;
        }
        // Same brightness, allowed tint.
        let y = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        let g = y - 0.299 * u[0] as f32 - 0.114 * u[1] as f32;
        p[0] = (g + u[0] as f32).round().clamp(0.0, 255.0) as u8;
        p[1] = g.round().clamp(0.0, 255.0) as u8;
        p[2] = (g + u[1] as f32).round().clamp(0.0, 255.0) as u8;
    }
}

/// Predict structural sharp-corner and straight-vs-curved boundary maps (`StructureHints`)
/// for geometry fitting. Disabled when `ai_preprocess == "off"` or in pixel/photo profiles.
pub fn predict_structure_hints(img: &RasterImage, cfg: &EngineConfig) -> Option<StructureHints> {
    if PreprocessMode::from_config(cfg) == PreprocessMode::Off
        || cfg.profile == "pixel"
        || cfg.profile == "photo"
    {
        return None;
    }
    Some(StructureHintNet::global().predict_hints(img))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct ParityFixture {
        width: usize,
        height: usize,
        input_chw: Vec<f32>,
        output_chw: Vec<f32>,
    }

    #[test]
    fn rust_net_matches_onnx_parity_fixture() {
        let json = include_str!("../../../models/parity_fixture.json");
        let fixture: ParityFixture = serde_json::from_str(json).expect("valid parity fixture JSON");
        let net = VectorCleanNet::global();
        let rust_out = net.forward_chw(&fixture.input_chw, fixture.height, fixture.width);
        assert_eq!(rust_out.len(), fixture.output_chw.len());

        let mut max_abs_diff = 0.0f32;
        for (a, b) in rust_out.iter().zip(fixture.output_chw.iter()) {
            let d = (a - b).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
        assert!(
            max_abs_diff < 1e-4,
            "Rust vs ONNX Runtime max_abs_diff={max_abs_diff} exceeded 1e-4"
        );
    }

    #[test]
    fn rust_struct_net_matches_onnx_parity_fixture() {
        let json = include_str!("../../../models/struct_parity_fixture.json");
        let fixture: ParityFixture =
            serde_json::from_str(json).expect("valid structure parity fixture JSON");
        let net = StructureHintNet::global();
        let rust_out = net.forward_chw(&fixture.input_chw, fixture.height, fixture.width);
        assert_eq!(rust_out.len(), fixture.output_chw.len());

        let mut max_abs_diff = 0.0f32;
        for (a, b) in rust_out.iter().zip(fixture.output_chw.iter()) {
            let d = (a - b).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
        assert!(
            max_abs_diff < 1e-4,
            "StructureHintNet Rust vs ONNX Runtime max_abs_diff={max_abs_diff} exceeded 1e-4"
        );
    }

    #[test]
    fn bypass_gate_skips_clean_graphic_and_triggers_on_blocky_image() {
        let w = 64u32;
        let h = 64u32;

        // Clean flat two-color graphic
        let mut clean_rgba = vec![255u8; (w * h * 4) as usize];
        for y in 16..48 {
            for x in 16..48 {
                let idx = ((y * w + x) * 4) as usize;
                clean_rgba[idx] = 30;
                clean_rgba[idx + 1] = 100;
                clean_rgba[idx + 2] = 220;
            }
        }
        let clean_img = RasterImage::new_rgba(w, h, clean_rgba).unwrap();
        let clean_metrics = analyze_degradation(&clean_img);
        assert!(
            !clean_metrics.needs_cleaning,
            "clean image should be bypassed: {clean_metrics:?}"
        );

        let cfg = EngineConfig::default();
        let (_, clean_outcome) = preprocess_image(&clean_img, &cfg);
        assert!(!clean_outcome.ran_model);

        // Synthetic 8x8 blocky noisy patch simulating heavy JPEG artifacts
        let mut blocky_rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let bx = (x / 8) as i32;
                let by = (y / 8) as i32;
                let base = 120 + ((bx * 11 + by * 7) % 14);
                let ripple = (((x * 3 + y * 5) % 9) as i32) - 4;
                let v = (base + ripple).clamp(0, 255) as u8;
                blocky_rgba[idx] = v;
                blocky_rgba[idx + 1] = v;
                blocky_rgba[idx + 2] = v;
            }
        }
        let blocky_img = RasterImage::new_rgba(w, h, blocky_rgba).unwrap();
        let blocky_metrics = analyze_degradation(&blocky_img);
        assert!(
            blocky_metrics.needs_cleaning,
            "blocky image should trigger cleaner: {blocky_metrics:?}"
        );
    }
}
