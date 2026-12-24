use crate::config::BenchConfig;
use anyhow::{bail, Result};
use ir::{RasterImage, StructuralStats};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageMetrics {
    pub mean_coverage_error: f64,
    pub ssim: f64,
    pub edge_f1: f64,
    pub node_count: usize,
    pub path_count: usize,
    pub shape_count: usize,
    pub circle_count: usize,
    pub ellipse_count: usize,
    pub rect_count: usize,
    pub rounded_rect_count: usize,
    pub polygon_count: usize,
    pub primitive_match_score: Option<f64>,
    pub file_size_bytes: usize,
    pub runtime_ms: f64,
}

#[inline]
fn luminance(rgba: &[u8], idx: usize) -> f64 {
    let r = rgba[idx] as f64 / 255.0;
    let g = rgba[idx + 1] as f64 / 255.0;
    let b = rgba[idx + 2] as f64 / 255.0;
    0.299 * r + 0.587 * g + 0.114 * b
}

fn to_luma_plane(img: &RasterImage) -> Vec<f64> {
    let n = (img.width as usize) * (img.height as usize);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(luminance(&img.rgba, i * 4));
    }
    out
}

fn compute_ssim_luma(a: &[f64], b: &[f64], w: usize, h: usize) -> f64 {
    const WIN: usize = 8;
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    if w < WIN || h < WIN {
        return compute_window_ssim(a, b, w, 0, 0, w, h, C1, C2);
    }

    let step = 4usize;
    let mut total = 0.0;
    let mut count = 0usize;
    let mut y = 0usize;
    while y + WIN <= h {
        let mut x = 0usize;
        while x + WIN <= w {
            total += compute_window_ssim(a, b, w, x, y, WIN, WIN, C1, C2);
            count += 1;
            x += step;
        }
        y += step;
    }
    if count == 0 {
        1.0
    } else {
        total / count as f64
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_window_ssim(
    a: &[f64],
    b: &[f64],
    stride: usize,
    x0: usize,
    y0: usize,
    ww: usize,
    wh: usize,
    c1: f64,
    c2: f64,
) -> f64 {
    let n = (ww * wh) as f64;
    let mut mean_a = 0.0;
    let mut mean_b = 0.0;
    for dy in 0..wh {
        let row = (y0 + dy) * stride + x0;
        for dx in 0..ww {
            mean_a += a[row + dx];
            mean_b += b[row + dx];
        }
    }
    mean_a /= n;
    mean_b /= n;

    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut cov = 0.0;
    for dy in 0..wh {
        let row = (y0 + dy) * stride + x0;
        for dx in 0..ww {
            let da = a[row + dx] - mean_a;
            let db = b[row + dx] - mean_b;
            var_a += da * da;
            var_b += db * db;
            cov += da * db;
        }
    }
    var_a /= n;
    var_b /= n;
    cov /= n;

    let num = (2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2);
    let den = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2);
    if den.abs() < 1e-12 {
        1.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}

fn sobel_edges(luma: &[f64], w: usize, h: usize, threshold: f64) -> Vec<bool> {
    let mut edges = vec![false; w * h];
    if w < 3 || h < 3 {
        return edges;
    }
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let at = |xx: usize, yy: usize| luma[yy * w + xx];
            let gx = -at(x - 1, y - 1)
                + at(x + 1, y - 1)
                - 2.0 * at(x - 1, y)
                + 2.0 * at(x + 1, y)
                - at(x - 1, y + 1)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1)
                - 2.0 * at(x, y - 1)
                - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            let mag = (gx * gx + gy * gy).sqrt() / 4.0;
            edges[y * w + x] = mag >= threshold;
        }
    }
    edges
}

fn compute_edge_f1(luma_a: &[f64], luma_b: &[f64], w: usize, h: usize, threshold: f64) -> f64 {
    let ea = sobel_edges(luma_a, w, h, threshold);
    let eb = sobel_edges(luma_b, w, h, threshold);

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;

    // Allow a 1-pixel tolerance neighborhood for edge alignment
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if ea[idx] {
                let mut matched = false;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0
                            && ny >= 0
                            && (nx as usize) < w
                            && (ny as usize) < h
                            && eb[ny as usize * w + nx as usize]
                        {
                            matched = true;
                        }
                    }
                }
                if matched {
                    tp += 1;
                } else {
                    fn_cnt += 1;
                }
            }
            if eb[idx] {
                let mut matched = false;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        if nx >= 0
                            && ny >= 0
                            && (nx as usize) < w
                            && (ny as usize) < h
                            && ea[ny as usize * w + nx as usize]
                        {
                            matched = true;
                        }
                    }
                }
                if !matched {
                    fp += 1;
                }
            }
        }
    }

    if tp == 0 && fp == 0 && fn_cnt == 0 {
        return 1.0;
    }
    if tp == 0 {
        return 0.0;
    }
    let prec = tp as f64 / (tp + fp) as f64;
    let rec = tp as f64 / (tp + fn_cnt) as f64;
    2.0 * prec * rec / (prec + rec)
}

fn compute_primitive_match_score(cand: &StructuralStats, gt: &StructuralStats) -> f64 {
    let gt_counts = [
        gt.circle_count,
        gt.ellipse_count,
        gt.rect_count - gt.rounded_rect_count,
        gt.rounded_rect_count,
        gt.polygon_count,
    ];
    let cand_counts = [
        cand.circle_count,
        cand.ellipse_count,
        cand.rect_count - cand.rounded_rect_count,
        cand.rounded_rect_count,
        cand.polygon_count,
    ];

    let gt_total: usize = gt_counts.iter().sum();
    if gt_total == 0 {
        return if cand.shape_count == gt.shape_count {
            1.0
        } else {
            let max_s = cand.shape_count.max(gt.shape_count).max(1) as f64;
            1.0 - (cand.shape_count.abs_diff(gt.shape_count) as f64 / max_s)
        };
    }

    let mut matched = 0usize;
    let mut excess = 0usize;
    for (c, g) in cand_counts.iter().zip(gt_counts.iter()) {
        matched += c.min(g);
        if c > g {
            excess += c - g;
        }
    }
    let denom = (gt_total + excess).max(1) as f64;
    (matched as f64 / denom).clamp(0.0, 1.0)
}

fn diff_ramp(t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    // Dark navy -> Cyan -> Yellow -> Red
    if t < 0.33 {
        let u = t / 0.33;
        [
            (15.0 * (1.0 - u) + 0.0 * u) as u8,
            (23.0 * (1.0 - u) + 190.0 * u) as u8,
            (42.0 * (1.0 - u) + 230.0 * u) as u8,
        ]
    } else if t < 0.66 {
        let u = (t - 0.33) / 0.33;
        [
            (0.0 * (1.0 - u) + 250.0 * u) as u8,
            (190.0 * (1.0 - u) + 215.0 * u) as u8,
            (230.0 * (1.0 - u) + 25.0 * u) as u8,
        ]
    } else {
        let u = (t - 0.66) / 0.34;
        [
            (250.0 * (1.0 - u) + 239.0 * u) as u8,
            (215.0 * (1.0 - u) + 45.0 * u) as u8,
            (25.0 * (1.0 - u) + 45.0 * u) as u8,
        ]
    }
}

pub fn compute_metrics(
    reference: &RasterImage,
    rendered: &RasterImage,
    candidate_stats: &StructuralStats,
    ground_truth: Option<&StructuralStats>,
    svg_bytes: usize,
    runtime_ms: f64,
    cfg: &BenchConfig,
) -> Result<(ImageMetrics, RasterImage)> {
    if reference.width != rendered.width || reference.height != rendered.height {
        bail!(
            "dimension mismatch: reference={}x{}, rendered={}x{}",
            reference.width,
            reference.height,
            rendered.width,
            rendered.height
        );
    }

    let w = reference.width as usize;
    let h = reference.height as usize;
    let px_count = w * h;

    let mut total_abs_diff = 0.0;
    let mut diff_rgba = Vec::with_capacity(px_count * 4);
    for i in 0..px_count {
        let idx = i * 4;
        let dr = (reference.rgba[idx] as f64 - rendered.rgba[idx] as f64).abs() / 255.0;
        let dg = (reference.rgba[idx + 1] as f64 - rendered.rgba[idx + 1] as f64).abs() / 255.0;
        let db = (reference.rgba[idx + 2] as f64 - rendered.rgba[idx + 2] as f64).abs() / 255.0;
        let px_err = (dr + dg + db) / 3.0;
        total_abs_diff += px_err;

        let heat = diff_ramp(px_err * cfg.diff_amplification);
        diff_rgba.extend_from_slice(&[heat[0], heat[1], heat[2], 255]);
    }

    let mean_coverage_error = total_abs_diff / px_count.max(1) as f64;
    let luma_a = to_luma_plane(reference);
    let luma_b = to_luma_plane(rendered);
    let ssim = compute_ssim_luma(&luma_a, &luma_b, w, h);
    let edge_f1 = compute_edge_f1(&luma_a, &luma_b, w, h, cfg.edge_threshold);
    let primitive_match_score =
        ground_truth.map(|gt| compute_primitive_match_score(candidate_stats, gt));

    let diff_img = RasterImage::new_rgba(reference.width, reference.height, diff_rgba)?;

    let metrics = ImageMetrics {
        mean_coverage_error,
        ssim,
        edge_f1,
        node_count: candidate_stats.node_count,
        path_count: candidate_stats.path_count,
        shape_count: candidate_stats.shape_count,
        circle_count: candidate_stats.circle_count,
        ellipse_count: candidate_stats.ellipse_count,
        rect_count: candidate_stats.rect_count,
        rounded_rect_count: candidate_stats.rounded_rect_count,
        polygon_count: candidate_stats.polygon_count,
        primitive_match_score,
        file_size_bytes: svg_bytes,
        runtime_ms,
    };

    Ok((metrics, diff_img))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_cfg() -> BenchConfig {
        BenchConfig {
            synthetic_seed: 1,
            synthetic_dir: PathBuf::from("data/synthetic"),
            real_dir: PathBuf::from("data/real"),
            output_dir: PathBuf::from("bench/out"),
            matte_rgb: [255, 255, 255],
            edge_threshold: 0.12,
            diff_amplification: 4.0,
            jpeg_qualities: vec![40, 25],
            merge_gate_tier: "real".to_string(),
        }
    }

    fn make_checker(w: u32, h: u32, invert: bool) -> RasterImage {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let on = ((x / 8) + (y / 8)) % 2 == 0;
                let v = if on ^ invert { 255 } else { 0 };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        RasterImage::new_rgba(w, h, rgba).unwrap()
    }

    #[test]
    fn identical_images_score_perfectly() {
        let img = make_checker(32, 32, false);
        let stats = StructuralStats::default();
        let (m, _) = compute_metrics(&img, &img, &stats, Some(&stats), 120, 1.0, &test_cfg()).unwrap();
        assert!((m.mean_coverage_error - 0.0).abs() < 1e-9);
        assert!(m.ssim > 0.999);
        assert!((m.edge_f1 - 1.0).abs() < 1e-9);
        assert_eq!(m.primitive_match_score, Some(1.0));
    }

    #[test]
    fn inverted_images_have_max_coverage_error_and_low_ssim() {
        let a = make_checker(32, 32, false);
        let b = make_checker(32, 32, true);
        let stats = StructuralStats::default();
        let (m, _) = compute_metrics(&a, &b, &stats, None, 120, 1.0, &test_cfg()).unwrap();
        assert!((m.mean_coverage_error - 1.0).abs() < 1e-9);
        assert!(m.ssim < 0.1);
    }
}
