use crate::palette::{composite_on_white, pixel_rgba, Palette};
use ir::color::{oklab_distance, solve_srgb_coverage, srgb_linear_blend, srgb_to_oklab};
use ir::{EngineConfig, RasterImage, Rgba8};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct LabelMap {
    pub width: usize,
    pub height: usize,
    pub labels: Vec<u16>,
}

impl LabelMap {
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u16 {
        self.labels[y * self.width + x]
    }
}

#[inline]
fn srgb_dist_sq(a: Rgba8, b: Rgba8) -> i32 {
    let dr = a.r as i32 - b.r as i32;
    let dg = a.g as i32 - b.g as i32;
    let db = a.b as i32 - b.b as i32;
    dr * dr + dg * dg + db * db
}

/// Assigns pixels to Oklab palette entries, snaps anti-aliased edge pixels using sRGB blend
/// hypothesis testing (anti-halo), and filters tiny speckles.
pub fn segment_image(img: &RasterImage, palette: &Palette, cfg: &EngineConfig) -> LabelMap {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut flat_rgb = Vec::with_capacity(w * h);
    let mut labels = vec![0u16; w * h];

    let bg_fallback = palette.background_idx.unwrap_or(0) as u16;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let raw = pixel_rgba(img, x, y);
            let c = composite_on_white(raw);
            flat_rgb.push(c);

            if raw.a < 24 && palette.has_transparency {
                labels[idx] = bg_fallback;
                continue;
            }

            let lab = srgb_to_oklab(c);
            let mut best_k = 0u16;
            let mut best_d = f32::MAX;
            for (ci, &clab) in palette.oklab.iter().enumerate() {
                let d = oklab_distance(lab, clab);
                if d < best_d {
                    best_d = d;
                    best_k = ci as u16;
                }
            }
            labels[idx] = best_k;
        }
    }

    // Anti-halo pass: resolve transition pixels along the sRGB line segment between 3x3 neighbor labels.
    if cfg.profile != "pixel" && palette.colors.len() > 2 {
        let mut next_labels = labels.clone();
        for _pass in 0..2 {
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let px = flat_rgb[idx];
                    let cur = labels[idx];
                    let cur_dist_sq = srgb_dist_sq(px, palette.colors[cur as usize]);
                    if cur_dist_sq <= 144 {
                        // Already very close to its palette color (<= 12 sRGB Euclidean)
                        continue;
                    }

                    // Collect unique labels in 3x3 neighborhood
                    let mut nbrs: [u16; 9] = [0; 9];
                    let mut ncnt = 0usize;
                    for dy in -1isize..=1 {
                        let ny = y as isize + dy;
                        if ny < 0 || ny >= h as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx = x as isize + dx;
                            if nx < 0 || nx >= w as isize {
                                continue;
                            }
                            let nl = labels[ny as usize * w + nx as usize];
                            if !nbrs[..ncnt].contains(&nl) {
                                nbrs[ncnt] = nl;
                                ncnt += 1;
                            }
                        }
                    }
                    if ncnt < 2 {
                        continue;
                    }

                    let mut best_pair_err = cur_dist_sq;
                    let mut best_snap = cur;

                    for i in 0..ncnt {
                        for j in (i + 1)..ncnt {
                            let a = nbrs[i];
                            let b = nbrs[j];
                            let ca = palette.colors[a as usize];
                            let cb = palette.colors[b as usize];
                            let t = solve_srgb_coverage(px, ca, cb);
                            let blended = srgb_linear_blend(ca, cb, t);
                            let err = srgb_dist_sq(px, blended);
                            if err + 64 < best_pair_err && err <= 18 * 18 * 3 {
                                best_pair_err = err;
                                best_snap = if t >= 0.5 { a } else { b };
                            }
                        }
                    }

                    next_labels[idx] = best_snap;
                }
            }
            labels.copy_from_slice(&next_labels);
        }
    }

    // Remove tiny 4-connected speckle components
    let min_area = if cfg.profile == "pixel" {
        1usize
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
                    } else {
                        neighbor_counts[nl as usize] += 1;
                    }
                }
            }

            if comp.len() < min_area {
                if let Some((best_nbr, &cnt)) =
                    neighbor_counts.iter().enumerate().max_by_key(|(_, c)| *c)
                {
                    if cnt > 0 {
                        for &pos in &comp {
                            labels[pos] = best_nbr as u16;
                        }
                    }
                }
            }
        }
    }

    LabelMap {
        width: w,
        height: h,
        labels,
    }
}

/// Computes the 0.5-isoline sub-pixel offset in `[-0.48, +0.48]` from the grid crack
/// between pixel `(x1, y1)` (label `l1`) and pixel `(x2, y2)` (label `l2`), using
/// gamma-encoded sRGB linear-blend coverage.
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
    let c1 = palette.colors[l1 as usize];
    let c2 = palette.colors[l2 as usize];
    let p1 = composite_on_white(pixel_rgba(img, x1, y1));
    let p2 = composite_on_white(pixel_rgba(img, x2, y2));

    // How much of c2 appears in p1 (moves boundary into p1 => negative)
    let t1 = solve_srgb_coverage(p1, c2, c1) as f64;
    // How much of c1 appears in p2 (moves boundary into p2 => positive)
    let t2 = solve_srgb_coverage(p2, c1, c2) as f64;

    // Require consistent edge colors (ignore wild outlier noise)
    let b1 = srgb_linear_blend(c2, c1, t1 as f32);
    let b2 = srgb_linear_blend(c1, c2, t2 as f32);
    if srgb_dist_sq(p1, b1) > 45 * 45 * 3 || srgb_dist_sq(p2, b2) > 45 * 45 * 3 {
        return 0.0;
    }

    (t2 - t1).clamp(-0.48, 0.48)
}
