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

/// Assigns pixels to Oklab palette entries (with transparent pixels mapped to `TRANSPARENT_LABEL`),
/// snaps anti-aliased edge pixels using sRGB blend hypothesis testing (anti-halo), and filters tiny speckles.
pub fn segment_image(img: &RasterImage, palette: &Palette, cfg: &EngineConfig) -> LabelMap {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut flat_rgb = Vec::with_capacity(w * h);
    let mut labels = vec![0u16; w * h];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let raw = pixel_rgba(img, x, y);
            if raw.a < 24 {
                flat_rgb.push(Rgba8::rgb(0, 0, 0));
                labels[idx] = TRANSPARENT_LABEL;
                continue;
            }

            let c = if raw.a == 255 {
                raw
            } else {
                composite_on_white(raw)
            };
            flat_rgb.push(c);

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

    // Anti-halo pass: resolve transition pixels along the sRGB line segment between 5x5 neighbor labels.
    if cfg.profile != "pixel" && palette.colors.len() > 2 {
        let mut next_labels = labels.clone();
        for _pass in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let cur = labels[idx];
                    if cur == TRANSPARENT_LABEL {
                        continue;
                    }
                    let px = flat_rgb[idx];
                    let cur_dist_sq = srgb_dist_sq(px, palette.colors[cur as usize]);
                    if cur_dist_sq <= 100 {
                        continue;
                    }

                    // Collect unique opaque labels in 5x5 neighborhood
                    let mut nbrs: [u16; 25] = [0; 25];
                    let mut ncnt = 0usize;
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
                            if err + 48 < best_pair_err && err <= 22 * 22 * 3 {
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

            if comp.len() < min_area {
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
                    let t = solve_srgb_coverage(ct, ca, cb);
                    if (0.04..=0.96).contains(&t) {
                        let blended = srgb_linear_blend(ca, cb, t);
                        if srgb_dist_sq(ct, blended) <= 24 * 24 * 3 {
                            let la = top1.0 as u16;
                            let lb = top2.0 as u16;
                            for &pos in &comp {
                                let lt = solve_srgb_coverage(flat_rgb[pos], ca, cb);
                                labels[pos] = if lt >= 0.5 { la } else { lb };
                            }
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

    let t1 = solve_srgb_coverage(p1, c2, c1) as f64;
    let t2 = solve_srgb_coverage(p2, c1, c2) as f64;

    let b1 = srgb_linear_blend(c2, c1, t1 as f32);
    let b2 = srgb_linear_blend(c1, c2, t2 as f32);
    if srgb_dist_sq(p1, b1) > 45 * 45 * 3 || srgb_dist_sq(p2, b2) > 45 * 45 * 3 {
        return 0.0;
    }

    (t2 - t1).clamp(-0.48, 0.48)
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
        let offset = (f_up + f_dn - 1.0).clamp(-0.48, 0.48);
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
        let offset = (f_lt + f_rt - 1.0).clamp(-0.48, 0.48);
        (Point::new(x as f64 + offset, y as f64 + 0.5), is_crisp)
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
    (f1 as f64, f2 as f64, ok)
}
