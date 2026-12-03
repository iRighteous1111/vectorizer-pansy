use ir::RasterImage;

/// Result of analyzing whether a raster image suffers from compression/blur degradation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DegradationMetrics {
    /// Fraction of adjacent pixel pairs whose max-channel difference is <= 2 levels.
    pub interior_ratio: f32,
    /// Ratio of 8x8 JPEG block-boundary step magnitude to non-boundary interior steps.
    pub blockiness_8x8: f32,
    /// Fraction of interior pixels exhibiting subtle ringing/mosquito variation (1 <= d <= 12).
    pub ring_frac: f32,
    /// Ratio of subtle ringing fraction to sharp-edge fraction (> 24 levels).
    pub ring_to_edge: f32,
    /// True when the heuristic recommends running `VectorCleanNet`.
    pub needs_cleaning: bool,
}

#[inline]
fn composite_white_channel(c: u8, a: u8) -> i16 {
    if a == 255 {
        c as i16
    } else if a == 0 {
        255
    } else {
        let a32 = a as i32;
        ((c as i32 * a32 + 255 * (255 - a32) + 127) / 255) as i16
    }
}

#[inline]
fn pixel_rgb_on_white(img: &RasterImage, idx: usize) -> [i16; 3] {
    let base = idx * 4;
    let a = img.rgba[base + 3];
    [
        composite_white_channel(img.rgba[base], a),
        composite_white_channel(img.rgba[base + 1], a),
        composite_white_channel(img.rgba[base + 2], a),
    ]
}

#[inline]
fn max_channel_diff(a: [i16; 3], b: [i16; 3]) -> i16 {
    let dr = (a[0] - b[0]).abs();
    let dg = (a[1] - b[1]).abs();
    let db = (a[2] - b[2]).abs();
    dr.max(dg).max(db)
}

/// Inspect a raster image to decide whether AI cleanup is needed or should be bypassed.
pub fn analyze_degradation(img: &RasterImage) -> DegradationMetrics {
    let w = img.width as usize;
    let h = img.height as usize;
    if w < 16 || h < 16 {
        return DegradationMetrics {
            interior_ratio: 1.0,
            blockiness_8x8: 1.0,
            ring_frac: 0.0,
            ring_to_edge: 0.0,
            needs_cleaning: false,
        };
    }

    let mut interior_count = 0usize;
    let mut interior_total = 0usize;
    let mut ring_count = 0usize;
    let mut edge_count = 0usize;

    let mut blk_sum = 0.0f64;
    let mut blk_cnt = 0usize;
    let mut non_blk_sum = 0.0f64;
    let mut non_blk_cnt = 0usize;

    // Pre-composite rows as needed
    for y in 0..h {
        for x in 0..w {
            let cur = pixel_rgb_on_white(img, y * w + x);
            if x + 1 < w && y + 1 < h {
                let right = pixel_rgb_on_white(img, y * w + x + 1);
                let down = pixel_rgb_on_white(img, (y + 1) * w + x);
                let dx = max_channel_diff(cur, right);
                let dy = max_channel_diff(cur, down);
                let d_max = dx.max(dy);
                interior_total += 1;
                if dx <= 2 && dy <= 2 {
                    interior_count += 1;
                }
                if (1..=12).contains(&d_max) {
                    ring_count += 1;
                }
                if d_max > 24 {
                    edge_count += 1;
                }
            }

            if x > 0 && x + 1 < w {
                let prev = pixel_rgb_on_white(img, y * w + x - 1);
                let d = max_channel_diff(cur, prev);
                // Ignore hard shape boundaries (>24) and perfectly flat fills (0) so geometric grids
                // aligned to multiples of 8 do not masquerade as JPEG ringing/blocking.
                if d > 0 && d <= 24 {
                    if x % 8 == 0 {
                        blk_sum += d as f64;
                        blk_cnt += 1;
                    } else {
                        non_blk_sum += d as f64;
                        non_blk_cnt += 1;
                    }
                }
            }

            if y > 0 && y + 1 < h {
                let up = pixel_rgb_on_white(img, (y - 1) * w + x);
                let d = max_channel_diff(cur, up);
                if d > 0 && d <= 24 {
                    if y % 8 == 0 {
                        blk_sum += d as f64;
                        blk_cnt += 1;
                    } else {
                        non_blk_sum += d as f64;
                        non_blk_cnt += 1;
                    }
                }
            }
        }
    }

    let interior_ratio = if interior_total > 0 {
        interior_count as f32 / interior_total as f32
    } else {
        1.0
    };

    let blockiness_8x8 = if blk_cnt >= 16 && non_blk_cnt >= 64 {
        let blk_avg = blk_sum / blk_cnt as f64;
        let non_avg = (non_blk_sum / non_blk_cnt as f64).max(0.25);
        (blk_avg / non_avg) as f32
    } else {
        1.0
    };

    let ring_frac = ring_count as f32 / interior_total.max(1) as f32;
    let edge_frac = edge_count as f32 / interior_total.max(1) as f32;
    let ring_to_edge = ring_frac / edge_frac.max(0.005);

    // Exact-palette rasters (pixel art, indexed PNGs, hard-edged renders) cannot carry JPEG
    // ringing or blur; their many small edges only *look* noisy to the heuristics above, and
    // running VectorCleanNet on them melts crisp blocks into blobs.
    let needs_cleaning = ((ring_frac > 0.03 && ring_to_edge > 0.45)
        || interior_ratio < 0.70
        || (blockiness_8x8 > 1.18 && interior_ratio < 0.88))
        && img.exact_palette_size(256).is_none();

    DegradationMetrics {
        interior_ratio,
        blockiness_8x8,
        ring_frac,
        ring_to_edge,
        needs_cleaning,
    }
}
