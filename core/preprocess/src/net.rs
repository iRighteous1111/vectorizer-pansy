use std::sync::OnceLock;

use ir::RasterImage;

const MODEL_BYTES: &[u8] = include_bytes!("../../../models/vector_clean_v1.vcw");

static GLOBAL_NET: OnceLock<VectorCleanNet> = OnceLock::new();

#[derive(Debug)]
pub(crate) struct ConvLayer {
    pub(crate) out_c: usize,
    pub(crate) in_c: usize,
    pub(crate) weight: Vec<f32>, // [out_c, in_c, 9]
    pub(crate) bias: Vec<f32>,   // [out_c]
}

pub(crate) fn load_vcw_layers(bytes: &[u8], expected_layers: usize) -> Result<Vec<ConvLayer>, String> {
    if bytes.len() < 8 || &bytes[0..4] != b"VCW1" {
        return Err("invalid VCW1 header".to_string());
    }
    let mut off = 4usize;
    let layer_count = read_u32(bytes, &mut off)? as usize;
    let mut convs = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        let out_c = read_u32(bytes, &mut off)? as usize;
        let in_c = read_u32(bytes, &mut off)? as usize;
        let w_len = out_c * in_c * 9;
        let weight = read_f32_vec(bytes, &mut off, w_len)?;
        let bias = read_f32_vec(bytes, &mut off, out_c)?;
        convs.push(ConvLayer {
            out_c,
            in_c,
            weight,
            bias,
        });
    }
    if convs.len() != expected_layers {
        return Err(format!("expected {expected_layers} conv layers, got {}", convs.len()));
    }
    Ok(convs)
}

/// Pure-Rust inference engine for `VectorCleanNet` (~145K params).
#[derive(Debug)]
pub struct VectorCleanNet {
    convs: Vec<ConvLayer>,
}

impl VectorCleanNet {
    pub fn global() -> &'static Self {
        GLOBAL_NET.get_or_init(|| Self::from_vcw_bytes(MODEL_BYTES).expect("valid embedded VCW1 weights"))
    }

    pub fn from_vcw_bytes(bytes: &[u8]) -> Result<Self, String> {
        Ok(Self {
            convs: load_vcw_layers(bytes, 13)?,
        })
    }

    /// Run `VectorCleanNet` on CHW float32 tensor `[3, h, w]` where `h` and `w` are even.
    /// The result does not depend on `threads`.
    pub fn forward_chw(&self, input: &[f32], h: usize, w: usize, threads: usize) -> Vec<f32> {
        assert_eq!(input.len(), 3 * h * w);
        assert!(h >= 2 && w >= 2 && h % 2 == 0 && w % 2 == 0);

        let s0 = conv3x3(&self.convs[0], input, h, w, true, threads);
        let s1 = res_block(&self.convs[1], &self.convs[2], &s0, h, w, threads);
        let s2 = res_block(&self.convs[3], &self.convs[4], &s1, h, w, threads);

        let hs = h / 2;
        let ws = w / 2;
        let p = avg_pool2x2(&s2, 32, h, w);
        let d1 = conv3x3(&self.convs[5], &p, hs, ws, true, threads);
        let d2 = res_block(&self.convs[6], &self.convs[7], &d1, hs, ws, threads);
        let d3 = conv3x3(&self.convs[8], &d2, hs, ws, true, threads);

        let u = upsample_bilinear2x(&d3, 32, hs, ws);

        // Concatenate s2 [32, h, w] and u [32, h, w] -> [64, h, w]
        let mut cat = Vec::with_capacity(64 * h * w);
        cat.extend_from_slice(&s2);
        cat.extend_from_slice(&u);

        let f0 = conv3x3(&self.convs[9], &cat, h, w, true, threads);
        let f1 = res_block(&self.convs[10], &self.convs[11], &f0, h, w, threads);
        let delta = conv3x3(&self.convs[12], &f1, h, w, false, threads);

        let mut out = vec![0.0f32; 3 * h * w];
        for i in 0..out.len() {
            out[i] = (input[i] + delta[i]).clamp(0.0, 1.0);
        }
        out
    }

    /// Run tiled inference over an RGBA image using 128x128 tiles with 16px overlap blending.
    pub fn clean_rgba_image(&self, img: &RasterImage) -> RasterImage {
        let w = img.width as usize;
        let h = img.height as usize;
        if w == 0 || h == 0 {
            return img.clone();
        }

        // Pad up to even dimensions (edge-replicated) so small images work identically.
        let pw = (w + (w & 1)).max(2);
        let ph = (h + (h & 1)).max(2);
        let plane = pw * ph;
        let mut src_chw = vec![0.0f32; 3 * plane];
        for y in 0..ph {
            let sy = y.min(h - 1);
            for x in 0..pw {
                let sx = x.min(w - 1);
                let base = (sy * w + sx) * 4;
                let a = img.rgba[base + 3] as f32 / 255.0;
                // Composite transparent pixels over white so halo doesn't bleed inward
                let r = (img.rgba[base] as f32 / 255.0) * a + (1.0 - a);
                let g = (img.rgba[base + 1] as f32 / 255.0) * a + (1.0 - a);
                let b = (img.rgba[base + 2] as f32 / 255.0) * a + (1.0 - a);
                let idx = y * pw + x;
                src_chw[idx] = r;
                src_chw[plane + idx] = g;
                src_chw[2 * plane + idx] = b;
            }
        }

        let clean_chw = if pw <= 160 && ph <= 160 {
            self.forward_chw(&src_chw, ph, pw, ir::threads())
        } else {
            self.run_tiled_chw(&src_chw, ph, pw, ir::threads())
        };

        let mut opaque_count = 0usize;
        let mut gray_count = 0usize;
        for px in img.rgba.chunks_exact(4) {
            if px[3] >= 24 {
                opaque_count += 1;
                let max_c = px[0].max(px[1]).max(px[2]);
                let min_c = px[0].min(px[1]).min(px[2]);
                if max_c - min_c <= 6 {
                    gray_count += 1;
                }
            }
        }
        let is_grayscale =
            opaque_count > 0 && (gray_count as f32 / opaque_count as f32) >= 0.985;

        let mut out_rgba = img.rgba.clone();
        for y in 0..h {
            for x in 0..w {
                let base = (y * w + x) * 4;
                let a = out_rgba[base + 3];
                if a == 0 {
                    continue;
                }
                let in_r = img.rgba[base];
                let in_g = img.rgba[base + 1];
                let in_b = img.rgba[base + 2];
                let in_min = in_r.min(in_g).min(in_b);
                let in_max = in_r.max(in_g).max(in_b);

                let idx = y * pw + x;
                let mut r = (clean_chw[idx] * 255.0).round().clamp(0.0, 255.0) as u8;
                let mut g = (clean_chw[plane + idx] * 255.0).round().clamp(0.0, 255.0) as u8;
                let mut b = (clean_chw[2 * plane + idx] * 255.0).round().clamp(0.0, 255.0) as u8;

                if is_grayscale || (r.max(g).max(b) <= 18 && in_max - in_min <= 8) {
                    let luma = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    r = luma;
                    g = luma;
                    b = luma;
                }

                let min_out = r.min(g).min(b);
                let max_out = r.max(g).max(b);
                if min_out >= 251 && (max_out - min_out) <= 4 && in_min >= 230 {
                    r = 255;
                    g = 255;
                    b = 255;
                } else if max_out <= 8 && (max_out - min_out) <= 6 && in_max <= 28 {
                    r = 0;
                    g = 0;
                    b = 0;
                }

                out_rgba[base] = r;
                out_rgba[base + 1] = g;
                out_rgba[base + 2] = b;
            }
        }

        RasterImage {
            width: img.width,
            height: img.height,
            rgba: out_rgba,
        }
    }

    pub(crate) fn run_tiled_chw(&self, src: &[f32], h: usize, w: usize, threads: usize) -> Vec<f32> {
        let tile = 128usize;
        let overlap = 16usize;
        let stride = tile - overlap;
        let plane = h * w;

        let mut accum = vec![0.0f32; 3 * plane];
        let mut weights = vec![0.0f32; plane];

        let xs = tile_starts(w, tile, stride);
        let ys = tile_starts(h, tile, stride);

        for &y0 in &ys {
            let th = (h - y0).min(tile);
            let th_even = (th + (th & 1)).max(2);
            let predict = |x0: usize| {
                let tw = (w - x0).min(tile);
                let tw_even = (tw + (tw & 1)).max(2);
                let tplane = tw_even * th_even;
                let mut patch = vec![0.0f32; 3 * tplane];
                for c in 0..3 {
                    for py in 0..th_even {
                        let sy = (y0 + py).min(h - 1);
                        for px in 0..tw_even {
                            let sx = (x0 + px).min(w - 1);
                            patch[c * tplane + py * tw_even + px] = src[c * plane + sy * w + sx];
                        }
                    }
                }
                self.forward_chw(&patch, th_even, tw_even, 1)
            };
            // Tiles side by side, one thread each; they are added up in order.
            for (&x0, pred) in xs.iter().zip(side_by_side(&xs, threads, predict)) {
                let tw = (w - x0).min(tile);
                let tw_even = (tw + (tw & 1)).max(2);
                let tplane = tw_even * th_even;
                for py in 0..th {
                    let sy = y0 + py;
                    let wy = blend_weight(py, th, y0 > 0, y0 + th < h, overlap);
                    for px in 0..tw {
                        let sx = x0 + px;
                        let wx = blend_weight(px, tw, x0 > 0, x0 + tw < w, overlap);
                        let wt = wx * wy;
                        let dst_idx = sy * w + sx;
                        let src_idx = py * tw_even + px;
                        weights[dst_idx] += wt;
                        for c in 0..3 {
                            accum[c * plane + dst_idx] += wt * pred[c * tplane + src_idx];
                        }
                    }
                }
            }
        }

        for i in 0..plane {
            let inv = 1.0 / weights[i].max(1e-6);
            accum[i] *= inv;
            accum[plane + i] *= inv;
            accum[2 * plane + i] *= inv;
        }
        accum
    }
}

/// Applies `work` to every item on all threads and returns the results in order.
fn side_by_side(items: &[usize], threads: usize, work: impl Fn(usize) -> Vec<f32> + Sync) -> Vec<Vec<f32>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<OnceLock<Vec<f32>>> = items.iter().map(|_| OnceLock::new()).collect();
    std::thread::scope(|scope| {
        // Every tile in work takes some 16 MB.
        for _ in 0..threads.min(items.len()).min(16) {
            scope.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&item) = items.get(k) else { return };
                    let _ = slots[k].set(work(item));
                }
            });
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap_or_default()).collect()
}

pub(crate) fn tile_starts(len: usize, tile: usize, stride: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    loop {
        if pos + tile >= len {
            starts.push(len - tile);
            break;
        }
        starts.push(pos);
        pos += stride;
    }
    starts
}

#[inline]
pub(crate) fn blend_weight(pos: usize, len: usize, has_prev: bool, has_next: bool, overlap: usize) -> f32 {
    let mut wt = 1.0f32;
    if has_prev && pos < overlap {
        wt = wt.min((pos as f32 + 0.5) / overlap as f32);
    }
    if has_next && pos + overlap >= len {
        let dist = len - 1 - pos;
        wt = wt.min((dist as f32 + 0.5) / overlap as f32);
    }
    wt.max(1e-3)
}

pub(crate) fn res_block(c1: &ConvLayer, c2: &ConvLayer, x: &[f32], h: usize, w: usize, threads: usize) -> Vec<f32> {
    let mid = conv3x3(c1, x, h, w, true, threads);
    let mut out = conv3x3(c2, &mid, h, w, false, threads);
    for i in 0..out.len() {
        out[i] += x[i];
    }
    out
}

pub(crate) fn conv3x3(layer: &ConvLayer, input: &[f32], h: usize, w: usize, leaky: bool, threads: usize) -> Vec<f32> {
    let plane = h * w;
    let out_c = layer.out_c;
    let mut out = vec![0.0f32; out_c * plane];

    let threads = threads.min(out_c).max(1);
    let use_parallel = out_c * plane >= 16_384 && threads > 1;

    if !use_parallel {
        conv3x3_range(layer, input, h, w, leaky, 0, &mut out);
        return out;
    }

    let chunk_oc = out_c.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut oc_start = 0usize;
        for chunk in out.chunks_mut(chunk_oc * plane) {
            let oc0 = oc_start;
            let count = chunk.len() / plane;
            oc_start += count;
            scope.spawn(move || {
                conv3x3_range(layer, input, h, w, leaky, oc0, chunk);
            });
        }
    });

    out
}

/// Uses the wide registers of the processor where it has them; the arithmetic is the same.
fn conv3x3_range(layer: &ConvLayer, input: &[f32], h: usize, w: usize, leaky: bool, oc_offset: usize, out_slice: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn wide(layer: &ConvLayer, input: &[f32], h: usize, w: usize, leaky: bool, oc_offset: usize, out_slice: &mut [f32]) {
            conv3x3_body(layer, input, h, w, leaky, oc_offset, out_slice)
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the required processor feature was just checked.
            return unsafe { wide(layer, input, h, w, leaky, oc_offset, out_slice) };
        }
    }
    conv3x3_body(layer, input, h, w, leaky, oc_offset, out_slice)
}

#[inline(always)]
fn conv3x3_body(
    layer: &ConvLayer,
    input: &[f32],
    h: usize,
    w: usize,
    leaky: bool,
    oc_offset: usize,
    out_slice: &mut [f32],
) {
    let plane = h * w;
    let in_c = layer.in_c;
    let oc_count = out_slice.len() / plane;

    for local_oc in 0..oc_count {
        let oc = oc_offset + local_oc;
        let out_plane = &mut out_slice[local_oc * plane..(local_oc + 1) * plane];
        out_plane.fill(layer.bias[oc]);

        let w_oc = &layer.weight[oc * in_c * 9..(oc + 1) * in_c * 9];
        for ic in 0..in_c {
            let in_plane = &input[ic * plane..(ic + 1) * plane];
            let k = &w_oc[ic * 9..(ic + 1) * 9];
            let (k0, k1, k2, k3, k4, k5, k6, k7, k8) =
                (k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]);

            // Interior rows [1..h-1] and cols [1..w-1] without boundary branching
            if h >= 3 && w >= 3 {
                for y in 1..(h - 1) {
                    let row_up = &in_plane[(y - 1) * w..y * w];
                    let row_mid = &in_plane[y * w..(y + 1) * w];
                    let row_dn = &in_plane[(y + 1) * w..(y + 2) * w];
                    let out_row = &mut out_plane[y * w..(y + 1) * w];
                    for x in 1..(w - 1) {
                        out_row[x] += row_up[x - 1] * k0
                            + row_up[x] * k1
                            + row_up[x + 1] * k2
                            + row_mid[x - 1] * k3
                            + row_mid[x] * k4
                            + row_mid[x + 1] * k5
                            + row_dn[x - 1] * k6
                            + row_dn[x] * k7
                            + row_dn[x + 1] * k8;
                    }
                }
            }

            // Border rows and columns
            for y in 0..h {
                let is_border_y = y == 0 || y + 1 == h;
                if is_border_y {
                    for x in 0..w {
                        out_plane[y * w + x] += sample_3x3(in_plane, h, w, y, x, k);
                    }
                } else {
                    out_plane[y * w] += sample_3x3(in_plane, h, w, y, 0, k);
                    if w > 1 {
                        out_plane[y * w + (w - 1)] += sample_3x3(in_plane, h, w, y, w - 1, k);
                    }
                }
            }
        }

        if leaky {
            for v in out_plane.iter_mut() {
                if *v < 0.0 {
                    *v *= 0.1;
                }
            }
        }
    }
}

#[inline]
fn sample_3x3(in_plane: &[f32], h: usize, w: usize, y: usize, x: usize, k: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for ky in 0..3isize {
        let sy = y as isize + ky - 1;
        if sy < 0 || sy >= h as isize {
            continue;
        }
        let row = &in_plane[(sy as usize) * w..];
        let k_row = &k[(ky as usize) * 3..];
        for kx in 0..3isize {
            let sx = x as isize + kx - 1;
            if sx >= 0 && sx < w as isize {
                sum += row[sx as usize] * k_row[kx as usize];
            }
        }
    }
    sum
}

pub(crate) fn avg_pool2x2(src: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hs = h / 2;
    let ws = w / 2;
    let in_plane = h * w;
    let out_plane = hs * ws;
    let mut out = vec![0.0f32; c * out_plane];
    for ch in 0..c {
        let s = &src[ch * in_plane..(ch + 1) * in_plane];
        let d = &mut out[ch * out_plane..(ch + 1) * out_plane];
        for y in 0..hs {
            let r0 = &s[(2 * y) * w..];
            let r1 = &s[(2 * y + 1) * w..];
            for x in 0..ws {
                d[y * ws + x] = 0.25 * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
            }
        }
    }
    out
}

pub(crate) fn upsample_bilinear2x(src: &[f32], c: usize, hs: usize, ws: usize) -> Vec<f32> {
    let h = hs * 2;
    let w = ws * 2;
    let in_plane = hs * ws;
    let out_plane = h * w;
    let mut out = vec![0.0f32; c * out_plane];

    let mut y_map = Vec::with_capacity(h);
    for y in 0..h {
        let fy = (y as f32 + 0.5) * 0.5 - 0.5;
        if fy <= 0.0 {
            y_map.push((0usize, 0usize, 0.0f32));
        } else if fy >= (hs - 1) as f32 {
            y_map.push((hs - 1, hs - 1, 0.0f32));
        } else {
            let y0 = fy.floor() as usize;
            y_map.push((y0, y0 + 1, fy - y0 as f32));
        }
    }

    let mut x_map = Vec::with_capacity(w);
    for x in 0..w {
        let fx = (x as f32 + 0.5) * 0.5 - 0.5;
        if fx <= 0.0 {
            x_map.push((0usize, 0usize, 0.0f32));
        } else if fx >= (ws - 1) as f32 {
            x_map.push((ws - 1, ws - 1, 0.0f32));
        } else {
            let x0 = fx.floor() as usize;
            x_map.push((x0, x0 + 1, fx - x0 as f32));
        }
    }

    for ch in 0..c {
        let s = &src[ch * in_plane..(ch + 1) * in_plane];
        let d = &mut out[ch * out_plane..(ch + 1) * out_plane];
        for (y, &(y0, y1, wy)) in y_map.iter().enumerate() {
            let r0 = &s[y0 * ws..];
            let r1 = &s[y1 * ws..];
            let dst_row = &mut d[y * w..];
            for (x, &(x0, x1, wx)) in x_map.iter().enumerate() {
                let top = r0[x0] * (1.0 - wx) + r0[x1] * wx;
                let bot = r1[x0] * (1.0 - wx) + r1[x1] * wx;
                dst_row[x] = top * (1.0 - wy) + bot * wy;
            }
        }
    }

    out
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > bytes.len() {
        return Err("unexpected EOF reading u32".to_string());
    }
    let val = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(val)
}

fn read_f32_vec(bytes: &[u8], off: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let byte_len = count * 4;
    if *off + byte_len > bytes.len() {
        return Err("unexpected EOF reading f32 array".to_string());
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes[*off..*off + byte_len].chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    *off += byte_len;
    Ok(out)
}
