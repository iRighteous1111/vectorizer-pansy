use std::sync::OnceLock;

use ir::{RasterImage, StructureHints};

use crate::net::{
    avg_pool2x2, blend_weight, conv3x3, load_vcw_layers, res_block, tile_starts,
    upsample_bilinear2x, ConvLayer,
};

const STRUCT_MODEL_BYTES: &[u8] = include_bytes!("../../../models/structure_hint_v1.vcw");

static GLOBAL_STRUCT_NET: OnceLock<StructureHintNet> = OnceLock::new();

/// Pure-Rust inference engine for `StructureHintNet` (~71K params, 2-channel corner/straightness maps).
#[derive(Debug)]
pub struct StructureHintNet {
    convs: Vec<ConvLayer>,
}

impl StructureHintNet {
    pub fn global() -> &'static Self {
        GLOBAL_STRUCT_NET
            .get_or_init(|| Self::from_vcw_bytes(STRUCT_MODEL_BYTES).expect("valid structure VCW1"))
    }

    pub fn from_vcw_bytes(bytes: &[u8]) -> Result<Self, String> {
        Ok(Self {
            convs: load_vcw_layers(bytes, 11)?,
        })
    }

    /// Run `StructureHintNet` on CHW float32 tensor `[3, h, w]` returning `[2, h, w]` sigmoid probabilities.
    pub fn forward_chw(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        assert_eq!(input.len(), 3 * h * w);
        assert!(h >= 2 && w >= 2 && h % 2 == 0 && w % 2 == 0);

        let s0 = conv3x3(&self.convs[0], input, h, w, true);
        let s1 = res_block(&self.convs[1], &self.convs[2], &s0, h, w);

        let hs = h / 2;
        let ws = w / 2;
        let p = avg_pool2x2(&s1, 24, h, w);
        let d1 = conv3x3(&self.convs[3], &p, hs, ws, true);
        let d2 = res_block(&self.convs[4], &self.convs[5], &d1, hs, ws);
        let d3 = conv3x3(&self.convs[6], &d2, hs, ws, true);

        let u = upsample_bilinear2x(&d3, 24, hs, ws);

        let mut cat = Vec::with_capacity(48 * h * w);
        cat.extend_from_slice(&s1);
        cat.extend_from_slice(&u);

        let f0 = conv3x3(&self.convs[7], &cat, h, w, true);
        let f1 = res_block(&self.convs[8], &self.convs[9], &f0, h, w);
        let mut logits = conv3x3(&self.convs[10], &f1, h, w, false);

        for v in &mut logits {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
        logits
    }

    pub fn predict_hints(&self, img: &RasterImage) -> StructureHints {
        let w = img.width as usize;
        let h = img.height as usize;
        if w == 0 || h == 0 {
            return StructureHints {
                width: img.width,
                height: img.height,
                corner_map: Vec::new(),
                straight_map: Vec::new(),
            };
        }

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
                let r = (img.rgba[base] as f32 / 255.0) * a + (1.0 - a);
                let g = (img.rgba[base + 1] as f32 / 255.0) * a + (1.0 - a);
                let b = (img.rgba[base + 2] as f32 / 255.0) * a + (1.0 - a);
                let idx = y * pw + x;
                src_chw[idx] = r;
                src_chw[plane + idx] = g;
                src_chw[2 * plane + idx] = b;
            }
        }

        let out_chw = if pw <= 160 && ph <= 160 {
            self.forward_chw(&src_chw, ph, pw)
        } else {
            self.run_tiled_chw(&src_chw, ph, pw)
        };

        let mut corner_map = Vec::with_capacity(w * h);
        let mut straight_map = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let idx = y * pw + x;
                corner_map.push(out_chw[idx]);
                straight_map.push(out_chw[plane + idx]);
            }
        }

        StructureHints {
            width: img.width,
            height: img.height,
            corner_map,
            straight_map,
        }
    }

    fn run_tiled_chw(&self, src: &[f32], h: usize, w: usize) -> Vec<f32> {
        let tile = 128usize;
        let overlap = 16usize;
        let stride = tile - overlap;
        let plane = h * w;

        let mut accum = vec![0.0f32; 2 * plane];
        let mut weights = vec![0.0f32; plane];

        let xs = tile_starts(w, tile, stride);
        let ys = tile_starts(h, tile, stride);

        for &y0 in &ys {
            let th = (h - y0).min(tile);
            let th_even = (th + (th & 1)).max(2);
            for &x0 in &xs {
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

                let pred = self.forward_chw(&patch, th_even, tw_even);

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
                        accum[dst_idx] += wt * pred[src_idx];
                        accum[plane + dst_idx] += wt * pred[tplane + src_idx];
                    }
                }
            }
        }

        for i in 0..plane {
            let inv = 1.0 / weights[i].max(1e-6);
            accum[i] *= inv;
            accum[plane + i] *= inv;
        }
        accum
    }
}
