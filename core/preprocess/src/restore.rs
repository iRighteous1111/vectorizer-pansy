//! Pictures from chats and the web, as they were before they were made small and compressed.
//!
//! The reading network gives back crisp colours at a multiple of the size. The engine measures
//! that picture as exactly as one fresh from the drawing program.

use crate::reader::{Reader, SCALE};
use crate::PreprocessMode;
use ir::{EngineConfig, RasterImage};

/// Longest side of a picture the network looks at. Larger ones are halved first.
const LOOK: u32 = 1100;
/// Longest side up to which the result is twice as large as the picture.
const DOUBLE: u32 = 1000;
/// Larger pictures have enough pixels for everything that matters in them.
const LARGEST: u32 = 2 * LOOK;

/// The picture without its damage, and how many times larger it is. `None` for pictures that have
/// none, and for those that are to be taken pixel by pixel.
pub fn restore(img: &RasterImage, cfg: &EngineConfig) -> Option<(RasterImage, usize)> {
    let long = img.width.max(img.height);
    let mode = PreprocessMode::from_config(cfg);
    let wanted = matches!(cfg.profile.as_str(), "auto" | "logo" | "poster" | "photo") && mode != PreprocessMode::Off;
    // Nothing to see, nothing to repair.
    let empty = img.rgba.iter().skip(3).step_by(4).all(|&a| a == 0);
    if !wanted || empty || long > LARGEST || img.width.min(img.height) < 8 || img.exact_palette_size(64).is_some() {
        return None;
    }
    if mode != PreprocessMode::On && is_untouched(img) {
        return None;
    }
    let halved = long > LOOK;
    let source = if halved { std::borrow::Cow::Owned(half(img)) } else { std::borrow::Cow::Borrowed(img) };
    let (w, h) = (source.width as usize, source.height as usize);
    let k = if long <= DOUBLE { 2 } else { 1 };
    let (nw, nh) = (img.width as usize * k, img.height as usize * k);
    // Cells of the network's picture per pixel of the result.
    let cells = SCALE / if halved { 2 } else { 1 } / k;
    let net = Reader::global();
    let read = |rgb: &(dyn Fn(usize) -> [u8; 3] + Sync)| {
        let fine = net.read(rgb, w, h, ir::threads());
        let mean = |i: usize| -> [u8; 3] {
            let at = i / nw * cells * w * SCALE + i % nw * cells;
            let mut sum = [0usize; 3];
            for y in 0..cells {
                for p in &fine[at + y * w * SCALE..][..cells] {
                    (0..3).for_each(|c| sum[c] += p[c] as usize);
                }
            }
            sum.map(|v| ((v + cells * cells / 2) / (cells * cells)) as u8)
        };
        (0..nw * nh).map(mean).collect::<Vec<[u8; 3]>>()
    };
    let clear = source.rgba.iter().skip(3).step_by(4).any(|&a| a < 250);
    let filled = if clear { spill(&source) } else { source.rgba.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect() };
    let color = read(&|i| filled[i]);
    // How solid the picture is, read as a grey picture of its own.
    let solid = clear.then(|| read(&|i| [source.rgba[i * 4 + 3]; 3]));
    let alpha = |i: usize| match &solid {
        Some(s) => match s[i][1] {
            0..=5 => 0,
            250.. => 255,
            a => a,
        },
        None => 255,
    };
    let rgba = (0..nw * nh).flat_map(|i| [color[i][0], color[i][1], color[i][2], alpha(i)]).collect();
    Some((RasterImage { width: nw as u32, height: nh as u32, rgba }, k))
}

/// The colours of a cut-out picture, going on into its empty areas. Its own soft edge has hardly
/// any colour to go by; a surface that is see-through all over does.
fn spill(img: &RasterImage) -> Vec<[u8; 3]> {
    let (w, h) = (img.width as usize, img.height as usize);
    let alpha = |i: usize| img.rgba[i * 4 + 3];
    let mut known: Vec<bool> = (0..w * h)
        .map(|i| {
            let beside = [(i % w > 0).then(|| i.wrapping_sub(1)), (i % w + 1 < w).then(|| i + 1), (i >= w).then(|| i.wrapping_sub(w)), (i + w < w * h).then(|| i + w)];
            alpha(i) >= 230 || alpha(i) >= 16 && beside.into_iter().flatten().all(|j| alpha(j).abs_diff(alpha(i)) < 16)
        })
        .collect();
    if !known.contains(&true) {
        known = (0..w * h).map(|i| alpha(i) > 0).collect();
    }
    let mut color: Vec<[u8; 3]> = img.rgba.chunks_exact(4).zip(&known).map(|(p, &k)| if k { [p[0], p[1], p[2]] } else { [128; 3] }).collect();
    let mut todo: Vec<usize> = (0..w * h).filter(|&i| !known[i]).collect();
    for _ in 0..24 {
        let found: Vec<(usize, [u8; 3])> = todo
            .iter()
            .filter_map(|&i| {
                let (x, y) = (i % w, i / w);
                let (mut sum, mut n) = ([0usize; 3], 0);
                for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for j in (x.saturating_sub(1)..=(x + 1).min(w - 1)).map(|xx| yy * w + xx).filter(|&j| known[j]) {
                        (0..3).for_each(|c| sum[c] += color[j][c] as usize);
                        n += 1;
                    }
                }
                (n > 0).then(|| (i, sum.map(|v| (v / n) as u8)))
            })
            .collect();
        if found.is_empty() {
            break;
        }
        found.iter().for_each(|&(i, c)| (color[i], known[i]) = (c, true));
        todo.retain(|&i| !known[i]);
    }
    color
}

/// The picture at half the size, rounded up; every pixel is the mean of four.
fn half(img: &RasterImage) -> RasterImage {
    let (w, h) = (img.width as usize, img.height as usize);
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut rgba = Vec::with_capacity(nw * nh * 4);
    for y in 0..nh {
        for x in 0..nw {
            let at = |dx: usize, dy: usize| ((2 * y + dy).min(h - 1) * w + (2 * x + dx).min(w - 1)) * 4;
            let four = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)];
            rgba.extend((0..4).map(|c| ((four.iter().map(|&i| img.rgba[i + c] as u32).sum::<u32>() + 2) / 4) as u8));
        }
    }
    RasterImage { width: nw as u32, height: nh as u32, rgba }
}

/// Whether the picture is as it was drawn. Compression ripples plain areas some way off every
/// edge; making a picture smaller does so only right beside it.
fn is_untouched(img: &RasterImage) -> bool {
    let (w, h) = (img.width as usize, img.height as usize);
    if w < 16 || h < 16 {
        return false;
    }
    let steps: Vec<u8> = (0..w * h)
        .map(|i| {
            let off = |j: usize| (0..4).map(|c| img.rgba[i * 4 + c].abs_diff(img.rgba[j * 4 + c])).max().unwrap();
            let empty = |j: usize| img.rgba[j * 4 + 3] == 0;
            let one = |there: bool, j: usize| if there && !(empty(i) && empty(j)) { off(j) } else { 0 };
            one(i % w + 1 < w, (i + 1).min(w * h - 1)).max(one(i + w < w * h, (i + w).min(w * h - 1)))
        })
        .collect();
    // Without an edge there is nothing to sharpen.
    if !steps.iter().any(|&s| s > 24) {
        return true;
    }
    // Steps to the nearest edge, along rows and columns, up to nine.
    let mut far: Vec<u8> = steps.iter().map(|&s| if s > 24 { 0 } else { 9 }).collect();
    for i in 0..w * h {
        if i % w > 0 { far[i] = far[i].min(far[i - 1] + 1); }
        if i >= w { far[i] = far[i].min(far[i - w] + 1); }
    }
    for i in (0..w * h).rev() {
        if i % w + 1 < w { far[i] = far[i].min(far[i + 1] + 1); }
        if i + w < w * h { far[i] = far[i].min(far[i + w] + 1); }
    }
    let (mut near, mut rippled) = (0usize, 0usize);
    for i in (0..w * h).filter(|&i| (6..9).contains(&far[i]) && img.rgba[i * 4 + 3] >= 250) {
        near += 1;
        rippled += usize::from(steps[i] > 0);
    }
    near > 50 && rippled * 12 < near
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 90;
    const H: usize = 70;

    /// A dark disc and a bar on light ground, with soft edges; `clear` leaves the ground empty.
    fn drawing(clear: bool, scale: usize) -> RasterImage {
        let (w, h) = (W * scale, H * scale);
        let rgba = (0..w * h).flat_map(|i| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let s = scale as f32;
            let disc = (20.0 * s + 0.5 - (x - 35.0 * s).hypot(y - 35.0 * s)).clamp(0.0, 1.0);
            let bar = (4.0 * s + 0.5 - (x - 75.0 * s).abs()).clamp(0.0, 1.0);
            let on = disc.max(bar);
            let mix = |a: f32, b: f32| (a * on + b * (1.0 - on)).round() as u8;
            if clear { [40, 60, 150, (255.0 * on) as u8] } else { [mix(40.0, 240.0), mix(60.0, 240.0), mix(150.0, 240.0), 255] }
        });
        RasterImage { width: w as u32, height: h as u32, rgba: rgba.collect() }
    }

    /// Ripple around every edge, as compression leaves it.
    fn damaged(mut img: RasterImage) -> RasterImage {
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            let wave = 5.0 * ((i % img.width as usize) as f32 * 1.9).sin() * ((i / img.width as usize) as f32 * 2.3).cos();
            p[..3].iter_mut().for_each(|v| *v = (*v as f32 + wave).round().clamp(0.0, 255.0) as u8);
        }
        img
    }

    #[test]
    fn only_damaged_pictures_are_restored() {
        let cfg = EngineConfig::default();
        assert!(restore(&drawing(false, 2), &cfg).is_none(), "nothing to repair");
        let bad = damaged(drawing(false, 2));
        assert!(restore(&bad, &cfg).is_some());
        assert!(restore(&bad, &EngineConfig { ai_preprocess: "off".into(), ..cfg.clone() }).is_none());
        assert!(restore(&bad, &EngineConfig { profile: "pixel".into(), ..cfg }).is_none());
    }

    #[test]
    fn settings_are_read_as_everywhere_and_empty_pictures_are_left_alone() {
        let bad = damaged(drawing(false, 2));
        let with = |ai: &str| EngineConfig { ai_preprocess: ai.into(), ..EngineConfig::default() };
        for off in ["OFF", "False", " none "] {
            assert!(restore(&bad, &with(off)).is_none(), "{off}");
        }
        for on in ["ON", "force", "true"] {
            assert!(restore(&drawing(false, 2), &with(on)).is_some(), "{on}");
        }
        let empty = RasterImage { width: 64, height: 64, rgba: vec![0; 64 * 64 * 4] };
        assert!(restore(&empty, &with("on")).is_none());
        let ramp = (0..96 * 64).flat_map(|i| [(i % 96 * 2) as u8, 80, 120, 255]).collect();
        assert!(restore(&RasterImage { width: 96, height: 64, rgba: ramp }, &with("auto")).is_none(), "a plain ramp has no damage");
    }

    /// A surface that is see-through all over has no solid pixel to take its colour from.
    #[test]
    fn see_through_surfaces_keep_their_colour() {
        let rgba = (0..48 * 48).flat_map(|i| if i % 48 < 40 { [240, 60, 16, 128] } else { [0; 4] }).collect();
        let (out, k) = restore(&RasterImage { width: 48, height: 48, rgba }, &EngineConfig { ai_preprocess: "on".into(), ..EngineConfig::default() }).unwrap();
        let p = &out.rgba[(24 * k * 48 * k + 20 * k) * 4..][..4];
        assert!(p[0] > 220 && p[1].abs_diff(60) < 16 && p[2] < 40 && p[3].abs_diff(128) < 10, "{p:?}");
    }

    #[test]
    fn a_restored_picture_is_twice_as_large_even_and_in_place() {
        for clear in [false, true] {
            let (out, k) = restore(&damaged(drawing(clear, 1)), &EngineConfig::default()).expect("a damaged picture");
            assert_eq!((k, out.width as usize, out.height as usize), (2, 2 * W, 2 * H));
            let want = drawing(clear, 2);
            let off = |c: usize| out.rgba.iter().zip(&want.rgba).skip(c).step_by(4).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / (4 * W * H) as f64;
            if clear {
                assert!(off(3) < 4.0, "the shape is off by {}", off(3));
            } else {
                assert!((0..3).all(|c| off(c) < 4.0), "off by {} {} {}", off(0), off(1), off(2));
            }
            // The middle of the disc has its colour, the corner is ground.
            let at = |x: usize, y: usize| &out.rgba[(y * 2 * W + x) * 4..][..4];
            assert!(at(70, 70)[0].abs_diff(40) < 8 && at(70, 70)[2].abs_diff(150) < 8 && at(70, 70)[3] == 255, "{:?}", at(70, 70));
            assert!(if clear { at(2, 2)[3] == 0 } else { at(2, 2)[1].abs_diff(240) < 6 }, "{:?}", at(2, 2));
        }
    }

    /// Large pictures are looked at in overlapping squares; the seams must not show.
    #[test]
    fn squares_fit_together() {
        let img = drawing(false, 1);
        let (w, h) = (W * 6, H * 7);
        let rgb = |i: usize| {
            let j = (i / w % H) * W + i % w % W;
            [img.rgba[j * 4], img.rgba[j * 4 + 1], img.rgba[j * 4 + 2]]
        };
        let out = Reader::global().read(rgb, w, h, ir::threads());
        assert_eq!(out.len(), w * h * SCALE * SCALE);
        // The pattern repeats, so the same place in the next tile looks the same, seam or not.
        let at = |x: usize, y: usize| out[y * w * SCALE + x];
        let mut worst = 0;
        for y in (H * SCALE..(6 * H) * SCALE).step_by(3) {
            for x in (W * SCALE..4 * W * SCALE).step_by(3) {
                let (a, b) = (at(x, y), at(x + W * SCALE, y));
                worst = worst.max((0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap());
            }
        }
        assert!(worst < 60, "{worst}");
    }
}
