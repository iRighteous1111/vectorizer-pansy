//! See-through surfaces: tinted glass, soft shadows, fading or pale fills made with opacity.
//!
//! The engine draws opaque shapes and leaves empty areas empty. A surface that is half
//! transparent on purpose is neither, so it is given the colour it has on white paper. Only the
//! fading at the edge towards empty areas stays transparent.

use ir::RasterImage;
use std::borrow::Cow;

/// Alpha up to which a pixel counts as empty. Fainter traces are invisible.
const EMPTY: u8 = 8;

/// The picture without see-through surfaces; the picture itself when it has none.
pub fn settle(img: &RasterImage) -> Cow<'_, RasterImage> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w < 3 || h < 3 || !has_glass(img) {
        return Cow::Borrowed(img);
    }
    let alpha = |x: usize, y: usize| img.rgba[(y * w + x) * 4 + 3];
    let rows = crate::relations::parallel(h, |y| {
        let paint = |x: usize| {
            let i = (y * w + x) * 4;
            let (p, a) = (&img.rgba[i..i + 3], alpha(x, y));
            if a <= EMPTY {
                return [0; 4];
            }
            if a >= 250 {
                return [p[0], p[1], p[2], 255];
            }
            // At the edge of something, the surface is as solid as its nearest full part.
            let around = |r: usize| {
                (y.saturating_sub(r)..=(y + r).min(h - 1)).flat_map(move |yy| (x.saturating_sub(r)..=(x + r).min(w - 1)).map(move |xx| (xx, yy)))
            };
            let edge = around(1).any(|q| alpha(q.0, q.1) <= EMPTY);
            let full = if edge { around(2).map(|q| alpha(q.0, q.1)).max().unwrap_or(a).max(a) } else { a } as f32 / 255.0;
            let on_paper = |v: u8| (v as f32 * full + 255.0 * (1.0 - full)).round() as u8;
            [on_paper(p[0]), on_paper(p[1]), on_paper(p[2]), (a as f32 / full).round().min(255.0) as u8]
        };
        (0..w).map(paint).collect::<Vec<[u8; 4]>>()
    });
    Cow::Owned(RasterImage { width: img.width, height: img.height, rgba: rows.concat().concat() })
}

/// Whether some area is evenly half transparent or slowly fading, which no edge is.
pub fn has_glass(img: &RasterImage) -> bool {
    let (w, h) = (img.width as usize, img.height as usize);
    let alpha = |x: usize, y: usize| img.rgba[(y * w + x) * 4 + 3];
    let mut count = 0usize;
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let a = alpha(x, y);
            // A surface that fades out changes slowly; even a very soft edge is steeper.
            let slope = if (40..215).contains(&a) { 10 } else { 3 };
            let steady = |b: u8| a.abs_diff(b) <= slope;
            if (16..240).contains(&a) && steady(alpha(x - 1, y)) && steady(alpha(x + 1, y)) && steady(alpha(x, y - 1)) && steady(alpha(x, y + 1)) {
                count += 1;
            }
        }
    }
    count > (w * h / 2000).max(12)
}
