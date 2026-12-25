//! Which of two drawings of a picture is closer to it.

use geom::Prepared;
use ir::{EngineConfig, RasterImage};
use resvg::{tiny_skia, usvg};

/// Difference in one channel from which a pixel is plainly the wrong colour.
const WRONG: i32 = 40;
/// Share of wrong pixels a reading of flat artwork may have without being doubted.
const DOUBT: f64 = 0.004;
/// How much of the flat reading's cost, errors times nodes, the other one may have. Nodes count
/// because noise can always be copied more closely with more of them.
const BETTER: f64 = 0.5;

/// How a drawing holds up against its picture.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    /// Share of the picture's pixels that come out plainly wrong.
    pub wrong: f64,
    pub nodes: usize,
}

impl Verdict {
    /// Good enough not to look for another reading.
    pub fn trusted(&self) -> bool {
        self.wrong <= DOUBT
    }

    /// Clearly the better reading of the two.
    pub fn beats(&self, flat: &Verdict) -> bool {
        self.wrong * (self.nodes as f64) < BETTER * flat.wrong * flat.nodes as f64
    }
}

/// Draws the picture and compares. `None` when it cannot be drawn.
pub fn judge(image: &RasterImage, prepared: &Prepared, config: &EngineConfig) -> Option<Verdict> {
    // The whole picture is compared, not what the user has removed from it.
    let plain = EngineConfig { strip_background: false, edits: Vec::new(), ..config.clone() };
    let doc = prepared.draw(&plain);
    let svg = svg_export::export_svg(&doc);
    let tree = usvg::Tree::from_str(&svg, &usvg::Options::default()).ok()?;
    let (w, h) = (image.width as usize, image.height as usize);
    // Two dots per pixel, averaged: seams between shapes must not count as errors.
    let mut map = tiny_skia::Pixmap::new(2 * image.width, 2 * image.height)?;
    map.fill(tiny_skia::Color::WHITE);
    let size = tree.size();
    let fit = tiny_skia::Transform::from_scale(2.0 * w as f32 / size.width(), 2.0 * h as f32 / size.height());
    resvg::render(&tree, fit, &mut map.as_mut());
    let drawn = map.data();

    let off = |x: usize, y: usize| {
        let p = &image.rgba[(y * w + x) * 4..][..4];
        let a = p[3] as i32;
        (0..3).any(|c| {
            let at = |x: usize, y: usize| drawn[(y * 2 * w + x) * 4 + c] as i32;
            // A quarter of the neighbours is mixed in, as in the softest edge a sharp picture has.
            let cell = |x: usize, y: usize| at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1);
            let (l, r, t, b) = (x.saturating_sub(1), (x + 1).min(w - 1), y.saturating_sub(1), (y + 1).min(h - 1));
            let got = (12 * cell(x, y) + cell(l, y) + cell(r, y) + cell(x, t) + cell(x, b)) / 64;
            let want = (p[c] as i32 * a + 255 * (255 - a)) / 255;
            (got - want).abs() > WRONG
        })
    };
    let count = (0..h).map(|y| (0..w).filter(|&x| off(x, y)).count()).sum::<usize>();
    Some(Verdict { wrong: count as f64 / (w * h).max(1) as f64, nodes: doc.structural_stats().node_count })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closer_wins_unless_it_only_copies_the_noise() {
        let flat = Verdict { wrong: 0.02, nodes: 100 };
        assert!(!flat.trusted() && Verdict { wrong: 0.003, nodes: 5 }.trusted());
        assert!(Verdict { wrong: 0.008, nodes: 105 }.beats(&flat));
        assert!(!Verdict { wrong: 0.015, nodes: 100 }.beats(&flat));
        assert!(!Verdict { wrong: 0.005, nodes: 900 }.beats(&flat));
    }

    #[test]
    fn a_missing_shape_is_seen() {
        let picture = |hole: bool| {
            let dark = |x: usize, y: usize| (12..52).contains(&x) && (12..52).contains(&y) && !(hole && (24..40).contains(&x) && (24..40).contains(&y));
            let rgba = (0..64 * 64).flat_map(|i| if dark(i % 64, i / 64) { [20, 20, 30, 255] } else { [250, 250, 250, 255] }).collect();
            RasterImage::new_rgba(64, 64, rgba).unwrap()
        };
        let config = EngineConfig::default();
        let drawn = geom::VectorGraphEngine.prepare(&picture(false), &config, None).unwrap();
        assert!(judge(&picture(false), &drawn, &config).unwrap().trusted());
        let off = judge(&picture(true), &drawn, &config).unwrap().wrong;
        assert!((off - 256.0 / 4096.0).abs() < 0.01, "{off}");
    }
}
