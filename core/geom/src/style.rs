//! Image-type analysis. The pipeline looks at the input before vectorizing it and picks a
//! style, so each kind of picture gets settings tuned for it and a change for one kind does
//! not disturb the others:
//!
//! * `Cartoon`  – drawn art with large flat fills and ink outlines (stickers, cartoons, chibi
//!   anime). Wants clean geometry: few, real colours, smooth curves, straight runs, round dots,
//!   unbroken outlines.
//! * `Anime`    – detailed illustration (manga covers, hatching, textured posters). Keeps fine
//!   structure; outlines still clean.
//! * `Photo`    – real-life photographs / portraits. Soft tonal regions, no line-art treatment.
//! * `Generic`  – clean logos/icons and anything else: the original, benchmark-tuned path.

use ir::RasterImage;
use std::cell::Cell;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    Generic,
    Cartoon,
    Anime,
    Photo,
}

thread_local! {
    static STYLE: Cell<Style> = const { Cell::new(Style::Generic) };
    static SCALE: Cell<usize> = const { Cell::new(1) };
    static MONOTONE: Cell<bool> = const { Cell::new(false) };
}

/// Single-hue colourful artwork (duotone posters, blue/red prints). These are usually
/// printed with grain/halftone texture and read best as flat posterised tone bands.
pub fn clear_monotone() {
    MONOTONE.with(|c| c.set(false));
}

pub fn monotone() -> bool {
    MONOTONE.with(|c| c.get())
}

/// Internal resolution factor (2 when vectorizing a 2x-upsampled raster). Width-based tests
/// ("is this a 1-2px fringe?") are defined in source pixels and scale with it.
pub fn set_scale(s: usize) {
    SCALE.with(|c| c.set(s.max(1)));
}

/// Internal resolution factor regardless of style (for geometric smoothing amounts).
pub fn raw_scale() -> usize {
    SCALE.with(|c| c.get())
}

pub fn scale() -> usize {
    // Only the cartoon profile is calibrated for scale-aware width tests; other styles keep
    // their own (benchmarked) behaviour, so tuning one kind never shifts another.
    if get() == Style::Cartoon {
        SCALE.with(|c| c.get())
    } else {
        1
    }
}

/// The settings of this thread, to be handed to its helpers: they start with the defaults.
#[derive(Clone, Copy)]
pub struct Settings(Style, usize, bool);

pub fn settings() -> Settings {
    Settings(get(), raw_scale(), monotone())
}

pub fn apply(s: Settings) {
    set(s.0);
    set_scale(s.1);
    MONOTONE.with(|c| c.set(s.2));
}

pub fn set(s: Style) {
    STYLE.with(|c| c.set(s));
}

pub fn get() -> Style {
    STYLE.with(|c| c.get())
}

/// Measured image statistics used for the decision.
#[derive(Debug, Clone, Copy)]
pub struct Stats {
    /// Share of pixels identical (±2) to their right and lower neighbour.
    pub flat: f64,
    /// Share of pixels with a soft step (3..20) to a neighbour: shading, gradients, grain.
    pub soft: f64,
    /// Share of pixels with a hard step (>60): ink edges, high-contrast detail.
    pub hard: f64,
    /// Mean chroma proxy (max-min channel) over the image.
    pub chroma: f64,
    /// Share of clearly coloured pixels (max-min > 40).
    pub colourful: f64,
    /// Hue concentration of the coloured pixels (1 = a single hue).
    pub hue_r: f64,
}

pub fn measure(img: &RasterImage) -> Stats {
    let w = img.width as usize;
    let h = img.height as usize;
    if w < 4 || h < 4 {
        return Stats { flat: 1.0, soft: 0.0, hard: 0.0, chroma: 0.0, colourful: 0.0, hue_r: 0.0 };
    }
    let px = |x: usize, y: usize| -> [i32; 4] {
        let i = (y * w + x) * 4;
        [img.rgba[i] as i32, img.rgba[i + 1] as i32, img.rgba[i + 2] as i32, img.rgba[i + 3] as i32]
    };
    let (mut flat, mut soft, mut hard, mut total) = (0usize, 0usize, 0usize, 0usize);
    let mut chroma = 0f64;
    let (mut ncol, mut hx, mut hy) = (0usize, 0f64, 0f64);
    for y in (0..h - 1).step_by(2) {
        for x in (0..w - 1).step_by(2) {
            let c = px(x, y);
            if c[3] < 128 {
                continue;
            }
            let r = px(x + 1, y);
            let d = px(x, y + 1);
            let diff = |o: [i32; 4]| (0..3).map(|k| (c[k] - o[k]).abs()).max().unwrap_or(0);
            let m = diff(r).max(diff(d));
            total += 1;
            if m <= 2 {
                flat += 1;
            } else if m <= 20 {
                soft += 1;
            } else if m > 60 {
                hard += 1;
            }
            let mx = c[0].max(c[1]).max(c[2]);
            let mn = c[0].min(c[1]).min(c[2]);
            chroma += (mx - mn) as f64;
            if mx - mn > 40 {
                ncol += 1;
                let (r, g, b) = (c[0] as f64, c[1] as f64, c[2] as f64);
                let d = (mx - mn) as f64;
                let hdeg = if mx as f64 == r {
                    60.0 * (((g - b) / d) % 6.0)
                } else if mx as f64 == g {
                    60.0 * ((b - r) / d + 2.0)
                } else {
                    60.0 * ((r - g) / d + 4.0)
                };
                let hr = hdeg.to_radians();
                hx += hr.cos();
                hy += hr.sin();
            }
        }
    }
    let t = total.max(1) as f64;
    let hue_r = if ncol > 0 { (hx * hx + hy * hy).sqrt() / ncol as f64 } else { 0.0 };
    Stats {
        flat: flat as f64 / t,
        soft: soft as f64 / t,
        hard: hard as f64 / t,
        chroma: chroma / t,
        colourful: ncol as f64 / t,
        hue_r,
    }
}

pub fn classify(img: &RasterImage) -> Style {
    let s = measure(img);
    let style = if s.flat > 0.93 {
        // Clean vector-like artwork: the original path is already exact here.
        Style::Generic
    } else if s.flat >= 0.74 {
        Style::Cartoon
    } else if s.soft > 0.15 && s.hard < 0.045 {
        // Soft tonal steps everywhere, few ink edges: a photograph.
        Style::Photo
    } else {
        Style::Anime
    };
    let mono = style == Style::Anime && s.colourful > 0.4 && s.hue_r > 0.9;
    MONOTONE.with(|c| c.set(mono));
    if std::env::var("VZ_DEBUG").is_ok() {
        eprintln!(
            "style={style:?} mono={mono} flat={:.3} soft={:.3} hard={:.3} colourful={:.2} hue_r={:.2}",
            s.flat, s.soft, s.hard, s.colourful, s.hue_r
        );
    }
    style
}
