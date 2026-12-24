use serde::{Deserialize, Serialize};

/// 8-bit straight (non-premultiplied) sRGB + Alpha color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba8 {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub fn from_hex(s: &str) -> Option<Self> {
        let s = s.trim().strip_prefix('#')?;
        if s.len() != 6 {
            return None;
        }
        let v = u32::from_str_radix(s, 16).ok()?;
        Some(Self::rgb((v >> 16) as u8, (v >> 8) as u8, v as u8))
    }

    pub fn to_hex_rgb(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }
}

/// Perceptual Oklab color space (for palette clustering & color equality).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

#[inline]
fn srgb_channel_to_linear(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_channel(x: f32) -> u8 {
    let clamped = x.clamp(0.0, 1.0);
    let srgb = if clamped <= 0.0031308 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Converts an sRGB `Rgba8` color (ignoring alpha) into Oklab using Björn Ottosson's transform.
pub fn srgb_to_oklab(c: Rgba8) -> Oklab {
    let r = srgb_channel_to_linear(c.r);
    let g = srgb_channel_to_linear(c.g);
    let b = srgb_channel_to_linear(c.b);

    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    Oklab {
        l: 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        a: 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        b: 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    }
}

/// Converts an Oklab color back to opaque `Rgba8` (clamped to sRGB gamut).
pub fn oklab_to_srgb(lab: Oklab) -> Rgba8 {
    let l_ = lab.l + 0.3963377774 * lab.a + 0.2158037573 * lab.b;
    let m_ = lab.l - 0.1055613458 * lab.a - 0.0638541728 * lab.b;
    let s_ = lab.l - 0.0894841775 * lab.a - 1.2914855480 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;

    Rgba8::rgb(
        linear_to_srgb_channel(r),
        linear_to_srgb_channel(g),
        linear_to_srgb_channel(b),
    )
}

/// Euclidean distance in Oklab space for palette clustering and color matching.
pub fn oklab_distance(x: Oklab, y: Oklab) -> f32 {
    let dl = x.l - y.l;
    let da = x.a - y.a;
    let db = x.b - y.b;
    (dl * dl + da * da + db * db).sqrt()
}

/// Linearly blends `fg` over `bg` in gamma-encoded sRGB space (matching typical rasterizers like `resvg` / browsers).
pub fn srgb_linear_blend(fg: Rgba8, bg: Rgba8, coverage: f32) -> Rgba8 {
    let t = coverage.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let r = (fg.r as f32 * t + bg.r as f32 * inv).round().clamp(0.0, 255.0) as u8;
    let g = (fg.g as f32 * t + bg.g as f32 * inv).round().clamp(0.0, 255.0) as u8;
    let b = (fg.b as f32 * t + bg.b as f32 * inv).round().clamp(0.0, 255.0) as u8;
    let a = (fg.a as f32 * t + bg.a as f32 * inv).round().clamp(0.0, 255.0) as u8;
    Rgba8::new(r, g, b, a)
}

/// Solves for sub-pixel foreground coverage `t in [0, 1]` assuming linear blending in gamma-encoded sRGB:
/// `pixel ≈ bg + t * (fg - bg)` via orthogonal projection onto `(fg - bg)`.
pub fn solve_srgb_coverage(pixel: Rgba8, fg: Rgba8, bg: Rgba8) -> f32 {
    let dr = fg.r as f32 - bg.r as f32;
    let dg = fg.g as f32 - bg.g as f32;
    let db = fg.b as f32 - bg.b as f32;
    let denom = dr * dr + dg * dg + db * db;
    if denom <= 1e-6 {
        return 0.0;
    }
    let pr = pixel.r as f32 - bg.r as f32;
    let pg = pixel.g as f32 - bg.g as f32;
    let pb = pixel.b as f32 - bg.b as f32;
    ((pr * dr + pg * dg + pb * db) / denom).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_roundtrip_accuracy() {
        let samples = [
            Rgba8::rgb(0, 0, 0),
            Rgba8::rgb(255, 255, 255),
            Rgba8::rgb(255, 0, 0),
            Rgba8::rgb(0, 255, 0),
            Rgba8::rgb(0, 0, 255),
            Rgba8::rgb(128, 128, 128),
            Rgba8::rgb(42, 179, 214),
            Rgba8::rgb(230, 91, 34),
        ];
        for c in samples {
            let back = oklab_to_srgb(srgb_to_oklab(c));
            assert!((c.r as i16 - back.r as i16).abs() <= 1, "r mismatch for {c:?}: {back:?}");
            assert!((c.g as i16 - back.g as i16).abs() <= 1, "g mismatch for {c:?}: {back:?}");
            assert!((c.b as i16 - back.b as i16).abs() <= 1, "b mismatch for {c:?}: {back:?}");
        }
    }

    #[test]
    fn oklab_distance_is_symmetric() {
        let a = srgb_to_oklab(Rgba8::rgb(20, 90, 200));
        let b = srgb_to_oklab(Rgba8::rgb(220, 60, 40));
        assert!((oklab_distance(a, b) - oklab_distance(b, a)).abs() < 1e-6);
        assert!(oklab_distance(a, a) < 1e-6);
    }

    #[test]
    fn srgb_coverage_recovery() {
        let fg = Rgba8::rgb(20, 100, 240);
        let bg = Rgba8::rgb(250, 245, 240);
        for t in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let blended = srgb_linear_blend(fg, bg, t);
            let recovered = solve_srgb_coverage(blended, fg, bg);
            assert!(
                (recovered - t).abs() <= 0.01,
                "t={t}, recovered={recovered}, blended={blended:?}"
            );
        }
    }
}
