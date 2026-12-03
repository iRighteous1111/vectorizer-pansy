pub mod color;

pub use color::Rgba8;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PathSegment {
    MoveTo {
        to: Point,
    },
    LineTo {
        to: Point,
    },
    QuadTo {
        ctrl: Point,
        to: Point,
    },
    CubicTo {
        ctrl1: Point,
        ctrl2: Point,
        to: Point,
    },
    ArcTo {
        rx: f64,
        ry: f64,
        x_axis_rotation_deg: f64,
        large_arc: bool,
        sweep: bool,
        to: Point,
    },
    Close,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Primitive {
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
    },
    Ellipse {
        cx: f64,
        cy: f64,
        rx: f64,
        ry: f64,
        rotation_deg: f64,
    },
    Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        rx: f64,
        ry: f64,
    },
    Polygon {
        points: Vec<Point>,
    },
    Path {
        segments: Vec<PathSegment>,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "color", rename_all = "snake_case")]
pub enum FillStyle {
    Solid(Rgba8),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeStyle {
    pub color: Rgba8,
    pub width: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    pub id: Option<String>,
    pub primitive: Primitive,
    pub fill: Option<FillStyle>,
    #[serde(default)]
    pub fill_rule: FillRule,
    pub stroke: Option<StrokeStyle>,
}

impl Shape {
    pub fn solid(id: Option<String>, primitive: Primitive, color: Rgba8) -> Self {
        Self {
            id,
            primitive,
            fill: Some(FillStyle::Solid(color)),
            fill_rule: FillRule::NonZero,
            stroke: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralStats {
    pub shape_count: usize,
    pub circle_count: usize,
    pub ellipse_count: usize,
    pub rect_count: usize,
    pub rounded_rect_count: usize,
    pub polygon_count: usize,
    pub path_count: usize,
    pub node_count: usize,
    pub corner_count_hint: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorDocument {
    pub width: f64,
    pub height: f64,
    pub background: Option<Rgba8>,
    pub shapes: Vec<Shape>,
}

impl VectorDocument {
    pub fn new(width: f64, height: f64) -> Self {
        Self {
            width,
            height,
            background: None,
            shapes: Vec::new(),
        }
    }

    pub fn structural_stats(&self) -> StructuralStats {
        let mut stats = StructuralStats::default();
        for shape in &self.shapes {
            stats.shape_count += 1;
            match &shape.primitive {
                Primitive::Circle { .. } => {
                    stats.circle_count += 1;
                    stats.node_count += 1;
                }
                Primitive::Ellipse { .. } => {
                    stats.ellipse_count += 1;
                    stats.node_count += 1;
                }
                Primitive::Rect { rx, ry, .. } => {
                    stats.rect_count += 1;
                    if *rx > 1e-6 || *ry > 1e-6 {
                        stats.rounded_rect_count += 1;
                    }
                    stats.node_count += 4;
                }
                Primitive::Polygon { points } => {
                    stats.polygon_count += 1;
                    stats.node_count += points.len();
                }
                Primitive::Path { segments } => {
                    stats.path_count += 1;
                    stats.node_count += segments
                        .iter()
                        .filter(|seg| !matches!(seg, PathSegment::Close))
                        .count();
                }
            }
        }
        stats
    }
}

/// Straight (non-premultiplied) RGBA8 raster image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RasterImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl RasterImage {
    /// Number of distinct opaque colours if the image is an exact-palette raster: hard alpha
    /// (only 0 or 255), at most `limit` distinct colours, and nearly every colour owns flat
    /// interior pixels. That last test separates indexed art / hard-edged renders (every colour
    /// is an intentional fill) from small anti-aliased graphics, whose few dozen extra colours
    /// are edge-only AA blends. Returns `None` otherwise.
    pub fn exact_palette_size(&self, limit: usize) -> Option<usize> {
        let w = self.width as usize;
        let h = self.height as usize;
        let key_at = |i: usize| -> Option<u32> {
            let px = &self.rgba[i * 4..i * 4 + 4];
            if px[3] == 0 {
                None
            } else {
                Some(u32::from_le_bytes([px[0], px[1], px[2], 0]))
            }
        };
        // (colour, has_interior) sorted by colour
        let mut seen: Vec<(u32, bool)> = Vec::with_capacity(limit + 1);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let a = self.rgba[i * 4 + 3];
                if a == 0 {
                    continue;
                }
                if a != 255 {
                    return None;
                }
                let k = key_at(i).unwrap_or(0);
                let interior = x > 0
                    && y > 0
                    && x + 1 < w
                    && y + 1 < h
                    && key_at(i - 1) == Some(k)
                    && key_at(i + 1) == Some(k)
                    && key_at(i - w) == Some(k)
                    && key_at(i + w) == Some(k);
                match seen.binary_search_by_key(&k, |e| e.0) {
                    Ok(pos) => seen[pos].1 |= interior,
                    Err(pos) => {
                        if seen.len() >= limit {
                            return None;
                        }
                        seen.insert(pos, (k, interior));
                    }
                }
            }
        }
        if seen.is_empty() {
            return None;
        }
        let with_interior = seen.iter().filter(|e| e.1).count();
        if with_interior * 10 < seen.len() * 6 {
            return None;
        }
        Some(seen.len())
    }

    pub fn new_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, EngineError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidInput("image dimensions overflow".into()))?;
        if rgba.len() != expected {
            return Err(EngineError::InvalidInput(format!(
                "expected {expected} RGBA bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }
}

/// Dense per-pixel AI structural guidance maps (sharp corners + straight-vs-curved boundary cues).
#[derive(Debug, Clone)]
pub struct StructureHints {
    pub width: u32,
    pub height: u32,
    pub corner_map: Vec<f32>,
    pub straight_map: Vec<f32>,
}

impl StructureHints {
    #[inline]
    pub fn sample_corner(&self, x: f64, y: f64) -> f32 {
        sample_bilinear(&self.corner_map, self.width as usize, self.height as usize, x, y)
    }

    #[inline]
    pub fn sample_straight(&self, x: f64, y: f64) -> f32 {
        sample_bilinear(&self.straight_map, self.width as usize, self.height as usize, x, y)
    }
}

#[inline]
fn sample_bilinear(map: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if w == 0 || h == 0 || map.len() < w * h {
        return 0.0;
    }
    let cx = x.clamp(0.0, (w - 1) as f64);
    let cy = y.clamp(0.0, (h - 1) as f64);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = (cx - x0 as f64) as f32;
    let wy = (cy - y0 as f64) as f32;

    let v00 = map[y0 * w + x0];
    let v10 = map[y0 * w + x1];
    let v01 = map[y1 * w + x0];
    let v11 = map[y1 * w + x1];

    let top = v00 * (1.0 - wx) + v10 * wx;
    let bot = v01 * (1.0 - wx) + v11 * wx;
    top * (1.0 - wy) + bot * wy
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub profile: String,
    pub max_colors: Option<usize>,
    pub preserve_primitives: bool,
    pub detail: f32,
    pub smoothness: f32,
    pub tolerance: f32,
    pub filter_speckle: usize,
    pub cutout: bool,
    pub strip_background: bool,
    pub ai_preprocess: String,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            profile: "auto".to_string(),
            max_colors: None,
            preserve_primitives: true,
            detail: 0.6,
            smoothness: 0.5,
            tolerance: 1.5,
            filter_speckle: 4,
            cutout: false,
            strip_background: false,
            ai_preprocess: "auto".to_string(),
        }
    }
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid raster input: {0}")]
    InvalidInput(String),
    #[error("vectorization failed: {0}")]
    Processing(String),
}

/// Callback invoked during vectorization to report `(stage_label, progress_percent_0_100)`.
pub type ProgressFn<'a> = &'a (dyn Fn(&str, u8) + Send + Sync);

/// Shared interface implemented by our custom geometry engine as well as baseline/fallback engines (VTracer, Open Vectorizer).
pub trait VectorizerEngine: Send + Sync {
    fn name(&self) -> &'static str;
    fn vectorize(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
    ) -> Result<VectorDocument, EngineError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structural_stats_counts_primitives_and_nodes() {
        let mut doc = VectorDocument::new(100.0, 100.0);
        doc.shapes.push(Shape::solid(
            Some("c".into()),
            Primitive::Circle {
                cx: 50.0,
                cy: 50.0,
                r: 20.0,
            },
            Rgba8::rgb(255, 0, 0),
        ));
        doc.shapes.push(Shape::solid(
            Some("r".into()),
            Primitive::Rect {
                x: 10.0,
                y: 10.0,
                width: 30.0,
                height: 20.0,
                rx: 4.0,
                ry: 4.0,
            },
            Rgba8::rgb(0, 255, 0),
        ));
        doc.shapes.push(Shape::solid(
            Some("poly".into()),
            Primitive::Polygon {
                points: vec![
                    Point::new(0.0, 0.0),
                    Point::new(10.0, 0.0),
                    Point::new(5.0, 10.0),
                ],
            },
            Rgba8::rgb(0, 0, 255),
        ));
        doc.shapes.push(Shape {
            id: Some("p".into()),
            primitive: Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo {
                        to: Point::new(0.0, 0.0),
                    },
                    PathSegment::LineTo {
                        to: Point::new(50.0, 0.0),
                    },
                    PathSegment::Close,
                ],
            },
            fill: None,
            fill_rule: FillRule::NonZero,
            stroke: Some(StrokeStyle {
                color: Rgba8::rgb(0, 0, 0),
                width: 2.0,
            }),
        });

        let stats = doc.structural_stats();
        assert_eq!(stats.shape_count, 4);
        assert_eq!(stats.circle_count, 1);
        assert_eq!(stats.ellipse_count, 0);
        assert_eq!(stats.rect_count, 1);
        assert_eq!(stats.rounded_rect_count, 1);
        assert_eq!(stats.polygon_count, 1);
        assert_eq!(stats.path_count, 1);
        assert_eq!(stats.node_count, 1 + 4 + 3 + 2);
    }
}
