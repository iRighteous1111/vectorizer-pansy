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
    Gradient(Gradient),
}

impl FillStyle {
    /// One colour that stands for the whole fill.
    pub fn color(&self) -> Rgba8 {
        match self {
            FillStyle::Solid(c) => *c,
            FillStyle::Gradient(g) => g.color_at(0.5),
        }
    }
}

/// Threads to work with: one per processor, or `VZ_THREADS` when several drawings are made side by
/// side. The result does not depend on it.
pub fn threads() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let wanted = || std::env::var("VZ_THREADS").ok()?.parse().ok().filter(|&n: &usize| n > 0);
    *COUNT.get_or_init(|| wanted().unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |c| c.get())))
}

/// A colour that changes evenly across a shape, in document coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gradient {
    pub kind: GradientKind,
    /// Position from 0 to 1 and colour, in rising order; at least two.
    pub stops: Vec<(f64, Rgba8)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GradientKind {
    Linear { from: Point, to: Point },
    /// Rings around a point. `radius` is measured along the direction `angle` (in degrees); across
    /// it the rings are `ratio` times as wide, so 1 gives circles.
    Radial { center: Point, radius: f64, ratio: f64, angle: f64 },
}

impl Gradient {
    /// Position of a point along the gradient, not limited to 0..1.
    pub fn position(&self, p: Point) -> f64 {
        match self.kind {
            GradientKind::Linear { from, to } => {
                let (dx, dy) = (to.x - from.x, to.y - from.y);
                ((p.x - from.x) * dx + (p.y - from.y) * dy) / (dx * dx + dy * dy).max(1e-12)
            }
            GradientKind::Radial { center, radius, ratio, angle } => {
                let (sin, cos) = angle.to_radians().sin_cos();
                let (x, y) = (p.x - center.x, p.y - center.y);
                (x * cos + y * sin).hypot((y * cos - x * sin) / ratio.max(1e-9)) / radius.max(1e-9)
            }
        }
    }

    /// Exact colour (0..255 per channel) at a position.
    pub fn rgb_at(&self, t: f64) -> [f64; 3] {
        let rgb = |c: Rgba8| [c.r as f64, c.g as f64, c.b as f64];
        if self.stops.is_empty() {
            return [0.0; 3];
        }
        let k = self.stops.iter().position(|s| s.0 >= t).unwrap_or(self.stops.len() - 1);
        if k == 0 {
            return rgb(self.stops[0].1);
        }
        let (a, b) = (self.stops[k - 1], self.stops[k]);
        let u = ((t - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0);
        let (ca, cb) = (rgb(a.1), rgb(b.1));
        std::array::from_fn(|c| ca[c] + (cb[c] - ca[c]) * u)
    }

    pub fn color_at(&self, t: f64) -> Rgba8 {
        let c = self.rgb_at(t).map(|v| v.round().clamp(0.0, 255.0) as u8);
        Rgba8::rgb(c[0], c[1], c[2])
    }

    pub fn scale(&mut self, s: f64) {
        let by = |p: &mut Point| *p = Point::new(p.x * s, p.y * s);
        match &mut self.kind {
            GradientKind::Linear { from, to } => {
                by(from);
                by(to);
            }
            GradientKind::Radial { center, radius, .. } => {
                by(center);
                *radius *= s;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeStyle {
    pub color: Rgba8,
    pub width: f64,
    /// Drawn instead of the plain colour where the format can do it.
    #[serde(default)]
    pub gradient: Option<Gradient>,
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
    /// How the outlines were understood (corners, symmetry, repeats), for the editor.
    #[serde(default)]
    pub contours: Vec<ContourInfo>,
}

/// One fitted outline and what was recognised about it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContourInfo {
    pub id: usize,
    pub segments: Vec<PathSegment>,
    /// Recognised as a geometric shape (rectangle, circle, ellipse, polygon).
    pub fitted: bool,
    /// Mirror axes as end point pairs.
    pub axes: Vec<(Point, Point)>,
    pub turn_symmetric: bool,
    /// Copies of the same shape share a group number.
    pub group: Option<usize>,
    pub corners: Vec<ContourCorner>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContourCorner {
    pub x: f64,
    pub y: f64,
    pub sharp: bool,
    pub radius: f64,
}

/// A manual correction made in the editor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Edit {
    /// Make the corner at this position sharp or round, on one outline or on all that pass there.
    Corner {
        x: f64,
        y: f64,
        sharp: bool,
        #[serde(default)]
        contour: Option<usize>,
    },
    /// Switch a recognised relation of one contour off.
    Unlink { contour: usize, relation: Relation },
    /// Recolour (`Some`) or remove (`None`) an output shape.
    Region { id: String, color: Option<String> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    Symmetry,
    Repeat,
    Shape,
}

fn scale_segments(segments: &mut [PathSegment], s: f64) {
    let sp = |p: &mut Point| {
        p.x *= s;
        p.y *= s;
    };
    for seg in segments {
        match seg {
            PathSegment::MoveTo { to } | PathSegment::LineTo { to } => sp(to),
            PathSegment::QuadTo { ctrl, to } => {
                sp(ctrl);
                sp(to);
            }
            PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                sp(ctrl1);
                sp(ctrl2);
                sp(to);
            }
            PathSegment::ArcTo { rx, ry, to, .. } => {
                *rx *= s;
                *ry *= s;
                sp(to);
            }
            PathSegment::Close => {}
        }
    }
}

impl Shape {
    /// Seam underlays (`vg_N_seam`) are strokes that hide anti-aliasing gaps between neighbours
    /// on screen. They repeat an outline that is already there: no part of the drawing.
    pub fn is_seam_underlay(&self) -> bool {
        self.fill.is_none() && self.id.as_deref().is_some_and(|id| id.starts_with("vg_") && id.ends_with("_seam"))
    }

    /// Layers of the soft shadow under a drawing (`shadow_N`). They have no edge of their own, so
    /// cutters and plotters leave them out.
    pub fn is_shadow(&self) -> bool {
        self.id.as_deref().is_some_and(|id| id.starts_with("shadow_"))
    }
}

impl VectorDocument {
    /// Uniformly scales every coordinate, size and stroke width (used when the image was
    /// vectorized at a higher internal resolution).
    pub fn scale(&mut self, s: f64) {
        let sp = |p: &mut Point| {
            p.x *= s;
            p.y *= s;
        };
        self.width *= s;
        self.height *= s;
        for shape in &mut self.shapes {
            if let Some(st) = &mut shape.stroke {
                st.width *= s;
                if let Some(g) = &mut st.gradient {
                    g.scale(s);
                }
            }
            if let Some(FillStyle::Gradient(g)) = &mut shape.fill {
                g.scale(s);
            }
            match &mut shape.primitive {
                Primitive::Circle { cx, cy, r } => {
                    *cx *= s;
                    *cy *= s;
                    *r *= s;
                }
                Primitive::Ellipse { cx, cy, rx, ry, .. } => {
                    *cx *= s;
                    *cy *= s;
                    *rx *= s;
                    *ry *= s;
                }
                Primitive::Rect { x, y, width, height, rx, ry } => {
                    *x *= s;
                    *y *= s;
                    *width *= s;
                    *height *= s;
                    *rx *= s;
                    *ry *= s;
                }
                Primitive::Polygon { points } => points.iter_mut().for_each(sp),
                Primitive::Path { segments } => {
                    scale_segments(segments, s);
                }
            }
        }
        for c in &mut self.contours {
            scale_segments(&mut c.segments, s);
            for (a, b) in &mut c.axes {
                sp(a);
                sp(b);
            }
            for k in &mut c.corners {
                k.x *= s;
                k.y *= s;
                k.radius *= s;
            }
        }
    }

    pub fn new(width: f64, height: f64) -> Self {
        Self {
            width,
            height,
            background: None,
            shapes: Vec::new(),
            contours: Vec::new(),
        }
    }

    pub fn structural_stats(&self) -> StructuralStats {
        let mut stats = StructuralStats::default();
        for shape in self.shapes.iter().filter(|s| !s.is_seam_underlay()) {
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
    /// Recognise mirror and point symmetry.
    pub symmetry: bool,
    /// Recognise repeated shapes and draw them identically.
    pub repeats: bool,
    /// `auto`, `sharp` (all corners sharp) or `round` (all corners round).
    pub corner_mode: String,
    /// 0..1: how readily a tight bend becomes a sharp corner (0.5 = automatic).
    pub corner_sharpness: f32,
    /// Radius multiplier for rounded corners.
    pub corner_radius: f32,
    pub edits: Vec<Edit>,
    /// The picture was cleaned and enlarged, so its edges are in place already. Set by the program.
    #[serde(skip)]
    pub crisp: bool,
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
            symmetry: true,
            repeats: true,
            corner_mode: "auto".to_string(),
            corner_sharpness: 0.5,
            corner_radius: 1.0,
            edits: Vec::new(),
            crisp: false,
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
                gradient: None,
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
