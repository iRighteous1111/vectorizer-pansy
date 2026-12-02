use ir::{
    EngineConfig, EngineError, FillRule, FillStyle, PathSegment, Point, Primitive, RasterImage,
    Rgba8, Shape, VectorDocument, VectorizerEngine,
};
use png2svg_core::path::{Contour, Outline, Segment};
use png2svg_core::{vectorize_rgba, VectorizeMode, VectorizeOptions};

pub struct OpenVectorizerEngine;

fn contour_to_segments(contour: &Contour, out: &mut Vec<PathSegment>) {
    out.push(PathSegment::MoveTo {
        to: Point::new(contour.start.x, contour.start.y),
    });
    for seg in &contour.segments {
        match *seg {
            Segment::Line { to } => out.push(PathSegment::LineTo {
                to: Point::new(to.x, to.y),
            }),
            Segment::Cubic { c1, c2, to } => out.push(PathSegment::CubicTo {
                ctrl1: Point::new(c1.x, c1.y),
                ctrl2: Point::new(c2.x, c2.y),
                to: Point::new(to.x, to.y),
            }),
        }
    }
    out.push(PathSegment::Close);
}

fn outline_to_primitive(outline: &Outline) -> Primitive {
    match *outline {
        Outline::Circle { center, radius } => Primitive::Circle {
            cx: center.x,
            cy: center.y,
            r: radius,
        },
        Outline::Ellipse {
            center,
            rx,
            ry,
            rotation,
        } => Primitive::Ellipse {
            cx: center.x,
            cy: center.y,
            rx,
            ry,
            rotation_deg: rotation.to_degrees(),
        },
        Outline::Rect {
            x,
            y,
            width,
            height,
        } => Primitive::Rect {
            x,
            y,
            width,
            height,
            rx: 0.0,
            ry: 0.0,
        },
        Outline::Path(ref contour) => {
            let mut segments = Vec::with_capacity(contour.segments.len() + 2);
            contour_to_segments(contour, &mut segments);
            Primitive::Path { segments }
        }
    }
}

impl VectorizerEngine for OpenVectorizerEngine {
    fn name(&self) -> &'static str {
        "open_vectorizer"
    }

    fn vectorize(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
    ) -> Result<VectorDocument, EngineError> {
        let mode = match config.profile.as_str() {
            "logo" => VectorizeMode::Logo,
            "poster" | "photo" => VectorizeMode::Poster,
            "pixel" => VectorizeMode::PixelArt,
            _ => VectorizeMode::Auto,
        };

        let opts = VectorizeOptions {
            colors: config.max_colors.unwrap_or(8).clamp(2, 64) as u8,
            detail: config.detail.clamp(0.0, 1.0),
            smoothness: config.smoothness.clamp(0.0, 1.0),
            tolerance: config.tolerance.clamp(0.2, 8.0),
            mode,
        };

        let ov_doc = vectorize_rgba(image.width, image.height, &image.rgba, &opts)
            .map_err(|e| EngineError::Processing(format!("open-vectorizer error: {e}")))?;
        let mut doc = VectorDocument::new(ov_doc.width as f64, ov_doc.height as f64);

        for (idx, s) in ov_doc.shapes.iter().enumerate() {
            let color = Rgba8::new(s.color[0], s.color[1], s.color[2], s.color[3]);
            if s.holes.is_empty() && config.preserve_primitives {
                doc.shapes.push(Shape {
                    id: Some(format!("ov_{idx}")),
                    primitive: outline_to_primitive(&s.outer),
                    fill: Some(FillStyle::Solid(color)),
                    fill_rule: FillRule::NonZero,
                    stroke: None,
                });
            } else {
                let mut segments = Vec::new();
                contour_to_segments(&s.outer.to_contour(), &mut segments);
                for hole in &s.holes {
                    contour_to_segments(&hole.to_contour(), &mut segments);
                }
                doc.shapes.push(Shape {
                    id: Some(format!("ov_{idx}")),
                    primitive: Primitive::Path { segments },
                    fill: Some(FillStyle::Solid(color)),
                    fill_rule: if s.holes.is_empty() {
                        FillRule::NonZero
                    } else {
                        FillRule::EvenOdd
                    },
                    stroke: None,
                });
            }
        }

        Ok(doc)
    }
}
