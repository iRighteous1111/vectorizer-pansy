pub mod open_vectorizer_engine;
pub mod vtracer_engine;

pub use geom::VectorGraphEngine;
pub use open_vectorizer_engine::OpenVectorizerEngine;
pub use vtracer_engine::VTracerEngine;

use ir::{EngineConfig, EngineError, RasterImage, VectorDocument, VectorizerEngine};
use preprocess::{predict_structure_hints, preprocess_image};

/// Wrapper around `VectorGraphEngine` that runs Faz 3 AI cleanup (with bypass gate)
/// and Faz 4 `StructureHintNet` structural hints before classical vectorization.
pub struct VectorGraphAiEngine;

impl VectorizerEngine for VectorGraphAiEngine {
    fn name(&self) -> &'static str {
        "vector_graph_ai"
    }

    fn vectorize(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
    ) -> Result<VectorDocument, EngineError> {
        let (cleaned, _outcome) = preprocess_image(image, config);
        let hints = predict_structure_hints(&cleaned, config);
        VectorGraphEngine.vectorize_with_hints(&cleaned, config, hints.as_ref())
    }
}

pub fn available_engines() -> &'static [&'static str] {
    &[
        "vector_graph_ai",
        "vector_graph",
        "open_vectorizer",
        "vtracer_stacked",
        "vtracer_cutout",
    ]
}

pub fn create_engine(name: &str) -> Option<Box<dyn VectorizerEngine>> {
    match name {
        "vector_graph_ai" => Some(Box::new(VectorGraphAiEngine)),
        "vector_graph" => Some(Box::new(VectorGraphEngine)),
        "open_vectorizer" => Some(Box::new(OpenVectorizerEngine)),
        "vtracer_stacked" => Some(Box::new(VTracerEngine { cutout: false })),
        "vtracer_cutout" => Some(Box::new(VTracerEngine { cutout: true })),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::{EngineConfig, RasterImage};
    use svg_export::export_svg;

    fn sample_circle_image() -> RasterImage {
        let w = 48u32;
        let h = 48u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - 24.0;
                let dy = y as f32 - 24.0;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= 14.0 {
                    rgba.extend_from_slice(&[220, 50, 50, 255]);
                } else {
                    rgba.extend_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        RasterImage::new_rgba(w, h, rgba).unwrap()
    }

    #[test]
    fn all_engines_vectorize_circle_into_valid_svg() {
        let img = sample_circle_image();
        let cfg = EngineConfig::default();

        for name in available_engines() {
            let eng = create_engine(name).expect("engine should exist");
            let doc = eng.vectorize(&img, &cfg).expect("vectorize should succeed");
            assert!(!doc.shapes.is_empty(), "{name} produced 0 shapes");
            let svg = export_svg(&doc);
            assert!(svg.starts_with("<svg"), "{name} invalid svg header");
            assert!(svg.trim_end().ends_with("</svg>"), "{name} invalid svg footer");
        }
    }
}
