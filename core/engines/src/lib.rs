mod judge;
pub mod open_vectorizer_engine;
pub mod vtracer_engine;

pub use geom::{Prepared, VectorGraphEngine};
pub use open_vectorizer_engine::OpenVectorizerEngine;
pub use vtracer_engine::VTracerEngine;

use ir::{EngineConfig, EngineError, ProgressFn, RasterImage, VectorDocument, VectorizerEngine};
use preprocess::preprocess_image;

/// `VectorGraphEngine` with AI cleanup of damaged inputs in front.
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
        vectorize_engine_with_progress(self.name(), image, config, &|_, _| {}).map(|r| r.1)
    }
}

/// The slow part of the main engine: cleanup, inks, regions and exact edges.
/// [`Prepared::draw`] turns the result into a document, as often as wanted.
pub fn prepare_with_progress(
    image: &RasterImage,
    config: &EngineConfig,
    progress: ProgressFn<'_>,
) -> Result<Prepared, EngineError> {
    progress("Analyzing image", 8);
    // A picture nobody has compressed is measured more exactly than any network can read it, if it
    // is flat artwork; the drawing tells.
    if let Some((clean, k)) = preprocess::restore::restore(image, config) {
        progress("Cleaning the picture", 12);
        let config = &EngineConfig { crisp: true, ..config.clone() };
        let read = geom::on_clean_paper(&clean, config, |image| prepare_drawing(image, config, progress))?;
        return Ok(read.reduced(k as f64));
    }
    geom::on_clean_paper(image, config, |image| prepare_drawing(image, config, progress))
}

fn prepare_drawing(image: &RasterImage, config: &EngineConfig, progress: ProgressFn<'_>) -> Result<Prepared, EngineError> {
    // Flat artwork is measured exactly; cleanup networks would only smear it. A drawing with shading
    // or thin lines can pass for flat, so the result is held against the picture: when it is off,
    // the picture is also read the general way and the closer of the two is kept.
    let flat = VectorGraphEngine.prepare_flat(image, config, Some(progress));
    let Some(flat) = flat else { return prepare_general(image, config, progress) };
    let Some(first) = judge::judge(image, &flat, config).filter(|v| !v.trusted()) else { return Ok(flat) };
    let general = prepare_general(image, config, progress)?;
    let second = judge::judge(image, &general, config);
    if std::env::var("VZ_DEBUG").is_ok() {
        eprintln!("doubted: flat {first:?}, general {second:?}");
    }
    Ok(if second.is_some_and(|v| v.beats(&first)) { general } else { flat })
}

/// Any other picture: cleaned up where it is damaged, then read by its areas and lines.
fn prepare_general(image: &RasterImage, config: &EngineConfig, progress: ProgressFn<'_>) -> Result<Prepared, EngineError> {
    if config.crisp {
        return VectorGraphEngine.prepare(image, config, Some(progress));
    }
    progress("Analyzing image quality", 12);
    let (cleaned, outcome) = preprocess_image(image, config);
    if outcome.ran_model {
        progress("AI artifact cleanup", 25);
    }
    VectorGraphEngine.prepare(&cleaned, config, Some(progress))
}

/// Runs any engine while reporting stage-by-stage progress notifications to `progress`.
pub fn vectorize_engine_with_progress(
    engine_name: &str,
    image: &RasterImage,
    config: &EngineConfig,
    progress: ProgressFn<'_>,
) -> Result<(&'static str, VectorDocument), EngineError> {
    match engine_name {
        "vector_graph_ai" => Ok(("vector_graph_ai", prepare_with_progress(image, config, progress)?.draw(config))),
        "vector_graph" => {
            let doc = VectorGraphEngine.vectorize_with_progress(image, config, Some(progress))?;
            Ok(("vector_graph", doc))
        }
        other => {
            let eng = create_engine(other).ok_or_else(|| {
                EngineError::InvalidInput(format!("unknown engine '{other}'"))
            })?;
            progress("Vectorizing image", 45);
            let doc = eng.vectorize(image, config)?;
            Ok((eng.name(), doc))
        }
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
