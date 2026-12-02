pub mod gate;
pub mod net;
pub mod struct_net;

use std::borrow::Cow;

use gate::{analyze_degradation, DegradationMetrics};
use ir::{EngineConfig, RasterImage, StructureHints};
use net::VectorCleanNet;
use struct_net::StructureHintNet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreprocessMode {
    Auto,
    On,
    Off,
}

impl PreprocessMode {
    pub fn from_config(cfg: &EngineConfig) -> Self {
        match cfg.ai_preprocess.trim().to_ascii_lowercase().as_str() {
            "on" | "force" | "true" => Self::On,
            "off" | "none" | "false" => Self::Off,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessOutcome {
    pub ran_model: bool,
    pub metrics: DegradationMetrics,
}

/// Preprocess an image according to `cfg.ai_preprocess`, bypassing clean graphics automatically.
pub fn preprocess_image<'a>(
    img: &'a RasterImage,
    cfg: &EngineConfig,
) -> (Cow<'a, RasterImage>, PreprocessOutcome) {
    let mode = PreprocessMode::from_config(cfg);
    let metrics = analyze_degradation(img);

    let should_run = match mode {
        PreprocessMode::Off => false,
        PreprocessMode::On => true,
        PreprocessMode::Auto => {
            cfg.profile != "pixel" && cfg.profile != "photo" && metrics.needs_cleaning
        }
    };

    if !should_run {
        return (
            Cow::Borrowed(img),
            PreprocessOutcome {
                ran_model: false,
                metrics,
            },
        );
    }

    let cleaned = VectorCleanNet::global().clean_rgba_image(img);
    (
        Cow::Owned(cleaned),
        PreprocessOutcome {
            ran_model: true,
            metrics,
        },
    )
}

/// Predict structural sharp-corner and straight-vs-curved boundary maps (`StructureHints`)
/// for geometry fitting. Disabled when `ai_preprocess == "off"` or in pixel/photo profiles.
pub fn predict_structure_hints(img: &RasterImage, cfg: &EngineConfig) -> Option<StructureHints> {
    if PreprocessMode::from_config(cfg) == PreprocessMode::Off
        || cfg.profile == "pixel"
        || cfg.profile == "photo"
    {
        return None;
    }
    Some(StructureHintNet::global().predict_hints(img))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct ParityFixture {
        width: usize,
        height: usize,
        input_chw: Vec<f32>,
        output_chw: Vec<f32>,
    }

    #[test]
    fn rust_net_matches_onnx_parity_fixture() {
        let json = include_str!("../../../models/parity_fixture.json");
        let fixture: ParityFixture = serde_json::from_str(json).expect("valid parity fixture JSON");
        let net = VectorCleanNet::global();
        let rust_out = net.forward_chw(&fixture.input_chw, fixture.height, fixture.width);
        assert_eq!(rust_out.len(), fixture.output_chw.len());

        let mut max_abs_diff = 0.0f32;
        for (a, b) in rust_out.iter().zip(fixture.output_chw.iter()) {
            let d = (a - b).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
        assert!(
            max_abs_diff < 1e-4,
            "Rust vs ONNX Runtime max_abs_diff={max_abs_diff} exceeded 1e-4"
        );
    }

    #[test]
    fn rust_struct_net_matches_onnx_parity_fixture() {
        let json = include_str!("../../../models/struct_parity_fixture.json");
        let fixture: ParityFixture =
            serde_json::from_str(json).expect("valid structure parity fixture JSON");
        let net = StructureHintNet::global();
        let rust_out = net.forward_chw(&fixture.input_chw, fixture.height, fixture.width);
        assert_eq!(rust_out.len(), fixture.output_chw.len());

        let mut max_abs_diff = 0.0f32;
        for (a, b) in rust_out.iter().zip(fixture.output_chw.iter()) {
            let d = (a - b).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
        assert!(
            max_abs_diff < 1e-4,
            "StructureHintNet Rust vs ONNX Runtime max_abs_diff={max_abs_diff} exceeded 1e-4"
        );
    }

    #[test]
    fn bypass_gate_skips_clean_graphic_and_triggers_on_blocky_image() {
        let w = 64u32;
        let h = 64u32;

        // Clean flat two-color graphic
        let mut clean_rgba = vec![255u8; (w * h * 4) as usize];
        for y in 16..48 {
            for x in 16..48 {
                let idx = ((y * w + x) * 4) as usize;
                clean_rgba[idx] = 30;
                clean_rgba[idx + 1] = 100;
                clean_rgba[idx + 2] = 220;
            }
        }
        let clean_img = RasterImage::new_rgba(w, h, clean_rgba).unwrap();
        let clean_metrics = analyze_degradation(&clean_img);
        assert!(
            !clean_metrics.needs_cleaning,
            "clean image should be bypassed: {clean_metrics:?}"
        );

        let cfg = EngineConfig::default();
        let (_, clean_outcome) = preprocess_image(&clean_img, &cfg);
        assert!(!clean_outcome.ran_model);

        // Synthetic 8x8 blocky noisy patch simulating heavy JPEG artifacts
        let mut blocky_rgba = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let bx = (x / 8) as i32;
                let by = (y / 8) as i32;
                let base = 120 + ((bx * 11 + by * 7) % 14);
                let ripple = (((x * 3 + y * 5) % 9) as i32) - 4;
                let v = (base + ripple).clamp(0, 255) as u8;
                blocky_rgba[idx] = v;
                blocky_rgba[idx + 1] = v;
                blocky_rgba[idx + 2] = v;
            }
        }
        let blocky_img = RasterImage::new_rgba(w, h, blocky_rgba).unwrap();
        let blocky_metrics = analyze_degradation(&blocky_img);
        assert!(
            blocky_metrics.needs_cleaning,
            "blocky image should trigger cleaner: {blocky_metrics:?}"
        );
    }
}
