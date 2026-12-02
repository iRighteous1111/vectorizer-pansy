use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchConfig {
    pub synthetic_seed: u64,
    pub synthetic_dir: PathBuf,
    pub real_dir: PathBuf,
    pub output_dir: PathBuf,
    pub matte_rgb: [u8; 3],
    pub edge_threshold: f64,
    pub diff_amplification: f64,
    pub jpeg_qualities: Vec<u8>,
    pub merge_gate_tier: String,
}

impl BenchConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read bench config at {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML config at {}", path.display()))?;
        Ok(cfg)
    }
}
