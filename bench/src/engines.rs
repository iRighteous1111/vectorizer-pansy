use anyhow::{Context, Result};
use ir::VectorDocument;
use std::fs;
use std::path::Path;

/// Synthetic-tier oracle runner: loads the ground-truth Vector IR to verify
/// that `svg-export -> resvg -> metrics` scores ~0 error and 1.0 primitive match.
pub fn run_oracle_ir(ir_path: &Path) -> Result<VectorDocument> {
    let raw = fs::read_to_string(ir_path)
        .with_context(|| format!("failed to read ground truth IR {}", ir_path.display()))?;
    let doc: VectorDocument = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse ground truth IR {}", ir_path.display()))?;
    Ok(doc)
}
