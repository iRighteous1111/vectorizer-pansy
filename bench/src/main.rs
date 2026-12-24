mod config;
mod engines;
mod metrics;
mod raster;
mod report;
mod synthetic;

use ::engines::{available_engines, create_engine};
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use config::BenchConfig;
use engines::run_oracle_ir;
use ir::{EngineConfig, RasterImage, StructuralStats, VectorDocument, VectorizerEngine};
use metrics::compute_metrics;
use raster::{cut_out, load_raster, render_svg_to_rgba, save_jpeg, save_png, small_jpeg};
use report::{
    build_category_summaries, build_summaries, write_reports, BaselineSnapshot, BenchReportData,
    CaseEvalRecord, EngineEvalRecord,
};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use svg_export::export_svg;
use synthetic::{generate_synthetic_set, SyntheticManifest};

#[derive(Parser)]
#[command(name = "bench", about = "Lokal Vectorizer AI — Benchmark & Raster Tool")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum TierArg {
    All,
    Synthetic,
    Real,
}

#[derive(Subcommand)]
enum Commands {
    /// Generates the deterministic two-tier synthetic golden set (isolated from ML training).
    GenerateSynthetic {
        #[arg(long, default_value = "config/bench.toml")]
        config: PathBuf,
    },
    /// Rasterizes an SVG file to PNG (or JPEG if --jpeg-quality is set).
    RasterizeSvg {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 256)]
        size: u32,
        #[arg(long)]
        jpeg_quality: Option<u8>,
    },
    /// Runs benchmark engines on real and/or synthetic sets and writes HTML + JSON reports.
    Run {
        #[arg(long, default_value = "config/bench.toml")]
        config: PathBuf,
        #[arg(long, value_enum, default_value_t = TierArg::All)]
        tier: TierArg,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Comma-separated engine names (defaults to all Faz 1 baseline engines).
        #[arg(long)]
        engines: Option<String>,
        /// Optional path to save a baseline summary JSON snapshot.
        #[arg(long)]
        save_baseline: Option<PathBuf>,
    },
}

#[derive(Debug, Deserialize)]
struct RealManifest {
    cases: Vec<RealCase>,
}

#[derive(Debug, Deserialize)]
struct RealCase {
    id: String,
    category: String,
    path: String,
    /// The clean original of a damaged picture. Results are judged against it: whoever
    /// reproduces the damage faithfully must not win.
    truth: Option<String>,
    #[allow(dead_code)]
    source_url: String,
    license: String,
}

fn evaluate_doc(
    tier: &str,
    id: &str,
    engine_name: &str,
    doc: &VectorDocument,
    reference: &RasterImage,
    gt_stats: Option<&StructuralStats>,
    runtime_ms: f64,
    out_dir: &Path,
    cfg: &BenchConfig,
) -> Result<EngineEvalRecord> {
    let svg = export_svg(doc);
    let svg_bytes = svg.len();
    let rendered = render_svg_to_rgba(&svg, reference.width, reference.height, cfg.matte_rgb)?;
    let cand_stats = doc.structural_stats();
    let (metrics, diff_img) = compute_metrics(
        reference,
        &rendered,
        &cand_stats,
        gt_stats,
        svg_bytes,
        runtime_ms,
        cfg,
    )?;

    let assets_dir = out_dir.join("assets").join(tier).join(id);
    fs::create_dir_all(&assets_dir)?;

    let svg_rel = format!("assets/{tier}/{id}/{engine_name}.svg");
    let rendered_rel = format!("assets/{tier}/{id}/{engine_name}_render.png");
    let diff_rel = format!("assets/{tier}/{id}/{engine_name}_diff.png");

    fs::write(out_dir.join(&svg_rel), &svg)?;
    save_png(&rendered, &out_dir.join(&rendered_rel))?;
    save_png(&diff_img, &out_dir.join(&diff_rel))?;

    Ok(EngineEvalRecord {
        engine: engine_name.to_string(),
        metrics,
        rendered_png_rel: rendered_rel,
        diff_png_rel: diff_rel,
        svg_rel,
    })
}

fn resolve_engines(engines_arg: Option<&str>) -> Result<Vec<Box<dyn VectorizerEngine>>> {
    let names: Vec<&str> = match engines_arg {
        Some(raw) => raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect(),
        None => available_engines().to_vec(),
    };
    if names.is_empty() {
        bail!("no engines selected");
    }
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        match create_engine(name) {
            Some(eng) => out.push(eng),
            None => bail!(
                "unknown engine '{name}' (available: {})",
                available_engines().join(", ")
            ),
        }
    }
    Ok(out)
}

fn run_bench(
    cfg: &BenchConfig,
    tier: TierArg,
    out_override: Option<PathBuf>,
    engines_arg: Option<String>,
    save_baseline: Option<PathBuf>,
) -> Result<()> {
    let out_dir = out_override.unwrap_or_else(|| cfg.output_dir.clone());
    fs::create_dir_all(&out_dir)?;

    let engines = resolve_engines(engines_arg.as_deref())?;
    let engine_cfg = EngineConfig::default();

    let mut cases = Vec::new();
    let mut synth_gen_id = None;
    let mut synth_seed = None;

    if matches!(tier, TierArg::All | TierArg::Real) {
        let real_manifest_path = cfg.real_dir.join("manifest.json");
        if real_manifest_path.exists() {
            let raw = fs::read_to_string(&real_manifest_path)?;
            let manifest: RealManifest = serde_json::from_str(&raw)?;
            let load = |file: &str| {
                let direct = Path::new(file);
                let resolved = if direct.exists() { direct.to_path_buf() } else { cfg.real_dir.join(file) };
                load_raster(&resolved, cfg.matte_rgb)
            };
            for item in manifest.cases {
                let input = load(&item.path)?;
                let truth = item.truth.as_deref().map(load).transpose()?;
                // Clean pictures are also tried small and compressed, and as cut-outs.
                let mut variants = Vec::new();
                if truth.is_none() {
                    variants.push(("_jpeg", "small_jpeg".to_string(), small_jpeg(&input, 128, 45)?));
                    if let Some(cut) = cut_out(&input) {
                        variants.push(("_cutout", "transparent".to_string(), cut));
                    }
                }
                let truth = truth.unwrap_or_else(|| input.clone());
                variants.insert(0, ("", item.category.clone(), input));
                for (suffix, category, input) in variants {
                    let id = format!("{}{suffix}", item.id);
                    let ref_rel = format!("assets/real/{id}/reference.png");
                    save_png(&truth, &out_dir.join(&ref_rel))?;
                    save_png(&input, &out_dir.join(format!("assets/real/{id}/input.png")))?;
                    let mut evals = Vec::new();
                    for eng in &engines {
                        let t0 = Instant::now();
                        let doc = eng.vectorize(&input, &engine_cfg)?;
                        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                        evals.push(evaluate_doc("real", &id, eng.name(), &doc, &truth, None, elapsed, &out_dir, cfg)?);
                    }
                    cases.push(CaseEvalRecord {
                        tier: "real".to_string(),
                        id,
                        category,
                        license: item.license.clone(),
                        reference_png_rel: ref_rel,
                        evaluations: evals,
                    });
                }
            }
        } else {
            eprintln!(
                "Warning: {} not found; skipping real tier.",
                real_manifest_path.display()
            );
        }
    }

    if matches!(tier, TierArg::All | TierArg::Synthetic) {
        let synth_manifest_path = cfg.synthetic_dir.join("manifest.json");
        let manifest: SyntheticManifest = if synth_manifest_path.exists() {
            let raw = fs::read_to_string(&synth_manifest_path)?;
            serde_json::from_str(&raw)?
        } else {
            generate_synthetic_set(cfg)?
        };
        synth_gen_id = Some(manifest.generator_id.clone());
        synth_seed = Some(manifest.seed);

        for item in manifest.cases {
            let raster_path = cfg.synthetic_dir.join(&item.raster_file);
            let ir_path = cfg.synthetic_dir.join(&item.ir_file);
            let reference = load_raster(&raster_path, cfg.matte_rgb)?;
            let ref_rel = format!("assets/synthetic/{}/reference.png", item.id);

            let oracle_t0 = Instant::now();
            let oracle_doc = run_oracle_ir(&ir_path)?;
            let oracle_ms = oracle_t0.elapsed().as_secs_f64() * 1000.0;
            let gt_stats = oracle_doc.structural_stats();
            let input = reference;
            let reference = if item.category == "degraded_jpeg" {
                render_svg_to_rgba(&export_svg(&oracle_doc), input.width, input.height, cfg.matte_rgb)?
            } else {
                input.clone()
            };
            save_png(&reference, &out_dir.join(&ref_rel))?;

            let mut evals = Vec::new();
            evals.push(evaluate_doc(
                "synthetic",
                &item.id,
                "oracle",
                &oracle_doc,
                &reference,
                Some(&gt_stats),
                oracle_ms,
                &out_dir,
                cfg,
            )?);

            for eng in &engines {
                let t0 = Instant::now();
                let doc = eng.vectorize(&input, &engine_cfg)?;
                let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                evals.push(evaluate_doc(
                    "synthetic",
                    &item.id,
                    eng.name(),
                    &doc,
                    &reference,
                    Some(&gt_stats),
                    elapsed,
                    &out_dir,
                    cfg,
                )?);
            }

            cases.push(CaseEvalRecord {
                tier: "synthetic".to_string(),
                id: item.id,
                category: item.category,
                license: "Synthetic (MIT OR Apache-2.0)".to_string(),
                reference_png_rel: ref_rel,
                evaluations: evals,
            });
        }
    }

    let summaries = build_summaries(&cases);
    let category_summaries = build_category_summaries(&cases);

    for s in &summaries {
        let prim_str = s
            .avg_primitive_match
            .map(|p| format!("{p:.3}"))
            .unwrap_or_else(|| "-".to_string());
        println!(
            "[{:<9}] {:<16} n={:<2} err={:.4} ssim={:.4} edgeF1={:.4} nodes={:.1} prim={} time={:.2}ms",
            s.tier,
            s.engine,
            s.count,
            s.avg_coverage_error,
            s.avg_ssim,
            s.avg_edge_f1,
            s.avg_node_count,
            prim_str,
            s.avg_runtime_ms
        );
    }

    if let Some(baseline_path) = save_baseline {
        if let Some(parent) = baseline_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let snapshot = BaselineSnapshot {
            merge_gate_tier: cfg.merge_gate_tier.clone(),
            synthetic_generator_id: synth_gen_id.clone(),
            synthetic_seed: synth_seed,
            summaries: summaries.clone(),
            category_summaries: category_summaries.clone(),
        };
        fs::write(&baseline_path, serde_json::to_string_pretty(&snapshot)?)?;
        println!("Baseline saved to {}", baseline_path.display());
    }

    let report_data = BenchReportData {
        merge_gate_tier: cfg.merge_gate_tier.clone(),
        synthetic_generator_id: synth_gen_id,
        synthetic_seed: synth_seed,
        summaries,
        category_summaries,
        cases,
    };
    write_reports(&out_dir, &report_data)?;
    println!(
        "Report written to {}",
        out_dir.join("report.html").display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::GenerateSynthetic { config } => {
            let cfg = BenchConfig::load(&config)?;
            let manifest = generate_synthetic_set(&cfg)?;
            println!(
                "Generated {} synthetic golden cases in {} (generator={}, seed={})",
                manifest.cases.len(),
                cfg.synthetic_dir.display(),
                manifest.generator_id,
                manifest.seed
            );
        }
        Commands::RasterizeSvg {
            input,
            output,
            size,
            jpeg_quality,
        } => {
            let svg = fs::read_to_string(&input)
                .with_context(|| format!("failed to read SVG {}", input.display()))?;
            let img = render_svg_to_rgba(&svg, size, size, [255, 255, 255])?;
            if let Some(q) = jpeg_quality {
                save_jpeg(&img, &output, q)?;
            } else {
                save_png(&img, &output)?;
            }
        }
        Commands::Run {
            config,
            tier,
            out,
            engines,
            save_baseline,
        } => {
            let cfg = BenchConfig::load(&config)?;
            run_bench(&cfg, tier, out, engines, save_baseline)?;
        }
    }
    Ok(())
}
