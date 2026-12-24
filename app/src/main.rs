use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use clap::{Parser, Subcommand};
use engines::{available_engines, create_engine, vectorize_engine_with_progress};
use ir::{EngineConfig, RasterImage, StructuralStats};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use svg_export::{export_dxf, export_pdf, export_svg};
use tiny_http::{Header, Method, Request, Response, StatusCode};

const INDEX_HTML: &str = include_str!("../../ui/index.html");

#[derive(Parser)]
#[command(
    name = "vectorizer-app",
    about = "Lokal Vectorizer AI — CLI & Local Web UI (defaults to `serve`)"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Vectorizes a raster image (PNG/JPG/WEBP) into an SVG file.
    Vectorize {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value = "vector_graph_ai")]
        engine: String,
        #[arg(long, default_value = "auto")]
        profile: String,
        #[arg(long, default_value = "auto")]
        ai: String,
        #[arg(long)]
        colors: Option<usize>,
        #[arg(long, default_value_t = 0.6)]
        detail: f32,
        #[arg(long, default_value_t = 0.5)]
        smoothness: f32,
        #[arg(long, default_value_t = 1.5)]
        tolerance: f32,
        #[arg(long, default_value_t = 4)]
        speckle: usize,
        #[arg(long)]
        cutout: bool,
        #[arg(long, default_value = "auto")]
        format: String,
    },
    /// Batch-vectorizes all PNG/JPG/WEBP images in a directory.
    Batch {
        input_dir: PathBuf,
        #[arg(short, long)]
        output_dir: PathBuf,
        #[arg(long, default_value = "svg")]
        format: String,
        #[arg(long, default_value = "vector_graph_ai")]
        engine: String,
        #[arg(long, default_value = "auto")]
        profile: String,
        #[arg(long, default_value = "auto")]
        ai: String,
        #[arg(long)]
        colors: Option<usize>,
    },
    /// Starts the local Web UI server and opens it in your default browser.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 3000)]
        port: u16,
        /// Do not open the browser automatically.
        #[arg(long)]
        no_open: bool,
    },
}

#[derive(Debug, Deserialize)]
struct VectorizeRequestPayload {
    image_base64: String,
    #[serde(default = "default_engine_name")]
    engine: String,
    #[serde(default)]
    config: EngineConfig,
}

#[derive(Debug, Deserialize)]
struct CompareRequestPayload {
    image_base64: String,
    #[serde(default)]
    config: EngineConfig,
}

#[derive(Debug, Deserialize)]
struct ExportRequestPayload {
    image_base64: String,
    #[serde(default = "default_engine_name")]
    engine: String,
    #[serde(default)]
    config: EngineConfig,
    #[serde(default = "default_export_format")]
    format: String,
}

fn default_export_format() -> String {
    "svg".to_string()
}

fn default_engine_name() -> String {
    "vector_graph_ai".to_string()
}

#[derive(Debug, Clone, Serialize)]
struct VectorizeResponsePayload {
    engine: String,
    width: u32,
    height: u32,
    svg: String,
    stats: StructuralStats,
    svg_bytes: usize,
    runtime_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
struct StageEntry {
    label: String,
    percent: u8,
    ms: f64,
}

#[derive(Debug, Clone, Serialize)]
struct JobStatusPayload {
    job_id: String,
    status: &'static str,
    stage: String,
    percent: u8,
    elapsed_ms: f64,
    stages: Vec<StageEntry>,
    result: Option<VectorizeResponsePayload>,
    error: Option<String>,
}

struct JobEntry {
    started_at: Instant,
    payload: JobStatusPayload,
}

#[derive(Default)]
struct JobStore {
    next_id: u64,
    order: VecDeque<String>,
    jobs: HashMap<String, JobEntry>,
}

impl JobStore {
    fn create_job(&mut self) -> String {
        self.next_id += 1;
        let id = format!("job_{}", self.next_id);
        let payload = JobStatusPayload {
            job_id: id.clone(),
            status: "running",
            stage: "Decoding image".to_string(),
            percent: 4,
            elapsed_ms: 0.0,
            stages: vec![StageEntry {
                label: "Decoding image".to_string(),
                percent: 4,
                ms: 0.0,
            }],
            result: None,
            error: None,
        };
        self.jobs.insert(
            id.clone(),
            JobEntry {
                started_at: Instant::now(),
                payload,
            },
        );
        self.order.push_back(id.clone());
        while self.order.len() > 16 {
            if let Some(old_id) = self.order.pop_front() {
                self.jobs.remove(&old_id);
            }
        }
        id
    }

    fn update_stage(&mut self, id: &str, label: &str, percent: u8) {
        if let Some(entry) = self.jobs.get_mut(id) {
            let ms = entry.started_at.elapsed().as_secs_f64() * 1000.0;
            entry.payload.stage = label.to_string();
            entry.payload.percent = percent.max(entry.payload.percent);
            entry.payload.elapsed_ms = ms;
            if entry
                .payload
                .stages
                .last()
                .map(|s| s.label != label)
                .unwrap_or(true)
            {
                entry.payload.stages.push(StageEntry {
                    label: label.to_string(),
                    percent,
                    ms,
                });
            }
        }
    }

    fn finish_ok(&mut self, id: &str, res: VectorizeResponsePayload) {
        if let Some(entry) = self.jobs.get_mut(id) {
            let ms = entry.started_at.elapsed().as_secs_f64() * 1000.0;
            entry.payload.status = "done";
            entry.payload.stage = "Complete".to_string();
            entry.payload.percent = 100;
            entry.payload.elapsed_ms = ms;
            entry.payload.stages.push(StageEntry {
                label: "Complete".to_string(),
                percent: 100,
                ms,
            });
            entry.payload.result = Some(res);
        }
    }

    fn finish_err(&mut self, id: &str, err: String) {
        if let Some(entry) = self.jobs.get_mut(id) {
            entry.payload.status = "error";
            entry.payload.elapsed_ms = entry.started_at.elapsed().as_secs_f64() * 1000.0;
            entry.payload.error = Some(err);
        }
    }

    fn snapshot(&self, id: &str) -> Option<JobStatusPayload> {
        self.jobs.get(id).map(|e| {
            let mut p = e.payload.clone();
            if p.status == "running" {
                p.elapsed_ms = e.started_at.elapsed().as_secs_f64() * 1000.0;
            }
            p
        })
    }
}

#[derive(Debug, Serialize)]
struct JobStartPayload {
    job_id: String,
}

#[derive(Debug, Serialize)]
struct HealthPayload {
    status: &'static str,
    engines: &'static [&'static str],
}

#[derive(Debug, Serialize)]
struct ErrorPayload {
    error: String,
}

fn open_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open").arg(url).spawn();
}

fn decode_raster_bytes(bytes: &[u8]) -> Result<RasterImage> {
    let img = image::load_from_memory(bytes)
        .context("failed to decode raster image (supported: PNG, JPEG, WEBP)")?
        .to_rgba8();
    let (w, h) = img.dimensions();
    RasterImage::new_rgba(w, h, img.into_raw()).map_err(|e| anyhow!("{e}"))
}

fn decode_base64_image(raw_b64: &str) -> Result<RasterImage> {
    let trimmed = raw_b64.trim();
    let b64_part = match trimmed.find("base64,") {
        Some(idx) => &trimmed[idx + "base64,".len()..],
        None => trimmed,
    };
    let bytes = BASE64
        .decode(b64_part)
        .context("invalid base64 image payload")?;
    decode_raster_bytes(&bytes)
}

fn resolve_export_format(fmt_arg: &str, out_path: Option<&Path>) -> Result<&'static str> {
    let lower = fmt_arg.trim().to_ascii_lowercase();
    let picked = if lower == "auto" {
        out_path
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "svg".to_string())
    } else {
        lower
    };
    match picked.as_str() {
        "svg" => Ok("svg"),
        "pdf" => Ok("pdf"),
        "dxf" => Ok("dxf"),
        other => bail!("unsupported export format '{other}' (expected svg, pdf, or dxf)"),
    }
}

fn encode_doc_format(doc: &ir::VectorDocument, fmt: &str) -> (&'static str, Vec<u8>) {
    match fmt {
        "pdf" => ("application/pdf", export_pdf(doc)),
        "dxf" => ("application/dxf; charset=utf-8", export_dxf(doc).into_bytes()),
        _ => ("image/svg+xml; charset=utf-8", export_svg(doc).into_bytes()),
    }
}

fn run_single_engine(
    engine_name: &str,
    raster: &RasterImage,
    cfg: &EngineConfig,
) -> Result<VectorizeResponsePayload> {
    let eng = create_engine(engine_name).ok_or_else(|| {
        anyhow!(
            "unknown engine '{engine_name}' (available: {})",
            available_engines().join(", ")
        )
    })?;
    let t0 = Instant::now();
    let doc = eng
        .vectorize(raster, cfg)
        .map_err(|e| anyhow!("vectorization failed: {e}"))?;
    let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let stats = doc.structural_stats();
    let svg = export_svg(&doc);
    let svg_bytes = svg.len();
    Ok(VectorizeResponsePayload {
        engine: eng.name().to_string(),
        width: raster.width,
        height: raster.height,
        svg,
        stats,
        svg_bytes,
        runtime_ms,
    })
}

fn json_response<T: Serialize>(status: u16, body: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let json = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let header = Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap();
    Response::from_string(json)
        .with_status_code(StatusCode(status))
        .with_header(header)
}

fn read_body_string(req: &mut Request, max_bytes: usize) -> Result<String> {
    let mut buf = Vec::new();
    let mut reader = req.as_reader().take((max_bytes + 1) as u64);
    reader.read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        bail!("request payload exceeds limit of {max_bytes} bytes");
    }
    Ok(String::from_utf8(buf).context("request body must be UTF-8 JSON")?)
}

fn handle_request(mut req: Request, store: &Arc<Mutex<JobStore>>) {
    let method = req.method().clone();
    let url = req.url().split('?').next().unwrap_or("/").to_string();

    if method == Method::Get && url.starts_with("/api/jobs/") {
        let id = &url["/api/jobs/".len()..];
        let snap = store.lock().unwrap().snapshot(id);
        let res = match snap {
            Some(p) => json_response(200, &p),
            None => json_response(
                404,
                &ErrorPayload {
                    error: format!("job not found: {id}"),
                },
            ),
        };
        let _ = req.respond(res);
        return;
    }

    let res = match (method, url.as_str()) {
        (Method::Get, "/") | (Method::Get, "/index.html") => {
            let ct = Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap();
            Response::from_string(INDEX_HTML)
                .with_status_code(StatusCode(200))
                .with_header(ct)
        }
        (Method::Get, "/api/health") => {
            let payload = HealthPayload {
                status: "ok",
                engines: available_engines(),
            };
            json_response(200, &payload)
        }
        (Method::Post, "/api/jobs/vectorize") => {
            match read_body_string(&mut req, 32 * 1024 * 1024)
                .and_then(|s| serde_json::from_str::<VectorizeRequestPayload>(&s).map_err(Into::into))
            {
                Ok(p) => {
                    let job_id = store.lock().unwrap().create_job();
                    let worker_id = job_id.clone();
                    let store_bg = Arc::clone(store);
                    std::thread::spawn(move || {
                        let res = decode_base64_image(&p.image_base64).and_then(|raster| {
                            let t0 = Instant::now();
                            let cb = |label: &str, pct: u8| {
                                store_bg.lock().unwrap().update_stage(&worker_id, label, pct);
                            };
                            let (eng_name, doc) =
                                vectorize_engine_with_progress(&p.engine, &raster, &p.config, &cb)
                                    .map_err(|e| anyhow!("{e}"))?;
                            store_bg.lock().unwrap().update_stage(&worker_id, "Generating SVG output", 97);
                            let svg = export_svg(&doc);
                            let stats = doc.structural_stats();
                            let svg_bytes = svg.len();
                            let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            Ok(VectorizeResponsePayload {
                                engine: eng_name.to_string(),
                                width: raster.width,
                                height: raster.height,
                                svg,
                                stats,
                                svg_bytes,
                                runtime_ms,
                            })
                        });
                        match res {
                            Ok(payload) => store_bg.lock().unwrap().finish_ok(&worker_id, payload),
                            Err(err) => store_bg.lock().unwrap().finish_err(&worker_id, err.to_string()),
                        }
                    });
                    json_response(200, &JobStartPayload { job_id })
                }
                Err(err) => json_response(400, &ErrorPayload { error: err.to_string() }),
            }
        }
        (Method::Post, "/api/vectorize") => {
            match read_body_string(&mut req, 32 * 1024 * 1024)
                .and_then(|s| serde_json::from_str::<VectorizeRequestPayload>(&s).map_err(Into::into))
                .and_then(|p| {
                    let raster = decode_base64_image(&p.image_base64)?;
                    run_single_engine(&p.engine, &raster, &p.config)
                }) {
                Ok(out) => json_response(200, &out),
                Err(err) => json_response(400, &ErrorPayload { error: err.to_string() }),
            }
        }
        (Method::Post, "/api/compare") => {
            match read_body_string(&mut req, 32 * 1024 * 1024)
                .and_then(|s| serde_json::from_str::<CompareRequestPayload>(&s).map_err(Into::into))
                .and_then(|p| {
                    let raster = decode_base64_image(&p.image_base64)?;
                    let mut results = Vec::new();
                    for name in available_engines() {
                        results.push(run_single_engine(name, &raster, &p.config)?);
                    }
                    Ok(results)
                }) {
                Ok(out) => json_response(200, &out),
                Err(err) => json_response(400, &ErrorPayload { error: err.to_string() }),
            }
        }
        (Method::Post, "/api/export") => {
            match read_body_string(&mut req, 32 * 1024 * 1024)
                .and_then(|s| serde_json::from_str::<ExportRequestPayload>(&s).map_err(Into::into))
                .and_then(|p| {
                    let fmt = resolve_export_format(&p.format, None)?;
                    let raster = decode_base64_image(&p.image_base64)?;
                    let eng = create_engine(&p.engine).ok_or_else(|| {
                        anyhow!(
                            "unknown engine '{}' (available: {})",
                            p.engine,
                            available_engines().join(", ")
                        )
                    })?;
                    let doc = eng
                        .vectorize(&raster, &p.config)
                        .map_err(|e| anyhow!("vectorization failed: {e}"))?;
                    Ok(encode_doc_format(&doc, fmt))
                }) {
                Ok((ct, bytes)) => {
                    let header = Header::from_bytes("Content-Type", ct).unwrap();
                    Response::from_data(bytes)
                        .with_status_code(StatusCode(200))
                        .with_header(header)
                }
                Err(err) => json_response(400, &ErrorPayload { error: err.to_string() }),
            }
        }
        _ => json_response(
            404,
            &ErrorPayload {
                error: format!("route not found: {url}"),
            },
        ),
    };

    let _ = req.respond(res);
}

fn serve_ui(host: &str, port: u16, no_open: bool) -> Result<()> {
    let addr = format!("{host}:{port}");
    let url = format!("http://{addr}");
    let server = tiny_http::Server::http(&addr)
        .map_err(|e| anyhow!("failed to bind HTTP server at {addr}: {e}"))?;
    let store = Arc::new(Mutex::new(JobStore::default()));
    println!("Local Vectorizer Web UI running at {url}");
    println!("Press Ctrl+C to stop");
    if !no_open {
        open_browser(&url);
    }
    for req in server.incoming_requests() {
        handle_request(req, &store);
    }
    Ok(())
}

/// Windows moves programs without a visible window to its slow efficiency cores. Vectorizing is
/// work the user is waiting for, so ask for normal speed.
#[cfg(windows)]
fn request_full_speed() {
    #[repr(C)]
    struct PowerThrottling {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessInformation(process: isize, class: i32, info: *const PowerThrottling, size: u32) -> i32;
    }
    const PROCESS_POWER_THROTTLING: i32 = 4;
    const EXECUTION_SPEED: u32 = 1;
    let info = PowerThrottling { version: 1, control_mask: EXECUTION_SPEED, state_mask: 0 };
    // SAFETY: plain system call on the own process with a correctly sized structure. Failure
    // (older Windows) only means the default speed.
    unsafe {
        SetProcessInformation(GetCurrentProcess(), PROCESS_POWER_THROTTLING, &info, std::mem::size_of_val(&info) as u32);
    }
}

#[cfg(not(windows))]
fn request_full_speed() {}

fn main() -> Result<()> {
    request_full_speed();
    let cli = Cli::parse();
    match cli.command {
        Some(Commands::Vectorize {
            input,
            output,
            engine,
            profile,
            ai,
            colors,
            detail,
            smoothness,
            tolerance,
            speckle,
            cutout,
            format,
        }) => {
            let fmt = resolve_export_format(&format, Some(&output))?;
            let bytes = fs::read(&input)
                .with_context(|| format!("failed to read input {}", input.display()))?;
            let raster = decode_raster_bytes(&bytes)?;
            let cfg = EngineConfig {
                profile,
                max_colors: colors,
                preserve_primitives: true,
                detail,
                smoothness,
                tolerance,
                filter_speckle: speckle,
                cutout,
                ai_preprocess: ai,
                ..EngineConfig::default()
            };
            let eng = create_engine(&engine).ok_or_else(|| {
                anyhow!(
                    "unknown engine '{engine}' (available: {})",
                    available_engines().join(", ")
                )
            })?;
            let t0 = Instant::now();
            let doc = eng
                .vectorize(&raster, &cfg)
                .map_err(|e| anyhow!("vectorization failed: {e}"))?;
            let runtime_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let stats = doc.structural_stats();
            let (_ct, out_bytes) = encode_doc_format(&doc, fmt);
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&output, &out_bytes)?;
            println!(
                "Vectorized {} -> {} ({}) | engine={} shapes={} nodes={} size={}B time={:.2}ms",
                input.display(),
                output.display(),
                fmt,
                eng.name(),
                stats.shape_count,
                stats.node_count,
                out_bytes.len(),
                runtime_ms
            );
        }
        Some(Commands::Batch {
            input_dir,
            output_dir,
            format,
            engine,
            profile,
            ai,
            colors,
        }) => {
            let fmt = resolve_export_format(&format, None)?;
            let eng = create_engine(&engine).ok_or_else(|| {
                anyhow!(
                    "unknown engine '{engine}' (available: {})",
                    available_engines().join(", ")
                )
            })?;
            let cfg = EngineConfig {
                profile,
                max_colors: colors,
                ai_preprocess: ai,
                ..EngineConfig::default()
            };
            fs::create_dir_all(&output_dir)?;
            let mut entries: Vec<PathBuf> = fs::read_dir(&input_dir)
                .with_context(|| format!("failed to read {}", input_dir.display()))?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp"))
                        .unwrap_or(false)
                })
                .collect();
            entries.sort();
            let mut ok_count = 0usize;
            for src_path in &entries {
                let bytes = fs::read(src_path)?;
                let raster = decode_raster_bytes(&bytes)?;
                let doc = eng
                    .vectorize(&raster, &cfg)
                    .map_err(|e| anyhow!("vectorization failed on {}: {e}", src_path.display()))?;
                let (_ct, out_bytes) = encode_doc_format(&doc, fmt);
                let stem = src_path.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
                let dst_path = output_dir.join(format!("{stem}.{fmt}"));
                fs::write(&dst_path, &out_bytes)?;
                ok_count += 1;
                println!("Batch [{ok_count}/{}] {} -> {}", entries.len(), src_path.display(), dst_path.display());
            }
            println!("Batch completed: {ok_count} file(s) written to {}", output_dir.display());
        }
        Some(Commands::Serve {
            host,
            port,
            no_open,
        }) => {
            serve_ui(&host, port, no_open)?;
        }
        None => {
            serve_ui("127.0.0.1", 3000, false)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_and_engine_wiring_smoke() {
        let raster = RasterImage::new_rgba(16, 16, vec![200u8; 16 * 16 * 4]).unwrap();
        let res = run_single_engine("vector_graph", &raster, &EngineConfig::default()).unwrap();
        assert!(res.svg.starts_with("<svg"));
    }
}
