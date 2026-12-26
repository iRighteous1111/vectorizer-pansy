use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use clap::{Parser, Subcommand};
use engines::{available_engines, create_engine, prepare_with_progress, Prepared};
use image::ImageDecoder as _;
use ir::{EngineConfig, RasterImage, StructuralStats};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use svg_export::{export_dxf, export_dxf_cut, export_eps, export_pdf, export_svg, path_data};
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
    /// Turns an image (PNG, JPG, WEBP) into SVG, PDF, EPS, DXF or a clean PNG.
    Vectorize {
        /// Image to read.
        input: PathBuf,
        /// File to write; its ending chooses the format.
        #[arg(short, long)]
        output: PathBuf,
        /// vector_graph_ai, vector_graph, open_vectorizer, vtracer_stacked or vtracer_cutout.
        #[arg(long, default_value = "vector_graph_ai")]
        engine: String,
        /// auto, logo, poster, photo, pixel or bw.
        #[arg(long, default_value = "auto")]
        profile: String,
        /// Cleanup of damaged images: auto, on or off.
        #[arg(long, default_value = "auto")]
        ai: String,
        /// Most colours to use, 2 to 64.
        #[arg(long)]
        colors: Option<usize>,
        /// Fine detail, 0 to 1. Only for the open_vectorizer engine.
        #[arg(long, default_value_t = 0.6)]
        detail: f32,
        /// Smoothing of outlines in pixel art and exact-colour images, 0 to 1.
        #[arg(long, default_value_t = 0.5)]
        smoothness: f32,
        /// How far simple shapes may leave the outline in such images, in pixels.
        #[arg(long, default_value_t = 1.5)]
        tolerance: f32,
        /// Drop spots smaller than this many pixels.
        #[arg(long, default_value_t = 4)]
        speckle: usize,
        /// Shapes side by side instead of stacked. Only for the vtracer engines.
        #[arg(long)]
        cutout: bool,
        /// svg, pdf, eps, dxf, png, or auto to follow the file name.
        #[arg(long, default_value = "auto")]
        format: String,
    },
    /// Batch-vectorizes all PNG/JPG/WEBP images in a directory.
    Batch {
        input_dir: PathBuf,
        #[arg(short, long)]
        output_dir: PathBuf,
        /// svg, pdf, eps, dxf, png, or auto to follow the file name.
        #[arg(long, default_value = "svg")]
        format: String,
        /// vector_graph_ai, vector_graph, open_vectorizer, vtracer_stacked or vtracer_cutout.
        #[arg(long, default_value = "vector_graph_ai")]
        engine: String,
        /// auto, logo, poster, photo, pixel or bw.
        #[arg(long, default_value = "auto")]
        profile: String,
        /// Cleanup of damaged images: auto, on or off.
        #[arg(long, default_value = "auto")]
        ai: String,
        /// Most colours to use, 2 to 64.
        #[arg(long)]
        colors: Option<usize>,
    },
    /// Starts the local Web UI server and opens it in your default browser.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to use; by default the first free one from 3000 on.
        #[arg(long)]
        port: Option<u16>,
        /// Do not open the browser automatically.
        #[arg(long)]
        no_open: bool,
    },
}

/// The image of a request: the id of an earlier upload, or the file itself.
#[derive(Debug, Default, Deserialize)]
struct ImageSource {
    image_id: Option<String>,
    image_base64: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VectorizeRequestPayload {
    #[serde(flatten)]
    image: ImageSource,
    #[serde(default)]
    config: EngineConfig,
}

#[derive(Debug, Deserialize)]
struct ExportRequestPayload {
    #[serde(flatten)]
    image: ImageSource,
    #[serde(default)]
    config: EngineConfig,
    #[serde(default = "default_export_format")]
    format: String,
}

fn default_export_format() -> String {
    "svg".to_string()
}

/// One outline for the editor: its path, corners and what was recognised about it.
#[derive(Debug, Clone, Serialize)]
struct ContourPayload {
    id: usize,
    d: String,
    fitted: bool,
    axes: Vec<[f64; 4]>,
    turn: bool,
    group: Option<usize>,
    corners: Vec<ir::ContourCorner>,
}

#[derive(Debug, Clone, Serialize)]
struct VectorizeResponsePayload {
    width: u32,
    height: u32,
    svg: String,
    stats: StructuralStats,
    svg_bytes: usize,
    runtime_ms: f64,
    contours: Vec<ContourPayload>,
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

/// Analyses running at the same time. Each one already uses every core.
const MAX_RUNNING: usize = 4;

impl JobStore {
    /// Registers a job, or refuses while too many are still running.
    fn create_job(&mut self) -> Option<String> {
        if self.jobs.values().filter(|j| j.payload.status == "running").count() >= MAX_RUNNING {
            return None;
        }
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
        // Old results go, running jobs stay until someone can read them.
        while self.order.len() > 16 {
            let done = self.order.iter().position(|id| self.jobs.get(id).is_none_or(|j| j.payload.status != "running"));
            let Some(old_id) = done.and_then(|k| self.order.remove(k)) else { break };
            self.jobs.remove(&old_id);
        }
        Some(id)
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
struct UploadPayload {
    image_id: String,
    width: u32,
    height: u32,
}

#[derive(Debug, Serialize)]
struct HealthPayload {
    status: &'static str,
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

/// Decodes an image the way viewers show it: phones store photos sideways and only note in the
/// EXIF data how to turn them.
fn decode_raster_bytes(bytes: &[u8]) -> Result<RasterImage> {
    const HELP: &str = "This file is not a readable PNG, JPG or WEBP image";
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .context(HELP)?
        .into_decoder()
        .context(HELP)?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder).context(HELP)?;
    img.apply_orientation(orientation);
    let img = img.to_rgba8();
    let (w, h) = img.dimensions();
    RasterImage::new_rgba(w, h, img.into_raw()).map_err(|e| anyhow!("{e}"))
}

fn decode_base64(raw_b64: &str) -> Result<Vec<u8>> {
    let trimmed = raw_b64.trim();
    let b64_part = match trimmed.find("base64,") {
        Some(idx) => &trimmed[idx + "base64,".len()..],
        None => trimmed,
    };
    BASE64.decode(b64_part).context("invalid base64 image payload")
}

/// Uploaded files, newest last, so an edit does not have to send its image again.
static UPLOADED: Mutex<VecDeque<(String, Arc<Vec<u8>>)>> = Mutex::new(VecDeque::new());
const KEEP_UPLOADED: usize = 4;
const MAX_IMAGE_BYTES: usize = 100 * 1024 * 1024;

fn content_hash(bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

/// Keeps an uploaded file and returns its id. The same file always gets the same id.
fn keep_upload(bytes: Vec<u8>) -> String {
    let id = format!("img_{:016x}", content_hash(&bytes));
    let mut list = UPLOADED.lock().unwrap();
    list.retain(|e| e.0 != id);
    list.push_back((id.clone(), Arc::new(bytes)));
    while list.len() > KEEP_UPLOADED {
        list.pop_front();
    }
    id
}

/// An error with the HTTP status it is answered with.
struct ApiError(u16, String);

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError(400, e.to_string())
    }
}

impl ImageSource {
    fn bytes(&self) -> Result<Arc<Vec<u8>>, ApiError> {
        if let Some(id) = &self.image_id {
            let mut list = UPLOADED.lock().unwrap();
            let at = list.iter().position(|e| e.0 == *id);
            // In use, so it moves to the end that is dropped last.
            let entry = at.and_then(|k| list.remove(k)).ok_or_else(|| ApiError(404, format!("image not found: {id}")))?;
            let bytes = Arc::clone(&entry.1);
            list.push_back(entry);
            return Ok(bytes);
        }
        match &self.image_base64 {
            Some(b64) => Ok(Arc::new(decode_base64(b64)?)),
            None => Err(ApiError(400, "image_id or image_base64 is required".to_string())),
        }
    }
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
        "dxf-cut" => Ok("dxf-cut"),
        "eps" => Ok("eps"),
        "png" => Ok("png"),
        other => bail!("unsupported export format '{other}' (expected svg, pdf, eps, dxf, dxf-cut or png)"),
    }
}

/// Longest side of an exported PNG: enough for print and screens, whatever the source size.
const PNG_SIDE: f32 = 2048.0;

/// The result as a clean, large picture. Without a background it stays transparent.
fn export_png(doc: &ir::VectorDocument) -> Result<Vec<u8>> {
    use resvg::{tiny_skia, usvg};
    let tree = usvg::Tree::from_str(&export_svg(doc), &usvg::Options::default()).context("cannot draw the result")?;
    let size = tree.size();
    let k = (PNG_SIDE / size.width().max(size.height())).max(1.0);
    let side = |v: f32| (v * k).round().max(1.0) as u32;
    let (w, h) = (side(size.width()), side(size.height()));
    let mut map = tiny_skia::Pixmap::new(w, h).context("the result is too large for a PNG")?;
    let scale = tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height());
    resvg::render(&tree, scale, &mut map.as_mut());
    map.encode_png().context("cannot write the PNG")
}

/// Converts every picture in a folder. A broken one is reported and skipped; the number of those
/// is returned.
fn run_batch(input_dir: &Path, output_dir: &Path, fmt: &'static str, engine: &str, cfg: &EngineConfig) -> Result<usize> {
    let eng = create_engine(engine)
        .ok_or_else(|| anyhow!("unknown engine '{engine}' (available: {})", available_engines().join(", ")))?;
    let is_picture = |p: &PathBuf| {
        let ending = p.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
        matches!(ending.as_str(), "png" | "jpg" | "jpeg" | "webp")
    };
    let mut entries: Vec<PathBuf> = fs::read_dir(input_dir)
        .with_context(|| format!("failed to read {}", input_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(is_picture)
        .collect();
    entries.sort();
    fs::create_dir_all(output_dir)?;
    let stem = |p: &Path| p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let ending = if fmt == "dxf-cut" { "cut.dxf" } else { fmt };
    let full_name = |p: &Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    // The results may go to the folder of the pictures, but never over one of them.
    let same_folder = fs::canonicalize(input_dir)? == fs::canonicalize(output_dir)?;
    let mut taken: std::collections::HashSet<String> =
        if same_folder { entries.iter().map(|p| full_name(p).to_lowercase()).collect() } else { Default::default() };
    let mut stems: std::collections::HashMap<String, usize> = Default::default();
    entries.iter().for_each(|p| *stems.entry(stem(p).to_lowercase()).or_default() += 1);
    let mut failed = 0;
    for (k, src) in entries.iter().enumerate() {
        // logo.png and logo.jpg must not end up in the same file.
        let name = if stems[&stem(src).to_lowercase()] > 1 { full_name(src) } else { stem(src) };
        let names = std::iter::once(format!("{name}.{ending}")).chain((2..).map(|n| format!("{name} ({n}).{ending}")));
        let free = names.into_iter().find(|n| taken.insert(n.to_lowercase())).expect("endless names");
        let dst = output_dir.join(free);
        let convert = || -> Result<()> {
            let raster = decode_raster_bytes(&fs::read(src)?)?;
            let doc = eng.vectorize(&raster, cfg).map_err(|e| anyhow!("vectorization failed: {e}"))?;
            // Moved into place when it is complete. That replaces an older result, but never writes
            // through a link into some other file.
            let bytes = encode_doc_format(&doc, fmt)?.1;
            let parts = (0..100).map(|n| output_dir.join(format!("{name}.{}-{n}.part", std::process::id())));
            let new = |part: PathBuf| fs::OpenOptions::new().write(true).create_new(true).open(&part).ok().map(|f| (f, part));
            let (mut file, part) = parts.into_iter().find_map(new).with_context(|| format!("cannot write to {}", output_dir.display()))?;
            let done = std::io::Write::write_all(&mut file, &bytes);
            drop(file);
            done.and_then(|()| fs::rename(&part, &dst)).inspect_err(|_| drop(fs::remove_file(&part)))?;
            Ok(())
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(convert)).unwrap_or_else(|_| Err(anyhow!("internal error")));
        match result {
            Ok(()) => println!("Batch [{}/{}] {} -> {}", k + 1, entries.len(), src.display(), dst.display()),
            Err(e) => {
                failed += 1;
                eprintln!("Batch [{}/{}] {} skipped: {e:#}", k + 1, entries.len(), src.display());
            }
        }
    }
    println!("Batch completed: {} file(s) written to {}", entries.len() - failed, output_dir.display());
    Ok(failed)
}

fn encode_doc_format(doc: &ir::VectorDocument, fmt: &str) -> Result<(&'static str, Vec<u8>)> {
    Ok(match fmt {
        "png" => ("image/png", export_png(doc)?),
        "eps" => ("application/postscript", export_eps(doc).into_bytes()),
        "pdf" => ("application/pdf", export_pdf(doc)),
        "dxf" => ("application/dxf; charset=utf-8", export_dxf(doc).into_bytes()),
        "dxf-cut" => ("application/dxf; charset=utf-8", export_dxf_cut(doc).into_bytes()),
        _ => ("image/svg+xml; charset=utf-8", export_svg(doc).into_bytes()),
    })
}

/// Analysed images, newest last. Finding regions and edges takes most of the time; corner,
/// symmetry and colour edits only draw the stored result again.
static ANALYSED: Mutex<VecDeque<(u64, bool, Arc<Prepared>)>> = Mutex::new(VecDeque::new());
const KEEP_ANALYSED: usize = 4;

/// Everything that influences the analysis: the image and the settings not used while drawing.
fn analysis_key(image: &[u8], cfg: &EngineConfig) -> u64 {
    let d = EngineConfig::default();
    let analysis = EngineConfig {
        symmetry: d.symmetry,
        repeats: d.repeats,
        corner_mode: d.corner_mode,
        corner_sharpness: d.corner_sharpness,
        corner_radius: d.corner_radius,
        edits: d.edits,
        preserve_primitives: d.preserve_primitives,
        ..cfg.clone()
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    image.hash(&mut h);
    format!("{analysis:?}").hash(&mut h);
    h.finish()
}

fn draw_image(image: &[u8], cfg: &EngineConfig, progress: ir::ProgressFn<'_>) -> Result<ir::VectorDocument> {
    let key = analysis_key(image, cfg);
    let shapes = cfg.preserve_primitives;
    let known = ANALYSED
        .lock()
        .unwrap()
        .iter()
        // Pixel art is drawn during the analysis, so there the shape setting counts too.
        .find(|e| e.0 == key && (e.1 == shapes || !e.2.is_drawn()))
        .map(|e| Arc::clone(&e.2));
    let prepared = match known {
        Some(p) => p,
        None => {
            let raster = decode_raster_bytes(image)?;
            let p = Arc::new(prepare_with_progress(&raster, cfg, progress).map_err(|e| anyhow!("{e}"))?);
            let mut list = ANALYSED.lock().unwrap();
            list.push_back((key, shapes, Arc::clone(&p)));
            while list.len() > KEEP_ANALYSED {
                list.pop_front();
            }
            p
        }
    };
    progress("Drawing corners and curves", 92);
    Ok(prepared.draw(cfg))
}

fn vectorize_payload(image: &[u8], cfg: &EngineConfig, progress: ir::ProgressFn<'_>) -> Result<VectorizeResponsePayload> {
    let t0 = Instant::now();
    let doc = draw_image(image, cfg, progress)?;
    let svg = export_svg(&doc);
    let contours = doc
        .contours
        .iter()
        .map(|c| ContourPayload {
            id: c.id,
            d: path_data(&c.segments),
            fitted: c.fitted,
            axes: c.axes.iter().map(|(a, b)| [a.x, a.y, b.x, b.y]).collect(),
            turn: c.turn_symmetric,
            group: c.group,
            corners: c.corners.clone(),
        })
        .collect();
    Ok(VectorizeResponsePayload {
        width: doc.width.round() as u32,
        height: doc.height.round() as u32,
        svg_bytes: svg.len(),
        svg,
        stats: doc.structural_stats(),
        runtime_ms: t0.elapsed().as_secs_f64() * 1000.0,
        contours,
    })
}

fn json_response<T: Serialize>(status: u16, body: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let json = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let header = Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap();
    Response::from_string(json)
        .with_status_code(StatusCode(status))
        .with_header(header)
}

fn read_body(req: &mut Request, max_bytes: usize) -> Result<Vec<u8>, ApiError> {
    let mut buf = Vec::new();
    let mut reader = req.as_reader().take((max_bytes + 1) as u64);
    reader.read_to_end(&mut buf).map_err(anyhow::Error::from)?;
    if buf.len() > max_bytes {
        return Err(ApiError(413, format!("The file is larger than {} MB", max_bytes / (1024 * 1024))));
    }
    Ok(buf)
}

fn read_json<T: serde::de::DeserializeOwned>(req: &mut Request) -> Result<T, ApiError> {
    // Base64 is a third longer than the file.
    let body = read_body(req, MAX_IMAGE_BYTES / 3 * 4 + 1024 * 1024)?;
    serde_json::from_slice(&body).map_err(|e| ApiError(400, format!("invalid request: {e}")))
}

fn upload_image(req: &mut Request) -> Result<UploadPayload, ApiError> {
    let bytes = read_body(req, MAX_IMAGE_BYTES)?;
    let raster = decode_raster_bytes(&bytes)?;
    Ok(UploadPayload { image_id: keep_upload(bytes), width: raster.width, height: raster.height })
}

fn start_job(req: &mut Request, store: &Arc<Mutex<JobStore>>) -> Result<JobStartPayload, ApiError> {
    let p: VectorizeRequestPayload = read_json(req)?;
    let image = p.image.bytes()?;
    let job_id = store
        .lock()
        .unwrap()
        .create_job()
        .ok_or_else(|| ApiError(429, "Still busy with earlier images. Try again in a moment.".to_string()))?;
    let worker_id = job_id.clone();
    let store = Arc::clone(store);
    std::thread::spawn(move || {
        let cb = |label: &str, pct: u8| {
            store.lock().unwrap().update_stage(&worker_id, label, pct);
        };
        // A crash on one image must not leave the page waiting forever.
        let run = std::panic::AssertUnwindSafe(|| vectorize_payload(&image, &p.config, &cb));
        let res = std::panic::catch_unwind(run)
            .unwrap_or_else(|_| Err(anyhow!("internal error while vectorizing this image")));
        match res {
            Ok(payload) => store.lock().unwrap().finish_ok(&worker_id, payload),
            Err(err) => store.lock().unwrap().finish_err(&worker_id, err.to_string()),
        }
    });
    Ok(JobStartPayload { job_id })
}

fn export_image(req: &mut Request) -> Result<(&'static str, Vec<u8>), ApiError> {
    let p: ExportRequestPayload = read_json(req)?;
    let fmt = resolve_export_format(&p.format, None)?;
    let image = p.image.bytes()?;
    let run = std::panic::AssertUnwindSafe(|| draw_image(&image, &p.config, &|_, _| {}));
    let doc = std::panic::catch_unwind(run)
        .unwrap_or_else(|_| Err(anyhow!("internal error while exporting this image")))?;
    Ok(encode_doc_format(&doc, fmt)?)
}

fn answer<T: Serialize>(result: Result<T, ApiError>) -> Response<std::io::Cursor<Vec<u8>>> {
    match result {
        Ok(body) => json_response(200, &body),
        Err(ApiError(status, error)) => json_response(status, &ErrorPayload { error }),
    }
}

/// Whether a request comes from our own page. Any website can make a browser send requests to
/// this computer; those name another origin, or reach us under a foreign host name.
fn is_own_request(req: &Request, local_only: bool) -> bool {
    let header = |name: &'static str| req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str());
    let computer = std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).ok();
    is_own_address(header("Host").unwrap_or_default(), header("Origin"), local_only, computer.as_deref())
}

fn is_own_address(host: &str, origin: Option<&str>, local_only: bool, computer: Option<&str>) -> bool {
    let name = host.rsplit_once(':').filter(|h| !h.1.ends_with(']')).map_or(host, |h| h.0);
    // Opened to the network on purpose, this computer goes by its address or its own name. Any
    // other name could belong to a website that points it here.
    let in_network = || {
        let address = name.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_ok();
        let short = name.to_ascii_lowercase();
        let short = short.strip_suffix(".local").unwrap_or(&short);
        address || computer.is_some_and(|c| !c.is_empty() && c.eq_ignore_ascii_case(short))
    };
    (matches!(name, "127.0.0.1" | "localhost" | "[::1]") || !local_only && in_network())
        && origin.is_none_or(|o| o.strip_prefix("http://") == Some(host))
}

fn handle_request(mut req: Request, store: &Arc<Mutex<JobStore>>, local_only: bool) {
    if !is_own_request(&req, local_only) {
        let refused = ErrorPayload { error: "Only the Vectorizer page may use this address".to_string() };
        let _ = req.respond(json_response(403, &refused));
        return;
    }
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
            };
            json_response(200, &payload)
        }
        (Method::Post, "/api/images") => answer(upload_image(&mut req)),
        (Method::Post, "/api/jobs/vectorize") => answer(start_job(&mut req, store)),
        (Method::Post, "/api/export") => match export_image(&mut req) {
            Ok((ct, bytes)) => {
                let header = Header::from_bytes("Content-Type", ct).unwrap();
                Response::from_data(bytes).with_status_code(StatusCode(200)).with_header(header)
            }
            Err(e) => answer::<()>(Err(e)),
        },
        _ => json_response(
            404,
            &ErrorPayload {
                error: format!("route not found: {url}"),
            },
        ),
    };

    let _ = req.respond(res);
}

const DEFAULT_PORT: u16 = 3000;

/// Opens the asked port. Without a wish, the next free one after the usual port is taken, so a
/// second window or another program on that port is no problem.
fn bind_server(host: &str, port: Option<u16>) -> Result<(tiny_http::Server, u16)> {
    let candidates = match port {
        Some(p) => p..=p,
        None => DEFAULT_PORT..=DEFAULT_PORT + 20,
    };
    let mut last = None;
    for p in candidates {
        match tiny_http::Server::http((host, p)) {
            Ok(server) => {
                // Port 0 lets the system choose.
                let used = server.server_addr().to_ip().map_or(p, |a| a.port());
                return Ok((server, used));
            }
            Err(e) => last = Some(e),
        }
    }
    let reason = last.map(|e| e.to_string()).unwrap_or_default();
    match port {
        Some(p) => bail!("Port {p} on {host} cannot be used ({reason}). Close the program that uses it or choose another one with --port."),
        None => bail!("No free port found from {DEFAULT_PORT} to {} on {host} ({reason}). Choose one with --port.", DEFAULT_PORT + 20),
    }
}

fn run_server(server: tiny_http::Server) {
    let store = Arc::new(Mutex::new(JobStore::default()));
    let local_only = server.server_addr().to_ip().is_some_and(|a| a.ip().is_loopback());
    for req in server.incoming_requests() {
        // An export can take as long as a whole analysis; the page must still get its answers.
        let store = Arc::clone(&store);
        std::thread::spawn(move || handle_request(req, &store, local_only));
    }
}

fn serve_ui(host: &str, port: Option<u16>, no_open: bool) -> Result<()> {
    let (server, port) = bind_server(host, port)?;
    let url = if host.contains(':') { format!("http://[{host}]:{port}") } else { format!("http://{host}:{port}") };
    println!("Local Vectorizer Web UI running at {url}");
    println!("Press Ctrl+C to stop");
    if !no_open {
        open_browser(&url);
    }
    run_server(server);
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
            let (_ct, out_bytes) = encode_doc_format(&doc, fmt)?;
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
            let cfg = EngineConfig {
                profile,
                max_colors: colors,
                ai_preprocess: ai,
                ..EngineConfig::default()
            };
            let failed = run_batch(&input_dir, &output_dir, resolve_export_format(&format, None)?, &engine, &cfg)?;
            if failed > 0 {
                bail!("{failed} file(s) could not be converted; see above");
            }
        }
        Some(Commands::Serve {
            host,
            port,
            no_open,
        }) => {
            serve_ui(&host, port, no_open)?;
        }
        None => {
            serve_ui("127.0.0.1", None, false)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_is_analysed_once_and_redrawn_with_edits() {
        // Red square on white.
        let mut px = vec![255u8; 64 * 64 * 4];
        for y in 16..48 {
            for x in 16..48 {
                px[(y * 64 + x) * 4 + 1] = 30;
                px[(y * 64 + x) * 4 + 2] = 30;
            }
        }
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_raw(64, 64, px).unwrap().write_to(&mut png, image::ImageFormat::Png).unwrap();
        let png = png.into_inner();
        let mut config = EngineConfig::default();
        let first = vectorize_payload(&png, &config, &|_, _| {}).unwrap();
        assert!(first.svg.starts_with("<svg"));
        let id = first.svg.split("id=\"").skip(1).map(|s| s.split('"').next().unwrap()).find(|s| s.starts_with("vg_")).unwrap().to_string();
        config.edits.push(ir::Edit::Region { id, color: Some("#00ff00".into()) });
        let stages = Mutex::new(Vec::new());
        let second = vectorize_payload(&png, &config, &|s, _| stages.lock().unwrap().push(s.to_string())).unwrap();
        assert!(second.svg.contains("#00ff00"));
        assert_eq!(stages.into_inner().unwrap(), ["Drawing corners and curves"]);
    }

    fn png(w: u32, h: u32, color: [u8; 4]) -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        let img = image::RgbaImage::from_fn(w, h, |x, y| {
            image::Rgba(if (4..12).contains(&x) && (4..12).contains(&y) { color } else { [255; 4] })
        });
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// One broken file does not stop the others, and equal names do not overwrite each other.
    #[test]
    fn batch_goes_on_after_a_broken_file() {
        let dir = std::env::temp_dir().join(format!("vectorizer-batch-{}", std::process::id()));
        let (from, to) = (dir.join("in"), dir.join("out"));
        fs::create_dir_all(&from).unwrap();
        let good = png(16, 16, [200, 20, 20, 255]);
        fs::write(from.join("a.png"), b"not a picture").unwrap();
        for name in ["b.png", "logo.png", "logo.webp", "notes.txt"] {
            fs::write(from.join(name), &good).unwrap();
        }
        let failed = run_batch(&from, &to, "dxf-cut", "vector_graph_ai", &EngineConfig::default()).unwrap();
        let mut made: Vec<String> = fs::read_dir(&to).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        made.sort();
        fs::write(from.join("linked.png"), &good).unwrap();
        fs::hard_link(from.join("linked.png"), to.join("linked.cut.dxf")).unwrap();
        assert_eq!(run_batch(&from, &to, "dxf-cut", "vector_graph_ai", &EngineConfig::default()).unwrap(), 1);
        assert_eq!(fs::read(from.join("linked.png")).unwrap(), good, "written through a link");
        assert!(fs::read_dir(&to).unwrap().all(|e| e.unwrap().path().extension().unwrap() == "dxf"), "nothing left behind");
        // Next to the pictures: one that is called like a result stays as it is.
        fs::write(from.join("logo.webp.png"), &good).unwrap();
        run_batch(&from, &from, "png", "vector_graph_ai", &EngineConfig::default()).unwrap();
        for name in ["b.png", "logo.png", "logo.webp", "logo.webp.png"] {
            assert_eq!(fs::read(from.join(name)).unwrap(), good, "{name} was overwritten");
        }
        assert!(from.join("b (2).png").exists() && from.join("logo.webp (2).png").exists());
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!((failed, made), (1, vec!["b.cut.dxf".to_string(), "logo.png.cut.dxf".into(), "logo.webp.cut.dxf".into()]));
    }

    /// A phone photo: stored 40x20, with the note "turn right to view".
    #[test]
    fn photos_are_turned_the_way_viewers_show_them() {
        let mut out = std::io::Cursor::new(Vec::new());
        // Left half black, so the top half is black once turned.
        let img = image::RgbImage::from_fn(40, 20, |x, _| image::Rgb(if x < 20 { [0; 3] } else { [255; 3] }));
        img.write_to(&mut out, image::ImageFormat::Jpeg).unwrap();
        let plain = out.into_inner();
        let tiff = [b"MM\0\x2a\0\0\0\x08\0\x01".as_slice(), &[1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0]].concat();
        let app1 = [&[0xff, 0xe1, 0, (tiff.len() + 8) as u8], b"Exif\0\0".as_slice(), &tiff].concat();
        let photo = [&plain[..2], &app1, &plain[2..]].concat();

        let before = decode_raster_bytes(&plain).unwrap();
        assert_eq!((before.width, before.height), (40, 20));
        let after = decode_raster_bytes(&photo).unwrap();
        assert_eq!((after.width, after.height), (20, 40));
        assert!(after.rgba[0] < 60, "top is dark");
        assert!(after.rgba[(39 * 20) * 4] > 200, "bottom is light");
    }

    fn call(port: u16, method: &str, path: &str, body: &[u8]) -> (u16, Vec<u8>) {
        call_with(port, method, path, body, &format!("Host: 127.0.0.1:{port}"))
    }

    fn call_with(port: u16, method: &str, path: &str, body: &[u8], headers: &str) -> (u16, Vec<u8>) {
        use std::io::Write;
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(s, "{method} {path} HTTP/1.0\r\n{headers}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
        s.write_all(body).unwrap();
        let mut all = Vec::new();
        s.read_to_end(&mut all).unwrap();
        let split = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let status = String::from_utf8_lossy(&all[9..12]).parse().unwrap();
        (status, all[split + 4..].to_vec())
    }

    fn text(body: &[u8], key: &str) -> String {
        let v: serde_json::Value = serde_json::from_slice(body).unwrap();
        v[key].as_str().unwrap_or_default().to_string()
    }

    fn test_server() -> u16 {
        let (server, port) = bind_server("127.0.0.1", Some(0)).unwrap();
        std::thread::spawn(move || run_server(server));
        port
    }

    #[test]
    fn image_is_sent_once_and_used_by_id() {
        let port = test_server();
        let (status, body) = call(port, "POST", "/api/images", &png(16, 24, [200, 20, 20, 255]));
        assert_eq!(status, 200);
        let size: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!((size["width"].as_u64(), size["height"].as_u64()), (Some(16), Some(24)));
        let id = text(&body, "image_id");
        // A later upload must not take its place.
        let (_, other) = call(port, "POST", "/api/images", &png(40, 16, [20, 20, 200, 255]));
        assert_ne!(text(&other, "image_id"), id);

        let (status, body) = call(port, "POST", "/api/jobs/vectorize", format!("{{\"image_id\":\"{id}\"}}").as_bytes());
        assert_eq!(status, 200);
        let job = text(&body, "job_id");
        let done = (0..500).find_map(|_| {
            let (_, body) = call(port, "GET", &format!("/api/jobs/{job}"), b"");
            assert_ne!(text(&body, "status"), "error");
            std::thread::sleep(std::time::Duration::from_millis(20));
            (text(&body, "status") == "done").then_some(body)
        });
        let v: serde_json::Value = serde_json::from_slice(&done.expect("job finishes")).unwrap();
        assert!(v["result"]["svg"].as_str().unwrap().starts_with("<svg"));
        assert_eq!(v["result"]["width"].as_u64(), Some(16));

        for (format, start) in [("svg", "<svg"), ("pdf", "%PDF"), ("eps", "%!PS-Adobe-3.0 EPSF-3.0"), ("dxf", "0\nSECTION"), ("dxf-cut", "0\nSECTION")] {
            let ask = format!("{{\"image_id\":\"{id}\",\"format\":\"{format}\"}}");
            let (status, file) = call(port, "POST", "/api/export", ask.as_bytes());
            assert_eq!(status, 200, "{format}");
            assert!(file.starts_with(start.as_bytes()), "{format}");
        }
        let ask = format!("{{\"image_id\":\"{id}\",\"format\":\"png\",\"config\":{{\"strip_background\":true}}}}");
        let (status, file) = call(port, "POST", "/api/export", ask.as_bytes());
        assert_eq!(status, 200);
        let png = image::load_from_memory(&file).unwrap().to_rgba8();
        assert_eq!(png.height(), 2048);
        assert_eq!(png.get_pixel(2, 2)[3], 0, "no background");
        let ink = png.get_pixel(png.width() / 2, png.height() / 3);
        assert!(ink[3] == 255 && ink[0] > 150 && ink[1] < 60, "{ink:?}");
    }

    #[test]
    fn bad_requests_get_a_status_and_a_readable_reason() {
        let port = test_server();
        let (status, body) = call(port, "POST", "/api/images", b"\x89PNG\r\n\x1a\nbroken");
        assert_eq!((status, text(&body, "error").as_str()), (400, "This file is not a readable PNG, JPG or WEBP image"));
        // The page sends the image again on 404, e.g. after the app was restarted.
        assert_eq!(call(port, "POST", "/api/jobs/vectorize", b"{\"image_id\":\"img_0\"}").0, 404);
        assert_eq!(call(port, "POST", "/api/jobs/vectorize", b"{}").0, 400);
        assert_eq!(call(port, "POST", "/api/export", b"not json").0, 400);
        assert_eq!(call(port, "GET", "/api/jobs/job_99", b"").0, 404);
    }

    /// Rings within rings: nothing may cover the gaps, in the middle and between the rings, in
    /// either name of the main engine.
    #[test]
    fn gaps_of_a_transparent_logo_stay_open() {
        let mut picture = image::RgbaImage::new(160, 160);
        for (x, y, p) in picture.enumerate_pixels_mut() {
            let r = (x as f64 + 0.5 - 80.0).hypot(y as f64 + 0.5 - 80.0);
            // Share of the pixel each ring covers; the first two touch.
            let ring = |a: f64, b: f64| (r - a + 0.5).clamp(0.0, 1.0) * (b - r + 0.5).clamp(0.0, 1.0);
            let (white, navy, outer) = (ring(12.0, 24.0), ring(24.0, 38.0), ring(52.0, 66.0));
            let all = white + navy + outer;
            let mix = |a: f64, b: f64| if all > 0.0 { ((a * white + b * (navy + outer)) / all).round() as u8 } else { 0 };
            *p = image::Rgba([mix(255.0, 20.0), mix(255.0, 42.0), mix(255.0, 86.0), (255.0 * all.min(1.0)).round() as u8]);
        }
        let raster = ir::RasterImage { width: 160, height: 160, rgba: picture.into_raw() };
        for engine in ["vector_graph_ai", "vector_graph"] {
            let doc = create_engine(engine).unwrap().vectorize(&raster, &EngineConfig::default()).unwrap();
            let drawn = image::load_from_memory(&export_png(&doc).unwrap()).unwrap().to_rgba8();
            let k = drawn.width() as f64 / 160.0;
            let at = |r: f64| drawn.get_pixel((k * (80.0 + r)) as u32, (k * 80.0) as u32).0;
            assert_eq!([0.0, 8.0, 45.0, 72.0].map(|r| at(r)[3]), [0; 4], "{engine}: the gaps");
            assert_eq!(at(18.0), [255; 4], "{engine}");
            for r in [31.0, 59.0] {
                let c = at(r);
                assert!(c[3] == 255 && c[0].abs_diff(20) < 6 && c[2].abs_diff(86) < 6, "{engine}: {c:?} at {r}");
            }
        }
    }

    /// Four tiles with periodic grain: a gradient fitted to all of them together fits none.
    #[test]
    fn a_common_gradient_that_fits_nothing_is_dropped() {
        let picture = image::load_from_memory(include_bytes!("../testdata/grainy_tiles.png")).unwrap().to_rgba8();
        let raster = ir::RasterImage { width: picture.width(), height: picture.height(), rgba: picture.into_raw() };
        let doc = create_engine("vector_graph").unwrap().vectorize(&raster, &EngineConfig::default()).unwrap();
        assert!(doc.structural_stats().shape_count >= 4);
    }

    /// A badge in two plain tones, small and compressed. The noise makes it look like a gradient and
    /// sprinkles each tone with the other; neither may reach the drawing.
    #[test]
    fn compressed_tones_stay_plain_and_clean() {
        let raster = decode_raster_bytes(include_bytes!("../testdata/two_tone_badge.jpg")).unwrap();
        let doc = create_engine("vector_graph_ai").unwrap().vectorize(&raster, &EngineConfig::default()).unwrap();
        let gradients = doc.shapes.iter().filter(|s| matches!(s.fill, Some(ir::FillStyle::Gradient(_)))).count();
        assert_eq!(gradients, 0);
        // A ring and two halves with holes, and a few flaws.
        assert!((3..=9).contains(&doc.structural_stats().shape_count), "{}", doc.structural_stats().shape_count);
    }

    /// Repairing a picture must neither close its holes nor bring gradients where none are wanted.
    #[test]
    fn repaired_pictures_keep_holes_and_colour_limits() {
        let ramp = |hole: bool| {
            let rgba = (0..96 * 64).flat_map(|i| {
                let (x, y) = (i % 96, i / 96);
                let inside = hole && (43..53).contains(&x) && (27..37).contains(&y);
                [(x * 2 + 20) as u8, 80, (200 - x) as u8, if inside { 0 } else { 255 }]
            });
            ir::RasterImage { width: 96, height: 64, rgba: rgba.collect() }
        };
        for profile in ["auto", "photo"] {
            let config = EngineConfig { profile: profile.into(), ai_preprocess: "on".into(), ..EngineConfig::default() };
            let doc = create_engine("vector_graph_ai").unwrap().vectorize(&ramp(true), &config).unwrap();
            let drawn = image::load_from_memory(&export_png(&doc).unwrap()).unwrap().to_rgba8();
            assert_eq!(drawn.get_pixel(drawn.width() / 2, drawn.height() / 2).0[3], 0, "{profile}: the hole");
            assert_eq!(drawn.get_pixel(drawn.width() / 5, drawn.height() / 2).0[3], 255, "{profile}: beside it");
        }
        let few = EngineConfig { max_colors: Some(2), ai_preprocess: "on".into(), ..EngineConfig::default() };
        let doc = create_engine("vector_graph_ai").unwrap().vectorize(&ramp(false), &few).unwrap();
        assert!(doc.shapes.iter().all(|s| !matches!(s.fill, Some(ir::FillStyle::Gradient(_)))));
    }

    /// Square cells of a few pixels in a compressed picture: every side is level or plumb.
    #[test]
    fn pixel_figures_get_straight_sides() {
        let raster = decode_raster_bytes(include_bytes!("../testdata/pixel_robot.jpg")).unwrap();
        let doc = create_engine("vector_graph_ai").unwrap().vectorize(&raster, &EngineConfig::default()).unwrap();
        let mut sides = 0;
        for s in doc.shapes.iter().filter(|s| s.fill.is_some()) {
            let mut points = match &s.primitive {
                ir::Primitive::Polygon { points } => points.clone(),
                ir::Primitive::Path { segments } => segments
                    .iter()
                    .filter_map(|p| match p {
                        ir::PathSegment::MoveTo { to } | ir::PathSegment::LineTo { to } => Some(*to),
                        ir::PathSegment::Close => None,
                        curve => panic!("{curve:?} in {:?}", s.id),
                    })
                    .collect(),
                _ => continue,
            };
            points.push(points[0]);
            for w in points.windows(2) {
                assert!((w[0].x - w[1].x).abs() < 1e-6 || (w[0].y - w[1].y).abs() < 1e-6, "{w:?} in {:?}", s.id);
                sides += usize::from(w[0] != w[1]);
            }
        }
        // The body has 24 sides, each eye 6 white and 4 black ones.
        assert_eq!(sides, 44);
    }

    #[test]
    fn other_websites_cannot_use_the_server() {
        let port = test_server();
        let image = png(16, 16, [200, 20, 20, 255]);
        let send = |headers: String| call_with(port, "POST", "/api/images", &image, &headers).0;
        assert_eq!(send(format!("Host: localhost:{port}\r\nOrigin: http://localhost:{port}")), 200);
        assert_eq!(send(format!("Host: 127.0.0.1:{port}\r\nOrigin: https://example.com")), 403);
        assert_eq!(send(format!("Host: 127.0.0.1:{port}\r\nOrigin: null")), 403);
        assert_eq!(send(format!("Host: example.com:{port}")), 403);

        for (host, own) in [("192.168.1.20:3000", true), ("[fe80::1]:3000", true), ("studio-pc:3000", true), ("studio-pc.local", true), ("other-pc:3000", false), ("evil.example:3000", false), ("", false)] {
            assert_eq!(is_own_address(host, None, false, Some("Studio-PC")), own, "{host}");
            assert!(!is_own_address(host, None, true, Some("Studio-PC")), "{host}");
        }
        assert!(!is_own_address("192.168.1.20:3000", Some("http://evil.example"), false, None));
    }

    #[test]
    fn running_jobs_are_limited_and_never_forgotten() {
        let mut store = JobStore::default();
        let running: Vec<String> = (0..MAX_RUNNING).map(|_| store.create_job().unwrap()).collect();
        assert!(store.create_job().is_none());
        store.finish_err(&running[1], "x".into());
        for _ in 0..40 {
            let id = store.create_job().unwrap();
            store.finish_err(&id, "x".into());
        }
        assert!(store.jobs.len() <= 17);
        assert!([0, 2, 3].iter().all(|&k| store.snapshot(&running[k]).is_some()));
    }

    #[test]
    fn a_busy_port_is_named_in_the_message() {
        let (_server, port) = bind_server("127.0.0.1", Some(0)).unwrap();
        let message = bind_server("127.0.0.1", Some(port)).err().expect("port is taken").to_string();
        assert!(message.contains(&port.to_string()) && message.contains("--port"), "{message}");
    }
}
