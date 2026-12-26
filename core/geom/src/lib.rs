pub mod contour;
pub mod fit;
pub mod flat;
mod glass;
pub mod gradient;
pub mod graph;
mod lines;
pub mod near;
pub mod optimize;
pub mod palette;
pub mod primitives;
pub mod refine;
pub mod relations;
pub mod segment;
pub mod shadow;
pub mod smooth;
mod square;
pub mod style;

use fit::{fit_graph_edge, FittedEdge};
use graph::{build_vector_graph, GraphEdge, Region, RegionLoop, VectorGraph, OUTSIDE_LABEL};
use ir::{
    ContourCorner, ContourInfo, Edit, EngineConfig, EngineError, FillRule, FillStyle, PathSegment, Point,
    Primitive, ProgressFn, RasterImage, Relation, Rgba8, Shape, StrokeStyle, VectorDocument, VectorizerEngine,
};
use optimize::{optimize_fitted_edges, refine_primitive};
use palette::{extract_palette, Palette};
use primitives::fit_whole_primitive;
use segment::{segment_image, TRANSPARENT_LABEL};

/// Hash tables with a fixed seed: the same image must give the same drawing every time.
type Seed = std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>;
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, Seed>;
pub(crate) type HashSet<K> = std::collections::HashSet<K, Seed>;

/// Faz 2 classical sub-pixel geometry engine with Oklab palette clustering,
/// sRGB linear-blend coverage positioning, shared-edge Vector Graph, and
/// native primitive detection + coverage refinement.
pub struct VectorGraphEngine;

fn assemble_loop_segments(
    loop_info: &RegionLoop,
    fitted_edges: &[FittedEdge],
    out: &mut Vec<PathSegment>,
) {
    if loop_info.edges.is_empty() {
        return;
    }
    for (i, se) in loop_info.edges.iter().enumerate() {
        let edge = &fitted_edges[se.edge_id];
        if se.forward {
            edge.append_to_path(out, i == 0);
        } else {
            edge.reversed().append_to_path(out, i == 0);
        }
    }
    out.push(PathSegment::Close);
}


/// Vectorize at 2x internal resolution? Fine print, hairlines and small glyph counters are
/// only 1-2 source pixels wide; at 2x they survive clustering, cleanup and curve fitting.
/// Large inputs already have the pixels (and would cost too much); pixel art / exact-palette
/// images must keep their hard grid.
fn should_supersample(image: &RasterImage, config: &EngineConfig) -> bool {
    if config.profile == "pixel" || image.exact_palette_size(64).is_some() {
        return false;
    }
    let (w, h) = (image.width as u64, image.height as u64);
    if w.max(h) > 1200 || w * h > 1_200_000 || w < 8 || h < 8 {
        return false;
    }
    // Clean flat artwork (logos, icons, clean cartoons: >81% of pixels identical to their neighbours) is
    // already exact at 1x; supersampling only adds interpolation ringing and nodes there.
    let (wu, hu) = (w as usize, h as usize);
    let px = |x: usize, y: usize| -> &[u8] { &image.rgba[(y * wu + x) * 4..(y * wu + x) * 4 + 3] };
    let diff = |a: &[u8], b: &[u8]| (0..3).map(|k| (a[k] as i32 - b[k] as i32).abs()).max().unwrap_or(0);
    let mut flat = 0usize;
    let mut total = 0usize;
    for y in (0..hu - 1).step_by(2) {
        for x in (0..wu - 1).step_by(2) {
            let c = px(x, y);
            total += 1;
            if diff(c, px(x + 1, y)) <= 2 && diff(c, px(x, y + 1)) <= 2 {
                flat += 1;
            }
        }
    }
    // Drawn cartoons gain cleaner small details (dots, glyphs, keylines) at 2x as well.
    let limit = if style::get() == style::Style::Cartoon { 0.88 } else { 0.81 };
    (flat as f64) < limit * total as f64
}

/// The single closed contour of a region without holes, if it has one.
fn isolated_loop<'a>(vg: &'a VectorGraph, region: &Region) -> Option<&'a GraphEdge> {
    if !region.holes.is_empty() || region.outer.edges.len() != 1 {
        return None;
    }
    let e = &vg.edges[region.outer.edges[0].edge_id];
    (e.is_closed && !e.touches_border).then_some(e)
}

/// Width of the seam underlay in pixels of the picture.
const SEAM: f64 = 0.9;

/// Turns regions and their fitted contours into output shapes, back to front. `pixel` is the size
/// of a pixel of the picture in the units of the graph.
fn build_shapes(
    vg: &VectorGraph,
    fitted: &[FittedEdge],
    palette: &Palette,
    is_pixel_mode: bool,
    pixel: f64,
    primitive: impl Fn(&Region) -> Option<Primitive> + Sync,
) -> Vec<Shape> {
    // Which regions border each edge: a region may extend underneath every neighbour painted
    // after it, so shared edges are never anti-aliased against the background.
    let mut last_user = vec![0usize; vg.edges.len()];
    for (ri, region) in vg.regions.iter().enumerate() {
        for l in std::iter::once(&region.outer).chain(region.holes.iter()) {
            for se in &l.edges {
                last_user[se.edge_id] = ri;
            }
        }
    }
    let per_region = relations::parallel(vg.regions.len(), |r_idx| {
        let region = &vg.regions[r_idx];
        let color = palette.colors[region.label as usize];
        let gradient = palette.gradients.iter().find(|g| g.0 == region.label as usize);
        let fill = gradient.map_or(FillStyle::Solid(color), |g| FillStyle::Gradient(g.1.clone()));
        let mut out = Vec::new();
        if let Some(prim) = primitive(region) {
            out.push(Shape { fill: Some(fill), ..Shape::solid(Some(format!("vg_{r_idx}")), prim, color) });
            return out;
        }
        // Assembled strictly from the canonical shared edges, so neighbours have no gaps.
        let mut segments = Vec::new();
        for l in std::iter::once(&region.outer).chain(region.holes.iter()) {
            assemble_loop_segments(l, fitted, &mut segments);
        }
        if !segments.is_empty() {
            out.push(Shape {
                id: Some(format!("vg_{r_idx}")),
                primitive: Primitive::Path { segments },
                fill: Some(fill),
                fill_rule: if region.holes.is_empty() { FillRule::NonZero } else { FillRule::EvenOdd },
                stroke: None,
            });
        }
        // Seam underlay: a thin stroke along edges shared with a region painted later, so its
        // anti-aliased edge blends with the true neighbour colour (no hairline seams). Edges
        // toward the background get nothing, so no colour leaks out as a rim.
        if !is_pixel_mode {
            let mut seam = Vec::new();
            for l in std::iter::once(&region.outer).chain(region.holes.iter()) {
                for se in &l.edges {
                    if last_user[se.edge_id] > r_idx {
                        fitted[se.edge_id].append_to_path(&mut seam, true);
                    }
                }
            }
            if !seam.is_empty() {
                out.push(Shape {
                    id: Some(format!("vg_{r_idx}_seam")),
                    primitive: Primitive::Path { segments: seam },
                    fill: None,
                    fill_rule: FillRule::NonZero,
                    stroke: Some(StrokeStyle { color, width: SEAM * pixel, gradient: gradient.map(|g| g.1.clone()) }),
                });
            }
        }
        out
    });
    per_region.into_iter().flatten().collect()
}

fn edge_path(e: &FittedEdge, closed: bool) -> Vec<PathSegment> {
    let mut p = Vec::new();
    e.append_to_path(&mut p, true);
    if closed {
        p.push(PathSegment::Close);
    }
    p
}

/// Contour descriptions for outlines that were fitted without relation analysis.
fn describe_edges(fitted: &[FittedEdge], vg: &VectorGraph) -> Vec<ContourInfo> {
    fitted
        .iter()
        .zip(&vg.edges)
        .enumerate()
        .filter(|(_, (f, e))| !f.segments.is_empty() && !e.touches_border)
        .map(|(id, (f, e))| ContourInfo {
            id,
            segments: edge_path(f, e.is_closed),
            fitted: false,
            axes: Vec::new(),
            turn_symmetric: false,
            group: None,
            corners: f
                .corner_points(e.is_closed)
                .into_iter()
                .map(|p| ContourCorner { x: p.x, y: p.y, sharp: true, radius: 0.0 })
                .collect(),
        })
        .collect()
}

/// Flat artwork: exact inks, corner-first contours, symmetry and repeated shapes.
fn prepare_flat(image: &RasterImage, config: &EngineConfig, report: &dyn Fn(&str, u8)) -> Option<Prepared> {
    report("Finding inks and regions", 15);
    style::set(style::Style::Generic);
    style::set_scale(1);
    style::clear_monotone();
    let (palette, labels) = flat::segment_flat(image, config)?;
    report("Tracing shared edges", 60);
    let vg = build_vector_graph(image, &labels, &palette, config);
    Some(Prepared::Outlines(Outlines {
        size: (labels.width as f64, labels.height as f64),
        unit: labels.fine.as_ref().map_or(1, |f| f.scale) as f64,
        blur: labels.blur,
        reduce: labels.fine.as_ref().map_or(1, |f| f.scale) as f64,
        zoom: 1.0,
        lines: Vec::new(),
        thin: Vec::new(),
        style: style::settings(),
        vg,
        palette,
    }))
}

/// Regions and exact edges of an image, before any curve is drawn. Finding them is the slow part;
/// drawing them again with other corner, symmetry or colour choices is quick.
pub enum Prepared {
    Outlines(Outlines),
    /// Pixel art and images without anti-aliasing keep their own fitter.
    Drawn(VectorDocument),
    /// A drawing on clean paper, and the soft shadow under it.
    OnShadow(Box<Prepared>, Vec<Shape>),
}

pub struct Outlines {
    vg: VectorGraph,
    palette: Palette,
    size: (f64, f64),
    /// Length of one source pixel in graph units, for noise and corner sizes.
    unit: f64,
    blur: f64,
    /// Graph units per output unit.
    reduce: f64,
    /// How many times larger the picture was made before it was read.
    zoom: f64,
    /// Hairlines drawn as strokes on top.
    lines: Vec<segment::LineRun>,
    /// Thin lines of varying width, drawn on top.
    thin: Vec<lines::Line>,
    /// What the analysis ran with. Later drawings may happen on another thread.
    style: style::Settings,
}

impl Prepared {
    /// Whether the drawing is finished, so that other corner or shape choices need a new analysis.
    pub fn is_drawn(&self) -> bool {
        match self {
            Prepared::Drawn(_) => true,
            Prepared::Outlines(_) => false,
            Prepared::OnShadow(p, _) => p.is_drawn(),
        }
    }

    /// The same drawing in the measures of a picture `k` times smaller than the one that was read.
    pub fn reduced(self, k: f64) -> Prepared {
        match self {
            Prepared::Outlines(o) => Prepared::Outlines(Outlines { reduce: o.reduce * k, zoom: k, ..o }),
            Prepared::Drawn(mut doc) => {
                doc.scale(1.0 / k);
                Prepared::Drawn(doc)
            }
            Prepared::OnShadow(p, shapes) => {
                let mut doc = VectorDocument { shapes, ..VectorDocument::new(1.0, 1.0) };
                doc.scale(1.0 / k);
                Prepared::OnShadow(Box::new(p.reduced(k)), doc.shapes)
            }
        }
    }

    /// Draws corners, curves and shapes, and applies the user's edits.
    pub fn draw(&self, config: &EngineConfig) -> VectorDocument {
        let mut doc = match self {
            Prepared::Outlines(o) => {
                let before = style::settings();
                style::apply(o.style);
                let mut doc = solve_contours(&o.vg, &o.palette, config, o);
                style::apply(before);
                doc.scale(1.0 / o.reduce);
                doc
            }
            Prepared::Drawn(doc) => {
                let mut doc = doc.clone();
                if config.strip_background {
                    doc.background = None;
                }
                doc
            }
            Prepared::OnShadow(drawing, shadow) => {
                let mut doc = drawing.draw(config);
                // Its layers are thin veils, so they suit any background.
                doc.shapes.splice(0..0, shadow.iter().cloned());
                doc
            }
        };
        apply_region_edits(&mut doc, config);
        doc
    }
}

/// Corner edits for an outline, by contour id and points.
type CornerEdits<'a> = dyn Fn(usize, &[Point]) -> Vec<(Point, bool)> + Sync + 'a;

/// Drawn hairlines as centre-line strokes on top: one smooth, single-colour, constant-width curve
/// per traced stroke, so thin outlines never pinch into dashes the way 1px-wide regions do.
fn draw_strokes(doc: &mut VectorDocument, runs: &[segment::LineRun], palette: &Palette, opts: &contour::FitOptions, first_id: usize, corners: &CornerEdits) {
    let fits = relations::parallel(runs.len(), |k| {
        let mut pts: Vec<Point> = runs[k].points.clone();
        for _ in 0..2 {
            let prev = pts.clone();
            for i in 1..pts.len().saturating_sub(1) {
                pts[i] = Point::new(
                    0.25 * prev[i - 1].x + 0.5 * prev[i].x + 0.25 * prev[i + 1].x,
                    0.25 * prev[i - 1].y + 0.5 * prev[i].y + 0.25 * prev[i + 1].y,
                );
            }
        }
        contour::fit_open(&pts, &contour::FitOptions { overrides: corners(first_id + k, &pts), ..opts.clone() })
    });
    for (k, (run, fit)) in runs.iter().zip(fits).enumerate() {
        let Some(fit) = fit.filter(|f| !f.edge.segments.is_empty()) else { continue };
        let segments = edge_path(&fit.edge, false);
        doc.contours.push(ContourInfo {
            id: first_id + k,
            segments: segments.clone(),
            fitted: false,
            axes: Vec::new(),
            turn_symmetric: false,
            group: None,
            corners: marks(fit.corners),
        });
        doc.shapes.push(Shape {
            id: Some(format!("line_{k}")),
            primitive: Primitive::Path { segments },
            fill: None,
            fill_rule: FillRule::NonZero,
            stroke: Some(StrokeStyle { color: palette.colors[run.label as usize], width: run.width * 0.85, gradient: None }),
        });
    }
}

fn marks(corners: Vec<contour::CornerMark>) -> Vec<ContourCorner> {
    corners.into_iter().map(|c| ContourCorner { x: c.p.x, y: c.p.y, sharp: c.sharp, radius: c.radius }).collect()
}

/// Fits every contour of the graph with the corner-first solver and assembles the document.
fn solve_contours(
    vg: &VectorGraph,
    palette: &Palette,
    config: &EngineConfig,
    o: &Outlines,
) -> VectorDocument {
    let (size, unit) = (o.size, o.unit);
    // Reconstruction removes most of the blur; what is left still rounds corners a little.
    let blur = 0.12 + 0.25 * o.blur;
    let sigma = relations::image_noise(vg.edges.iter().map(|e| (&e.points[..], e.is_closed)), unit);
    let opts = contour::FitOptions {
        px: unit * o.zoom,
        unit,
        sigma,
        blur: blur * unit,
        mode: match config.corner_mode.as_str() {
            "sharp" => contour::CornerMode::Sharp,
            "round" => contour::CornerMode::Round,
            _ => contour::CornerMode::Auto,
        },
        sharpness: config.corner_sharpness.clamp(0.0, 1.0) as f64,
        radius: config.corner_radius.clamp(0.0, 6.0) as f64,
        overrides: Vec::new(),
        tol: 0.0,
        // In a very small picture every fraction of a pixel counts.
        ease: (size.0.max(size.1) / unit / 800.0).clamp(1.0, 2.5) / (1.0 + (o.zoom - 1.0) * ((500.0 - size.0.max(size.1) / o.reduce) / 300.0).clamp(0.0, 1.0)),
    };
    let reduce = o.reduce;
    // Corner edits of one outline. Edits without a contour id go to whatever lies there.
    let corners = |id: usize, outline: &[Point]| -> Vec<(Point, bool)> {
        let edits = config.edits.iter().filter_map(|e| match e {
            Edit::Corner { x, y, sharp, contour } if contour.is_none_or(|c| c == id) => {
                Some((Point::new(x * reduce, y * reduce), *sharp, contour.is_some()))
            }
            _ => None,
        });
        edits
            .filter(|(p, _, known)| *known || contour::dist_to_polyline(*p, outline).0 < 4.0 * unit)
            .map(|(p, sharp, _)| (p, sharp))
            .collect()
    };
    let unlinked = |id: usize, r: Relation| {
        config.edits.iter().any(|e| matches!(e, Edit::Unlink { contour, relation } if *contour == id && *relation == r))
    };
    let closed: Vec<usize> =
        (0..vg.edges.len()).filter(|&k| vg.edges[k].is_closed && !vg.edges[k].touches_border).collect();
    let pts: Vec<&[Point]> = closed.iter().map(|&k| &vg.edges[k].points[..]).collect();
    let switches: Vec<relations::Switches> = closed
        .iter()
        .map(|&k| relations::Switches {
            repeats: config.repeats && !unlinked(k, Relation::Repeat),
            symmetry: config.symmetry && !unlinked(k, Relation::Symmetry),
            primitives: config.preserve_primitives && !unlinked(k, Relation::Shape),
            corners: corners(k, &vg.edges[k].points),
        })
        .collect();
    let solved = relations::solve_closed(&pts, &opts, &switches);
    let mut slot = vec![usize::MAX; vg.edges.len()];
    closed.iter().enumerate().for_each(|(s, &k)| slot[k] = s);

    let own: Vec<contour::FitOptions> = relations::parallel(vg.edges.len(), |k| {
        let e = &vg.edges[k];
        let overrides = if e.is_closed || e.touches_border { Vec::new() } else { corners(k, &e.points) };
        contour::FitOptions { overrides, ..opts.clone() }
    });
    let open: Vec<Option<&[Point]>> =
        vg.edges.iter().map(|e| (!e.is_closed && !e.touches_border && e.points.len() > 1).then_some(&e.points[..])).collect();
    let fixed: Vec<Point> =
        vg.edges.iter().filter(|e| e.touches_border).flat_map(|e| [e.points.first(), e.points.last()]).flatten().copied().collect();
    let square = square::network(&open, &fixed, &own);

    let fits: Vec<(FittedEdge, Vec<contour::CornerMark>)> = relations::parallel(vg.edges.len(), |k| {
        let e = &vg.edges[k];
        let fit = if slot[k] != usize::MAX {
            solved[slot[k]].fit.clone()
        } else if e.touches_border {
            None
        } else {
            square[k].clone().or_else(|| contour::fit_open(&e.points, &own[k]))
        };
        match fit {
            Some(f) => (f.edge, f.corners),
            None => (fit_graph_edge(e, config, unit > 1.0, false), Vec::new()),
        }
    });

    let mut doc = VectorDocument::new(size.0, size.1);
    if !palette.has_transparency && !config.strip_background {
        doc.background = palette.background_idx.map(|b| palette.colors[b]);
    }
    let edges: Vec<FittedEdge> = fits.iter().map(|f| f.0.clone()).collect();
    doc.shapes = build_shapes(vg, &edges, palette, false, reduce, |region| {
        let e = isolated_loop(vg, region)?;
        solved.get(slot[e.id])?.primitive.clone()
    });
    doc.contours = fits
        .into_iter()
        .enumerate()
        .filter(|(k, f)| !f.0.segments.is_empty() && !vg.edges[*k].touches_border)
        .map(|(id, (edge, corners))| {
            let s = solved.get(slot[id]);
            ContourInfo {
                id,
                segments: edge_path(&edge, vg.edges[id].is_closed),
                fitted: s.is_some_and(|s| s.primitive.is_some())
                    || (vg.edges[id].is_closed && edge.segments.iter().all(|s| matches!(s, fit::FittedSegment::Line { .. }))),
                axes: s.map_or(Vec::new(), |s| s.axes.clone()),
                turn_symmetric: s.is_some_and(|s| s.turn_symmetric),
                group: s.and_then(|s| s.group),
                corners: marks(corners),
            }
        })
        .collect();
    draw_strokes(&mut doc, &o.lines, palette, &opts, vg.edges.len(), &corners);
    let outlines = relations::parallel(o.thin.len(), |k| o.thin[k].outline(&opts));
    for (k, (line, edge)) in o.thin.iter().zip(outlines).enumerate() {
        let Some(edge) = edge else { continue };
        let segments = edge_path(&edge, true);
        doc.contours.push(ContourInfo {
            id: vg.edges.len() + k,
            segments: segments.clone(),
            fitted: false,
            axes: Vec::new(),
            turn_symmetric: false,
            group: None,
            corners: Vec::new(),
        });
        doc.shapes.push(Shape {
            id: Some(format!("line_{k}")),
            primitive: Primitive::Path { segments },
            fill: Some(FillStyle::Solid(palette.colors[line.label as usize])),
            fill_rule: FillRule::NonZero,
            stroke: None,
        });
    }
    doc
}

/// Recolours or removes shapes the user edited.
fn apply_region_edits(doc: &mut VectorDocument, config: &EngineConfig) {
    for e in &config.edits {
        let Edit::Region { id, color } = e else { continue };
        let seam = format!("{id}_seam");
        // A shadow is removed or tinted as a whole, not layer by layer.
        let whole = id.starts_with("shadow_");
        let mine = |s: &Shape| s.id.as_deref() == Some(id) || s.id.as_deref() == Some(&seam) || whole && s.is_shadow();
        match color.as_deref().and_then(Rgba8::from_hex) {
            Some(c) => {
                if id == "background" {
                    doc.background = Some(c);
                }
                for s in doc.shapes.iter_mut().filter(|s| mine(s)) {
                    if s.fill.is_some() {
                        // A shadow stays as faint as it is.
                        let a = s.fill.as_ref().map_or(255, |f| f.color().a);
                        s.fill = Some(FillStyle::Solid(Rgba8 { a, ..c }));
                    }
                    if let Some(st) = &mut s.stroke {
                        st.color = c;
                        st.gradient = None;
                    }
                }
            }
            None => {
                if id == "background" {
                    doc.background = None;
                }
                doc.shapes.retain(|s| !mine(s));
            }
        }
    }
}

/// Reads a picture without its soft shadow, if it has one, and puts the shadow back under it.
pub fn on_clean_paper(
    image: &RasterImage,
    config: &EngineConfig,
    read: impl FnOnce(&RasterImage) -> Result<Prepared, EngineError>,
) -> Result<Prepared, EngineError> {
    let plain = matches!(config.profile.as_str(), "pixel" | "photo" | "bw");
    match if plain { None } else { shadow::lift(image) } {
        Some((clean, shadow)) => Ok(Prepared::OnShadow(Box::new(read(&clean)?), shadow)),
        None => read(image),
    }
}

impl VectorGraphEngine {
    pub fn vectorize_with_progress(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
        progress: Option<ProgressFn<'_>>,
    ) -> Result<VectorDocument, EngineError> {
        on_clean_paper(image, config, |image| match self.prepare_flat(image, config, progress) {
            Some(flat) => Ok(flat),
            None => self.prepare(image, config, progress),
        })
        .map(|p| p.draw(config))
    }

    /// Flat artwork path only; `None` when the image needs the general pipeline.
    pub fn prepare_flat(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
        progress: Option<ProgressFn<'_>>,
    ) -> Option<Prepared> {
        let image = &*glass::settle(image);
        if image.exact_palette_size(64).is_some() {
            return None;
        }
        prepare_flat(image, config, &|l, p| {
            if let Some(cb) = progress {
                cb(l, p)
            }
        })
    }

    pub fn prepare(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
        progress: Option<ProgressFn<'_>>,
    ) -> Result<Prepared, EngineError> {
        let image = &*glass::settle(image);
        let st = if config.profile == "pixel"
            || image.width == 0
            || image.height == 0
            || image.exact_palette_size(64).is_some()
        {
            style::Style::Generic
        } else {
            style::classify(image)
        };
        if st == style::Style::Generic {
            style::clear_monotone();
        }
        style::set(st);
        if image.width > 0 && image.height > 0 && should_supersample(image, config) {
            // Grain is judged (and removed) at source scale: interpolation would hide it from
            // the estimator. Clean inputs get their edges re-sharpened after upsampling.
            let denoised = smooth::denoise_for_vectorization(image);
            let base: &RasterImage = denoised.as_ref().unwrap_or(image);
            let mut up = smooth::upscale2x(base);
            {
                // Denoised (grainy) inputs are already free of grain, so the sharpening only
                // restores edge contrast lost to upsampling.
                // Cartoons: flat inks need no edge boost, and the overshoot would invent
                // tinted halo colours (grey parts turning lilac/green).
                if style::get() != style::Style::Cartoon {
                    up = smooth::unsharp(&up, 0.45);
                }
            }
            style::set_scale(2);
            let res = self.prepare_at_scale(&up, config, progress);
            style::set_scale(1);
            let mut res = res?;
            match &mut res {
                Prepared::Outlines(o) => o.reduce = 2.0,
                Prepared::Drawn(doc) => doc.scale(0.5),
                Prepared::OnShadow(..) => unreachable!("shadows are added to the finished analysis"),
            }
            return Ok(res);
        }
        self.prepare_at_scale(image, config, progress)
    }

    fn prepare_at_scale(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
        progress: Option<ProgressFn<'_>>,
    ) -> Result<Prepared, EngineError> {
        if image.width == 0 || image.height == 0 {
            return Err(EngineError::InvalidInput("empty image".into()));
        }
        let report = |label: &str, pct: u8| {
            if let Some(cb) = progress {
                cb(label, pct);
            }
        };

        let is_pixel_mode = config.profile == "pixel";
        let denoised = if is_pixel_mode || image.exact_palette_size(64).is_some() {
            None
        } else {
            smooth::denoise_for_vectorization(image)
        };
        let image: &RasterImage = denoised.as_ref().unwrap_or(image);
        report("Extracting palette & removing fringes", 60);
        // Only a restored picture is even enough to tell a gradient from uneven shading.
        let shaded = image;
        let opaque = image.rgba.iter().skip(3).step_by(4).all(|&a| a >= 250);
        let painted = if config.crisp && opaque && flat::may_shade(config) { gradient::flatten_apart(image, 45.0) } else { None };
        let image = painted.as_ref().map_or(image, |p| &p.image);
        let palette = extract_palette(image, config);
        report("Segmenting regions & anti-halo pass", 70);
        let mut palette = palette;
        // Thin lines are measured first and leave the picture: pixels cannot tell their ink.
        let drawn = !is_pixel_mode && !palette.exact && style::get() != style::Style::Photo;
        let (mut thin, without) = match drawn.then(|| lines::take_all_lines(image, &palette)) {
            Some((thin, clean, painted)) => (thin, Some((clean, painted))),
            None => (Vec::new(), None),
        };
        let image = without.as_ref().map_or(image, |t| &t.0);
        let mut label_map = segment_image(image, &palette, config);
        if let Some((_, painted)) = &without {
            label_map.line_runs.clear();
            segment::settle_remains(&mut label_map, &palette, image, painted);
        }
        if !is_pixel_mode && !palette.exact {
            // Ragged borders between neighbouring tones of one surface (shading bands on a
            // tooth, cloth, skin) read as noise; grainy inputs get a stronger pass.
            let iters = match style::get() {
                // Detailed drawings: grain and hatching split each surface into mottled tone
                // islands; a stronger majority pass gives clean posterised forms.
                style::Style::Anime => 5,
                style::Style::Photo => 4,
                _ if denoised.is_some() => 4,
                _ => 2,
            };
            segment::smooth_tone_boundaries(&mut label_map, &palette, iters);
        }
        if !is_pixel_mode && !palette.exact {
            segment::verify_slivers(image, &mut label_map, &palette);
            if config.max_colors.is_none() {
                segment::refine_region_colours(image, &mut label_map, &mut palette);
            }
            segment::refine_stroke_colours(image, &label_map, &mut palette);
        }
        if painted.is_some() {
            lines::true_inks(&mut thin, shaded);
        }
        lines::match_inks(&mut thin, &label_map.labels, label_map.width as usize, &mut palette);
        if let Some(p) = &painted {
            flat::correct_spots(&mut label_map, &palette, shaded, p);
            flat::give_back(&mut palette, &label_map, shaded, p, 1.0, config);
        }
        report("Building shared-edge Vector Graph", 78);
        let vg = build_vector_graph(image, &label_map, &palette, config);

        if !is_pixel_mode && !palette.exact {
            return Ok(Prepared::Outlines(Outlines {
                size: (image.width as f64, image.height as f64),
                unit: style::scale() as f64,
                blur: 0.7,
                reduce: 1.0,
                zoom: 1.0,
                lines: label_map.line_runs,
                thin,
                style: style::settings(),
                vg,
                palette,
            }));
        }

        // Fit each canonical shared edge ONCE .
        report("Corner sharpening & Bézier fairing", 86);
        let is_noisy = palette.interior_ratio < 0.68 && !is_pixel_mode;
        let mut fitted_edges: Vec<FittedEdge> = vg
            .edges
            .iter()
            .map(|e| fit_graph_edge(e, config, is_noisy, palette.exact))
            .collect();
        report("Optimizing sub-pixel edge coverage", 93);
        optimize_fitted_edges(image, &vg.edges, &mut fitted_edges, &palette, is_pixel_mode);

        let mut doc = VectorDocument::new(image.width as f64, image.height as f64);
        let fallback_bg = palette
            .background_idx
            .map(|idx| palette.colors[idx])
            .unwrap_or(Rgba8::rgb(255, 255, 255));

        if !palette.has_transparency && !config.strip_background {
            if let Some(bg_idx) = palette.background_idx {
                doc.background = Some(palette.colors[bg_idx]);
            }
        }

        let prim_tol = (config.tolerance as f64 * 0.85).clamp(0.4, 3.0);

        let refine = |region: &Region| -> Option<Primitive> {
            if !config.preserve_primitives {
                return None;
            }
            let e = isolated_loop(&vg, region)?;
            let fg_color = palette.colors[region.label as usize];
            let other = if e.left_label == region.label { e.right_label } else { e.left_label };
            let bg_ref = if other != TRANSPARENT_LABEL && other != OUTSIDE_LABEL && (other as usize) < palette.colors.len() {
                palette.colors[other as usize]
            } else if palette.has_transparency {
                Rgba8::rgb(255, 255, 255)
            } else {
                fallback_bg
            };
            // Tolerance relative to the shape: 1.3px is nothing on a 200px circle but
            // swallows a whole 8px letter, turning fine print into ovals.
            let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
            for p in &region.outer.points {
                x0 = x0.min(p.x);
                y0 = y0.min(p.y);
                x1 = x1.max(p.x);
                y1 = y1.max(p.y);
            }
            let min_side = (x1 - x0).min(y1 - y0);
            // Drawn art (cartoon/anime) uses true circles and ellipses for dots, pupils,
            // buttons: accept a slightly looser fit there.
            let rel = match style::get() {
                style::Style::Cartoon | style::Style::Anime => 0.08,
                _ => 0.05,
            };
            let local_tol = prim_tol.min((rel * min_side).max(0.2));
            let prim = fit_whole_primitive(&region.outer.points, local_tol, is_pixel_mode)?;
            Some(if is_pixel_mode { prim } else { refine_primitive(image, prim, fg_color, bg_ref) })
        };
        doc.shapes = build_shapes(&vg, &fitted_edges, &palette, is_pixel_mode, 1.0, refine);
        doc.contours = describe_edges(&fitted_edges, &vg);

        Ok(Prepared::Drawn(doc))
    }
}

impl VectorizerEngine for VectorGraphEngine {
    fn name(&self) -> &'static str {
        "vector_graph"
    }

    fn vectorize(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
    ) -> Result<VectorDocument, EngineError> {
        self.vectorize_with_progress(image, config, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Black curved hairs on a pale ground, each thinning out from 2 pixels to nothing, blurred, and
    /// a black square of the same ink.
    fn hairs(n: usize) -> RasterImage {
        let (w, h) = (300usize, 200usize);
        let k = 4;
        let mut fine = vec![0f32; w * k * h * k];
        for i in 0..n {
            for t in 0..4000 {
                let t = t as f64 / 4000.0;
                let (x, y) = (40.0 + 60.0 * i as f64 + 40.0 * t * t, 30.0 + 130.0 * t);
                let r = 1.0 * (1.0 - t);
                for v in ((y - r) * k as f64) as usize..=((y + r) * k as f64) as usize {
                    for u in ((x - r) * k as f64) as usize..=((x + r) * k as f64) as usize {
                        if ((u as f64 + 0.5) / k as f64 - x).hypot((v as f64 + 0.5) / k as f64 - y) <= r {
                            fine[v * w * k + u] = 1.0;
                        }
                    }
                }
            }
        }
        for v in 5 * k..25 * k {
            fine[v * w * k + 5 * k..v * w * k + 25 * k].fill(1.0);
        }
        let cover: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w * k, i / w * k);
                (0..k * k).map(|j| fine[(y + j / k) * w * k + x + j % k]).sum::<f32>() / (k * k) as f32
            })
            .collect();
        let at = |x: isize, y: isize| cover[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
        let mut rgba = Vec::new();
        for i in 0..(w * h) as isize {
            let (x, y) = (i % w as isize, i / w as isize);
            let mut c = 0.0;
            for (dy, a) in [(-1, 0.2), (0, 0.6), (1, 0.2)] {
                for (dx, b) in [(-1, 0.2), (0, 0.6), (1, 0.2)] {
                    c += a * b * at(x + dx, y + dy);
                }
            }
            let v = |g: f32| (g + c * (12.0 - g)).round() as u8;
            rgba.extend([v(244.0), v(238.0), v(240.0), 255]);
        }
        RasterImage { width: w as u32, height: h as u32, rgba }
    }

    /// Pixels of a hair are any grey between ground and ink. It must still come out as one line of
    /// one ink that ends in a point, and nothing may be left of it in the picture.
    #[test]
    fn a_thinning_hair_is_one_line_of_one_ink() {
        let img = hairs(4);
        style::set(style::Style::Cartoon);
        style::set_scale(1);
        let palette = extract_palette(&img, &EngineConfig::default());
        let (mut thin, clean, _) = lines::take_lines(&img, &palette, false);
        assert_eq!(thin.len(), 4);
        let darkest = clean.rgba.chunks_exact(4).skip(300 * 29).map(|p| p[0]).min().unwrap();
        assert!(darkest > 200, "left behind: {darkest}");
        let mut palette = palette;
        lines::match_inks(&mut thin, &[0; 300 * 200], 300, &mut palette);
        let opts = contour::FitOptions {
            px: 1.0,
            unit: 1.0,
            sigma: 0.1,
            blur: 0.6,
            mode: contour::CornerMode::Auto,
            sharpness: 0.5,
            radius: 1.0,
            overrides: Vec::new(),
            tol: 0.05,
            ease: 1.0,
        };
        for line in &thin {
            let ink = palette.colors[line.label as usize];
            assert!(ink.r < 60 && ink.g < 60 && ink.b < 60, "{ink:?}");
            let edge = line.outline(&opts).unwrap();
            assert!(edge.segments.len() <= 16, "{} segments", edge.segments.len());
            let p = contour::flatten(&edge, 8);
            let (top, low) = p.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.y), a.1.max(p.y)));
            assert!(top < 32.0 && low > 145.0, "{top} {low}");
            // Width across at a height, from the crossings of the outline.
            let wide = |y: f64| {
                let x: Vec<f64> = p
                    .windows(2)
                    .filter(|q| (q[0].y < y) != (q[1].y < y))
                    .map(|q| q[0].x + (y - q[0].y) / (q[1].y - q[0].y) * (q[1].x - q[0].x))
                    .collect();
                assert_eq!(x.len(), 2, "bulges at {y}");
                (x[0] - x[1]).abs()
            };
            assert!((1.2..2.4).contains(&wide(50.0)), "{}", wide(50.0));
            assert!((0.5..1.4).contains(&wide(100.0)), "{}", wide(100.0));
            assert!(wide(50.0) > wide(100.0) && wide(100.0) > wide(140.0));
        }
    }
    use crate::optimize::score_primitive_srgb;
    use ir::color::{oklab_to_srgb, srgb_linear_blend, srgb_to_oklab};
    use ir::Point;

    fn render_aa_circle(w: u32, h: u32, cx: f64, cy: f64, r: f64, fg: Rgba8, bg: Rgba8) -> RasterImage {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let mut inside = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                        if (x - cx).hypot(y - cy) <= r {
                            inside += 1;
                        }
                    }
                }
                let cov = inside as f32 / 16.0;
                let c = srgb_linear_blend(fg, bg, cov);
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        RasterImage::new_rgba(w, h, rgba).unwrap()
    }

    fn render_aa_rounded_rect(
        w: u32,
        h: u32,
        x0: f64,
        y0: f64,
        rw: f64,
        rh: f64,
        rad: f64,
        fg: Rgba8,
        bg: Rgba8,
    ) -> RasterImage {
        let cx = x0 + 0.5 * rw;
        let cy = y0 + 0.5 * rh;
        let hw = 0.5 * rw;
        let hh = 0.5 * rh;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let mut inside = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                        let qx = (x - cx).abs() - (hw - rad);
                        let qy = (y - cy).abs() - (hh - rad);
                        let sd = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - rad;
                        if sd <= 0.0 {
                            inside += 1;
                        }
                    }
                }
                let cov = inside as f32 / 16.0;
                let c = srgb_linear_blend(fg, bg, cov);
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        RasterImage::new_rgba(w, h, rgba).unwrap()
    }

    #[test]
    fn recovers_exact_circle_with_subpixel_precision() {
        let fg = Rgba8::rgb(235, 78, 66);
        let bg = Rgba8::rgb(255, 255, 255);
        let img = render_aa_circle(128, 128, 64.3, 63.7, 40.4, fg, bg);

        let eng = VectorGraphEngine;
        let doc = eng.vectorize(&img, &EngineConfig::default()).unwrap();
        let stats = doc.structural_stats();
        assert_eq!(stats.circle_count, 1, "expected 1 circle, got {:?}", doc.shapes);

        if let Primitive::Circle { cx, cy, r } = doc.shapes[0].primitive {
            assert!((cx - 64.3).abs() < 0.35, "cx={cx}");
            assert!((cy - 63.7).abs() < 0.35, "cy={cy}");
            assert!((r - 40.4).abs() < 0.35, "r={r}");
        } else {
            panic!("expected Circle primitive");
        }
    }

    #[test]
    fn recovers_rounded_rectangle_primitive() {
        let fg = Rgba8::rgb(67, 56, 202);
        let bg = Rgba8::rgb(246, 248, 252);
        let img = render_aa_rounded_rect(128, 128, 20.0, 28.0, 88.0, 72.0, 14.0, fg, bg);

        let eng = VectorGraphEngine;
        let doc = eng.vectorize(&img, &EngineConfig::default()).unwrap();
        let stats = doc.structural_stats();
        assert_eq!(
            stats.rounded_rect_count, 1,
            "expected rounded rect, got {:?}",
            doc.shapes
        );
    }

    #[test]
    fn recovers_crisp_triangle_polygon() {
        let w = 128u32;
        let h = 128u32;
        let fg = Rgba8::rgb(20, 42, 86);
        let bg = Rgba8::rgb(255, 255, 255);
        let tri = [
            Point::new(64.0, 20.0),
            Point::new(108.0, 104.0),
            Point::new(20.0, 104.0),
        ];
        let edge_fn = |a: Point, b: Point, px: f64, py: f64| -> f64 {
            (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x)
        };
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let x = px as f64 + 0.5;
                let y = py as f64 + 0.5;
                let inside = edge_fn(tri[0], tri[1], x, y) >= 0.0
                    && edge_fn(tri[1], tri[2], x, y) >= 0.0
                    && edge_fn(tri[2], tri[0], x, y) >= 0.0;
                let c = if inside { fg } else { bg };
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let doc = VectorGraphEngine
            .vectorize(&img, &EngineConfig::default())
            .unwrap();
        let stats = doc.structural_stats();
        assert_eq!(stats.polygon_count, 1, "got {:?}", doc.shapes);
        if let Primitive::Polygon { points } = &doc.shapes[0].primitive {
            assert!(points.len() <= 4, "expected clean polygon (<=4 vertices), got {points:?}");
        }
    }

    #[test]
    fn shared_edge_reversal_and_adjacent_seam_are_exact() {
        let edge = FittedEdge {
            start: Point::new(10.0, 10.0),
            segments: vec![
                fit::FittedSegment::Line {
                    to: Point::new(40.0, 10.0),
                },
                fit::FittedSegment::Cubic {
                    c1: Point::new(50.0, 20.0),
                    c2: Point::new(55.0, 35.0),
                    to: Point::new(40.0, 50.0),
                },
            ],
        };
        let round = edge.reversed().reversed();
        assert_eq!(edge, round);

        // Two adjacent half-rectangles sharing exact x = 32 seam
        let mut rgba = Vec::with_capacity(64 * 64 * 4);
        for py in 0..64 {
            for px in 0..64 {
                if (12..52).contains(&py) && (12..32).contains(&px) {
                    rgba.extend_from_slice(&[20, 42, 86, 255]);
                } else if (12..52).contains(&py) && (32..52).contains(&px) {
                    rgba.extend_from_slice(&[16, 185, 129, 255]);
                } else {
                    rgba.extend_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let img = RasterImage::new_rgba(64, 64, rgba).unwrap();
        let lm = segment_image(&img, &extract_palette(&img, &EngineConfig::default()), &EngineConfig::default());
        let pal = extract_palette(&img, &EngineConfig::default());
        let vg = build_vector_graph(&img, &lm, &pal, &EngineConfig::default());
        assert_eq!(vg.regions.len(), 2);
        // Verify both regions reference a shared canonical edge_id with opposite directions
        let e0: Vec<_> = vg.regions[0].outer.edges.iter().collect();
        let e1: Vec<_> = vg.regions[1].outer.edges.iter().collect();
        let shared = e0
            .iter()
            .any(|a| e1.iter().any(|b| a.edge_id == b.edge_id && a.forward != b.forward));
        assert!(shared, "adjacent regions must share a canonical edge in opposite directions");
    }

    #[test]
    fn srgb_coverage_beats_oklab_blended_assumption_on_srgb_rasterizer() {
        // Demonstrates empirically why sRGB linear blending matches standard rasterizers (`resvg`)
        // better than Oklab-blended coverage.
        let fg = Rgba8::rgb(20, 42, 86);
        let bg = Rgba8::rgb(255, 255, 255);
        let srgb_img = render_aa_circle(96, 96, 48.0, 48.0, 30.0, fg, bg);

        let fg_lab = srgb_to_oklab(fg);
        let bg_lab = srgb_to_oklab(bg);
        let mut oklab_rgba = Vec::with_capacity(96 * 96 * 4);
        for py in 0..96 {
            for px in 0..96 {
                let mut inside = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                        if (x - 48.0).hypot(y - 48.0) <= 30.0 {
                            inside += 1;
                        }
                    }
                }
                let cov = inside as f32 / 16.0;
                let mix_lab = ir::color::Oklab {
                    l: fg_lab.l * cov + bg_lab.l * (1.0 - cov),
                    a: fg_lab.a * cov + bg_lab.a * (1.0 - cov),
                    b: fg_lab.b * cov + bg_lab.b * (1.0 - cov),
                };
                let c = oklab_to_srgb(mix_lab);
                oklab_rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        let oklab_img = RasterImage::new_rgba(96, 96, oklab_rgba).unwrap();
        let true_prim = Primitive::Circle {
            cx: 48.0,
            cy: 48.0,
            r: 30.0,
        };
        let err_srgb = score_primitive_srgb(&srgb_img, &true_prim, fg, bg);
        let err_oklab = score_primitive_srgb(&oklab_img, &true_prim, fg, bg);
        assert!(
            err_srgb < err_oklab,
            "expected srgb coverage error ({err_srgb}) < oklab blend error ({err_oklab})"
        );
    }

    #[test]
    fn transparent_png_preserves_opaque_white_shapes() {
        let w = 64u32;
        let h = 64u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let d = ((px as f64 + 0.5) - 32.0).hypot((py as f64 + 0.5) - 32.0);
                if d <= 12.0 {
                    // Opaque white inner circle
                    rgba.extend_from_slice(&[255, 255, 255, 255]);
                } else if d <= 24.0 {
                    // Opaque red outer ring
                    rgba.extend_from_slice(&[220, 40, 40, 255]);
                } else {
                    // Transparent canvas
                    rgba.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let doc = VectorGraphEngine
            .vectorize(&img, &EngineConfig::default())
            .unwrap();
        assert!(doc.background.is_none(), "transparent PNG must not emit opaque background");
        let has_white = doc.shapes.iter().any(|s| {
            matches!(s.fill, Some(FillStyle::Solid(c)) if c.r >= 250 && c.g >= 250 && c.b >= 250)
        });
        assert!(has_white, "opaque white shape inside transparent PNG must be preserved");
    }

    #[test]
    fn recovers_rotated_ellipse_primitive() {
        let w = 128u32;
        let h = 128u32;
        let fg = Rgba8::rgb(67, 56, 202);
        let bg = Rgba8::rgb(246, 248, 252);
        let th = 35.0_f64.to_radians();
        let ct = th.cos();
        let st = th.sin();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let mut inside = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25 - 64.0;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25 - 64.0;
                        let u = x * ct + y * st;
                        let v = -x * st + y * ct;
                        if (u / 44.0).powi(2) + (v / 19.0).powi(2) <= 1.0 {
                            inside += 1;
                        }
                    }
                }
                let cov = inside as f32 / 16.0;
                let c = srgb_linear_blend(fg, bg, cov);
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let doc = VectorGraphEngine
            .vectorize(&img, &EngineConfig::default())
            .unwrap();
        let stats = doc.structural_stats();
        assert_eq!(stats.ellipse_count, 1, "got {:?}", doc.shapes);
    }

    #[test]
    fn concentric_circles_stack_as_native_primitives() {
        let w = 128u32;
        let h = 128u32;
        let bg = Rgba8::rgb(255, 255, 255);
        let navy = Rgba8::rgb(20, 42, 86);
        let coral = Rgba8::rgb(235, 78, 66);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let d = ((px as f64 + 0.5) - 64.0).hypot((py as f64 + 0.5) - 64.0);
                let c = if d <= 17.0 {
                    coral
                } else if d <= 33.0 {
                    bg
                } else if d <= 48.0 {
                    navy
                } else {
                    bg
                };
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let doc = VectorGraphEngine
            .vectorize(&img, &EngineConfig::default())
            .unwrap();
        let stats = doc.structural_stats();
        assert_eq!(stats.circle_count, 3, "expected 3 concentric circles, got {:?}", doc.shapes);
    }

    #[test]
    fn diagonal_aa_edge_fits_clean_straight_line_without_zigzag() {
        let w = 128u32;
        let h = 128u32;
        let fg = Rgba8::rgb(20, 42, 86);
        let bg = Rgba8::rgb(255, 255, 255);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let mut inside = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                        // 45-degree diamond centered at (64, 64) with L1 radius 36
                        if (x - 64.0).abs() + (y - 64.0).abs() <= 36.0 {
                            inside += 1;
                        }
                    }
                }
                let cov = inside as f32 / 16.0;
                let c = srgb_linear_blend(fg, bg, cov);
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let doc = VectorGraphEngine
            .vectorize(&img, &EngineConfig::default())
            .unwrap();
        let stats = doc.structural_stats();
        assert!(
            stats.node_count <= 8,
            "expected <= 8 nodes on 45-degree AA diamond, got {} ({:?})",
            stats.node_count,
            doc.shapes
        );
    }

    #[test]
    fn crisp_axis_aligned_square_keeps_sharp_corners() {
        let w = 128u32;
        let h = 128u32;
        let fg = Rgba8::rgb(20, 42, 86);
        let bg = Rgba8::rgb(255, 255, 255);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let c = if (32..96).contains(&px) && (32..96).contains(&py) {
                    fg
                } else {
                    bg
                };
                rgba.extend_from_slice(&[c.r, c.g, c.b, 255]);
            }
        }
        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let doc = VectorGraphEngine
            .vectorize(&img, &EngineConfig::default())
            .unwrap();
        let stats = doc.structural_stats();
        assert_eq!(stats.rect_count, 1, "expected 1 rect, got {:?}", doc.shapes);
        if let Primitive::Rect {
            x,
            y,
            width,
            height,
            rx,
            ry,
        } = doc.shapes[0].primitive
        {
            assert!((x - 32.0).abs() <= 0.1, "x={x}");
            assert!((y - 32.0).abs() <= 0.1, "y={y}");
            assert!((width - 64.0).abs() <= 0.1, "width={width}");
            assert!((height - 64.0).abs() <= 0.1, "height={height}");
            assert!(rx <= 1e-6 && ry <= 1e-6, "rx={rx}, ry={ry}");
        } else {
            panic!("expected Rect primitive");
        }
    }

    #[test]
    fn edge_coverage_optimization_preserves_shared_seams() {
        let w = 96u32;
        let h = 96u32;
        let fg = Rgba8::rgb(220, 60, 40);
        let bg = Rgba8::rgb(250, 250, 250);
        let img = render_aa_circle(w, h, 48.0, 48.0, 26.0, fg, bg);
        let mut cfg = EngineConfig::default();
        cfg.preserve_primitives = false;
        let palette = extract_palette(&img, &cfg);
        let lm = segment_image(&img, &palette, &cfg);
        let vg = build_vector_graph(&img, &lm, &palette, &cfg);
        let mut fitted: Vec<FittedEdge> = vg
            .edges
            .iter()
            .map(|e| fit_graph_edge(e, &cfg, false, false))
            .collect();
        let before = fitted.clone();
        optimize_fitted_edges(&img, &vg.edges, &mut fitted, &palette, false);

        for ((edge, fe), b) in vg.edges.iter().zip(fitted.iter()).zip(before.iter()) {
            if edge.is_closed {
                assert_eq!(fe.start, fe.end_point(), "closed edge must remain seamlessly closed");
            } else {
                assert_eq!(fe.start, b.start, "open edge start junction must stay locked");
                assert_eq!(fe.end_point(), b.end_point(), "open edge end junction must stay locked");
            }
            assert_eq!(fe.reversed().reversed(), *fe);
        }
    }

    #[test]
    fn anti_fringe_and_taubin_fairing_produces_smooth_red_black_white_mascot() {
        let w = 160u32;
        let h = 160u32;
        let red = Rgba8::rgb(218, 18, 28);
        let black = Rgba8::rgb(10, 10, 10);
        let white = Rgba8::rgb(255, 255, 255);

        let mut buf = vec![red; (w * h) as usize];
        // Supersampled curved crescent horn + white inner eye
        for py in 0..h {
            for px in 0..w {
                let mut black_cov = 0usize;
                let mut white_cov = 0usize;
                for sy in 0..4 {
                    let y = py as f64 + (sy as f64 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let x = px as f64 + (sx as f64 + 0.5) * 0.25;
                        // Curved horn/head outer body
                        let in_outer = (x - 76.0).hypot(y - 72.0) <= 52.0
                            && (x - 54.0).hypot(y - 42.0) >= 34.0;
                        let in_jaw = (x - 105.0).hypot(y - 102.0) <= 36.0;
                        // Tapered horn tip on left
                        let in_horn = x >= 22.0
                            && x <= 75.0
                            && y >= 32.0
                            && y <= 98.0
                            && ((x - 58.0) / 36.0).powi(2) + ((y - 68.0) / 30.0).powi(2) <= 1.0
                            && (x - 45.0).hypot(y - 46.0) >= 22.0;
                        // White curved eye inside black mask
                        let in_eye = (x - 102.0).hypot(y - 90.0) <= 20.0
                            && (x - 94.0).hypot(y - 78.0) >= 16.0;
                        if in_eye {
                            white_cov += 1;
                        } else if in_outer || in_jaw || in_horn {
                            black_cov += 1;
                        }
                    }
                }
                let idx = (py * w + px) as usize;
                let bc = black_cov as f32 / 16.0;
                let wc = white_cov as f32 / 16.0;
                let mut col = srgb_linear_blend(black, red, bc);
                col = srgb_linear_blend(white, col, wc);
                buf[idx] = col;
            }
        }

        // Apply mild 3x3 raster soften kernel simulating real-world AA/re-sampled PNG edges
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let mut r_acc = 0u32;
                let mut g_acc = 0u32;
                let mut b_acc = 0u32;
                let mut w_acc = 0u32;
                for dy in -1isize..=1 {
                    let ny = (py as isize + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -1isize..=1 {
                        let nx = (px as isize + dx).clamp(0, w as isize - 1) as usize;
                        let wt = match (dx.abs(), dy.abs()) {
                            (0, 0) => 4,
                            (1, 0) | (0, 1) => 2,
                            _ => 1,
                        };
                        let c = buf[ny * w as usize + nx];
                        r_acc += c.r as u32 * wt;
                        g_acc += c.g as u32 * wt;
                        b_acc += c.b as u32 * wt;
                        w_acc += wt;
                    }
                }
                rgba.push((r_acc / w_acc) as u8);
                rgba.push((g_acc / w_acc) as u8);
                rgba.push((b_acc / w_acc) as u8);
                rgba.push(255);
            }
        }

        let img = RasterImage::new_rgba(w, h, rgba).unwrap();
        let cfg = EngineConfig::default();
        let doc = VectorGraphEngine.vectorize(&img, &cfg).unwrap();
        let mut fills = std::collections::BTreeSet::new();
        if let Some(bg) = doc.background {
            fills.insert(bg.to_hex_rgb());
        }
        for s in &doc.shapes {
            if let Some(FillStyle::Solid(c)) = s.fill {
                fills.insert(c.to_hex_rgb());
            }
        }
        assert!(
            fills.len() <= 3,
            "expected at most 3 clean fills (no dark-red/gray fringe halos), got {}: {:?}",
            fills.len(),
            fills
        );
        let stats = doc.structural_stats();
        assert!(
            stats.node_count <= 160,
            "expected smooth sparse nodes <= 160 on curved mascot, got {}",
            stats.node_count
        );
    }

    /// Renders `color_at` with 4x4 samples per pixel; `None` is transparent.
    fn render_cutout(w: u32, h: u32, color_at: impl Fn(f64, f64) -> Option<Rgba8>) -> RasterImage {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for py in 0..h {
            for px in 0..w {
                let (mut sum, mut hit) = ([0.0f64; 3], 0.0f64);
                for k in 0..16 {
                    let (x, y) = (px as f64 + ((k % 4) as f64 + 0.5) / 4.0, py as f64 + ((k / 4) as f64 + 0.5) / 4.0);
                    if let Some(c) = color_at(x, y) {
                        hit += 1.0;
                        for (s, v) in sum.iter_mut().zip([c.r, c.g, c.b]) {
                            *s += v as f64;
                        }
                    }
                }
                let c = sum.map(|s| (s / hit.max(1.0)).round() as u8);
                rgba.extend_from_slice(&[c[0], c[1], c[2], (hit / 16.0 * 255.0f64).round() as u8]);
            }
        }
        RasterImage::new_rgba(w, h, rgba).unwrap()
    }

    fn fills(doc: &VectorDocument) -> Vec<String> {
        doc.shapes.iter().filter_map(|s| s.fill.as_ref().map(|f| f.color().to_hex_rgb())).collect()
    }

    /// Logos usually come as transparent PNGs. They get the same exact treatment as on paper: thin
    /// strokes survive, white parts stay and the holes stay open.
    #[test]
    fn transparent_logo_keeps_thin_strokes_white_parts_and_holes() {
        let (navy, white) = (Rgba8::rgb(20, 42, 86), Rgba8::rgb(255, 255, 255));
        let img = render_cutout(160, 120, |x, y| {
            let d = (x - 50.0).hypot(y - 60.0);
            if d < 14.0 {
                return None; // open centre
            }
            if d < 26.0 {
                return Some(white);
            }
            if d < 40.0 {
                return Some(navy);
            }
            // Fine print: bars 1.6 px wide with gaps of 3.4 px.
            let bar = (105.0..145.0).contains(&x) && (40.0..80.0).contains(&y) && (x - 105.0) % 5.0 < 1.6;
            bar.then_some(navy)
        });
        let doc = VectorGraphEngine
            .prepare_flat(&img, &EngineConfig::default(), None)
            .expect("a transparent logo is flat artwork")
            .draw(&EngineConfig::default());
        assert!(doc.background.is_none());
        // Nothing covers the open centre: a ray from it crosses every outline an even number of times.
        let crossings: usize = doc
            .shapes
            .iter()
            .filter(|s| s.fill.is_some())
            .filter_map(|s| match &s.primitive {
                Primitive::Path { segments } => Some(segments.iter().filter(|s| matches!(s, PathSegment::MoveTo { .. })).count()),
                Primitive::Circle { cx, cy, .. } if (cx - 50.0).hypot(cy - 60.0) < 5.0 => Some(1),
                _ => None,
            })
            .sum();
        assert!(crossings >= 4 && crossings % 2 == 0, "both rings need a hole: {crossings}");
        let mut colors = fills(&doc);
        assert_eq!(colors.iter().filter(|c| **c == "#ffffff").count(), 1, "{colors:?}");
        assert_eq!(colors.iter().filter(|c| **c != "#ffffff").count(), 9, "ring and eight bars: {colors:?}");
        colors.sort();
        colors.dedup();
        assert_eq!(colors.len(), 2, "no colour of the empty area may show up: {colors:?}");
    }

    /// Nearly solid everywhere: no pixel shows a pure ink, so nothing may be taken for empty.
    #[test]
    fn faintly_transparent_picture_is_not_lost() {
        let mut img = render_cutout(32, 32, |x, y| ((8.0..24.0).contains(&x) && (8.0..24.0).contains(&y)).then_some(Rgba8::rgb(255, 255, 255)));
        img.rgba.chunks_exact_mut(4).for_each(|p| p[3] = p[3].min(249));
        let config = EngineConfig::default();
        let flat = VectorGraphEngine.prepare_flat(&img, &config, None).map(|p| p.draw(&config));
        let doc = flat.unwrap_or_else(|| VectorGraphEngine.vectorize(&img, &config).unwrap());
        assert_eq!(fills(&doc), ["#ffffff"]);
    }

    /// Drawing must not leave its settings behind for the next picture on the same thread.
    #[test]
    fn drawing_restores_the_settings_of_the_thread() {
        let img = render_cutout(64, 64, |x, y| Some(if (x - 32.0).hypot(y - 32.0) < 20.0 { Rgba8::rgb(200, 30, 40) } else { Rgba8::rgb(255, 255, 255) }));
        let config = EngineConfig::default();
        let mut p = VectorGraphEngine.prepare(&img, &config, None).unwrap();
        style::set(style::Style::Cartoon);
        style::set_scale(2);
        if let Prepared::Outlines(o) = &mut p {
            o.style = style::settings();
        }
        style::set(style::Style::Generic);
        style::set_scale(1);
        p.draw(&config);
        assert_eq!((style::get(), style::raw_scale()), (style::Style::Generic, 1));
    }

    /// A card that fills the picture except for its cut corners is no background to leave out.
    #[test]
    fn large_shape_with_transparent_corners_is_drawn() {
        let red = Rgba8::rgb(184, 33, 38);
        for corner in [3.0, 22.0] {
            let img = render_cutout(120, 80, |x, y| {
                let inside = x + y > corner && (120.0 - x) + (80.0 - y) > corner;
                inside.then_some(if (x - 60.0).hypot(y - 40.0) < 15.0 { Rgba8::rgb(250, 250, 250) } else { red })
            });
            let doc = VectorGraphEngine.vectorize(&img, &EngineConfig::default()).unwrap();
            let flat = VectorGraphEngine
                .prepare_flat(&img, &EngineConfig::default(), None)
                .expect("flat artwork")
                .draw(&EngineConfig::default());
            for doc in [doc, flat] {
                assert!(doc.background.is_none());
                assert_eq!(fills(&doc).iter().filter(|c| **c == "#b82126").count(), 1, "corner {corner}: {:?}", fills(&doc));
            }
        }
    }

    /// Compression turns one black into patches of nearly the same black. That is still one ink on
    /// paper, while a real gradient stays one.
    #[test]
    fn patches_of_nearly_the_same_ink_are_one_ink_but_a_gradient_is_not() {
        let ripple = |x: u32, y: u32| ((x * 7 + y * 13) % 3) as u8;
        let paint = |f: &dyn Fn(f64, f64, u8) -> Rgba8| {
            let mut img = render_cutout(120, 120, |x, y| Some(f(x, y, 0)));
            for y in 0..120 {
                for x in 0..120 {
                    let c = f(x as f64 + 0.5, y as f64 + 0.5, ripple(x, y));
                    let i = ((y * 120 + x) * 4) as usize;
                    // Only even areas ripple; the smooth edges stay.
                    if (0..3).all(|k| img.rgba[i + k].abs_diff([c.r, c.g, c.b][k]) <= 2) {
                        img.rgba[i..i + 3].copy_from_slice(&[c.r, c.g, c.b]);
                    }
                }
            }
            img
        };
        let disc = paint(&|x, y, r| {
            if (x - 60.0).hypot(y - 60.0) > 40.0 {
                let v = 255 - r;
                return Rgba8::rgb(v, v, v);
            }
            let v = [2, 5, 9][((x / 8.0) as usize + (y / 8.0) as usize) % 3] + r;
            Rgba8::rgb(v, v, v)
        });
        let doc = VectorGraphEngine
            .prepare_flat(&disc, &EngineConfig::default(), None)
            .expect("one black disc on paper")
            .draw(&EngineConfig::default());
        assert_eq!(doc.shapes.len(), 1, "{:?}", fills(&doc));

        let sky = paint(&|_, y, r| Rgba8::rgb(40 + y as u8 + r, 90 + (y * 0.8) as u8 + r, 200 + r));
        let sky = VectorGraphEngine.prepare_flat(&sky, &EngineConfig::default(), None).expect("one gradient");
        let sky = sky.draw(&EngineConfig::default());
        assert_eq!((gradients(&sky).len(), sky.shapes.len(), sky.background), (1, 1, None));
    }

    /// Hairlines of two inks that cross each other stay whole and keep their own colours.
    #[test]
    fn crossing_hairlines_keep_their_inks() {
        let (navy, red, white) = (Rgba8::rgb(17, 24, 39), Rgba8::rgb(220, 38, 38), Rgba8::rgb(255, 255, 255));
        let img = render_cutout(160, 160, |x, y| {
            let on = |v: f64| v.abs() < 0.6;
            let r = (x - 80.0).hypot(y - 80.0);
            Some(if on(x - 80.0) && (12.0..148.0).contains(&y) || on((x - y) / 2f64.sqrt()) && (30.0..130.0).contains(&x) {
                red
            } else if [20.0, 34.0, 48.0, 62.0].iter().any(|c| on(r - c)) {
                navy
            } else {
                white
            })
        });
        let config = EngineConfig::default();
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat artwork").draw(&config);
        let near = |c: &str, want: Rgba8| {
            let c = Rgba8::from_hex(c).unwrap();
            c.r.abs_diff(want.r).max(c.g.abs_diff(want.g)).max(c.b.abs_diff(want.b)) < 24
        };
        let used = fills(&doc);
        assert!(used.iter().all(|c| [navy, red, white].iter().any(|w| near(c, *w))), "{used:?}");
        let reds: Vec<&Shape> = doc
            .shapes
            .iter()
            .filter(|s| matches!(&s.fill, Some(FillStyle::Solid(c)) if near(&c.to_hex_rgb(), red)))
            .collect();
        assert_eq!(reds.len(), 1, "one connected cross, no dashes: {used:?}");
    }

    fn gradients(doc: &VectorDocument) -> Vec<&ir::Gradient> {
        doc.shapes.iter().filter_map(|s| if let Some(FillStyle::Gradient(g)) = &s.fill { Some(g) } else { None }).collect()
    }

    /// A badge with a gradient comes back as one shape with that gradient, whether the paper is
    /// white or missing, and the sign on it stays plain.
    #[test]
    fn gradients_become_gradients() {
        let ramp = |a: Rgba8, b: Rgba8, t: f64| {
            let mix = |p: u8, q: u8| (p as f64 + (q as f64 - p as f64) * t.clamp(0.0, 1.0)).round() as u8;
            Rgba8::rgb(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b))
        };
        let (violet, orange, white) = (Rgba8::rgb(124, 58, 237), Rgba8::rgb(249, 115, 22), Rgba8::rgb(255, 255, 255));
        let config = EngineConfig::default();
        let close = |a: Rgba8, b: Rgba8| a.r.abs_diff(b.r).max(a.g.abs_diff(b.g)).max(a.b.abs_diff(b.b)) <= 6;
        for paper in [Some(white), None] {
            let img = render_cutout(140, 140, |x, y| {
                let sign = (x - 70.0).abs() < 18.0 - 0.6 * (y - 70.0).abs() && (y - 70.0).abs() < 26.0;
                let badge = (20.0..120.0).contains(&x) && (20.0..120.0).contains(&y);
                if sign { Some(white) } else if badge { Some(ramp(violet, orange, (x + y - 40.0) / 200.0)) } else { paper }
            });
            let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat but for the gradient").draw(&config);
            let g = gradients(&doc);
            assert_eq!((g.len(), doc.structural_stats().shape_count), (1, 2), "{:?}", fills(&doc));
            assert!(matches!(g[0].kind, ir::GradientKind::Linear { .. }));
            for (p, want) in [((20.0, 20.0), violet), ((70.0, 70.0), ramp(violet, orange, 0.5)), ((120.0, 120.0), orange)] {
                let got = g[0].color_at(g[0].position(Point::new(p.0, p.1)));
                assert!(close(got, want), "at {p:?}: {got:?} instead of {want:?}");
            }
        }

        let ball = render_cutout(140, 140, |x, y| {
            let inside = (x - 70.0).hypot(y - 70.0) < 50.0;
            Some(if inside { ramp(Rgba8::rgb(219, 234, 254), Rgba8::rgb(30, 58, 138), (x - 55.0).hypot(y - 50.0) / 80.0) } else { white })
        });
        let doc = VectorGraphEngine.prepare_flat(&ball, &config, None).expect("a ball").draw(&config);
        let g = gradients(&doc);
        assert_eq!(g.len(), 1);
        let ir::GradientKind::Radial { center, .. } = g[0].kind else { panic!("{:?}", g[0].kind) };
        assert!((center.x - 55.0).hypot(center.y - 50.0) < 2.0, "{center:?}");
    }

    fn blend(a: Rgba8, b: Rgba8, t: f64) -> Rgba8 {
        let mix = |p: u8, q: u8| (p as f64 + (q as f64 - p as f64) * t.clamp(0.0, 1.0)).round() as u8;
        Rgba8::rgb(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b))
    }

    /// Rings that are squashed and turned are measured as what they are.
    #[test]
    fn squashed_rings_become_an_elliptical_gradient() {
        let (sin, cos) = 30f64.to_radians().sin_cos();
        let img = render_cutout(160, 160, |x, y| {
            let (u, v) = (x - 85.0, y - 75.0);
            let t = (u * cos + v * sin).hypot((v * cos - u * sin) / 0.5) / 120.0;
            let inside = (x - 80.0).hypot(y - 80.0) < 62.0;
            Some(if inside { blend(Rgba8::rgb(255, 230, 120), Rgba8::rgb(150, 20, 60), t) } else { Rgba8::rgb(255, 255, 255) })
        });
        let config = EngineConfig::default();
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("a ball").draw(&config);
        let g = gradients(&doc);
        assert_eq!((g.len(), doc.shapes.len()), (1, 1), "{:?}", fills(&doc));
        let ir::GradientKind::Radial { center, ratio, angle, .. } = g[0].kind else { panic!("{:?}", g[0].kind) };
        assert!((center.x - 85.0).hypot(center.y - 75.0) < 1.5 && (ratio - 0.5).abs() < 0.03, "{:?}", g[0].kind);
        assert!((angle - 30.0).rem_euclid(180.0).min((30.0 - angle).rem_euclid(180.0)) < 2.0, "{angle}");
    }

    /// Thirteen levels from pixel to pixel is no edge as long as it goes on evenly.
    #[test]
    fn a_steep_gradient_in_a_tiny_picture_is_one_gradient() {
        let ramp = render_cutout(24, 24, |x, _| Some(blend(Rgba8::rgb(0, 0, 0), Rgba8::rgb(255, 0, 0), x / 24.0)));
        assert_eq!(gradient::flatten(&ramp).expect("a gradient").fields.len(), 1);
    }

    /// Compression ripples along the border of a panel. Faint bars far from it are no ripples.
    #[test]
    fn faint_marks_on_a_rippled_gradient_stay() {
        let panel = |x: f64, y: f64| (20.0..180.0).contains(&x) && (20.0..120.0).contains(&y);
        let bar = |x: f64, y: f64| (60.0..140.0).contains(&x) && (55.0..85.0).contains(&y) && (x - 60.0) % 25.0 < 3.0;
        let mut img = render_cutout(200, 140, |x, y| {
            let ground = blend(Rgba8::rgb(20, 30, 60), Rgba8::rgb(120, 150, 210), (x - 20.0) / 160.0);
            Some(if bar(x, y) { Rgba8::rgb(ground.r + 12, ground.g + 12, ground.b + 12) } else if panel(x, y) { ground } else { Rgba8::rgb(255, 255, 255) })
        });
        let mut state = 5u32;
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            let (x, y) = ((i % 200) as f64, (i / 200) as f64);
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if panel(x, y) && !((27.0..173.0).contains(&x) && (27.0..113.0).contains(&y)) {
                let d = (state >> 24) as i32 % 9 - 4;
                p[..3].iter_mut().for_each(|v| *v = (*v as i32 + d).clamp(0, 255) as u8);
            }
        }
        let config = EngineConfig::default();
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("a panel with bars").draw(&config);
        assert_eq!(doc.structural_stats().shape_count, 5, "{:?}", fills(&doc));
    }

    /// A small noisy panel with a gradient, lost in a large empty page, is still a gradient.
    #[test]
    fn a_small_gradient_on_a_large_page_is_kept() {
        let panel = |x: f64, y: f64| (100.0..170.0).contains(&x) && (100.0..124.0).contains(&y);
        let mut img = render_cutout(512, 256, |x, y| {
            Some(if panel(x, y) { blend(Rgba8::rgb(30, 90, 190), Rgba8::rgb(90, 150, 250), (x - 100.0) / 70.0) } else { Rgba8::rgb(255, 255, 255) })
        });
        let mut state = 11u32;
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if panel((i % 512) as f64, (i / 512) as f64) {
                let d = (state >> 24) as i32 % 9 - 4;
                p[..3].iter_mut().for_each(|v| *v = (*v as i32 + d).clamp(0, 255) as u8);
            }
        }
        let config = EngineConfig::default();
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("one panel").draw(&config);
        assert_eq!((gradients(&doc).len(), doc.structural_stats().shape_count), (1, 1), "{:?}", fills(&doc));
    }

    /// Two gradients that touch, and run into each other without an edge at one end, stay two.
    #[test]
    fn touching_gradients_are_told_apart() {
        let (blue, navy, sky) = (Rgba8::rgb(40, 130, 255), Rgba8::rgb(0, 60, 190), Rgba8::rgb(150, 220, 255));
        let img = render_cutout(200, 200, |x, y| {
            let inside = (20.0..180.0).contains(&x) && (20.0..180.0).contains(&y);
            let shade = if y < 100.0 { blend(blue, sky, (x - 20.0) / 160.0) } else { blend(blue, navy, (x - 20.0) / 160.0) };
            Some(if inside { shade } else { Rgba8::rgb(255, 255, 255) })
        });
        let config = EngineConfig::default();
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("two gradients").draw(&config);
        assert_eq!((gradients(&doc).len(), doc.structural_stats().shape_count), (2, 2), "{:?}", fills(&doc));
        // The seam between them is backed by a stroke in the gradient of the lower one.
        let seam = doc.shapes.iter().find(|s| s.is_seam_underlay()).and_then(|s| s.stroke.clone()).expect("a seam");
        assert!((seam.width - 0.9).abs() < 1e-9 && seam.gradient.as_ref() == Some(gradients(&doc)[0]), "{seam:?}");
        for (p, want) in [((160.0, 60.0), blend(blue, sky, 0.875)), ((160.0, 140.0), blend(blue, navy, 0.875))] {
            let at = Point::new(p.0, p.1);
            let near = |g: &&ir::Gradient| {
                let c = g.color_at(g.position(at));
                c.r.abs_diff(want.r).max(c.g.abs_diff(want.g)).max(c.b.abs_diff(want.b)) <= 6
            };
            assert!(gradients(&doc).iter().any(near), "nothing like {want:?} at {p:?}");
        }
    }

    /// Resizing leaves black text a unit or two off here and there. That is still one black.
    #[test]
    fn nearly_black_is_black() {
        let config = EngineConfig::default();
        let mut img = render_cutout(120, 60, |x, y| {
            let bar = (10.0..110.0).contains(&x) && (10.0..50.0).contains(&y) && (x + 0.2 * y - 10.0) % 20.0 < 9.0;
            Some(if bar { Rgba8::rgb(0, 0, 0) } else { Rgba8::rgb(255, 255, 255) })
        });
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            // Bands of ten rows.
            if p[0] == 0 && i / 1200 % 2 == 0 {
                p[..3].copy_from_slice(&[1, 1, 1]);
            }
        }
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat artwork").draw(&config);
        assert!(!doc.shapes.is_empty() && fills(&doc).iter().all(|c| c == "#000000"), "{:?}", fills(&doc));
    }

    /// Compression noise is cut off at 255 and at 0, which pulls averages inwards.
    #[test]
    fn noisy_paper_and_ink_are_pure() {
        let config = EngineConfig::default();
        let mut img = render_cutout(160, 160, |x, y| {
            Some(if (x - 80.0).hypot(y - 80.0) < 45.0 { Rgba8::rgb(230, 0, 0) } else { Rgba8::rgb(255, 255, 255) })
        });
        let mut state = 7u32;
        for v in img.rgba.iter_mut().enumerate().filter(|v| v.0 % 4 != 3).map(|v| v.1) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (*v as i32 + (state >> 24) as i32 % 13 - 6).clamp(0, 255) as u8;
        }
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat artwork").draw(&config);
        assert_eq!(doc.background, Some(Rgba8::rgb(255, 255, 255)));
        let c = Rgba8::from_hex(&fills(&doc)[0]).unwrap();
        assert!(c.r.abs_diff(230) <= 2 && (c.g, c.b) == (0, 0), "{c:?}");
    }

    /// A small line of text with a gradient across all of it: no letter is large enough to
    /// measure it alone, and dots have hardly any inside at all.
    #[test]
    fn small_letters_share_one_gradient() {
        let config = EngineConfig::default();
        let img = render_cutout(150, 44, |x, y| {
            let k = ((x - 6.0) / 14.0).floor();
            let letter = (0.0..10.0).contains(&k) && (x - 6.0) % 14.0 < 5.3;
            let dot = (x - 6.0) % 14.0 < 5.3 && k % 3.0 == 0.0 && (6.0..11.0).contains(&y);
            let t = ((y - 4.0) / 36.0).clamp(0.0, 1.0);
            ((letter && (13.0..40.0).contains(&y)) || (letter && dot))
                .then(|| Rgba8::rgb((150.0 + 10.0 * t) as u8, (50.0 + 80.0 * t) as u8, 250))
        });
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat but for the gradient").draw(&config);
        let g = gradients(&doc);
        assert_eq!((g.len(), doc.structural_stats().shape_count), (14, 14), "{:?}", fills(&doc));
        assert!(g.iter().all(|x| *x == g[0]));
    }

    /// A panel that fades out towards the top looks like a gradient to white, and becomes one.
    #[test]
    fn fading_surfaces_become_gradients() {
        let config = EngineConfig::default();
        let mut img = render_cutout(120, 120, |x, y| {
            ((20.0..100.0).contains(&x) && (10.0..110.0).contains(&y)).then_some(Rgba8::rgb(90, 0, 200))
        });
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            let t = ((i / 120) as f32 - 10.0) / 100.0;
            p[3] = (p[3] as f32 * (0.1 + 0.8 * t).clamp(0.0, 1.0)).round() as u8;
        }
        let doc = VectorGraphEngine.vectorize(&img, &config).unwrap();
        let g = gradients(&doc);
        assert_eq!((g.len(), doc.structural_stats().shape_count), (1, 1), "{:?}", fills(&doc));
        let middle = g[0].color_at(g[0].position(Point::new(60.0, 60.0)));
        assert!(middle.r.abs_diff(172) < 6 && middle.g.abs_diff(127) < 6 && middle.b.abs_diff(227) < 6, "{middle:?}");
    }

    /// Tinted glass gets the colour it has on white paper, not its full colour, and no rim.
    #[test]
    fn see_through_surfaces_keep_their_look() {
        let config = EngineConfig::default();
        let mut img = render_cutout(140, 100, |x, y| {
            let glass = (x - 45.0).hypot(y - 50.0) < 30.0;
            let solid = (90.0..125.0).contains(&x) && (30.0..70.0).contains(&y);
            if glass { Some(Rgba8::rgb(200, 0, 0)) } else { solid.then_some(Rgba8::rgb(0, 0, 160)) }
        });
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            if i % 140 < 80 {
                p[3] = (p[3] as f32 * 0.4).round() as u8;
            }
        }
        let flat = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat artwork").draw(&config);
        let any = VectorGraphEngine.prepare(&img, &config, None).unwrap().draw(&config);
        for doc in [flat, any] {
            assert!(doc.background.is_none());
            let mut used = fills(&doc);
            used.sort();
            let near = |c: &str, want: [u8; 3]| {
                let c = Rgba8::from_hex(c).unwrap();
                c.r.abs_diff(want[0]).max(c.g.abs_diff(want[1])).max(c.b.abs_diff(want[2])) <= 4
            };
            assert!(used.len() == 2 && near(&used[0], [0, 0, 160]) && near(&used[1], [233, 153, 153]), "{used:?}");
        }
    }

    /// A grey outline between a dark sign and white paper has just the colour a blurred edge
    /// between them would have. Ripple in a compressed picture may not make it one.
    #[test]
    fn rippled_grey_outline_is_kept() {
        let config = EngineConfig::default();
        let mut img = render_cutout(160, 160, |x, y| {
            let r = (x - 80.0).abs().max((y - 80.0).abs()).max(((x - 80.0).abs() + (y - 80.0).abs()) * 0.75);
            Some(if r < 60.0 { Rgba8::rgb(60, 58, 72) } else if r < 64.5 { Rgba8::rgb(204, 204, 204) } else { Rgba8::rgb(255, 255, 255) })
        });
        for (i, p) in img.rgba.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % 160, i / 160);
            let ripple = if (190..220).contains(&p[0]) { [7, 0, -7, 0][(x + y) % 4] } else { [1, -1, 2, 0][(x * 3 + y) % 4] };
            (0..3).for_each(|c| p[c] = (p[c] as i32 + ripple).clamp(0, 255) as u8);
        }
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat artwork").draw(&config);
        let grey = |c: &String| Rgba8::from_hex(c).is_some_and(|c| c.r.abs_diff(204) < 8 && c.b.abs_diff(204) < 8);
        assert!(fills(&doc).iter().any(grey), "{:?}", fills(&doc));
    }

    /// What is painted over a gradient must keep clear of everything else in the picture: thin
    /// strokes without a calm inside, and small spots in one of the gradient's own colours.
    #[test]
    fn small_things_next_to_a_gradient_stay_what_they_are() {
        let white = Rgba8::rgb(255, 255, 255);
        let ramp = |t: f64| {
            let t = t.clamp(0.0, 1.0);
            Rgba8::rgb((20.0 + 200.0 * t) as u8, (150.0 - 60.0 * t) as u8, (60.0 + 120.0 * t) as u8)
        };
        let config = EngineConfig::default();
        let img = render_cutout(200, 200, |x, y| {
            let line = (x - 80.0).abs() < 0.9 && (y - 80.0).abs() < 40.0 || (y - 80.0).abs() < 0.9 && (x - 80.0).abs() < 40.0;
            let badge = (20.0..140.0).contains(&x) && (20.0..140.0).contains(&y);
            // Two spots outside in the colours the gradient has in its middle and at a quarter.
            let spot = |cx: f64| (x - cx).hypot(y - 170.0) < 4.0;
            Some(if spot(60.0) { ramp(0.5) } else if spot(110.0) { ramp(0.25) } else if badge && !line { ramp((x - 20.0) / 120.0) } else { white })
        });
        let doc = VectorGraphEngine.prepare_flat(&img, &config, None).expect("flat but for the gradient").draw(&config);
        assert_eq!(gradients(&doc).len(), 1, "{:?}", fills(&doc));
        let near = |c: &str, want: Rgba8| {
            let c = Rgba8::from_hex(c).unwrap();
            c.r.abs_diff(want.r).max(c.g.abs_diff(want.g)).max(c.b.abs_diff(want.b)) <= 12
        };
        let plain: Vec<String> =
            doc.shapes.iter().filter_map(|s| if let Some(FillStyle::Solid(c)) = &s.fill { Some(c.to_hex_rgb()) } else { None }).collect();
        for want in [ramp(0.5), ramp(0.25)] {
            assert_eq!(plain.iter().filter(|c| near(c, want)).count(), 1, "one plain spot {want:?}: {plain:?}");
        }
        assert!(plain.iter().all(|c| [white, ramp(0.5), ramp(0.25)].iter().any(|w| near(c, *w))), "no other ink: {plain:?}");
    }

    /// Neither soft steps between plain colours nor picture-like shading may turn into a gradient.
    #[test]
    fn steps_and_shading_are_no_gradients() {
        let ripple = |x: f64, y: f64| (((x as u32) * 7 + (y as u32) * 13) % 4) as u8;
        let steps = render_cutout(120, 120, |x, y| {
            let v = if x < 60.0 { 236 } else { 250 } + ripple(x, y);
            Some(Rgba8::rgb(v, v, v))
        });
        assert!(gradient::flatten(&steps).is_none());
        let shaded = render_cutout(120, 120, |x, y| {
            let v = 128.0 + 60.0 * (x / 11.0).sin() * (y / 13.0).cos() + 20.0 * (x / 40.0).cos();
            Some(Rgba8::rgb(v as u8, (v * 0.8) as u8, 90))
        });
        assert!(gradient::flatten(&shaded).is_none());
    }

    /// High-chroma diagonal edges with 4:2:0-style chroma smear (Cb/Cr blurred 2x wider than Y)
    /// must not invent fake brown/maroon halo bands, attract unrelated slate-grey droplets, or
    /// emit backwards-tangent ballooning cubics.
    #[test]
    fn chroma_smeared_red_blue_edge_produces_clean_seams_and_no_hallucinated_halos() {
        let (w, h) = (180usize, 180usize);
        let red = [220.0f32, 20.0, 20.0];
        let blue = [29.0f32, 64.0, 109.0];
        let grey = [71.0f32, 92.0, 120.0];

        let mut base = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let d_diag = (x as f32 - y as f32) / 2.0f32.sqrt();
                let c = if d_diag.abs() <= 10.0 {
                    red
                } else if x >= 120 && y <= 60 {
                    grey
                } else {
                    blue
                };
                base[y * w + x] = c;
            }
        }

        // Convert to YCbCr, blur Y narrowly (r=1) and Cb/Cr widely (r=3) to emulate JPEG 4:2:0.
        let to_ycc = |c: [f32; 3]| {
            let y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
            [y, c[2] - y, c[0] - y]
        };
        let ycc: Vec<[f32; 3]> = base.iter().copied().map(to_ycc).collect();
        let box_blur = |ch: usize, r: isize| -> Vec<f32> {
            let mut out = vec![0.0f32; w * h];
            for y in 0..h as isize {
                for x in 0..w as isize {
                    let (mut sum, mut cnt) = (0.0f32, 0.0f32);
                    for dy in -r..=r {
                        let yy = (y + dy).clamp(0, h as isize - 1) as usize;
                        for dx in -r..=r {
                            let xx = (x + dx).clamp(0, w as isize - 1) as usize;
                            sum += ycc[yy * w + xx][ch];
                            cnt += 1.0;
                        }
                    }
                    out[y as usize * w + x as usize] = sum / cnt;
                }
            }
            out
        };
        let yb = box_blur(0, 1);
        let cbb = box_blur(1, 3);
        let crb = box_blur(2, 3);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for i in 0..w * h {
            let (yy, cb, cr) = (yb[i], cbb[i], crb[i]);
            let r = (yy + cr).round().clamp(0.0, 255.0) as u8;
            let g = (yy - 0.50937 * cr - 0.19421 * cb).round().clamp(0.0, 255.0) as u8;
            let b = (yy + cb).round().clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }

        let img = RasterImage::new_rgba(w as u32, h as u32, rgba).unwrap();
        let cfg = EngineConfig::default();
        let doc = VectorGraphEngine.prepare(&img, &cfg, None).unwrap().draw(&cfg);

        // No fake brown/maroon/orange halo shapes (red-dominant dark midtones outside true red/blue/grey).
        for s in &doc.shapes {
            if s.is_seam_underlay() {
                continue;
            }
            if let Some(FillStyle::Solid(c)) = s.fill {
                let d_red = (c.r as i32 - 220).abs() + (c.g as i32 - 20).abs() + (c.b as i32 - 20).abs();
                let d_blue = (c.r as i32 - 29).abs() + (c.g as i32 - 64).abs() + (c.b as i32 - 109).abs();
                let d_grey = (c.r as i32 - 71).abs() + (c.g as i32 - 92).abs() + (c.b as i32 - 120).abs();
                assert!(
                    d_red < 85 || d_blue < 55 || d_grey < 55,
                    "unexpected chroma-smear halo fill {c:?}"
                );
            }
        }
        assert!(
            doc.shapes.iter().filter(|s| !s.is_seam_underlay()).count() <= 8,
            "expected clean minimal shapes on 3-color chroma-smeared image, got {}",
            doc.shapes.iter().filter(|s| !s.is_seam_underlay()).count()
        );

        // Zero backwards-tangent cubics.
        for s in &doc.shapes {
            if s.is_seam_underlay() {
                continue;
            }
            if let Primitive::Path { segments } = &s.primitive {
                let mut cur = Point::new(0.0, 0.0);
                let mut start = cur;
                for seg in segments {
                    match *seg {
                        PathSegment::MoveTo { to } => {
                            cur = to;
                            start = to;
                        }
                        PathSegment::LineTo { to } => cur = to,
                        PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                            let (dx, dy) = (to.x - cur.x, to.y - cur.y);
                            let d1 = (ctrl1.x - cur.x) * dx + (ctrl1.y - cur.y) * dy;
                            let d2 = (to.x - ctrl2.x) * dx + (to.y - ctrl2.y) * dy;
                            assert!(
                                d1 >= -1e-4 && d2 >= -1e-4,
                                "backwards-tangent cubic: p0={cur:?} c1={ctrl1:?} c2={ctrl2:?} p3={to:?}"
                            );
                            cur = to;
                        }
                        PathSegment::Close => cur = start,
                        _ => {}
                    }
                }
            }
        }
    }
}
