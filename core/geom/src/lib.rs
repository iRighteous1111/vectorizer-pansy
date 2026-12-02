pub mod fit;
pub mod graph;
pub mod optimize;
pub mod palette;
pub mod primitives;
pub mod segment;

use fit::{fit_graph_edge, FittedEdge};
use graph::{build_vector_graph, RegionLoop, OUTSIDE_LABEL};
use ir::{
    EngineConfig, EngineError, FillRule, FillStyle, PathSegment, Primitive, RasterImage, Rgba8,
    Shape, StructureHints, VectorDocument, VectorizerEngine,
};
use optimize::{optimize_fitted_edges, refine_primitive};
use palette::extract_palette;
use primitives::fit_whole_primitive;
use segment::{segment_image, TRANSPARENT_LABEL};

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

impl VectorGraphEngine {
    pub fn vectorize_with_hints(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
        hints: Option<&StructureHints>,
    ) -> Result<VectorDocument, EngineError> {
        if image.width == 0 || image.height == 0 {
            return Err(EngineError::InvalidInput("empty image".into()));
        }

        let is_pixel_mode = config.profile == "pixel";
        let palette = extract_palette(image, config);
        let label_map = segment_image(image, &palette, config);
        let vg = build_vector_graph(image, &label_map, &palette, config);

        // Fit each canonical shared edge ONCE (optionally guided by Faz 4 StructureHints).
        let is_noisy = palette.interior_ratio < 0.68 && !is_pixel_mode;
        let mut fitted_edges: Vec<FittedEdge> = vg
            .edges
            .iter()
            .map(|e| fit_graph_edge(e, config, is_noisy, hints))
            .collect();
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

        for (r_idx, region) in vg.regions.iter().enumerate() {
            let fg_color = palette.colors[region.label as usize];

            // Any single closed non-border loop with no cut holes (whether bordered by
            // background, transparency, or an enclosing parent shape) can use whole-contour
            // native primitive fitting + local sRGB coverage refinement.
            let is_isolated_loop = region.holes.is_empty()
                && region.outer.edges.len() == 1
                && {
                    let e = &vg.edges[region.outer.edges[0].edge_id];
                    e.is_closed && !e.touches_border
                };

            if config.preserve_primitives && is_isolated_loop {
                let e = &vg.edges[region.outer.edges[0].edge_id];
                let other = if e.left_label == region.label {
                    e.right_label
                } else {
                    e.left_label
                };
                let bg_ref = if other != TRANSPARENT_LABEL
                    && other != OUTSIDE_LABEL
                    && (other as usize) < palette.colors.len()
                {
                    palette.colors[other as usize]
                } else if palette.has_transparency {
                    Rgba8::rgb(255, 255, 255)
                } else {
                    fallback_bg
                };

                if let Some(prim) =
                    fit_whole_primitive(&region.outer.points, prim_tol, is_pixel_mode)
                {
                    let refined = if is_pixel_mode {
                        prim
                    } else {
                        refine_primitive(image, prim, fg_color, bg_ref)
                    };
                    doc.shapes.push(Shape {
                        id: Some(format!("vg_{r_idx}")),
                        primitive: refined,
                        fill: Some(FillStyle::Solid(fg_color)),
                        fill_rule: FillRule::NonZero,
                        stroke: None,
                    });
                    continue;
                }
            }

            // General case (shared edges with neighbors or shapes with holes):
            // assemble strictly from canonical FittedEdge + reversed() for zero-gap seams.
            let mut segments = Vec::new();
            assemble_loop_segments(&region.outer, &fitted_edges, &mut segments);
            for hole in &region.holes {
                assemble_loop_segments(hole, &fitted_edges, &mut segments);
            }

            if !segments.is_empty() {
                doc.shapes.push(Shape {
                    id: Some(format!("vg_{r_idx}")),
                    primitive: Primitive::Path { segments },
                    fill: Some(FillStyle::Solid(fg_color)),
                    fill_rule: if region.holes.is_empty() {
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

impl VectorizerEngine for VectorGraphEngine {
    fn name(&self) -> &'static str {
        "vector_graph"
    }

    fn vectorize(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
    ) -> Result<VectorDocument, EngineError> {
        self.vectorize_with_hints(image, config, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            .map(|e| fit_graph_edge(e, &cfg, false, None))
            .collect();
        let before = fitted.clone();
        optimize_fitted_edges(&img, &vg.edges, &mut fitted, &palette, false);

        for (fe, b) in fitted.iter().zip(before.iter()) {
            assert_eq!(fe.start, b.start);
            assert_eq!(fe.end_point(), b.end_point());
            assert_eq!(fe.reversed().reversed(), *fe);
        }
    }
}
