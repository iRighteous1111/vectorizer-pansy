use crate::config::BenchConfig;
use crate::raster::{degrade_downscale_jpeg, render_svg_to_rgba, save_png, upscale_nearest};
use anyhow::Result;
use ir::{FillRule, FillStyle, PathSegment, Point, Primitive, Rgba8, Shape, StrokeStyle, VectorDocument};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use svg_export::export_svg;

pub const GENERATOR_ID: &str = "bench_golden_v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticCase {
    pub id: String,
    pub category: String,
    pub raster_file: String,
    pub svg_file: String,
    pub ir_file: String,
    pub width: u32,
    pub height: u32,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticManifest {
    pub generator_id: String,
    pub seed: u64,
    pub cases: Vec<SyntheticCase>,
}

/// Simple deterministic SplitMix64 PRNG strictly scoped to the benchmark golden generator.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

fn fill_shape(id: &str, primitive: Primitive, color: Rgba8) -> Shape {
    Shape {
        id: Some(id.to_string()),
        primitive,
        fill: Some(FillStyle::Solid(color)),
        fill_rule: FillRule::NonZero,
        stroke: None,
    }
}

fn star_points(cx: f64, cy: f64, outer_r: f64, inner_r: f64, tips: usize, rot_deg: f64) -> Vec<Point> {
    let mut pts = Vec::with_capacity(tips * 2);
    let rot = rot_deg.to_radians();
    for i in 0..(tips * 2) {
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        let angle = rot - PI / 2.0 + (i as f64) * PI / (tips as f64);
        pts.push(Point::new(cx + r * angle.cos(), cy + r * angle.sin()));
    }
    pts
}

fn regular_polygon_points(cx: f64, cy: f64, r: f64, sides: usize, rot_deg: f64) -> Vec<Point> {
    let mut pts = Vec::with_capacity(sides);
    let rot = rot_deg.to_radians();
    for i in 0..sides {
        let angle = rot - PI / 2.0 + (i as f64) * 2.0 * PI / (sides as f64);
        pts.push(Point::new(cx + r * angle.cos(), cy + r * angle.sin()));
    }
    pts
}

fn doc_base(w: f64, h: f64, bg: Rgba8) -> VectorDocument {
    let mut doc = VectorDocument::new(w, h);
    doc.background = Some(bg);
    doc
}

fn build_golden_documents(seed: u64) -> Vec<(&'static str, &'static str, &'static str, VectorDocument, Option<(u32, u8)>)> {
    let mut rng = SplitMix64(seed);
    let white = Rgba8::rgb(255, 255, 255);
    let off_white = Rgba8::rgb(246, 248, 252);
    let navy = Rgba8::rgb(20, 42, 86);
    let coral = Rgba8::rgb(235, 78, 66);
    let teal = Rgba8::rgb(22, 163, 148);
    let amber = Rgba8::rgb(245, 166, 35);
    let indigo = Rgba8::rgb(67, 56, 202);
    let slate = Rgba8::rgb(51, 65, 85);
    let emerald = Rgba8::rgb(16, 185, 129);

    let mut out: Vec<(&'static str, &'static str, &'static str, VectorDocument, Option<(u32, u8)>)> = Vec::new();

    // 1. circle (4 cases)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("c1", Primitive::Circle { cx: 128.0, cy: 128.0, r: 82.0 }, coral));
        out.push(("circle_01_single", "circle", "Single anti-aliased solid circle", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape("c1", Primitive::Circle { cx: 102.0, cy: 124.0, r: 62.0 }, indigo));
        d.shapes.push(fill_shape("c2", Primitive::Circle { cx: 158.0, cy: 132.0, r: 54.0 }, teal));
        out.push(("circle_02_overlapping", "circle", "Two overlapping circles", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("outer", Primitive::Circle { cx: 128.0, cy: 128.0, r: 96.0 }, navy));
        d.shapes.push(fill_shape("mid", Primitive::Circle { cx: 128.0, cy: 128.0, r: 66.0 }, white));
        d.shapes.push(fill_shape("inner", Primitive::Circle { cx: 128.0, cy: 128.0, r: 34.0 }, coral));
        out.push(("circle_03_concentric", "circle", "Concentric target circles", d, None));

        let r_jit = rng.range_f64(18.0, 24.0);
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("small", Primitive::Circle { cx: 128.5, cy: 127.5, r: r_jit }, slate));
        out.push(("circle_04_small_aa", "circle", "Small sub-pixel centered circle", d, None));
    }

    // 2. ellipse (3 cases)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "e1",
            Primitive::Ellipse { cx: 128.0, cy: 128.0, rx: 94.0, ry: 48.0, rotation_deg: 0.0 },
            teal,
        ));
        out.push(("ellipse_01_horizontal", "ellipse", "Horizontal solid ellipse", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape(
            "e1",
            Primitive::Ellipse { cx: 128.0, cy: 128.0, rx: 88.0, ry: 38.0, rotation_deg: 35.0 },
            indigo,
        ));
        out.push(("ellipse_02_rotated35", "ellipse", "35-degree rotated ellipse", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        for (idx, deg) in [0.0, 60.0, 120.0].into_iter().enumerate() {
            d.shapes.push(Shape {
                id: Some(format!("ring_{idx}")),
                primitive: Primitive::Ellipse { cx: 128.0, cy: 128.0, rx: 86.0, ry: 30.0, rotation_deg: deg },
                fill: None,
                fill_rule: FillRule::NonZero,
                stroke: Some(StrokeStyle { color: navy, width: 8.0, gradient: None }),
            });
        }
        d.shapes.push(fill_shape("core", Primitive::Circle { cx: 128.0, cy: 128.0, r: 16.0 }, coral));
        out.push(("ellipse_03_atom", "ellipse", "3-ellipse atom emblem + center circle", d, None));
    }

    // 3. rect_rounded (4 cases)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "sq",
            Primitive::Rect { x: 48.0, y: 48.0, width: 160.0, height: 160.0, rx: 0.0, ry: 0.0 },
            navy,
        ));
        out.push(("rect_01_square", "rect_rounded", "Crisp solid square", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape(
            "rr",
            Primitive::Rect { x: 36.0, y: 56.0, width: 184.0, height: 144.0, rx: 28.0, ry: 28.0 },
            indigo,
        ));
        out.push(("rect_02_rounded", "rect_rounded", "Rounded rectangle card", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "outer",
            Primitive::Rect { x: 28.0, y: 28.0, width: 200.0, height: 200.0, rx: 36.0, ry: 36.0 },
            slate,
        ));
        d.shapes.push(fill_shape(
            "inner",
            Primitive::Rect { x: 56.0, y: 56.0, width: 144.0, height: 144.0, rx: 20.0, ry: 20.0 },
            white,
        ));
        d.shapes.push(fill_shape(
            "pill",
            Primitive::Rect { x: 80.0, y: 108.0, width: 96.0, height: 40.0, rx: 20.0, ry: 20.0 },
            emerald,
        ));
        out.push(("rect_03_nested_cards", "rect_rounded", "Nested rounded UI cards + pill", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "b1",
            Primitive::Rect { x: 32.0, y: 40.0, width: 92.0, height: 176.0, rx: 14.0, ry: 14.0 },
            coral,
        ));
        d.shapes.push(fill_shape(
            "b2",
            Primitive::Rect { x: 132.0, y: 40.0, width: 92.0, height: 176.0, rx: 14.0, ry: 14.0 },
            amber,
        ));
        out.push(("rect_04_dual_badges", "rect_rounded", "Dual multi-color rounded badges", d, None));
    }

    // 4. polygon_star (4 cases)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "tri",
            Primitive::Polygon { points: regular_polygon_points(128.0, 138.0, 88.0, 3, 0.0) },
            coral,
        ));
        out.push(("poly_01_triangle", "polygon_star", "Equilateral triangle", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape(
            "hex",
            Primitive::Polygon { points: regular_polygon_points(128.0, 128.0, 86.0, 6, 30.0) },
            teal,
        ));
        out.push(("poly_02_hexagon", "polygon_star", "Flat-top regular hexagon", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "star",
            Primitive::Polygon { points: star_points(128.0, 132.0, 92.0, 38.0, 5, 0.0) },
            amber,
        ));
        out.push(("poly_03_star5", "polygon_star", "5-point star polygon", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        // Two touching polygons sharing a vertical edge at x = 128
        d.shapes.push(fill_shape(
            "left_half",
            Primitive::Polygon {
                points: vec![
                    Point::new(128.0, 36.0),
                    Point::new(44.0, 92.0),
                    Point::new(44.0, 164.0),
                    Point::new(128.0, 220.0),
                ],
            },
            navy,
        ));
        d.shapes.push(fill_shape(
            "right_half",
            Primitive::Polygon {
                points: vec![
                    Point::new(128.0, 36.0),
                    Point::new(212.0, 92.0),
                    Point::new(212.0, 164.0),
                    Point::new(128.0, 220.0),
                ],
            },
            emerald,
        ));
        out.push(("poly_04_shared_edge_hex", "polygon_star", "Two adjacent polygons sharing exact seam", d, None));
    }

    // 5. composite_logo (6 cases)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "shield",
            Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo { to: Point::new(128.0, 26.0) },
                    PathSegment::LineTo { to: Point::new(206.0, 56.0) },
                    PathSegment::LineTo { to: Point::new(196.0, 146.0) },
                    PathSegment::CubicTo {
                        ctrl1: Point::new(186.0, 192.0),
                        ctrl2: Point::new(152.0, 218.0),
                        to: Point::new(128.0, 232.0),
                    },
                    PathSegment::CubicTo {
                        ctrl1: Point::new(104.0, 218.0),
                        ctrl2: Point::new(70.0, 192.0),
                        to: Point::new(60.0, 146.0),
                    },
                    PathSegment::LineTo { to: Point::new(50.0, 56.0) },
                    PathSegment::Close,
                ],
            },
            navy,
        ));
        d.shapes.push(fill_shape("emblem", Primitive::Circle { cx: 128.0, cy: 122.0, r: 36.0 }, amber));
        out.push(("logo_01_shield_circle", "composite_logo", "Shield path + centered circle", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape("ring_outer", Primitive::Circle { cx: 128.0, cy: 128.0, r: 88.0 }, indigo));
        d.shapes.push(fill_shape("ring_cutout", Primitive::Circle { cx: 128.0, cy: 128.0, r: 52.0 }, off_white));
        d.shapes.push(fill_shape(
            "bar",
            Primitive::Rect { x: 118.0, y: 116.0, width: 100.0, height: 24.0, rx: 12.0, ry: 12.0 },
            coral,
        ));
        out.push(("logo_02_ring_cutout", "composite_logo", "Ring cutout + rounded bar", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "frame",
            Primitive::Rect { x: 28.0, y: 28.0, width: 200.0, height: 200.0, rx: 32.0, ry: 32.0 },
            navy,
        ));
        d.shapes.push(fill_shape("sun", Primitive::Circle { cx: 174.0, cy: 84.0, r: 22.0 }, amber));
        d.shapes.push(fill_shape(
            "m1",
            Primitive::Polygon {
                points: vec![Point::new(48.0, 196.0), Point::new(112.0, 96.0), Point::new(172.0, 196.0)],
            },
            teal,
        ));
        d.shapes.push(fill_shape(
            "m2",
            Primitive::Polygon {
                points: vec![Point::new(124.0, 196.0), Point::new(168.0, 128.0), Point::new(212.0, 196.0)],
            },
            emerald,
        ));
        out.push(("logo_03_mountain_sun", "composite_logo", "Rounded frame + sun + mountain peaks", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("c", Primitive::Circle { cx: 128.0, cy: 128.0, r: 80.0 }, coral));
        d.shapes.push(fill_shape(
            "h_bar",
            Primitive::Rect { x: 32.0, y: 116.0, width: 192.0, height: 24.0, rx: 6.0, ry: 6.0 },
            white,
        ));
        d.shapes.push(fill_shape(
            "v_bar",
            Primitive::Rect { x: 116.0, y: 32.0, width: 24.0, height: 192.0, rx: 6.0, ry: 6.0 },
            white,
        ));
        out.push(("logo_04_target_cross", "composite_logo", "Circle + clean cross cutout", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape(
            "wave",
            Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo { to: Point::new(40.0, 180.0) },
                    PathSegment::CubicTo {
                        ctrl1: Point::new(60.0, 50.0),
                        ctrl2: Point::new(196.0, 206.0),
                        to: Point::new(216.0, 76.0),
                    },
                    PathSegment::LineTo { to: Point::new(216.0, 126.0) },
                    PathSegment::CubicTo {
                        ctrl1: Point::new(186.0, 240.0),
                        ctrl2: Point::new(70.0, 96.0),
                        to: Point::new(40.0, 210.0),
                    },
                    PathSegment::Close,
                ],
            },
            indigo,
        ));
        d.shapes.push(fill_shape("dot1", Primitive::Circle { cx: 64.0, cy: 64.0, r: 18.0 }, coral));
        d.shapes.push(fill_shape("dot2", Primitive::Circle { cx: 192.0, cy: 192.0, r: 18.0 }, teal));
        out.push(("logo_05_swave_bez", "composite_logo", "Smooth cubic Bezier ribbon + dots", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("q1", Primitive::Rect { x: 40.0, y: 40.0, width: 84.0, height: 84.0, rx: 12.0, ry: 12.0 }, coral));
        d.shapes.push(fill_shape("q2", Primitive::Circle { cx: 174.0, cy: 82.0, r: 42.0 }, amber));
        d.shapes.push(fill_shape("q3", Primitive::Circle { cx: 82.0, cy: 174.0, r: 42.0 }, teal));
        d.shapes.push(fill_shape("q4", Primitive::Rect { x: 132.0, y: 132.0, width: 84.0, height: 84.0, rx: 12.0, ry: 12.0 }, indigo));
        out.push(("logo_06_quadrant", "composite_logo", "4-quadrant geometric emblem", d, None));
    }

    // 6. typography_geom (3 cases — geometric vector letterforms)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "letter_a_outer",
            Primitive::Polygon {
                points: vec![
                    Point::new(128.0, 36.0),
                    Point::new(204.0, 216.0),
                    Point::new(168.0, 216.0),
                    Point::new(150.0, 172.0),
                    Point::new(106.0, 172.0),
                    Point::new(88.0, 216.0),
                    Point::new(52.0, 216.0),
                ],
            },
            navy,
        ));
        d.shapes.push(fill_shape(
            "letter_a_hole",
            Primitive::Polygon {
                points: vec![
                    Point::new(128.0, 84.0),
                    Point::new(144.0, 140.0),
                    Point::new(112.0, 140.0),
                ],
            },
            white,
        ));
        out.push(("type_01_letter_a", "typography_geom", "Sharp geometric letter A", d, None));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape(
            "letter_v",
            Primitive::Polygon {
                points: vec![
                    Point::new(48.0, 44.0),
                    Point::new(88.0, 44.0),
                    Point::new(128.0, 166.0),
                    Point::new(168.0, 44.0),
                    Point::new(208.0, 44.0),
                    Point::new(146.0, 212.0),
                    Point::new(110.0, 212.0),
                ],
            },
            indigo,
        ));
        out.push(("type_02_letter_v", "typography_geom", "Sharp geometric letter V", d, None));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "mark_a",
            Primitive::Polygon {
                points: vec![
                    Point::new(88.0, 48.0),
                    Point::new(148.0, 208.0),
                    Point::new(116.0, 208.0),
                    Point::new(88.0, 124.0),
                    Point::new(60.0, 208.0),
                    Point::new(28.0, 208.0),
                ],
            },
            slate,
        ));
        d.shapes.push(fill_shape(
            "mark_i_stem",
            Primitive::Rect { x: 172.0, y: 96.0, width: 32.0, height: 112.0, rx: 6.0, ry: 6.0 },
            coral,
        ));
        d.shapes.push(fill_shape("mark_i_dot", Primitive::Circle { cx: 188.0, cy: 64.0, r: 18.0 }, coral));
        out.push(("type_03_wordmark_ai", "typography_geom", "Geometric AI wordmark", d, None));
    }

    // 7. degraded_jpeg (4 cases — downscaled + JPEG compressed inputs)
    {
        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("c", Primitive::Circle { cx: 128.0, cy: 128.0, r: 80.0 }, coral));
        out.push(("jpeg_01_circle_q40", "degraded_jpeg", "2x downscaled + JPEG q=40 circle", d, Some((2, 40))));

        let mut d = doc_base(256.0, 256.0, off_white);
        d.shapes.push(fill_shape(
            "card",
            Primitive::Rect { x: 40.0, y: 56.0, width: 176.0, height: 144.0, rx: 24.0, ry: 24.0 },
            indigo,
        ));
        d.shapes.push(fill_shape("badge", Primitive::Circle { cx: 180.0, cy: 84.0, r: 22.0 }, amber));
        out.push(("jpeg_02_card_q25", "degraded_jpeg", "2x downscaled + JPEG q=25 rounded card", d, Some((2, 25))));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape(
            "star",
            Primitive::Polygon { points: star_points(128.0, 132.0, 90.0, 36.0, 5, 10.0) },
            teal,
        ));
        out.push(("jpeg_03_star_q40", "degraded_jpeg", "2x downscaled + JPEG q=40 star", d, Some((2, 40))));

        let mut d = doc_base(256.0, 256.0, white);
        d.shapes.push(fill_shape("bg", Primitive::Rect { x: 32.0, y: 32.0, width: 192.0, height: 192.0, rx: 32.0, ry: 32.0 }, navy));
        d.shapes.push(fill_shape("c1", Primitive::Circle { cx: 100.0, cy: 128.0, r: 44.0 }, emerald));
        d.shapes.push(fill_shape("c2", Primitive::Circle { cx: 156.0, cy: 128.0, r: 44.0 }, coral));
        out.push(("jpeg_04_logo_q25", "degraded_jpeg", "2x downscaled + JPEG q=25 composite logo", d, Some((2, 25))));
    }

    // 8. pixel_art (4 cases — exact 16x16 grid scaled 16x to 256x256)
    {
        let grid_cell = 16.0;
        let make_pixel_doc = |grid: &[&str], bg: Rgba8, palette: &[(char, Rgba8)]| -> VectorDocument {
            let mut d = doc_base(256.0, 256.0, bg);
            for (y, row) in grid.iter().enumerate() {
                for (x, ch) in row.chars().enumerate() {
                    if let Some((_, col)) = palette.iter().find(|(k, _)| *k == ch) {
                        d.shapes.push(fill_shape(
                            &format!("px_{x}_{y}"),
                            Primitive::Rect {
                                x: x as f64 * grid_cell,
                                y: y as f64 * grid_cell,
                                width: grid_cell,
                                height: grid_cell,
                                rx: 0.0,
                                ry: 0.0,
                            },
                            *col,
                        ));
                    }
                }
            }
            d
        };

        let heart = [
            "................",
            "................",
            "..RRRR....RRRR..",
            ".RRRRRR..RRRRRR.",
            ".RRWRRRR.RRRRRR.",
            ".RRWRRRRRRRRRRR.",
            ".RRRRRRRRRRRRRR.",
            "..RRRRRRRRRRRR..",
            "...RRRRRRRRRR...",
            "....RRRRRRRR....",
            ".....RRRRRR.....",
            "......RRRR......",
            ".......RR.......",
            "................",
            "................",
            "................",
        ];
        out.push((
            "pixel_01_heart",
            "pixel_art",
            "16x16 pixel heart upscaled 16x nearest",
            make_pixel_doc(&heart, white, &[('R', coral), ('W', white)]),
            None,
        ));

        let invader = [
            "................",
            "....G......G....",
            ".....G....G.....",
            "....GGGGGGGG....",
            "...GG.GGGG.GG...",
            "..GGGGGGGGGGGG..",
            "..G.GGGGGGGG.G..",
            "..G.G......G.G..",
            ".....GG..GG.....",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
        ];
        out.push((
            "pixel_02_invader",
            "pixel_art",
            "16x16 retro sprite",
            make_pixel_doc(&invader, navy, &[('G', emerald)]),
            None,
        ));

        let gem = [
            "................",
            ".....TTTTTT.....",
            "....TTTTTTTT....",
            "...TTWWTTTTTT...",
            "..TTWTTTTTTTTT..",
            "..TTTTTTTTTTTT..",
            "...TTTTTTTTTT...",
            "....TTTTTTTT....",
            ".....TTTTTT.....",
            "......TTTT......",
            ".......TT.......",
            "................",
            "................",
            "................",
            "................",
            "................",
        ];
        out.push((
            "pixel_03_gem",
            "pixel_art",
            "16x16 pixel gem",
            make_pixel_doc(&gem, off_white, &[('T', teal), ('W', white)]),
            None,
        ));

        let crown = [
            "................",
            "................",
            "..A....AA....A..",
            "..AA..AAAA..AA..",
            "..AAAAAAAAAAAA..",
            "..AA.AAAAAA.AA..",
            "..AAAAAAAAAAAA..",
            "..AAAAAAAAAAAA..",
            "..IIIIIIIIIIII..",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
            "................",
        ];
        out.push((
            "pixel_04_crown",
            "pixel_art",
            "16x16 pixel crown",
            make_pixel_doc(&crown, white, &[('A', amber), ('I', indigo)]),
            None,
        ));
    }

    out
}

pub fn generate_synthetic_set(cfg: &BenchConfig) -> Result<SyntheticManifest> {
    let dir = &cfg.synthetic_dir;
    fs::create_dir_all(dir)?;

    let docs = build_golden_documents(cfg.synthetic_seed);
    let mut cases = Vec::with_capacity(docs.len());

    for (id, category, notes, doc, degrade) in docs {
        let svg_name = format!("{id}.svg");
        let ir_name = format!("{id}.ir.json");
        let svg_str = export_svg(&doc);

        fs::write(dir.join(&svg_name), &svg_str)?;
        fs::write(dir.join(&ir_name), serde_json::to_string_pretty(&doc)?)?;

        let raster_name = if let Some((downscale, quality)) = degrade {
            let clean = render_svg_to_rgba(&svg_str, doc.width as u32, doc.height as u32, cfg.matte_rgb)?;
            let jpg_name = format!("{id}.jpg");
            let _degraded = degrade_downscale_jpeg(&clean, downscale, &dir.join(&jpg_name), quality)?;
            jpg_name
        } else if category == "pixel_art" {
            // Render at 16x16 and nearest-upscale 16x to guarantee crisp integer pixel squares.
            let tiny = render_svg_to_rgba(&svg_str, 16, 16, cfg.matte_rgb)?;
            let big = upscale_nearest(&tiny, 16)?;
            let png_name = format!("{id}.png");
            save_png(&big, &dir.join(&png_name))?;
            png_name
        } else {
            let rendered = render_svg_to_rgba(&svg_str, doc.width as u32, doc.height as u32, cfg.matte_rgb)?;
            let png_name = format!("{id}.png");
            save_png(&rendered, &dir.join(&png_name))?;
            png_name
        };

        cases.push(SyntheticCase {
            id: id.to_string(),
            category: category.to_string(),
            raster_file: raster_name,
            svg_file: svg_name,
            ir_file: ir_name,
            width: doc.width as u32,
            height: doc.height as u32,
            notes: notes.to_string(),
        });
    }

    let manifest = SyntheticManifest {
        generator_id: GENERATOR_ID.to_string(),
        seed: cfg.synthetic_seed,
        cases,
    };
    let manifest_path = Path::new(dir).join("manifest.json");
    fs::write(manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}
