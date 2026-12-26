pub mod dxf;
pub mod eps;
pub mod pdf;

pub use dxf::{export_dxf, export_dxf_cut};
pub use eps::export_eps;
pub use pdf::export_pdf;

use ir::{FillRule, FillStyle, Gradient, GradientKind, PathSegment, Primitive, Rgba8, Shape, StrokeStyle, VectorDocument};
use std::fmt::Write;

fn fmt_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-4 {
        let rounded = v.round();
        if rounded == 0.0 {
            return "0".to_string();
        }
        return format!("{rounded:.0}");
    }
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// A share from 0 to 1, finer than coordinates need to be.
pub(crate) fn fmt_share(v: f64) -> String {
    let s = format!("{:.5}", v.clamp(0.0, 1.0));
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn escape_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn write_paint_attrs(
    out: &mut String,
    fill: Option<&FillStyle>,
    fill_rule: FillRule,
    stroke: Option<&StrokeStyle>,
    seam: bool,
    gradients: &[&Gradient],
) {
    match fill {
        Some(FillStyle::Gradient(g)) => {
            let k = gradients.iter().position(|x| *x == g).unwrap_or(0);
            let _ = write!(out, " fill=\"url(#gradient_{k})\"");
            if fill_rule == FillRule::EvenOdd {
                out.push_str(" fill-rule=\"evenodd\"");
            }
        }
        Some(FillStyle::Solid(c)) => {
            let _ = write!(out, " fill=\"{}\"", c.to_hex_rgb());
            if c.a < 255 {
                let _ = write!(out, " fill-opacity=\"{}\"", fmt_num(c.a as f64 / 255.0));
            }
            if fill_rule == FillRule::EvenOdd {
                out.push_str(" fill-rule=\"evenodd\"");
            }
        }
        None => {
            out.push_str(" fill=\"none\"");
        }
    }

    if let Some(st) = stroke {
        let known = st.gradient.as_ref().and_then(|g| gradients.iter().position(|x| *x == g));
        let stroke_paint = known.map_or_else(|| st.color.to_hex_rgb(), |k| format!("url(#gradient_{k})"));
        let _ = write!(
            out,
            " stroke=\"{}\" stroke-width=\"{}\"",
            stroke_paint,
            fmt_num(st.width)
        );
        if st.color.a < 255 {
            let _ = write!(
                out,
                " stroke-opacity=\"{}\"",
                fmt_num(st.color.a as f64 / 255.0)
            );
        }
        // A round end would stick out where a seam meets the outer edge.
        out.push_str(if seam { " stroke-linejoin=\"round\"" } else { " stroke-linecap=\"round\" stroke-linejoin=\"round\"" });
    }
}

/// The `d` attribute of a path.
pub fn path_data(segments: &[PathSegment]) -> String {
    let mut d = String::new();
    for (i, seg) in segments.iter().enumerate() {
        if i > 0 {
            d.push(' ');
        }
        match seg {
            PathSegment::MoveTo { to } => {
                let _ = write!(d, "M {} {}", fmt_num(to.x), fmt_num(to.y));
            }
            PathSegment::LineTo { to } => {
                let _ = write!(d, "L {} {}", fmt_num(to.x), fmt_num(to.y));
            }
            PathSegment::QuadTo { ctrl, to } => {
                let _ = write!(
                    d,
                    "Q {} {} {} {}",
                    fmt_num(ctrl.x),
                    fmt_num(ctrl.y),
                    fmt_num(to.x),
                    fmt_num(to.y)
                );
            }
            PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                let _ = write!(
                    d,
                    "C {} {} {} {} {} {}",
                    fmt_num(ctrl1.x),
                    fmt_num(ctrl1.y),
                    fmt_num(ctrl2.x),
                    fmt_num(ctrl2.y),
                    fmt_num(to.x),
                    fmt_num(to.y)
                );
            }
            PathSegment::ArcTo {
                rx,
                ry,
                x_axis_rotation_deg,
                large_arc,
                sweep,
                to,
            } => {
                let _ = write!(
                    d,
                    "A {} {} {} {} {} {} {}",
                    fmt_num(*rx),
                    fmt_num(*ry),
                    fmt_num(*x_axis_rotation_deg),
                    if *large_arc { 1 } else { 0 },
                    if *sweep { 1 } else { 0 },
                    fmt_num(to.x),
                    fmt_num(to.y)
                );
            }
            PathSegment::Close => d.push('Z'),
        }
    }
    d
}

/// The different gradients of a drawing. Shapes painted alike share one.
pub(crate) fn gradients_of(doc: &VectorDocument) -> Vec<&Gradient> {
    let mut all: Vec<&Gradient> = Vec::new();
    for shape in &doc.shapes {
        let fill = if let Some(FillStyle::Gradient(g)) = &shape.fill { Some(g) } else { None };
        let stroke = shape.stroke.as_ref().and_then(|s| s.gradient.as_ref());
        for g in fill.into_iter().chain(stroke) {
            if !all.contains(&g) {
                all.push(g);
            }
        }
    }
    all
}

/// Whether some outline is drawn with this gradient.
pub(crate) fn strokes_with(doc: &VectorDocument, g: &Gradient) -> bool {
    doc.shapes.iter().any(|s| s.stroke.as_ref().is_some_and(|st| st.gradient.as_ref() == Some(g)))
}

fn write_gradient(out: &mut String, k: usize, g: &Gradient) {
    let (tag, place) = match g.kind {
        GradientKind::Linear { from, to } => (
            "linearGradient",
            format!("x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"", fmt_num(from.x), fmt_num(from.y), fmt_num(to.x), fmt_num(to.y)),
        ),
        GradientKind::Radial { center, radius, ratio, .. } if ratio == 1.0 => {
            ("radialGradient", format!("cx=\"{}\" cy=\"{}\" r=\"{}\"", fmt_num(center.x), fmt_num(center.y), fmt_num(radius)))
        }
        GradientKind::Radial { center, radius, ratio, angle } => (
            "radialGradient",
            format!(
                "cx=\"0\" cy=\"0\" r=\"{}\" gradientTransform=\"translate({} {}) rotate({}) scale(1 {ratio:.4})\"",
                fmt_num(radius),
                fmt_num(center.x),
                fmt_num(center.y),
                fmt_num(angle)
            ),
        ),
    };
    let _ = write!(out, "    <{tag} id=\"gradient_{k}\" gradientUnits=\"userSpaceOnUse\" {place}>");
    // Without a stop the shape would vanish; every format paints it black instead.
    let black = [(0.0, Rgba8::rgb(0, 0, 0))];
    for (t, c) in if g.stops.is_empty() { &black[..] } else { &g.stops } {
        let _ = write!(out, "<stop offset=\"{}\" stop-color=\"{}\" />", fmt_share(*t), c.to_hex_rgb());
    }
    let _ = writeln!(out, "</{tag}>");
}

fn write_shape(out: &mut String, shape: &Shape, gradients: &[&Gradient]) {
    let id_attr = shape
        .id
        .as_ref()
        .map(|id| format!(" id=\"{}\"", escape_attr(id)))
        .unwrap_or_default();

    let mut paint = String::new();
    write_paint_attrs(&mut paint, shape.fill.as_ref(), shape.fill_rule, shape.stroke.as_ref(), shape.is_seam_underlay(), gradients);

    match &shape.primitive {
        Primitive::Circle { cx, cy, r } => {
            let _ = writeln!(
                out,
                "  <circle{id_attr} cx=\"{}\" cy=\"{}\" r=\"{}\"{paint} />",
                fmt_num(*cx),
                fmt_num(*cy),
                fmt_num(*r),
            );
        }
        Primitive::Ellipse {
            cx,
            cy,
            rx,
            ry,
            rotation_deg,
        } => {
            if rotation_deg.abs() > 1e-4 && matches!(shape.fill, Some(FillStyle::Gradient(_))) {
                // A transform would turn the gradient along with the shape.
                let (sin, cos) = rotation_deg.to_radians().sin_cos();
                let at = |x: f64, y: f64| format!("{} {}", fmt_num(cx + x * cos - y * sin), fmt_num(cy + x * sin + y * cos));
                let arc = format!("A {} {} {} 0 1 ", fmt_num(*rx), fmt_num(*ry), fmt_num(*rotation_deg));
                // Quarters, because rounded ends barely move them.
                let ends = [at(*rx, 0.0), at(0.0, *ry), at(-rx, 0.0), at(0.0, -ry), at(*rx, 0.0)].join(&arc);
                let _ = writeln!(out, "  <path{id_attr} d=\"M {ends}Z\"{paint} />");
                return;
            }
            let transform = if rotation_deg.abs() > 1e-4 {
                format!(
                    " transform=\"rotate({} {} {})\"",
                    fmt_num(*rotation_deg),
                    fmt_num(*cx),
                    fmt_num(*cy)
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "  <ellipse{id_attr} cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\"{transform}{paint} />",
                fmt_num(*cx),
                fmt_num(*cy),
                fmt_num(*rx),
                fmt_num(*ry),
            );
        }
        Primitive::Rect {
            x,
            y,
            width,
            height,
            rx,
            ry,
        } => {
            let mut radii = String::new();
            if *rx > 1e-6 {
                let _ = write!(radii, " rx=\"{}\"", fmt_num(*rx));
            }
            if *ry > 1e-6 {
                let _ = write!(radii, " ry=\"{}\"", fmt_num(*ry));
            }
            let _ = writeln!(
                out,
                "  <rect{id_attr} x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"{radii}{paint} />",
                fmt_num(*x),
                fmt_num(*y),
                fmt_num(*width),
                fmt_num(*height),
            );
        }
        Primitive::Polygon { points } => {
            let pts = points
                .iter()
                .map(|p| format!("{},{}", fmt_num(p.x), fmt_num(p.y)))
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(out, "  <polygon{id_attr} points=\"{pts}\"{paint} />");
        }
        Primitive::Path { segments } => {
            let d = path_data(segments);
            let _ = writeln!(out, "  <path{id_attr} d=\"{d}\"{paint} />");
        }
    }
}

fn write_bg(out: &mut String, doc: &VectorDocument, bg: Rgba8) {
    let shape = Shape::solid(
        Some("background".to_string()),
        Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: doc.width,
            height: doc.height,
            rx: 0.0,
            ry: 0.0,
        },
        bg,
    );
    write_shape(out, &shape, &[]);
}

/// Serializes a `VectorDocument` IR into an SVG 1.1 string preserving native geometric primitives.
pub fn export_svg(doc: &VectorDocument) -> String {
    let w = fmt_num(doc.width);
    let h = fmt_num(doc.height);
    let mut out = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">\n"
    );
    let gradients = gradients_of(doc);
    if !gradients.is_empty() {
        out.push_str("  <defs>\n");
        gradients.iter().enumerate().for_each(|(k, g)| write_gradient(&mut out, k, g));
        out.push_str("  </defs>\n");
    }
    if let Some(bg) = doc.background {
        write_bg(&mut out, doc, bg);
    }
    for shape in &doc.shapes {
        write_shape(&mut out, shape, &gradients);
    }
    out.push_str("</svg>\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::Point;

    #[test]
    fn exports_all_primitives_cleanly() {
        let mut doc = VectorDocument::new(256.0, 256.0);
        doc.background = Some(Rgba8::rgb(255, 255, 255));
        doc.shapes.push(Shape::solid(
            Some("c1".into()),
            Primitive::Circle {
                cx: 128.0,
                cy: 128.0,
                r: 64.0,
            },
            Rgba8::rgb(220, 40, 40),
        ));
        doc.shapes.push(Shape::solid(
            Some("e1".into()),
            Primitive::Ellipse {
                cx: 100.0,
                cy: 100.0,
                rx: 40.0,
                ry: 20.0,
                rotation_deg: 35.0,
            },
            Rgba8::rgb(30, 120, 220),
        ));
        doc.shapes.push(Shape::solid(
            Some("r1".into()),
            Primitive::Rect {
                x: 10.0,
                y: 20.0,
                width: 80.0,
                height: 40.0,
                rx: 8.0,
                ry: 8.0,
            },
            Rgba8::rgb(20, 180, 90),
        ));
        doc.shapes.push(Shape::solid(
            Some("poly1".into()),
            Primitive::Polygon {
                points: vec![
                    Point::new(0.0, 0.0),
                    Point::new(20.0, 0.0),
                    Point::new(10.0, 15.0),
                ],
            },
            Rgba8::rgb(0, 0, 0),
        ));
        doc.shapes.push(Shape {
            id: Some("path1".into()),
            primitive: Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo {
                        to: Point::new(10.0, 10.0),
                    },
                    PathSegment::CubicTo {
                        ctrl1: Point::new(20.0, 5.0),
                        ctrl2: Point::new(30.0, 25.0),
                        to: Point::new(40.0, 10.0),
                    },
                    PathSegment::Close,
                ],
            },
            fill: None,
            fill_rule: FillRule::NonZero,
            stroke: Some(StrokeStyle {
                color: Rgba8::rgb(17, 17, 17),
                width: 3.0,
                gradient: None,
            }),
        });

        let svg = export_svg(&doc);
        assert!(svg.contains("<circle id=\"c1\" cx=\"128\" cy=\"128\" r=\"64\" fill=\"#dc2828\" />"));
        assert!(svg.contains("<ellipse id=\"e1\" cx=\"100\" cy=\"100\" rx=\"40\" ry=\"20\" transform=\"rotate(35 100 100)\""));
        assert!(svg.contains("<rect id=\"r1\" x=\"10\" y=\"20\" width=\"80\" height=\"40\" rx=\"8\" ry=\"8\""));
        assert!(svg.contains("<polygon id=\"poly1\" points=\"0,0 20,0 10,15\""));
        assert!(svg.contains("<path id=\"path1\" d=\"M 10 10 C 20 5 30 25 40 10 Z\" fill=\"none\" stroke=\"#111111\" stroke-width=\"3\""));
    }

    #[test]
    fn exports_evenodd_fill_rule() {
        let mut doc = VectorDocument::new(64.0, 64.0);
        doc.shapes.push(Shape {
            id: Some("ring".into()),
            primitive: Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo { to: Point::new(0.0, 0.0) },
                    PathSegment::LineTo { to: Point::new(64.0, 0.0) },
                    PathSegment::LineTo { to: Point::new(64.0, 64.0) },
                    PathSegment::Close,
                ],
            },
            fill: Some(FillStyle::Solid(Rgba8::rgb(10, 20, 30))),
            fill_rule: FillRule::EvenOdd,
            stroke: None,
        });
        let svg = export_svg(&doc);
        assert!(svg.contains("fill-rule=\"evenodd\""));
    }

    #[test]
    fn exports_valid_pdf_and_dxf() {
        let mut doc = VectorDocument::new(128.0, 128.0);
        doc.background = Some(Rgba8::rgb(255, 255, 255));
        doc.shapes.push(Shape::solid(
            Some("c1".into()),
            Primitive::Circle { cx: 64.0, cy: 64.0, r: 30.0 },
            Rgba8::rgb(220, 40, 40),
        ));
        doc.shapes.push(Shape::solid(
            Some("p1".into()),
            Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo { to: Point::new(10.0, 10.0) },
                    PathSegment::CubicTo {
                        ctrl1: Point::new(20.0, 5.0),
                        ctrl2: Point::new(30.0, 25.0),
                        to: Point::new(40.0, 10.0),
                    },
                    PathSegment::Close,
                ],
            },
            Rgba8::rgb(10, 20, 30),
        ));

        let pdf_bytes = export_pdf(&doc);
        let pdf_str = String::from_utf8_lossy(&pdf_bytes);
        assert!(pdf_str.starts_with("%PDF-1.4\n"));
        assert!(pdf_str.contains("/MediaBox [0 0 128 128]"));
        assert!(pdf_str.contains("xref\n0 5\n"));
        assert!(pdf_str.trim_end().ends_with("%%EOF"));

        let dxf = export_dxf(&doc);
        assert!(dxf.contains("SECTION\n2\nENTITIES\n"));
        assert!(dxf.contains("0\nCIRCLE\n"));
        assert!(dxf.contains("0\nPOLYLINE\n"));
        assert!(dxf.trim_end().ends_with("EOF"));
    }

    /// Seam underlays only hide anti-aliasing gaps on screen. In a DXF they are an extra
    /// toolpath on top of the outline, while drawn hairlines are real geometry.
    #[test]
    fn dxf_skips_seam_underlays_but_keeps_drawn_lines() {
        let line = |id: &str, x: f64| Shape {
            id: Some(id.into()),
            primitive: Primitive::Path {
                segments: vec![
                    PathSegment::MoveTo { to: Point::new(x, 10.0) },
                    PathSegment::LineTo { to: Point::new(x, 50.0) },
                ],
            },
            fill: None,
            fill_rule: FillRule::NonZero,
            stroke: Some(ir::StrokeStyle { color: Rgba8::rgb(10, 20, 30), width: 0.9, gradient: None }),
        };
        let square = |id: &str, x: f64| {
            let points = vec![
                Point::new(x, 10.0),
                Point::new(x + 20.0, 10.0),
                Point::new(x + 20.0, 50.0),
                Point::new(x, 50.0),
            ];
            Shape::solid(Some(id.into()), Primitive::Polygon { points }, Rgba8::rgb(200, 30, 40))
        };
        let mut doc = VectorDocument::new(64.0, 64.0);
        doc.shapes = vec![square("vg_0", 10.0), line("vg_0_seam", 30.0), square("vg_1", 30.0), line("line_0", 5.0), square("shadow_0", 2.0)];

        let dxf = export_dxf(&doc);
        assert_eq!(dxf.matches("0\nPOLYLINE\n").count(), 3, "two squares and one drawn line, no shadow");
        assert!(export_dxf_cut(&doc).matches("0\nPOLYLINE\n").count() == 3 && export_svg(&doc).contains("shadow_0"));
        assert!(dxf.contains("10\n5.0\n"), "the drawn line must stay");
        assert!(export_svg(&doc).contains("vg_0_seam"), "the SVG still needs the underlay");
    }

    #[test]
    fn see_through_layers_in_every_format() {
        let layer = |id: &str, x: f64| {
            let points = vec![Point::new(x, x), Point::new(60.0, x), Point::new(60.0, 60.0)];
            Shape::solid(Some(id.into()), Primitive::Polygon { points }, Rgba8::new(0, 0, 0, 51))
        };
        let mut doc = VectorDocument::new(64.0, 64.0);
        doc.shapes = vec![layer("shadow_0", 5.0), layer("shadow_1", 10.0)];
        assert_eq!(export_svg(&doc).matches("fill-opacity=\"0.2\"").count(), 2);
        let pdf = String::from_utf8_lossy(&export_pdf(&doc)).into_owned();
        assert!(pdf.contains("/ExtGState << /A51 << /ca 0.2000 >>") && pdf.matches("/A51 gs").count() == 2);
        // PostScript has no such fills: the colours on white paper, one layer on the other.
        let eps = export_eps(&doc);
        assert!(!eps.contains(" gs") && eps.contains("0.8000 0.8000 0.8000 rg") && eps.contains("0.6392 0.6392 0.6392 rg"), "{eps}");
    }

    /// Points of the only polyline in a DXF, with Y down again.
    fn dxf_points(doc: &VectorDocument) -> Vec<Point> {
        let dxf = export_dxf(doc);
        assert_eq!(dxf.matches("0\nPOLYLINE\n").count(), 1);
        dxf.split("0\nVERTEX\n")
            .skip(1)
            .map(|v| {
                let f: Vec<&str> = v.lines().collect();
                Point::new(f[3].parse().unwrap(), doc.height - f[5].parse::<f64>().unwrap())
            })
            .collect()
    }

    /// Curves become as many lines as they need: one when straight, enough when large.
    #[test]
    fn dxf_lines_follow_curves_closely_without_waste() {
        let one = |primitive| {
            let mut doc = VectorDocument::new(1000.0, 1000.0);
            doc.shapes.push(Shape::solid(None, primitive, Rgba8::rgb(0, 0, 0)));
            dxf_points(&doc)
        };
        let cubic = |c1: Point, c2: Point, to: Point| {
            let from = Point::new(100.0, 100.0);
            one(Primitive::Path {
                segments: vec![PathSegment::MoveTo { to: from }, PathSegment::CubicTo { ctrl1: c1, ctrl2: c2, to }],
            })
        };
        assert_eq!(cubic(Point::new(200.0, 100.0), Point::new(300.0, 100.0), Point::new(400.0, 100.0)).len(), 2);

        // Middle of every line against the shape it stands for.
        let off = |pts: &[Point], centre: Point, r: f64| {
            pts.windows(2)
                .map(|w| (r - (0.5 * (w[0].x + w[1].x) - centre.x).hypot(0.5 * (w[0].y + w[1].y) - centre.y)).abs())
                .fold(0.0, f64::max)
        };
        let k = 0.5522847 * 400.0;
        let quarter = cubic(Point::new(100.0 + k, 100.0), Point::new(500.0, 500.0 - k), Point::new(500.0, 500.0));
        // The cubic itself is 0.03% of the radius away from a true circle.
        assert!(off(&quarter, Point::new(100.0, 500.0), 400.0) < 0.05 + 0.0003 * 400.0 + 0.002);

        let ring = one(Primitive::Ellipse { cx: 500.0, cy: 500.0, rx: 400.0, ry: 400.0, rotation_deg: 0.0 });
        assert!(off(&ring, Point::new(500.0, 500.0), 400.0) < 0.052);

        let card = one(Primitive::Rect { x: 0.0, y: 0.0, width: 800.0, height: 800.0, rx: 200.0, ry: 200.0 });
        let corner: Vec<Point> = card.into_iter().filter(|p| p.x <= 200.001 && p.y <= 200.001).collect();
        assert!(corner.len() > 8 && off(&corner, Point::new(200.0, 200.0), 200.0) < 0.052);
    }

    #[test]
    fn gradients_reach_every_format() {
        let g = Gradient {
            kind: GradientKind::Linear { from: Point::new(10.0, 0.0), to: Point::new(90.0, 0.0) },
            stops: vec![(0.0, Rgba8::rgb(255, 0, 0)), (0.25, Rgba8::rgb(0, 255, 0)), (1.0, Rgba8::rgb(0, 0, 255))],
        };
        let bar = |y: f64| Shape {
            fill: Some(FillStyle::Gradient(g.clone())),
            ..Shape::solid(None, Primitive::Rect { x: 10.0, y, width: 80.0, height: 20.0, rx: 0.0, ry: 0.0 }, Rgba8::rgb(0, 0, 0))
        };
        let mut doc = VectorDocument::new(100.0, 100.0);
        doc.shapes = vec![bar(10.0), bar(50.0)];

        let svg = export_svg(&doc);
        assert_eq!(svg.matches("<linearGradient").count(), 1, "alike gradients are shared");
        assert_eq!(svg.matches("fill=\"url(#gradient_0)\"").count(), 2);
        assert!(svg.contains("<stop offset=\"0.25\" stop-color=\"#00ff00\" />"));

        let pdf = String::from_utf8_lossy(&export_pdf(&doc)).into_owned();
        assert!(pdf.contains("/Shading << /Sh0 << /ShadingType 2") && pdf.contains("/Bounds [0.25]"));
        assert_eq!(pdf.matches("W n\n/Sh0 sh\nQ").count(), 2);
        let eps = export_eps(&doc);
        assert!(eps.contains("%%LanguageLevel: 3") && eps.contains("/Sh0 << /ShadingType 2"));
        let dxf = export_dxf(&doc);
        assert_eq!(dxf.matches("0\nPOLYLINE\n").count(), 2);
        // DXF has no gradients; the middle colour stands for it.
        let middle = g.color_at(0.5);
        let rgb = (middle.r as u32) << 16 | (middle.g as u32) << 8 | middle.b as u32;
        assert!(dxf.contains(&format!("420\n{rgb}\n")), "{rgb}");

        doc.scale(2.0);
        let FillStyle::Gradient(g) = doc.shapes[0].fill.clone().unwrap() else { unreachable!() };
        assert_eq!(g.color_at(g.position(Point::new(60.0, 5.0))), Rgba8::rgb(0, 255, 0));
    }

    /// Odd gradients: close stops, no stops, an outline on top, a turned ellipse.
    #[test]
    fn unusual_gradients_are_written_correctly() {
        let across = GradientKind::Linear { from: Point::new(10.0, 0.0), to: Point::new(90.0, 0.0) };
        let (red, blue) = (Rgba8::rgb(255, 0, 0), Rgba8::rgb(0, 0, 255));
        let ellipse = Primitive::Ellipse { cx: 50.0, cy: 50.0, rx: 30.0, ry: 10.0, rotation_deg: 90.0 };
        let mut doc = VectorDocument::new(100.0, 100.0);
        doc.shapes.push(Shape {
            fill: Some(FillStyle::Gradient(Gradient { kind: across, stops: vec![(0.0, red), (0.4996, red), (0.5004, blue), (1.0, blue)] })),
            stroke: Some(StrokeStyle { color: Rgba8::rgb(0, 0, 0), width: 2.0, gradient: None }),
            ..Shape::solid(None, ellipse, red)
        });
        let svg = export_svg(&doc);
        assert!(svg.contains("offset=\"0.4996\"") && svg.contains("offset=\"0.5004\""), "{svg}");
        assert!(!svg.contains("transform") && svg.contains("d=\"M 50 80A 30 10 90 0 1 40 50A 30 10 90 0 1 50 20A 30 10 90 0 1 60 50A 30 10 90 0 1 50 80Z\""), "{svg}");
        let pdf = String::from_utf8_lossy(&export_pdf(&doc)).into_owned();
        assert!(pdf.contains("/Bounds [0.4996 0.5004]"));
        let (fill, line) = (pdf.find("/Sh0 sh").unwrap(), pdf.rfind("\nS\n").expect("the outline is drawn too"));
        assert!(fill < line);

        let close = Gradient { kind: across, stops: vec![(0.0, red), (0.500001, red), (0.500004, blue), (0.999999, blue), (1.0, red)] };
        doc.shapes[0].fill = Some(FillStyle::Gradient(close));
        assert!(String::from_utf8_lossy(&export_pdf(&doc)).contains("/Bounds [0.5]"));

        // Squashed rings, turned by a quarter: 40 up and down, 10 to the sides.
        let rings = GradientKind::Radial { center: Point::new(30.0, 60.0), radius: 40.0, ratio: 0.25, angle: 90.0 };
        let rings = Gradient { kind: rings, stops: vec![(0.0, red), (1.0, blue)] };
        assert!((rings.position(Point::new(30.0, 100.0)) - 1.0).abs() < 1e-9 && (rings.position(Point::new(40.0, 60.0)) - 1.0).abs() < 1e-9);
        doc.shapes[0].fill = Some(FillStyle::Gradient(rings));
        assert!(export_svg(&doc).contains("cx=\"0\" cy=\"0\" r=\"40\" gradientTransform=\"translate(30 60) rotate(90) scale(1 0.2500)\""));
        let placed = "0.000000 1.000000 -0.250000 0.000000 30 60 cm\n/Sh0 sh";
        assert!(String::from_utf8_lossy(&export_pdf(&doc)).contains(placed) && export_eps(&doc).contains(placed));

        // An outline can have a gradient as well; print formats take it from a pattern, which is
        // placed on the page and so upside down.
        let FillStyle::Gradient(rings) = doc.shapes[0].fill.clone().unwrap() else { unreachable!() };
        doc.shapes[0].stroke = Some(StrokeStyle { color: red, width: 2.0, gradient: Some(rings) });
        assert!(export_svg(&doc).contains("stroke=\"url(#gradient_0)\""));
        let at = "[0.000000 -1.000000 -0.250000 -0.000000 30 40]";
        let (pdf, eps) = (String::from_utf8_lossy(&export_pdf(&doc)).into_owned(), export_eps(&doc));
        assert!(pdf.contains(&format!("/Matrix {at}")) && pdf.contains("/Pattern CS /P0 SCN"), "{pdf}");
        assert!(eps.contains(&format!("{at} makepattern def")) && eps.contains("/Pattern CS /P0 SCN"));

        doc.shapes[0].fill = None;
        assert!(export_svg(&doc).contains("<radialGradient") && export_svg(&doc).contains("stroke=\"url(#gradient_0)\""));
        assert!(export_eps(&doc).contains("/P0 SCN"), "also without a fill that uses it");

        let empty = Gradient { kind: across, stops: Vec::new() };
        doc.shapes[0].fill = Some(FillStyle::Gradient(empty));
        assert!(export_svg(&doc).contains("stop-color=\"#000000\""));
        assert!(export_eps(&doc).contains("/C0 [0.0000 0.0000 0.0000]"));
        export_pdf(&doc);
        export_dxf(&doc);
    }

    /// Total length of all lines in a DXF, and how many outlines are closed.
    fn cut_length(dxf: &str) -> (f64, usize) {
        let codes: Vec<&str> = dxf.lines().collect();
        let (mut length, mut closed) = (0.0, 0);
        let mut line: Vec<(f64, f64)> = Vec::new();
        let mut shut = false;
        for (k, pair) in codes.chunks_exact(2).enumerate() {
            let value = |at: usize| codes[(k + at) * 2 + 1].parse::<f64>().unwrap();
            match (pair[0], pair[1]) {
                ("0", "POLYLINE") => (line, shut) = (Vec::new(), false),
                ("70", "1") => shut = true,
                ("0", "VERTEX") => line.push((value(2), value(3))),
                ("0", "SEQEND") => {
                    if shut {
                        line.push(line[0]);
                        closed += 1;
                    }
                    length += line.windows(2).map(|w| (w[0].0 - w[1].0).hypot(w[0].1 - w[1].1)).sum::<f64>();
                }
                ("0", "CIRCLE") => {
                    let radius = (1..9).find(|&at| codes[(k + at) * 2] == "40").map(value).unwrap();
                    length += 2.0 * std::f64::consts::PI * radius;
                    closed += 1;
                }
                _ => {}
            }
        }
        (length, closed)
    }

    /// Two halves of a square, and a disc in a hole of its own size: every edge is cut once.
    #[test]
    fn shared_edges_are_cut_once() {
        let black = Rgba8::rgb(0, 0, 0);
        let half = |x: f64| Shape::solid(None, Primitive::Rect { x, y: 10.0, width: 40.0, height: 80.0, rx: 0.0, ry: 0.0 }, black);
        let mut doc = VectorDocument::new(200.0, 100.0);
        doc.shapes = vec![half(10.0), half(50.0)];
        assert_eq!(cut_length(&export_dxf(&doc)), (480.0, 2));
        let (length, closed) = cut_length(&export_dxf_cut(&doc));
        assert!((length - 400.0).abs() < 1.0 && closed == 1, "{length} {closed}");

        // The hole is drawn with curves that are not quite the circle.
        let k = 0.5523 * 20.0;
        let at = |x: f64, y: f64| Point::new(150.0 + x, 50.0 + y);
        let curve = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| PathSegment::CubicTo { ctrl1: at(a.0, a.1), ctrl2: at(b.0, b.1), to: at(c.0, c.1) };
        let hole = vec![
            PathSegment::MoveTo { to: at(20.0, 0.0) },
            curve((20.0, k), (k, 20.0), (0.0, 20.0)),
            curve((-k, 20.0), (-20.0, k), (-20.0, 0.0)),
            curve((-20.0, -k), (-k, -20.0), (0.0, -20.0)),
            curve((k, -20.0), (20.0, -k), (20.0, 0.0)),
            PathSegment::Close,
        ];
        doc.shapes = vec![
            Shape::solid(None, Primitive::Path { segments: hole }, black),
            Shape::solid(None, Primitive::Circle { cx: 150.0, cy: 50.0, r: 20.0 }, black),
        ];
        let (length, closed) = cut_length(&export_dxf_cut(&doc));
        assert!((length - 40.0 * std::f64::consts::PI).abs() < 0.1 && closed == 1, "{length} {closed}");

        // Lines that cross at a flat angle are both kept whole.
        let line = |y0: f64, y1: f64| {
            let segments = vec![PathSegment::MoveTo { to: Point::new(10.0, y0) }, PathSegment::LineTo { to: Point::new(90.0, y1) }];
            Shape::solid(None, Primitive::Path { segments }, black)
        };
        doc.shapes = vec![line(50.0, 50.0), line(27.0, 73.0)];
        let (length, _) = cut_length(&export_dxf_cut(&doc));
        assert!((length - 80.0 - 80f64.hypot(46.0)).abs() < 0.01, "{length}");
        doc.shapes = vec![Shape::solid(None, Primitive::Circle { cx: 5.0, cy: 5.0, r: 2.0 }, Rgba8::rgb(200, 20, 30))];
        assert!(export_dxf_cut(&doc).contains("CIRCLE\n8\n0\n62\n1\n10\n"), "nearest basic colour, nothing newer than R12");

        // Lines that merely cross are both kept.
        doc.shapes = vec![half(10.0), Shape::solid(None, Primitive::Rect { x: 0.0, y: 40.0, width: 90.0, height: 20.0, rx: 0.0, ry: 0.0 }, black)];
        let (length, _) = cut_length(&export_dxf_cut(&doc));
        assert!((length - 460.0).abs() < 3.0, "{length}");
    }
}
