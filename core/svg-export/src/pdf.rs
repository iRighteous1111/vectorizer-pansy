use ir::{FillRule, FillStyle, Gradient, GradientKind, PathSegment, Primitive, Rgba8, Shape, VectorDocument};
use std::fmt::Write;

const KAPPA: f64 = 0.552_284_749_830_793_6;

fn fmt(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn push_ellipse_path(out: &mut String, cx: f64, cy: f64, rx: f64, ry: f64, rot_deg: f64) {
    let th = rot_deg.to_radians();
    let ct = th.cos();
    let st = th.sin();
    let xform = |lx: f64, ly: f64| -> (f64, f64) { (cx + lx * ct - ly * st, cy + lx * st + ly * ct) };

    let kx = rx * KAPPA;
    let ky = ry * KAPPA;
    let p0 = xform(rx, 0.0);
    let p1 = xform(0.0, ry);
    let p2 = xform(-rx, 0.0);
    let p3 = xform(0.0, -ry);

    let c0a = xform(rx, ky);
    let c0b = xform(kx, ry);
    let c1a = xform(-kx, ry);
    let c1b = xform(-rx, ky);
    let c2a = xform(-rx, -ky);
    let c2b = xform(-kx, -ry);
    let c3a = xform(kx, -ry);
    let c3b = xform(rx, -ky);

    let _ = writeln!(out, "{} {} m", fmt(p0.0), fmt(p0.1));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(c0a.0), fmt(c0a.1), fmt(c0b.0), fmt(c0b.1), fmt(p1.0), fmt(p1.1));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(c1a.0), fmt(c1a.1), fmt(c1b.0), fmt(c1b.1), fmt(p2.0), fmt(p2.1));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(c2a.0), fmt(c2a.1), fmt(c2b.0), fmt(c2b.1), fmt(p3.0), fmt(p3.1));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(c3a.0), fmt(c3a.1), fmt(c3b.0), fmt(c3b.1), fmt(p0.0), fmt(p0.1));
    out.push_str("h\n");
}

fn push_rect_path(out: &mut String, x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) {
    let r_x = rx.min(w * 0.5).max(0.0);
    let r_y = ry.min(h * 0.5).max(0.0);
    if r_x <= 1e-4 && r_y <= 1e-4 {
        let _ = writeln!(out, "{} {} {} {} re", fmt(x), fmt(y), fmt(w), fmt(h));
        return;
    }
    let kx = r_x * KAPPA;
    let ky = r_y * KAPPA;
    let x1 = x + w;
    let y1 = y + h;

    let _ = writeln!(out, "{} {} m", fmt(x + r_x), fmt(y));
    let _ = writeln!(out, "{} {} l", fmt(x1 - r_x), fmt(y));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(x1 - r_x + kx), fmt(y), fmt(x1), fmt(y + r_y - ky), fmt(x1), fmt(y + r_y));
    let _ = writeln!(out, "{} {} l", fmt(x1), fmt(y1 - r_y));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(x1), fmt(y1 - r_y + ky), fmt(x1 - r_x + kx), fmt(y1), fmt(x1 - r_x), fmt(y1));
    let _ = writeln!(out, "{} {} l", fmt(x + r_x), fmt(y1));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(x + r_x - kx), fmt(y1), fmt(x), fmt(y1 - r_y + ky), fmt(x), fmt(y1 - r_y));
    let _ = writeln!(out, "{} {} l", fmt(x), fmt(y + r_y));
    let _ = writeln!(out, "{} {} {} {} {} {} c", fmt(x), fmt(y + r_y - ky), fmt(x + r_x - kx), fmt(y), fmt(x + r_x), fmt(y));
    out.push_str("h\n");
}

fn push_rgb(out: &mut String, op: &str, c: Rgba8) {
    let _ = writeln!(
        out,
        "{:.4} {:.4} {:.4} {op}",
        c.r as f64 / 255.0,
        c.g as f64 / 255.0,
        c.b as f64 / 255.0
    );
}

/// A gradient as a shading dictionary. PDF and PostScript write it the same way.
pub(crate) fn shading(g: &Gradient) -> String {
    let rgb = |c: Rgba8| format!("[{:.4} {:.4} {:.4}]", c.r as f64 / 255.0, c.g as f64 / 255.0, c.b as f64 / 255.0);
    let step = |a: Rgba8, b: Rgba8| format!("<< /FunctionType 2 /Domain [0 1] /C0 {} /C1 {} /N 1 >>", rgb(a), rgb(b));
    // The function has to cover 0..1 without a jump at either end.
    let mut stops = g.stops.clone();
    let black = (0.5, Rgba8::rgb(0, 0, 0));
    let (first, last) = (*stops.first().unwrap_or(&black), *stops.last().unwrap_or(&black));
    if first.0 > 0.0 {
        stops.insert(0, (0.0, first.1));
    }
    if last.0 < 1.0 {
        stops.push((1.0, last.1));
    }
    // Stops that are written alike would make an empty step, which is not allowed.
    let mut k = 1;
    while k + 1 < stops.len() {
        let at = |k: usize| crate::fmt_share(stops[k].0);
        if at(k) == at(k - 1) || at(k) == at(stops.len() - 1) {
            stops.remove(k);
        } else {
            k += 1;
        }
    }
    let parts: Vec<String> = stops.windows(2).map(|w| step(w[0].1, w[1].1)).collect();
    let bounds: Vec<String> = stops[1..stops.len() - 1].iter().map(|s| crate::fmt_share(s.0)).collect();
    let function = format!(
        "<< /FunctionType 3 /Domain [0 1] /Functions [{}] /Bounds [{}] /Encode [{}] >>",
        parts.join(" "),
        bounds.join(" "),
        vec!["0 1"; parts.len()].join(" ")
    );
    let (kind, coords) = match g.kind {
        GradientKind::Linear { from, to } => (2, format!("{} {} {} {}", fmt(from.x), fmt(from.y), fmt(to.x), fmt(to.y))),
        // Placed by `placing`, because a shading only knows circles.
        GradientKind::Radial { radius, .. } => (3, format!("0 0 0 0 0 {}", fmt(radius))),
    };
    format!("<< /ShadingType {kind} /ColorSpace /DeviceRGB /Coords [{coords}] /Function {function} /Extend [true true] >>")
}

/// Matrix that moves, turns and squashes the circles of a radial shading into place.
fn place(g: &Gradient) -> [f64; 6] {
    let GradientKind::Radial { center, ratio, angle, .. } = g.kind else { return [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] };
    let (sin, cos) = angle.to_radians().sin_cos();
    [cos, sin, -sin * ratio, cos * ratio, center.x, center.y]
}

fn placing(g: &Gradient) -> String {
    let [a, b, c, d, e, f] = place(g);
    if matches!(g.kind, GradientKind::Linear { .. }) { String::new() } else { format!("{a:.6} {b:.6} {c:.6} {d:.6} {} {} cm\n", fmt(e), fmt(f)) }
}

/// The same for a pattern, which starts from the page and not from the flipped drawing on it.
pub(crate) fn pattern_matrix(g: &Gradient, page_height: f64) -> String {
    let [a, b, c, d, e, f] = place(g);
    format!("[{a:.6} {:.6} {c:.6} {:.6} {} {}]", -b, -d, fmt(e), fmt(page_height - f))
}

fn write_pdf_shape(out: &mut String, shape: &Shape, gradients: &[&Gradient]) {
    let has_fill = shape.fill.is_some();
    let has_stroke = shape.stroke.is_some();
    if !has_fill && !has_stroke {
        return;
    }

    out.push_str("q\n");
    if let Some(FillStyle::Solid(c)) = shape.fill {
        push_rgb(out, "rg", c);
        if c.a < 255 {
            let _ = writeln!(out, "/A{} gs", c.a);
        }
    }
    if let Some(st) = &shape.stroke {
        // A stroke takes its gradient from a pattern.
        match st.gradient.as_ref().and_then(|g| gradients.iter().position(|x| *x == g)) {
            Some(k) => {
                let _ = writeln!(out, "/Pattern CS /P{k} SCN");
            }
            None => push_rgb(out, "RG", st.color),
        }
        let _ = writeln!(out, "{} w {} J 1 j", fmt(st.width), !shape.is_seam_underlay() as u8);
    }
    let start = out.len();
    match &shape.primitive {
        Primitive::Circle { cx, cy, r } => push_ellipse_path(out, *cx, *cy, *r, *r, 0.0),
        Primitive::Ellipse { cx, cy, rx, ry, rotation_deg } => {
            push_ellipse_path(out, *cx, *cy, *rx, *ry, *rotation_deg)
        }
        Primitive::Rect { x, y, width, height, rx, ry } => {
            push_rect_path(out, *x, *y, *width, *height, *rx, *ry)
        }
        Primitive::Polygon { points } => {
            if let Some(first) = points.first() {
                let _ = writeln!(out, "{} {} m", fmt(first.x), fmt(first.y));
                for p in &points[1..] {
                    let _ = writeln!(out, "{} {} l", fmt(p.x), fmt(p.y));
                }
                out.push_str("h\n");
            }
        }
        Primitive::Path { segments } => {
            let mut cur = ir::Point::new(0.0, 0.0);
            let mut start = cur;
            for seg in segments {
                match *seg {
                    PathSegment::MoveTo { to } => {
                        let _ = writeln!(out, "{} {} m", fmt(to.x), fmt(to.y));
                        cur = to;
                        start = to;
                    }
                    PathSegment::LineTo { to } => {
                        let _ = writeln!(out, "{} {} l", fmt(to.x), fmt(to.y));
                        cur = to;
                    }
                    PathSegment::QuadTo { ctrl, to } => {
                        let c1x = cur.x + (2.0 / 3.0) * (ctrl.x - cur.x);
                        let c1y = cur.y + (2.0 / 3.0) * (ctrl.y - cur.y);
                        let c2x = to.x + (2.0 / 3.0) * (ctrl.x - to.x);
                        let c2y = to.y + (2.0 / 3.0) * (ctrl.y - to.y);
                        let _ = writeln!(
                            out,
                            "{} {} {} {} {} {} c",
                            fmt(c1x),
                            fmt(c1y),
                            fmt(c2x),
                            fmt(c2y),
                            fmt(to.x),
                            fmt(to.y)
                        );
                        cur = to;
                    }
                    PathSegment::CubicTo { ctrl1, ctrl2, to } => {
                        let _ = writeln!(
                            out,
                            "{} {} {} {} {} {} c",
                            fmt(ctrl1.x),
                            fmt(ctrl1.y),
                            fmt(ctrl2.x),
                            fmt(ctrl2.y),
                            fmt(to.x),
                            fmt(to.y)
                        );
                        cur = to;
                    }
                    PathSegment::ArcTo { to, .. } => {
                        let _ = writeln!(out, "{} {} l", fmt(to.x), fmt(to.y));
                        cur = to;
                    }
                    PathSegment::Close => {
                        out.push_str("h\n");
                        cur = start;
                    }
                }
            }
        }
    }

    if let Some(FillStyle::Gradient(g)) = &shape.fill {
        // The shading covers everything, so the shape becomes the clip.
        let clip = if shape.fill_rule == FillRule::EvenOdd { "W*" } else { "W" };
        let k = gradients.iter().position(|x| *x == g).unwrap_or(0);
        // The outline is drawn on top, without the clip that would cut it in half.
        let outline = has_stroke.then(|| out[start..].to_string());
        if outline.is_some() {
            out.insert_str(start, "q\n");
        }
        let _ = writeln!(out, "{clip} n\n{}/Sh{k} sh\nQ", placing(g));
        if let Some(path) = outline {
            let _ = write!(out, "{path}S\nQ\n");
        }
        return;
    }
    let paint_op = match (has_fill, has_stroke, shape.fill_rule) {
        (true, true, FillRule::EvenOdd) => "B*",
        (true, true, FillRule::NonZero) => "B",
        (true, false, FillRule::EvenOdd) => "f*",
        (true, false, FillRule::NonZero) => "f",
        (false, true, _) => "S",
        (false, false, _) => "n",
    };
    out.push_str(paint_op);
    out.push('\n');
    out.push_str("Q\n");
}

/// The drawing as PDF operators; EPS uses the same ones.
pub(crate) fn page_content(doc: &VectorDocument) -> String {
    let w = doc.width.max(1.0);
    let h = doc.height.max(1.0);

    // Flip top-down SVG Y axis to bottom-up PDF user space once at page root
    let mut stream = format!("q\n1 0 0 -1 0 {} cm\n", fmt(h));
    if let Some(bg) = doc.background {
        push_rgb(&mut stream, "rg", bg);
        let _ = writeln!(stream, "0 0 {} {} re f", fmt(w), fmt(h));
    }
    let gradients = crate::gradients_of(doc);
    for shape in &doc.shapes {
        write_pdf_shape(&mut stream, shape, &gradients);
    }
    stream.push_str("Q\n");
    stream
}

/// Export a `VectorDocument` as a self-contained PDF 1.4 byte vector using exact cubic Béziers.
pub fn export_pdf(doc: &VectorDocument) -> Vec<u8> {
    let w = doc.width.max(1.0);
    let h = doc.height.max(1.0);
    let stream = page_content(doc);

    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets = vec![0usize; 6];

    offsets[1] = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets[2] = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    let gradients = crate::gradients_of(doc);
    let shadings: String = gradients.iter().enumerate().map(|(k, g)| format!("/Sh{k} {} ", shading(g))).collect();
    let pattern = |(k, g): (usize, &&Gradient)| format!("/P{k} << /PatternType 2 /Shading {} /Matrix {} >> ", shading(g), pattern_matrix(g, h));
    let patterns: String = gradients.iter().enumerate().filter(|g| crate::strokes_with(doc, g.1)).map(pattern).collect();
    let mut veils: Vec<u8> = doc.shapes.iter().filter_map(|s| s.fill.as_ref()).map(|f| f.color().a).filter(|&a| a < 255).collect();
    veils.sort_unstable();
    veils.dedup();
    let veils: String = veils.iter().map(|&a| format!("/A{a} << /ca {:.4} >> ", a as f64 / 255.0)).collect();
    let resources = [("Shading", shadings), ("Pattern", patterns), ("ExtGState", veils)].into_iter().filter(|r| !r.1.is_empty());
    let resources: String = resources.map(|(name, all)| format!("/{name} << {all}>> ")).collect();
    offsets[3] = pdf.len();
    pdf.extend_from_slice(
        format!(
            "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /Contents 4 0 R /Resources << {resources}>> >>\nendobj\n",
            fmt(w),
            fmt(h)
        )
        .as_bytes(),
    );

    offsets[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", stream.len()).as_bytes());
    pdf.extend_from_slice(stream.as_bytes());
    pdf.extend_from_slice(b"endstream\nendobj\n");

    let xref_offset = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets[1..=4] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    pdf
}
