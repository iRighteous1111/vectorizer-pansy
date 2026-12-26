use crate::pdf::{page_content, pattern_matrix, shading};
use ir::{FillStyle, Rgba8, VectorDocument};

/// The PDF drawing operators in PostScript. PDF keeps separate colours for filling and stroking,
/// PostScript has one, so both are remembered until something is painted.
const PROLOG: &str = "\
/q{gsave}bind def /Q{grestore}bind def
/cm{6 array astore concat}bind def
/m{moveto}bind def /l{lineto}bind def /c{curveto}bind def /h{closepath}bind def
/re{4 2 roll moveto 1 index 0 rlineto 0 exch rlineto neg 0 rlineto closepath}bind def
/w{setlinewidth}bind def /J{setlinecap}bind def /j{setlinejoin}bind def
/fc[0 0 0]def /sc[0 0 0]def
/rg{3 array astore /fc exch def}bind def /RG{3 array astore /sc exch def}bind def
/f{fc aload pop setrgbcolor fill}bind def /f*{fc aload pop setrgbcolor eofill}bind def
/CS{pop}bind def /SCN{load /sc exch def}bind def
/S{sc type/dicttype eq{sc setpattern}{sc aload pop setrgbcolor}ifelse stroke}bind def /n{newpath}bind def
/W{clip}bind def /W*{eoclip}bind def /sh{load shfill}bind def
/B{gsave f grestore S}bind def /B*{gsave f* grestore S}bind def
";

/// PostScript knows no see-through fills. The layers of a shadow lie on each other and on white
/// paper, so each gets the colour it has there.
fn opaque(doc: &VectorDocument) -> VectorDocument {
    let mut doc = doc.clone();
    let paper = doc.background.unwrap_or(Rgba8::rgb(255, 255, 255));
    let ground = [paper.r as f64, paper.g as f64, paper.b as f64];
    let mut below = ground;
    for s in doc.shapes.iter_mut() {
        let shadow = s.is_shadow();
        let Some(FillStyle::Solid(c)) = &mut s.fill else { continue };
        if c.a == 255 {
            continue;
        }
        let a = c.a as f64 / 255.0;
        let on = if shadow { below } else { ground };
        let mixed = [(c.r, 0), (c.g, 1), (c.b, 2)].map(|(v, k)| v as f64 * a + on[k] * (1.0 - a));
        if shadow {
            below = mixed;
        }
        let [r, g, b] = mixed.map(|v| v.round() as u8);
        *c = Rgba8::rgb(r, g, b);
    }
    doc
}

/// Export a `VectorDocument` as Encapsulated PostScript, for cutters and older layout programs.
pub fn export_eps(doc: &VectorDocument) -> String {
    let doc = &opaque(doc);
    let (w, h) = (doc.width.max(1.0), doc.height.max(1.0));
    let gradients = crate::gradients_of(doc);
    let mut shadings: String = gradients.iter().enumerate().map(|(k, g)| format!("/Sh{k} {} def\n", shading(g))).collect();
    for (k, g) in gradients.iter().enumerate().filter(|g| crate::strokes_with(doc, g.1)) {
        shadings += &format!("/P{k} << /PatternType 2 /Shading Sh{k} >> {} makepattern def\n", pattern_matrix(g, h));
    }
    // Shadings came with the third version of the language.
    let level = if gradients.is_empty() { 2 } else { 3 };
    format!(
        "%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 {} {}\n%%HiResBoundingBox: 0 0 {w:.3} {h:.3}\n\
         %%LanguageLevel: {level}\n%%Pages: 1\n%%EndComments\n%%BeginProlog\n{} dict begin\n{PROLOG}{shadings}%%EndProlog\n\
         %%Page: 1 1\n{}showpage\nend\n%%EOF\n",
        w.ceil(),
        h.ceil(),
        40 + 2 * gradients.len(),
        page_content(doc),
    )
}
