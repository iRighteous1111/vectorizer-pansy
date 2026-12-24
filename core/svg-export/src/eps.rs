use crate::pdf::page_content;
use ir::VectorDocument;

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
/S{sc aload pop setrgbcolor stroke}bind def /n{newpath}bind def
/B{gsave f grestore S}bind def /B*{gsave f* grestore S}bind def
";

/// Export a `VectorDocument` as Encapsulated PostScript, for cutters and older layout programs.
pub fn export_eps(doc: &VectorDocument) -> String {
    let (w, h) = (doc.width.max(1.0), doc.height.max(1.0));
    format!(
        "%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 {} {}\n%%HiResBoundingBox: 0 0 {w:.3} {h:.3}\n\
         %%LanguageLevel: 2\n%%Pages: 1\n%%EndComments\n%%BeginProlog\n40 dict begin\n{PROLOG}%%EndProlog\n\
         %%Page: 1 1\n{}showpage\nend\n%%EOF\n",
        w.ceil(),
        h.ceil(),
        page_content(doc),
    )
}
