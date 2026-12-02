use crate::metrics::ImageMetrics;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineEvalRecord {
    pub engine: String,
    pub metrics: ImageMetrics,
    pub rendered_png_rel: String,
    pub diff_png_rel: String,
    pub svg_rel: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseEvalRecord {
    pub tier: String,
    pub id: String,
    pub category: String,
    pub license: String,
    pub reference_png_rel: String,
    pub evaluations: Vec<EngineEvalRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSummary {
    pub tier: String,
    pub engine: String,
    pub count: usize,
    pub avg_coverage_error: f64,
    pub avg_ssim: f64,
    pub avg_edge_f1: f64,
    pub avg_node_count: f64,
    pub avg_primitive_match: Option<f64>,
    pub avg_runtime_ms: f64,
    pub avg_svg_bytes: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategorySummary {
    pub tier: String,
    pub category: String,
    pub engine: String,
    pub count: usize,
    pub avg_coverage_error: f64,
    pub avg_ssim: f64,
    pub avg_edge_f1: f64,
    pub avg_node_count: f64,
    pub avg_primitive_match: Option<f64>,
    pub avg_runtime_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineSnapshot {
    pub merge_gate_tier: String,
    pub synthetic_generator_id: Option<String>,
    pub synthetic_seed: Option<u64>,
    pub summaries: Vec<EngineSummary>,
    pub category_summaries: Vec<CategorySummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReportData {
    pub merge_gate_tier: String,
    pub synthetic_generator_id: Option<String>,
    pub synthetic_seed: Option<u64>,
    pub summaries: Vec<EngineSummary>,
    pub category_summaries: Vec<CategorySummary>,
    pub cases: Vec<CaseEvalRecord>,
}

pub fn build_summaries(cases: &[CaseEvalRecord]) -> Vec<EngineSummary> {
    let mut grouped: BTreeMap<(String, String), Vec<&ImageMetrics>> = BTreeMap::new();
    for c in cases {
        for ev in &c.evaluations {
            grouped
                .entry((c.tier.clone(), ev.engine.clone()))
                .or_default()
                .push(&ev.metrics);
        }
    }

    let mut out = Vec::new();
    for ((tier, engine), items) in grouped {
        let n = items.len().max(1) as f64;
        let prim_vals: Vec<f64> = items
            .iter()
            .filter_map(|m| m.primitive_match_score)
            .collect();
        let avg_primitive_match = if prim_vals.is_empty() {
            None
        } else {
            Some(prim_vals.iter().sum::<f64>() / prim_vals.len() as f64)
        };

        out.push(EngineSummary {
            tier,
            engine,
            count: items.len(),
            avg_coverage_error: items.iter().map(|m| m.mean_coverage_error).sum::<f64>() / n,
            avg_ssim: items.iter().map(|m| m.ssim).sum::<f64>() / n,
            avg_edge_f1: items.iter().map(|m| m.edge_f1).sum::<f64>() / n,
            avg_node_count: items.iter().map(|m| m.node_count as f64).sum::<f64>() / n,
            avg_primitive_match,
            avg_runtime_ms: items.iter().map(|m| m.runtime_ms).sum::<f64>() / n,
            avg_svg_bytes: items.iter().map(|m| m.file_size_bytes as f64).sum::<f64>() / n,
        });
    }
    out
}

pub fn build_category_summaries(cases: &[CaseEvalRecord]) -> Vec<CategorySummary> {
    let mut grouped: BTreeMap<(String, String, String), Vec<&ImageMetrics>> = BTreeMap::new();
    for c in cases {
        for ev in &c.evaluations {
            grouped
                .entry((c.tier.clone(), c.category.clone(), ev.engine.clone()))
                .or_default()
                .push(&ev.metrics);
        }
    }

    let mut out = Vec::new();
    for ((tier, category, engine), items) in grouped {
        let n = items.len().max(1) as f64;
        let prim_vals: Vec<f64> = items
            .iter()
            .filter_map(|m| m.primitive_match_score)
            .collect();
        let avg_primitive_match = if prim_vals.is_empty() {
            None
        } else {
            Some(prim_vals.iter().sum::<f64>() / prim_vals.len() as f64)
        };

        out.push(CategorySummary {
            tier,
            category,
            engine,
            count: items.len(),
            avg_coverage_error: items.iter().map(|m| m.mean_coverage_error).sum::<f64>() / n,
            avg_ssim: items.iter().map(|m| m.ssim).sum::<f64>() / n,
            avg_edge_f1: items.iter().map(|m| m.edge_f1).sum::<f64>() / n,
            avg_node_count: items.iter().map(|m| m.node_count as f64).sum::<f64>() / n,
            avg_primitive_match,
            avg_runtime_ms: items.iter().map(|m| m.runtime_ms).sum::<f64>() / n,
        });
    }
    out
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

pub fn write_reports(out_dir: &Path, report: &BenchReportData) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let json_path = out_dir.join("results.json");
    fs::write(&json_path, serde_json::to_string_pretty(report)?)?;

    let mut html = String::new();
    html.push_str(
        r#"<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Lokal Vectorizer AI — Benchmark Raporu (Faz 1 Baseline)</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #131a2e;
    --panel2: #1a233d;
    --border: #263252;
    --text: #e6ebf5;
    --muted: #9aa7c2;
    --accent: #38bdf8;
    --good: #34d399;
    --warn: #fbbf24;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }
  header { padding: 24px 32px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #0f172a, #17203a); }
  h1 { margin: 0 0 6px; font-size: 22px; }
  .subtitle { color: var(--muted); font-size: 13px; }
  .badges { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
  .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel); }
  .badge.gate { border-color: var(--good); color: var(--good); font-weight: 600; }
  .badge.synth { border-color: var(--accent); color: var(--accent); }
  main { padding: 24px 32px; max-width: 1440px; margin: 0 auto; }
  section { margin-bottom: 32px; }
  h2 { font-size: 17px; margin: 0 0 12px; color: var(--accent); }
  table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; font-size: 13px; }
  th, td { padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: left; }
  th { background: var(--panel2); color: var(--muted); font-weight: 600; }
  .controls { display: flex; gap: 12px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }
  select, input { background: var(--panel); color: var(--text); border: 1px solid var(--border); padding: 7px 11px; border-radius: 6px; font-size: 13px; }
  .case-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .case-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }
  .case-title { font-weight: 600; font-size: 15px; }
  .case-meta { font-size: 12px; color: var(--muted); }
  .engine-block { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
  .engine-name { font-size: 13px; font-weight: 600; color: var(--warn); margin-bottom: 8px; }
  .triad { display: grid; grid-template-columns: repeat(3, minmax(140px, 200px)) 1fr; gap: 14px; align-items: start; }
  .img-box { background: #ffffff; border-radius: 6px; padding: 6px; text-align: center; border: 1px solid var(--border); }
  .img-box.dark { background: #0f172a; }
  .img-box img { width: 100%; height: auto; display: block; image-rendering: pixelated; }
  .img-cap { font-size: 11px; color: #334155; margin-top: 4px; font-weight: 600; }
  .img-box.dark .img-cap { color: var(--muted); }
  .metric-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 8px; }
  .m-cell { background: var(--panel2); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }
  .m-k { font-size: 11px; color: var(--muted); }
  .m-v { font-size: 14px; font-weight: 600; }
  @media (max-width: 900px) { .triad { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>Lokal Vectorizer AI — Benchmark Raporu (Faz 1 Baseline)</h1>
  <div class="subtitle">Otomatik <code>resvg</code> yeniden-rasterizasyon, fark haritası ve Vector IR yapısal metrikleri</div>
  <div class="badges">
    <span class="badge gate">MERGE KAPISI: "#,
    );
    html.push_str(&escape_html(&report.merge_gate_tier.to_uppercase()));
    html.push_str(" SET</span>");
    if let (Some(gen_id), Some(seed)) = (&report.synthetic_generator_id, report.synthetic_seed) {
        let _ = write!(
            html,
            "<span class=\"badge synth\">SENTETİK ALTIN SET: {} (seed={}, ML eğitiminden izole)</span>",
            escape_html(gen_id),
            seed
        );
    }
    html.push_str(
        r#"
  </div>
</header>
<main>
  <section>
    <h2>Özet Skorlar</h2>
    <table>
      <thead>
        <tr>
          <th>Katman (Tier)</th>
          <th>Motor</th>
          <th>Adet</th>
          <th>Ort. Kapsama Hatası ↓</th>
          <th>Ort. SSIM ↑</th>
          <th>Ort. Kenar F1 ↑</th>
          <th>Ort. Düğüm ↓</th>
          <th>Ort. Primitive Eşleşme ↑</th>
          <th>Ort. SVG Boyutu</th>
          <th>Ort. Süre (ms)</th>
        </tr>
      </thead>
      <tbody>
"#,
    );

    for s in &report.summaries {
        let prim = s
            .avg_primitive_match
            .map(|v| format!("{:.3}", v))
            .unwrap_or_else(|| "—".to_string());
        let tier_label = if s.tier == report.merge_gate_tier {
            format!("{} (MERGE GATE)", s.tier)
        } else {
            s.tier.clone()
        };
        let _ = writeln!(
            html,
            "        <tr><td>{}</td><td><strong>{}</strong></td><td>{}</td><td>{:.4}</td><td>{:.4}</td><td>{:.4}</td><td>{:.1}</td><td>{}</td><td>{:.0} B</td><td>{:.2}</td></tr>",
            escape_html(&tier_label),
            escape_html(&s.engine),
            s.count,
            s.avg_coverage_error,
            s.avg_ssim,
            s.avg_edge_f1,
            s.avg_node_count,
            prim,
            s.avg_svg_bytes,
            s.avg_runtime_ms
        );
    }

    html.push_str(
        r#"      </tbody>
    </table>
  </section>

  <section>
    <h2>Kategori Bazlı Kırılım</h2>
    <table>
      <thead>
        <tr>
          <th>Katman</th>
          <th>Kategori</th>
          <th>Motor</th>
          <th>Adet</th>
          <th>Kapsama Hatası ↓</th>
          <th>SSIM ↑</th>
          <th>Kenar F1 ↑</th>
          <th>Düğüm ↓</th>
          <th>Primitive ↑</th>
          <th>Süre (ms)</th>
        </tr>
      </thead>
      <tbody>
"#,
    );

    for cs in &report.category_summaries {
        let prim = cs
            .avg_primitive_match
            .map(|v| format!("{:.3}", v))
            .unwrap_or_else(|| "—".to_string());
        let _ = writeln!(
            html,
            "        <tr><td>{}</td><td>{}</td><td><strong>{}</strong></td><td>{}</td><td>{:.4}</td><td>{:.4}</td><td>{:.4}</td><td>{:.1}</td><td>{}</td><td>{:.2}</td></tr>",
            escape_html(&cs.tier),
            escape_html(&cs.category),
            escape_html(&cs.engine),
            cs.count,
            cs.avg_coverage_error,
            cs.avg_ssim,
            cs.avg_edge_f1,
            cs.avg_node_count,
            prim,
            cs.avg_runtime_ms
        );
    }

    html.push_str(
        r#"      </tbody>
    </table>
  </section>

  <section>
    <h2>Görsel Karşılaştırma (Kaynak | Çıktı | Fark Haritası)</h2>
    <div class="controls">
      <label>Katman:
        <select id="tierFilter" onchange="filterCases()">
          <option value="all">Tümü</option>
          <option value="real">real (Merge Gate)</option>
          <option value="synthetic">synthetic (Fast Feedback)</option>
        </select>
      </label>
      <label>Kategori:
        <select id="catFilter" onchange="filterCases()">
          <option value="all">Tümü</option>
        </select>
      </label>
      <label>Ara:
        <input id="searchBox" type="text" placeholder="id ara..." oninput="filterCases()" />
      </label>
    </div>
    <div id="casesContainer">
"#,
    );

    for c in &report.cases {
        let _ = writeln!(
            html,
            "      <div class=\"case-card\" data-tier=\"{}\" data-cat=\"{}\" data-id=\"{}\">",
            escape_html(&c.tier),
            escape_html(&c.category),
            escape_html(&c.id)
        );
        let _ = writeln!(
            html,
            "        <div class=\"case-head\"><div class=\"case-title\">[{}] {}</div><div class=\"case-meta\">kategori: {} · lisans: {}</div></div>",
            escape_html(&c.tier),
            escape_html(&c.id),
            escape_html(&c.category),
            escape_html(&c.license)
        );
        for ev in &c.evaluations {
            let m = &ev.metrics;
            let prim = m
                .primitive_match_score
                .map(|v| format!("{:.3}", v))
                .unwrap_or_else(|| "—".to_string());
            let _ = writeln!(html, "        <div class=\"engine-block\">");
            let _ = writeln!(
                html,
                "          <div class=\"engine-name\">Motor: {} (<a href=\"{}\" style=\"color:#38bdf8\">SVG</a>)</div>",
                escape_html(&ev.engine),
                escape_html(&ev.svg_rel)
            );
            html.push_str("          <div class=\"triad\">\n");
            let _ = writeln!(
                html,
                "            <div class=\"img-box\"><img src=\"{}\" loading=\"lazy\" /><div class=\"img-cap\">Kaynak</div></div>",
                escape_html(&c.reference_png_rel)
            );
            let _ = writeln!(
                html,
                "            <div class=\"img-box\"><img src=\"{}\" loading=\"lazy\" /><div class=\"img-cap\">{} Çıktı</div></div>",
                escape_html(&ev.rendered_png_rel),
                escape_html(&ev.engine)
            );
            let _ = writeln!(
                html,
                "            <div class=\"img-box dark\"><img src=\"{}\" loading=\"lazy\" /><div class=\"img-cap\">Fark Haritası</div></div>",
                escape_html(&ev.diff_png_rel)
            );
            html.push_str("            <div class=\"metric-grid\">\n");
            let items = [
                ("Kapsama Hatası", format!("{:.4}", m.mean_coverage_error)),
                ("SSIM", format!("{:.4}", m.ssim)),
                ("Kenar F1", format!("{:.4}", m.edge_f1)),
                ("Düğüm / Path", format!("{} / {}", m.node_count, m.path_count)),
                (
                    "Primitives (C/E/R/RR/P)",
                    format!(
                        "{}/{}/{}/{}/{}",
                        m.circle_count,
                        m.ellipse_count,
                        m.rect_count,
                        m.rounded_rect_count,
                        m.polygon_count
                    ),
                ),
                ("Primitive Eşleşme", prim),
                ("SVG Boyutu", format!("{} B", m.file_size_bytes)),
                ("Süre", format!("{:.2} ms", m.runtime_ms)),
            ];
            for (k, v) in items {
                let _ = writeln!(
                    html,
                    "              <div class=\"m-cell\"><div class=\"m-k\">{}</div><div class=\"m-v\">{}</div></div>",
                    k, v
                );
            }
            html.push_str("            </div>\n          </div>\n        </div>\n");
        }
        html.push_str("      </div>\n");
    }

    html.push_str(
        r#"    </div>
  </section>
</main>
<script>
  (function initFilters() {
    const cards = Array.from(document.querySelectorAll('.case-card'));
    const cats = Array.from(new Set(cards.map(c => c.dataset.cat))).sort();
    const sel = document.getElementById('catFilter');
    for (const cat of cats) {
      const opt = document.createElement('option');
      opt.value = cat;
      opt.textContent = cat;
      sel.appendChild(opt);
    }
  })();
  function filterCases() {
    const tier = document.getElementById('tierFilter').value;
    const cat = document.getElementById('catFilter').value;
    const q = document.getElementById('searchBox').value.trim().toLowerCase();
    for (const card of document.querySelectorAll('.case-card')) {
      const okTier = tier === 'all' || card.dataset.tier === tier;
      const okCat = cat === 'all' || card.dataset.cat === cat;
      const okQ = !q || card.dataset.id.toLowerCase().includes(q);
      card.style.display = (okTier && okCat && okQ) ? '' : 'none';
    }
  }
</script>
</body>
</html>
"#,
    );

    fs::write(out_dir.join("report.html"), html)?;
    Ok(())
}
