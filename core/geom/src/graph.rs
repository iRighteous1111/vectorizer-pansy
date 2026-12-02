use crate::palette::Palette;
use crate::segment::{subpixel_crossing, LabelMap, TRANSPARENT_LABEL};
use ir::{EngineConfig, Point, RasterImage};
use std::collections::{HashMap, VecDeque};

pub const OUTSIDE_LABEL: u16 = u16::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedEdge {
    pub edge_id: usize,
    pub forward: bool,
}

#[derive(Debug, Clone)]
pub struct GraphEdge {
    pub id: usize,
    pub left_label: u16,
    pub right_label: u16,
    pub points: Vec<Point>,
    pub is_closed: bool,
    pub touches_border: bool,
}

#[derive(Debug, Clone)]
pub struct RegionLoop {
    pub edges: Vec<SignedEdge>,
    pub area: f64,
    pub points: Vec<Point>,
    /// True if this loop borders transparent space or a skipped background region (so a hole must be cut via EvenOdd).
    pub must_cut: bool,
}

#[derive(Debug, Clone)]
pub struct Region {
    pub label: u16,
    pub area_px: usize,
    pub touches_border: bool,
    pub bbox_area: f64,
    pub outer: RegionLoop,
    pub holes: Vec<RegionLoop>,
}

#[derive(Debug, Clone)]
pub struct VectorGraph {
    pub width: usize,
    pub height: usize,
    pub edges: Vec<GraphEdge>,
    pub regions: Vec<Region>,
}

#[derive(Debug, Clone, Copy)]
struct UnitCrack {
    u: usize,
    v: usize,
    left_label: u16,
    right_label: u16,
    on_border: bool,
}

#[inline]
fn vid(vx: usize, vy: usize, w1: usize) -> usize {
    vy * w1 + vx
}

#[inline]
fn label_or_outside(lm: &LabelMap, x: isize, y: isize) -> u16 {
    if x < 0 || y < 0 || x >= lm.width as isize || y >= lm.height as isize {
        OUTSIDE_LABEL
    } else {
        lm.get(x as usize, y as usize)
    }
}

fn compute_displaced_vertices(
    img: &RasterImage,
    lm: &LabelMap,
    palette: &Palette,
    is_pixel_mode: bool,
) -> Vec<Point> {
    let w = lm.width;
    let h = lm.height;
    let w1 = w + 1;
    let mut pts = Vec::with_capacity(w1 * (h + 1));

    for vy in 0..=h {
        for vx in 0..=w {
            let base = Point::new(vx as f64, vy as f64);
            if is_pixel_mode || vx == 0 || vx == w || vy == 0 || vy == h {
                pts.push(base);
                continue;
            }

            let tl = lm.get(vx - 1, vy - 1);
            let tr = lm.get(vx, vy - 1);
            let bl = lm.get(vx - 1, vy);
            let br = lm.get(vx, vy);

            let mut uniq = [tl, 0, 0, 0];
            let mut ucnt = 1usize;
            for l in [tr, bl, br] {
                if !uniq[..ucnt].contains(&l) {
                    uniq[ucnt] = l;
                    ucnt += 1;
                }
            }

            // Pin uniform interiors and 3+/4-label junctions
            if ucnt != 2 {
                pts.push(base);
                continue;
            }

            let mut dx_sum = 0.0;
            let mut dx_n = 0usize;
            if tl != tr {
                dx_sum += subpixel_crossing(img, palette, vx - 1, vy - 1, tl, vx, vy - 1, tr, false);
                dx_n += 1;
            }
            if bl != br {
                dx_sum += subpixel_crossing(img, palette, vx - 1, vy, bl, vx, vy, br, false);
                dx_n += 1;
            }

            let mut dy_sum = 0.0;
            let mut dy_n = 0usize;
            if tl != bl {
                dy_sum += subpixel_crossing(img, palette, vx - 1, vy - 1, tl, vx - 1, vy, bl, false);
                dy_n += 1;
            }
            if tr != br {
                dy_sum += subpixel_crossing(img, palette, vx, vy - 1, tr, vx, vy, br, false);
                dy_n += 1;
            }

            let dx = if dx_n > 0 {
                (dx_sum / dx_n as f64).clamp(-0.48, 0.48)
            } else {
                0.0
            };
            let dy = if dy_n > 0 {
                (dy_sum / dy_n as f64).clamp(-0.48, 0.48)
            } else {
                0.0
            };

            pts.push(Point::new(vx as f64 + dx, vy as f64 + dy));
        }
    }

    pts
}

fn signed_area(pts: &[Point]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

fn bbox_area(pts: &[Point]) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for p in pts {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    (max_x - min_x).max(0.0) * (max_y - min_y).max(0.0)
}

struct ComponentRaw {
    label: u16,
    pixels: Vec<usize>,
    touches_border: bool,
    skipped: bool,
}

/// Builds a shared-edge Vector Graph from the labeled segmentation map.
pub fn build_vector_graph(
    img: &RasterImage,
    lm: &LabelMap,
    palette: &Palette,
    cfg: &EngineConfig,
) -> VectorGraph {
    let w = lm.width;
    let h = lm.height;
    let w1 = w + 1;
    let is_pixel_mode = cfg.profile == "pixel";

    let vertices = compute_displaced_vertices(img, lm, palette, is_pixel_mode);

    // 1. Collect all active undirected crack segments (u < v).
    let mut cracks: Vec<UnitCrack> = Vec::new();
    let mut edge_lookup: HashMap<(usize, usize), usize> = HashMap::new();
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); w1 * (h + 1)];

    // Horizontal cracks: (x, y) -> (x+1, y)
    for y in 0..=h {
        for x in 0..w {
            let up = label_or_outside(lm, x as isize, y as isize - 1);
            let dn = label_or_outside(lm, x as isize, y as isize);
            if up != dn {
                let u = vid(x, y, w1);
                let v = vid(x + 1, y, w1);
                let ci = cracks.len();
                cracks.push(UnitCrack {
                    u,
                    v,
                    left_label: up,
                    right_label: dn,
                    on_border: y == 0 || y == h,
                });
                edge_lookup.insert((u, v), ci);
                adj[u].push((v, ci));
                adj[v].push((u, ci));
            }
        }
    }

    // Vertical cracks: (x, y) -> (x, y+1)
    for y in 0..h {
        for x in 0..=w {
            let lt = label_or_outside(lm, x as isize - 1, y as isize);
            let rt = label_or_outside(lm, x as isize, y as isize);
            if lt != rt {
                let u = vid(x, y, w1);
                let v = vid(x, y + 1, w1);
                let ci = cracks.len();
                cracks.push(UnitCrack {
                    u,
                    v,
                    left_label: rt,
                    right_label: lt,
                    on_border: x == 0 || x == w,
                });
                edge_lookup.insert((u, v), ci);
                adj[u].push((v, ci));
                adj[v].push((u, ci));
            }
        }
    }

    // Identify junction vertices (degree != 2 or image border corners)
    let mut is_junction = vec![false; w1 * (h + 1)];
    for v in 0..adj.len() {
        if !adj[v].is_empty() && adj[v].len() != 2 {
            is_junction[v] = true;
        }
    }
    for (cx, cy) in [(0, 0), (w, 0), (0, h), (w, h)] {
        let v = vid(cx, cy, w1);
        if !adj[v].is_empty() {
            is_junction[v] = true;
        }
    }

    // 2. Trace canonical shared edges (each crack segment belongs to exactly 1 GraphEdge).
    let mut crack_used = vec![false; cracks.len()];
    let mut crack_to_edge: Vec<SignedEdge> = vec![
        SignedEdge {
            edge_id: 0,
            forward: true
        };
        cracks.len()
    ];
    let mut edges: Vec<GraphEdge> = Vec::new();

    // 2a. Open edges starting and ending at junction vertices
    for start_v in 0..adj.len() {
        if !is_junction[start_v] {
            continue;
        }
        for &(next_v, first_ci) in &adj[start_v] {
            if crack_used[first_ci] {
                continue;
            }
            let edge_id = edges.len();
            let first = cracks[first_ci];
            let (left_label, right_label) = if first.u == start_v {
                (first.left_label, first.right_label)
            } else {
                (first.right_label, first.left_label)
            };

            let mut pts = vec![vertices[start_v]];
            let mut touches_border = first.on_border;
            let mut segs: Vec<(usize, bool)> = Vec::new();

            let mut cur_v = start_v;
            let mut nxt_v = next_v;
            let mut cur_ci = first_ci;

            loop {
                crack_used[cur_ci] = true;
                let c = cracks[cur_ci];
                let fwd = c.u == cur_v;
                touches_border |= c.on_border;
                segs.push((cur_ci, fwd));
                pts.push(vertices[nxt_v]);

                if is_junction[nxt_v] || nxt_v == start_v {
                    break;
                }

                let step = adj[nxt_v]
                    .iter()
                    .copied()
                    .find(|&(_, ci)| !crack_used[ci]);
                match step {
                    Some((nn_v, nn_ci)) => {
                        cur_v = nxt_v;
                        nxt_v = nn_v;
                        cur_ci = nn_ci;
                    }
                    None => break,
                }
            }

            let is_closed = nxt_v == start_v && adj[start_v].len() == 2;
            for (ci, fwd) in segs {
                crack_to_edge[ci] = SignedEdge {
                    edge_id,
                    forward: fwd,
                };
            }
            edges.push(GraphEdge {
                id: edge_id,
                left_label,
                right_label,
                points: pts,
                is_closed,
                touches_border,
            });
        }
    }

    // 2b. Remaining pure closed loops (no junctions)
    for start_ci in 0..cracks.len() {
        if crack_used[start_ci] {
            continue;
        }
        let edge_id = edges.len();
        let first = cracks[start_ci];
        let start_v = first.u;
        let mut pts = vec![vertices[start_v]];
        let mut touches_border = first.on_border;
        let mut segs: Vec<(usize, bool)> = Vec::new();

        let mut cur_v = start_v;
        let mut nxt_v = first.v;
        let mut cur_ci = start_ci;

        loop {
            crack_used[cur_ci] = true;
            let c = cracks[cur_ci];
            let fwd = c.u == cur_v;
            touches_border |= c.on_border;
            segs.push((cur_ci, fwd));
            if nxt_v == start_v {
                break;
            }
            pts.push(vertices[nxt_v]);

            let step = adj[nxt_v]
                .iter()
                .copied()
                .find(|&(_, ci)| !crack_used[ci]);
            match step {
                Some((nn_v, nn_ci)) => {
                    cur_v = nxt_v;
                    nxt_v = nn_v;
                    cur_ci = nn_ci;
                }
                None => break,
            }
        }

        for (ci, fwd) in segs {
            crack_to_edge[ci] = SignedEdge {
                edge_id,
                forward: fwd,
            };
        }
        edges.push(GraphEdge {
            id: edge_id,
            left_label: first.left_label,
            right_label: first.right_label,
            points: pts,
            is_closed: true,
            touches_border,
        });
    }

    // 3. Connected component BFS: determine which components are skipped background vs kept shapes.
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    let mut raw_comps: Vec<ComponentRaw> = Vec::new();
    let mut is_skipped_bg = vec![false; w * h];

    for start in 0..(w * h) {
        if visited[start] {
            continue;
        }
        let label = lm.labels[start];
        visited[start] = true;
        queue.clear();
        let mut pixels = Vec::new();
        queue.push_back(start);

        let mut touches_border = false;
        while let Some(pos) = queue.pop_front() {
            pixels.push(pos);
            let x = pos % w;
            let y = pos / w;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }
            if x > 0 && !visited[pos - 1] && lm.labels[pos - 1] == label {
                visited[pos - 1] = true;
                queue.push_back(pos - 1);
            }
            if x + 1 < w && !visited[pos + 1] && lm.labels[pos + 1] == label {
                visited[pos + 1] = true;
                queue.push_back(pos + 1);
            }
            if y > 0 && !visited[pos - w] && lm.labels[pos - w] == label {
                visited[pos - w] = true;
                queue.push_back(pos - w);
            }
            if y + 1 < h && !visited[pos + w] && lm.labels[pos + w] == label {
                visited[pos + w] = true;
                queue.push_back(pos + w);
            }
        }

        let is_bg_color = palette.background_idx == Some(label as usize);
        let skipped = label == TRANSPARENT_LABEL
            || (is_bg_color && (touches_border || cfg.strip_background));

        if skipped {
            for &pos in &pixels {
                is_skipped_bg[pos] = true;
            }
        }

        raw_comps.push(ComponentRaw {
            label,
            pixels,
            touches_border,
            skipped,
        });
    }

    // 4. Trace boundary loops for every non-skipped component.
    let mut comp_mask = vec![false; w * h];
    let mut regions = Vec::new();

    for comp in raw_comps {
        if comp.skipped {
            continue;
        }

        for &pos in &comp.pixels {
            comp_mask[pos] = true;
        }

        // (u, v, dir, crack_idx, step_fwd, borders_skipped_bg)
        let mut dir_steps: Vec<(usize, usize, u8, usize, bool, bool)> = Vec::new();
        let mut out_map: HashMap<usize, Vec<usize>> = HashMap::new();

        for &pos in &comp.pixels {
            let x = pos % w;
            let y = pos / w;

            if y == 0 || !comp_mask[pos - w] {
                let u = vid(x, y, w1);
                let v = vid(x + 1, y, w1);
                let ci = edge_lookup[&(u, v)];
                let b_skip = y == 0 || is_skipped_bg[pos - w];
                let idx = dir_steps.len();
                dir_steps.push((u, v, 0, ci, true, b_skip));
                out_map.entry(u).or_default().push(idx);
            }
            if x + 1 == w || !comp_mask[pos + 1] {
                let u = vid(x + 1, y, w1);
                let v = vid(x + 1, y + 1, w1);
                let ci = edge_lookup[&(u, v)];
                let b_skip = x + 1 == w || is_skipped_bg[pos + 1];
                let idx = dir_steps.len();
                dir_steps.push((u, v, 1, ci, true, b_skip));
                out_map.entry(u).or_default().push(idx);
            }
            if y + 1 == h || !comp_mask[pos + w] {
                let u = vid(x, y + 1, w1);
                let v = vid(x + 1, y + 1, w1);
                let ci = edge_lookup[&(u, v)];
                let b_skip = y + 1 == h || is_skipped_bg[pos + w];
                let idx = dir_steps.len();
                dir_steps.push((v, u, 2, ci, false, b_skip));
                out_map.entry(v).or_default().push(idx);
            }
            if x == 0 || !comp_mask[pos - 1] {
                let u = vid(x, y, w1);
                let v = vid(x, y + 1, w1);
                let ci = edge_lookup[&(u, v)];
                let b_skip = x == 0 || is_skipped_bg[pos - 1];
                let idx = dir_steps.len();
                dir_steps.push((v, u, 3, ci, false, b_skip));
                out_map.entry(v).or_default().push(idx);
            }
        }

        for &pos in &comp.pixels {
            comp_mask[pos] = false;
        }

        let mut step_used = vec![false; dir_steps.len()];
        let mut loops: Vec<RegionLoop> = Vec::new();

        for pass in 0..2 {
            for start_si in 0..dir_steps.len() {
                if step_used[start_si] {
                    continue;
                }
                if pass == 0 && !is_junction[dir_steps[start_si].0] {
                    continue;
                }
                let mut cur_si = start_si;
                let start_v = dir_steps[start_si].0;
                let mut loop_pts: Vec<Point> = Vec::new();
                let mut signed_edges: Vec<SignedEdge> = Vec::new();
                let mut must_cut = false;

                loop {
                    step_used[cur_si] = true;
                    let (u, v, in_dir, ci, step_fwd, b_skip) = dir_steps[cur_si];
                    must_cut |= b_skip;
                    loop_pts.push(vertices[u]);

                    let ce = crack_to_edge[ci];
                    let se = SignedEdge {
                        edge_id: ce.edge_id,
                        forward: if step_fwd { ce.forward } else { !ce.forward },
                    };
                    if signed_edges.last().copied() != Some(se) {
                        signed_edges.push(se);
                    }

                    if v == start_v {
                        break;
                    }

                    let cands = match out_map.get(&v) {
                        Some(c) => c,
                        None => break,
                    };
                    let pref_order = [
                        (in_dir + 3) % 4,
                        in_dir,
                        (in_dir + 1) % 4,
                        (in_dir + 2) % 4,
                    ];
                    let mut chosen = None;
                    for &want_dir in &pref_order {
                        if let Some(&cand_si) = cands
                            .iter()
                            .find(|&&si| !step_used[si] && dir_steps[si].2 == want_dir)
                        {
                            chosen = Some(cand_si);
                            break;
                        }
                    }
                    match chosen {
                        Some(nsi) => cur_si = nsi,
                        None => break,
                    }
                }

                if signed_edges.len() > 1 && signed_edges.first() == signed_edges.last() {
                    signed_edges.pop();
                }

                let area = signed_area(&loop_pts);
                if loop_pts.len() >= 3 && area.abs() > 1e-4 {
                    loops.push(RegionLoop {
                        edges: signed_edges,
                        area,
                        points: loop_pts,
                        must_cut,
                    });
                }
            }
        }

        if loops.is_empty() {
            continue;
        }

        loops.sort_by(|a, b| b.area.partial_cmp(&a.area).unwrap_or(std::cmp::Ordering::Equal));
        let outer = loops.remove(0);
        // Only keep holes that border skipped background / transparent cutouts;
        // holes completely filled by opaque child shapes will be covered by those children cleanly.
        let holes: Vec<RegionLoop> = loops.into_iter().filter(|h| h.must_cut).collect();
        let b_area = bbox_area(&outer.points);

        regions.push(Region {
            label: comp.label,
            area_px: comp.pixels.len(),
            touches_border: comp.touches_border,
            bbox_area: b_area,
            outer,
            holes,
        });
    }

    regions.sort_by(|a, b| {
        b.bbox_area
            .partial_cmp(&a.bbox_area)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.area_px.cmp(&a.area_px))
    });

    VectorGraph {
        width: w,
        height: h,
        edges,
        regions,
    }
}
