use crate::palette::Palette;
use crate::segment::{crack_isoline_point, LabelMap, TRANSPARENT_LABEL};
use ir::{EngineConfig, Point, RasterImage};
use crate::HashMap;
use std::collections::VecDeque;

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
fn coords(v: usize, w1: usize) -> (usize, usize) {
    (v % w1, v / w1)
}

#[inline]
fn grid_point(v: usize, w1: usize) -> Point {
    let (vx, vy) = coords(v, w1);
    Point::new(vx as f64, vy as f64)
}

#[inline]
fn label_or_outside(lm: &LabelMap, x: isize, y: isize) -> u16 {
    if x < 0 || y < 0 || x >= lm.width as isize || y >= lm.height as isize {
        OUTSIDE_LABEL
    } else {
        lm.get(x as usize, y as usize)
    }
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

/// Whether one of the points, sorted from top to bottom, lies inside the outline.
fn encloses_any(outline: &[Point], points: &[Point]) -> bool {
    let range = |v: fn(&Point) -> f64| outline.iter().map(v).fold((f64::MAX, f64::MIN), |r, v| (r.0.min(v), r.1.max(v)));
    let ((x0, x1), (y0, y1)) = (range(|p| p.x), range(|p| p.y));
    let first = points.partition_point(|p| p.y < y0);
    points[first..].iter().take_while(|p| p.y <= y1).any(|&p| p.x >= x0 && p.x <= x1 && encloses(outline, p))
}

fn encloses(outline: &[Point], p: Point) -> bool {
    let mut inside = false;
    for (k, b) in outline.iter().enumerate() {
        let a = outline[(k + outline.len() - 1) % outline.len()];
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) {
            inside = !inside;
        }
    }
    inside
}

fn push_dedup(out: &mut Vec<Point>, p: Point) {
    if let Some(&last) = out.last() {
        if (last.x - p.x).hypot(last.y - p.y) < 1e-3 {
            return;
        }
    }
    out.push(p);
}

/// Converts a sequence of directed grid crack steps `(u, v)` into smooth Marching-Squares
/// 0.5-isoline points while preserving crisp 90° box corners (axis-aligned runs >= 2 on both sides).
fn cracks_to_isoline_points(
    steps: &[(usize, usize)],
    seg_cis: &[usize],
    is_closed: bool,
    w1: usize,
    lm: &LabelMap,
    crack_iso: &[(Point, bool, bool)],
    junction_pts: &[Point],
    is_pixel_mode: bool,
    allow_filter_risers: bool,
) -> Vec<Point> {
    if steps.is_empty() {
        return Vec::new();
    }

    if is_pixel_mode {
        let mut pts = Vec::with_capacity(steps.len() + 1);
        for &(u, _) in steps {
            pts.push(grid_point(u, w1));
        }
        if !is_closed {
            pts.push(grid_point(steps[steps.len() - 1].1, w1));
        }
        return pts;
    }

    if let Some(fine) = &lm.fine {
        let st: Vec<_> = steps.iter().map(|&(u, v)| (coords(u, w1), coords(v, w1))).collect();
        return crate::flat::precise_points(&st, is_closed, fine);
    }

    let m = steps.len();
    let mut mids = Vec::with_capacity(m);
    let mut crisps = Vec::with_capacity(m);
    let mut is_horiz = Vec::with_capacity(m);

    for &ci in seg_cis {
        let (pt, crisp, horiz) = crack_iso[ci];
        mids.push(pt);
        crisps.push(crisp);
        is_horiz.push(horiz);
    }

    // Precompute run lengths of identical crack orientation ending at `k` and starting at `k`.
    let mut run_ending = vec![1usize; m];
    let mut run_starting = vec![1usize; m];
    for k in 1..m {
        if is_horiz[k] == is_horiz[k - 1] {
            run_ending[k] = run_ending[k - 1] + 1;
        }
    }
    for k in (0..m.saturating_sub(1)).rev() {
        if is_horiz[k] == is_horiz[k + 1] {
            run_starting[k] = run_starting[k + 1] + 1;
        }
    }
    if is_closed && m >= 2 && is_horiz[0] == is_horiz[m - 1] {
        // Handle cyclic run wrap-around when checking corner between m-1 and 0
        let total = (run_ending[m - 1] + run_starting[0]).min(m);
        if run_ending[m - 1] < m {
            run_ending[m - 1] = total;
            run_starting[0] = total;
        }
    }

    let mut pts = Vec::with_capacity(m + 4);
    if !is_closed {
        // Pin start junction vertex to its canonical sub-pixel position so shared edges stay watertight without V-notches.
        pts.push(junction_pts[steps[0].0]);
    }

    let filter_risers = allow_filter_risers && m >= 6;
    let reach = 2usize;

    for k in 0..m {
        let next_k = if k + 1 < m {
            Some(k + 1)
        } else if is_closed && m > 1 {
            Some(0)
        } else {
            None
        };
        let prev_k = if k > 0 {
            Some(k - 1)
        } else if is_closed && m > 1 {
            Some(m - 1)
        } else {
            None
        };
        let at_box_corner = (next_k.is_some_and(|nk| {
            is_horiz[k] != is_horiz[nk]
                && crisps[k]
                && crisps[nk]
                && run_ending[k] >= 4
                && run_starting[nk] >= 4
        })) || (prev_k.is_some_and(|pk| {
            is_horiz[pk] != is_horiz[k]
                && crisps[pk]
                && crisps[k]
                && run_ending[pk] >= 4
                && run_starting[k] >= 4
        }));

        let mut emit_mid = true;
        if filter_risers && !at_box_corner {
            let (i0, i1) = if is_closed {
                ((k + m - reach) % m, (k + reach) % m)
            } else {
                (k.saturating_sub(reach), (k + reach).min(m - 1))
            };
            let (sx, sy) = coords(steps[i0].0, w1);
            let (ex_p, ey_p) = coords(steps[i1].1, w1);
            let ex = (ex_p as f64 - sx as f64).abs();
            let ey = (ey_p as f64 - sy as f64).abs();
            if (is_horiz[k] && ey > 1.8 * ex) || (!is_horiz[k] && ex > 1.8 * ey) {
                emit_mid = false;
            }
        }
        if emit_mid {
            push_dedup(&mut pts, mids[k]);
        }
        if let Some(nk) = next_k {
            if is_horiz[k] != is_horiz[nk]
                && crisps[k]
                && crisps[nk]
                && run_ending[k] >= 4
                && run_starting[nk] >= 4
            {
                // Preserve crisp 90-degree box corner at grid vertex `steps[k].1`
                push_dedup(&mut pts, grid_point(steps[k].1, w1));
            }
        }
    }

    if !is_closed {
        // Pin end junction vertex to its canonical sub-pixel position.
        push_dedup(&mut pts, junction_pts[steps[m - 1].1]);
    } else if pts.len() >= 2 {
        let first = pts[0];
        let last = pts[pts.len() - 1];
        if (first.x - last.x).hypot(first.y - last.y) < 1e-3 {
            pts.pop();
        }
    }

    pts
}

struct ComponentRaw {
    label: u16,
    pixels: Vec<usize>,
    touches_border: bool,
    skipped: bool,
}

/// Builds a shared-edge Vector Graph with Marching-Squares 0.5-isoline boundaries.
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

    // 1. Collect all active undirected crack segments (u < v).
    let mut cracks: Vec<UnitCrack> = Vec::new();
    let mut edge_lookup: HashMap<(usize, usize), usize> = Default::default();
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

    // Precompute crack sub-pixel midpoints and canonical sub-pixel junction positions so
    // T-junctions lie on the true sub-pixel edge instead of snapping to integer grid corners.
    let mut crack_iso: Vec<(Point, bool, bool)> = Vec::new();
    let mut junction_pts: Vec<Point> = (0..w1 * (h + 1)).map(|v| grid_point(v, w1)).collect();
    if !is_pixel_mode && lm.fine.is_none() {
        crack_iso = cracks
            .iter()
            .map(|c| {
                let (ux, uy) = coords(c.u, w1);
                let (vx, vy) = coords(c.v, w1);
                let (pt, crisp) = crack_isoline_point(img, lm, palette, ux, uy, vx, vy, false);
                (pt, crisp, uy == vy)
            })
            .collect();
        for v in 0..adj.len() {
            if !is_junction[v] {
                continue;
            }
            let (vx, vy) = coords(v, w1);
            let (mut sx, mut nx) = (0.0f64, 0u32);
            let (mut sy, mut ny) = (0.0f64, 0u32);
            for &(_, ci) in &adj[v] {
                let (pt, _, horiz) = crack_iso[ci];
                if horiz {
                    sy += pt.y - vy as f64;
                    ny += 1;
                } else {
                    sx += pt.x - vx as f64;
                    nx += 1;
                }
            }
            let jx = if vx == 0 || vx == w || nx == 0 {
                vx as f64
            } else {
                vx as f64 + (sx / nx as f64).clamp(-0.48, 0.48)
            };
            let jy = if vy == 0 || vy == h || ny == 0 {
                vy as f64
            } else {
                vy as f64 + (sy / ny as f64).clamp(-0.48, 0.48)
            };
            junction_pts[v] = Point::new(jx, jy);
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

            let mut steps: Vec<(usize, usize)> = Vec::new();
            let mut seg_cis: Vec<usize> = Vec::new();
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
                seg_cis.push(cur_ci);
                steps.push((cur_v, nxt_v));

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
            let pts = cracks_to_isoline_points(&steps, &seg_cis, is_closed, w1, lm, &crack_iso, &junction_pts, is_pixel_mode, !palette.exact);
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
        let mut steps: Vec<(usize, usize)> = Vec::new();
        let mut seg_cis: Vec<usize> = Vec::new();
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
            seg_cis.push(cur_ci);
            steps.push((cur_v, nxt_v));

            if nxt_v == start_v {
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

        let pts = cracks_to_isoline_points(&steps, &seg_cis, true, w1, lm, &crack_iso, &junction_pts, is_pixel_mode, !palette.exact);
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
            || palette.clear_idx == Some(label as usize)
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

    // 4. Trace boundary loops for every non-skipped component and assemble isoline points from canonical GraphEdges.
    let mut comp_mask = vec![false; w * h];
    let mut regions = Vec::new();
    // A spot inside every enclosed gap of the picture, from top to bottom.
    let mut gaps: Vec<Point> = raw_comps
        .iter()
        .filter(|c| c.skipped && !c.touches_border)
        .map(|c| c.pixels[c.pixels.len() / 2])
        .map(|pos| Point::new((pos % w) as f64 + 0.5, (pos / w) as f64 + 0.5))
        .collect();
    gaps.sort_by(|a, b| a.y.total_cmp(&b.y));

    for comp in raw_comps {
        if comp.skipped {
            continue;
        }

        for &pos in &comp.pixels {
            comp_mask[pos] = true;
        }

        // (u, v, dir, crack_idx, step_fwd, borders_skipped_bg)
        let mut dir_steps: Vec<(usize, usize, u8, usize, bool, bool)> = Vec::new();
        let mut out_map: HashMap<usize, Vec<usize>> = Default::default();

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
                let mut signed_edges: Vec<SignedEdge> = Vec::new();
                let mut must_cut = false;

                loop {
                    step_used[cur_si] = true;
                    let (_u, v, in_dir, ci, step_fwd, b_skip) = dir_steps[cur_si];
                    must_cut |= b_skip;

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

                // Assemble isoline contour points directly from canonical GraphEdges
                let mut loop_pts: Vec<Point> = Vec::new();
                for se in &signed_edges {
                    let e_pts = &edges[se.edge_id].points;
                    if se.forward {
                        for &p in e_pts {
                            push_dedup(&mut loop_pts, p);
                        }
                    } else {
                        for &p in e_pts.iter().rev() {
                            push_dedup(&mut loop_pts, p);
                        }
                    }
                }
                if loop_pts.len() >= 2 {
                    let first = loop_pts[0];
                    let last = loop_pts[loop_pts.len() - 1];
                    if (first.x - last.x).hypot(first.y - last.y) < 1e-3 {
                        loop_pts.pop();
                    }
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
        // A hole filled by other regions may stay covered, unless a gap further in must show
        // through all of them: rings within rings.
        let holes: Vec<RegionLoop> =
            loops.into_iter().filter(|h| h.must_cut || encloses_any(&h.points, &gaps)).collect();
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
