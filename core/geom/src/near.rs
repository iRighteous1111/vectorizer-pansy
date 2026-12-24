//! Finds the closest segment of a long polyline without looking at all of them.

use ir::Point;

/// A grid over a polyline that lists the segments passing through each cell. Queries give exactly
/// the same answer as checking every segment in order.
pub struct SegmentGrid {
    x0: f64,
    y0: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    /// Segments of cell `c` are `items[start[c]..start[c + 1]]`; empty for short polylines.
    start: Vec<u32>,
    items: Vec<u32>,
}

impl SegmentGrid {
    pub fn new(poly: &[Point]) -> Self {
        let n = poly.len().saturating_sub(1);
        let mut g = SegmentGrid { x0: 0.0, y0: 0.0, cell: 1.0, nx: 0, ny: 0, start: Vec::new(), items: Vec::new() };
        if n < 48 {
            return g;
        }
        let (mut x1, mut y1) = (f64::MIN, f64::MIN);
        (g.x0, g.y0) = (f64::MAX, f64::MAX);
        for p in poly {
            g.x0 = g.x0.min(p.x);
            g.y0 = g.y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
        }
        let (w, h) = (x1 - g.x0, y1 - g.y0);
        // About as many cells as segments, whatever the outline's proportions.
        g.cell = ((w * h) / n as f64).sqrt().max(w.max(h) / n as f64).max(1e-6);
        g.nx = (w / g.cell) as usize + 1;
        g.ny = (h / g.cell) as usize + 1;
        let mut cells: Vec<(u32, u32)> = Vec::with_capacity(2 * n);
        for k in 0..n {
            g.cells_of(poly[k], poly[k + 1], |c| cells.push((c as u32, k as u32)));
        }
        g.start = vec![0; g.nx * g.ny + 1];
        cells.iter().for_each(|c| g.start[c.0 as usize + 1] += 1);
        (0..g.nx * g.ny).for_each(|c| g.start[c + 1] += g.start[c]);
        let mut at = g.start.clone();
        g.items = vec![0; cells.len()];
        for (c, k) in cells {
            g.items[at[c as usize] as usize] = k;
            at[c as usize] += 1;
        }
        g
    }

    /// Cells touched by a segment, row by row, with a hair of overlap against rounding.
    fn cells_of(&self, a: Point, b: Point, mut f: impl FnMut(usize)) {
        let eps = 1e-6 * self.cell;
        let column = |x: f64| (((x - self.x0) / self.cell).max(0.0) as usize).min(self.nx - 1);
        let row = |y: f64| (((y - self.y0) / self.cell).max(0.0) as usize).min(self.ny - 1);
        for r in row(a.y.min(b.y) - eps)..=row(a.y.max(b.y) + eps) {
            let (lo, hi) = (self.y0 + r as f64 * self.cell - eps, self.y0 + (r + 1) as f64 * self.cell + eps);
            let (mut t0, mut t1) = (0.0f64, 1.0f64);
            let dy = b.y - a.y;
            if dy.abs() > 1e-12 {
                let (p, q) = ((lo - a.y) / dy, (hi - a.y) / dy);
                t0 = t0.max(p.min(q));
                t1 = t1.min(p.max(q));
            }
            let (xa, xb) = (a.x + (b.x - a.x) * t0, a.x + (b.x - a.x) * t1);
            for c in column(xa.min(xb) - eps)..=column(xa.max(xb) + eps) {
                f(r * self.nx + c);
            }
        }
    }

    /// Index of the segment with the smallest squared distance, the first one on a tie.
    /// `squared` gives the squared distance of a segment from `p`, infinity to leave it out.
    pub fn nearest(&self, p: Point, segments: usize, squared: impl Fn(usize) -> f64) -> Option<usize> {
        let mut best = (f64::INFINITY, usize::MAX);
        let look = |k: usize, best: &mut (f64, usize)| {
            let d = squared(k);
            if d < best.0 || (d == best.0 && k < best.1) {
                *best = (d, k);
            }
        };
        // Cell numbers of points absurdly far away would not fit an integer.
        let reach = ((p.x - self.x0) / self.cell).abs().max(((p.y - self.y0) / self.cell).abs());
        if self.start.is_empty() || reach.is_nan() || reach > 1e9 {
            (0..segments).for_each(|k| look(k, &mut best));
            return best.0.is_finite().then_some(best.1);
        }
        let (cx, cy) = (((p.x - self.x0) / self.cell).floor() as i64, ((p.y - self.y0) / self.cell).floor() as i64);
        let (nx, ny) = (self.nx as i64, self.ny as i64);
        let outside = |c: i64, n: i64| if c < 0 { -c } else { (c - n + 1).max(0) };
        let far = |c: i64, n: i64| c.abs().max((n - 1 - c).abs());
        for ring in outside(cx, nx).max(outside(cy, ny))..=far(cx, nx).max(far(cy, ny)) {
            let mut cell = |x: i64, y: i64| {
                let c = (y * nx + x) as usize;
                for &k in &self.items[self.start[c] as usize..self.start[c + 1] as usize] {
                    look(k as usize, &mut best);
                }
            };
            for y in (cy - ring).max(0)..=(cy + ring).min(ny - 1) {
                if (y - cy).abs() == ring {
                    ((cx - ring).max(0)..=(cx + ring).min(nx - 1)).for_each(|x| cell(x, y));
                } else {
                    [cx - ring, cx + ring].into_iter().filter(|x| (0..nx).contains(x)).for_each(|x| cell(x, y));
                }
            }
            // Everything not looked at yet is at least `ring` whole cells away.
            if best.0 < (ring as f64 * self.cell).powi(2) {
                break;
            }
        }
        best.0.is_finite().then_some(best.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn squared(p: Point, a: Point, b: Point) -> f64 {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let l = dx * dx + dy * dy;
        let t = if l > 0.0 { (((p.x - a.x) * dx + (p.y - a.y) * dy) / l).clamp(0.0, 1.0) } else { 0.0 };
        (p.x - a.x - dx * t).powi(2) + (p.y - a.y - dy * t).powi(2)
    }

    #[test]
    fn finds_the_same_segment_as_checking_all() {
        let mut seed = 7u64;
        let mut rnd = |scale: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 * scale
        };
        // A wavy loop, a random tangle with long segments, a straight line and a repeated point.
        let mut polys: Vec<Vec<Point>> = vec![
            (0..=900).map(|k| k as f64 * 0.00698).map(|a| Point::new((200.0 + 30.0 * (9.0 * a).sin()) * a.cos(), 90.0 * a.sin())).collect(),
            (0..200).map(|_| Point::new(rnd(500.0), rnd(40.0))).collect(),
            (0..100).map(|k| Point::new(k as f64, 5.0)).collect(),
        ];
        polys.push(vec![Point::new(3.0, 4.0); 80]);
        for poly in &polys {
            let grid = SegmentGrid::new(poly);
            for k in 0..400 {
                let p = if k == 0 { Point::new(-1e20, 0.0) } else { Point::new(rnd(900.0) - 300.0, rnd(600.0) - 300.0) };
                let d = |k: usize| squared(p, poly[k], poly[k + 1]);
                let all = (0..poly.len() - 1).fold((f64::INFINITY, 0), |b, k| if d(k) < b.0 { (d(k), k) } else { b }).1;
                assert_eq!(grid.nearest(p, poly.len() - 1, d), Some(all));
            }
        }
    }
}
