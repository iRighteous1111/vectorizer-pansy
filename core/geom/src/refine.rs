//! Super-resolved segmentation of flat artwork.
//!
//! A pixel at an edge is a blurred mixture of inks. Instead of deciding pixel by pixel, the ink
//! layout is reconstructed on a finer grid as the simplest one (shortest outlines) that gives
//! back the observed image after the measured blur. Strokes thinner than a pixel, small print
//! and the gaps inside letters come out in their true shape.
//!
//! Convex relaxation of the multi-ink problem, solved tile by tile with a primal-dual scheme.

type C3 = [f32; 3];

/// Reconstructed layout on the fine grid.
#[derive(Debug, Clone)]
pub struct Fine {
    pub width: usize,
    pub height: usize,
    pub scale: usize,
    pub labels: Vec<u16>,
    /// Runner-up ink and the shares (0..=255) of the winner and the runner-up.
    pub second: Vec<u16>,
    pub share: Vec<[u8; 2]>,
}

pub struct Task<'a> {
    pub width: usize,
    pub height: usize,
    /// Observed image and inks in the same linear working space.
    pub image: &'a [C3],
    pub inks: &'a [C3],
    /// First guess, one ink per pixel.
    pub guess: &'a [u16],
    /// Total edge softness (standard deviation in pixels, pixel aperture included).
    pub blur: f64,
    /// Noise level in working units.
    pub noise: f32,
}

/// Upsampling factor that keeps the fine grid at a workable size.
pub fn scale_for(w: usize, h: usize) -> usize {
    match w.max(h) {
        0..=420 => 6,
        421..=1700 => 4,
        1701..=2600 => 3,
        _ => 2,
    }
}

const CORE: usize = 24;
const MARGIN: usize = 6;

fn phi(x: f64) -> f64 {
    // Logistic-like approximation of the normal CDF (error < 2e-4 after normalisation).
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let d = 0.3989423 * (-x * x / 2.0).exp();
    let p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    if x > 0.0 { 1.0 - p } else { p }
}

/// Weights of the fine cells that make up one pixel, along one axis.
fn aperture(scale: usize, blur: f64) -> (isize, Vec<f32>) {
    let g = (blur * blur - 1.0 / 12.0).max(0.0025).sqrt();
    let r = ((0.5 + 3.0 * g) * scale as f64).ceil() as isize;
    let first = -r;
    let mut w: Vec<f64> = (first..scale as isize + r)
        .map(|f| {
            let d = (f as f64 + 0.5) / scale as f64 - 0.5;
            phi((d + 0.5) / g) - phi((d - 0.5) / g)
        })
        .collect();
    let s: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= s);
    (first, w.into_iter().map(|v| v as f32).collect())
}

struct Tile {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[inline(always)]
fn axpy(out: &mut [f32], k: f32, v: &[f32]) {
    for (o, x) in out.iter_mut().zip(v) {
        *o += k * x;
    }
}

/// `fine` (rows of width `fw`) -> pixels, separable. `tmp` holds one row per pixel row.
#[inline(always)]
fn down(fine: &[f32], fw: usize, t: &Tile, s: usize, ap: &(isize, Vec<f32>), tmp: &mut [f32], out: &mut [f32]) {
    let fh = t.h * s;
    for y in 0..t.h {
        let row = &mut tmp[y * fw..(y + 1) * fw];
        row.fill(0.0);
        let b = (y * s) as isize + ap.0;
        for (k, &c) in ap.1.iter().enumerate() {
            let yy = (b + k as isize).clamp(0, fh as isize - 1) as usize;
            axpy(row, c, &fine[yy * fw..(yy + 1) * fw]);
        }
        for x in 0..t.w {
            let b = (x * s) as isize + ap.0;
            out[y * t.w + x] = if b >= 0 && b as usize + ap.1.len() <= fw {
                dot(&row[b as usize..b as usize + ap.1.len()], &ap.1)
            } else {
                ap.1.iter().enumerate().map(|(k, c)| c * row[(b + k as isize).clamp(0, fw as isize - 1) as usize]).sum()
            };
        }
    }
}

/// Transpose of [`down`].
#[inline(always)]
fn up(px: &[f32], fw: usize, t: &Tile, s: usize, ap: &(isize, Vec<f32>), tmp: &mut [f32], out: &mut [f32]) {
    let fh = t.h * s;
    out.fill(0.0);
    for y in 0..t.h {
        let row = &mut tmp[y * fw..(y + 1) * fw];
        row.fill(0.0);
        for x in 0..t.w {
            let v = px[y * t.w + x];
            let b = (x * s) as isize + ap.0;
            if b >= 0 && b as usize + ap.1.len() <= fw {
                axpy(&mut row[b as usize..b as usize + ap.1.len()], v, &ap.1);
            } else {
                for (k, c) in ap.1.iter().enumerate() {
                    row[(b + k as isize).clamp(0, fw as isize - 1) as usize] += v * c;
                }
            }
        }
        let b = (y * s) as isize + ap.0;
        for (k, &c) in ap.1.iter().enumerate() {
            let yy = (b + k as isize).clamp(0, fh as isize - 1) as usize;
            axpy(&mut out[yy * fw..(yy + 1) * fw], c, row);
        }
    }
}

/// One dual ascent step for a share field, with the total variation ball of radius `lim`.
/// Dual fields are stored with one empty row above and one empty column to the left.
#[inline(always)]
fn dual_step(ub: &[f32], px: &mut [f32], py: &mut [f32], fw: usize, fh: usize, sigma: f32, lim: f32) {
    let w1 = fw + 1;
    for y in 0..fh {
        let row = &ub[y * fw..(y + 1) * fw];
        let below = if y + 1 == fh { row } else { &ub[(y + 1) * fw..(y + 2) * fw] };
        let qx = &mut px[(y + 1) * w1 + 1..(y + 2) * w1];
        let qy = &mut py[(y + 1) * w1 + 1..(y + 2) * w1];
        for x in 0..fw - 1 {
            let a = qx[x] + sigma * (row[x + 1] - row[x]);
            let b = qy[x] + sigma * (below[x] - row[x]);
            let m = (a * a + b * b).sqrt();
            let f = lim / if m > lim { m } else { lim };
            qx[x] = a * f;
            qy[x] = b * f;
        }
        let x = fw - 1;
        qy[x] = (qy[x] + sigma * (below[x] - row[x])).clamp(-lim, lim);
    }
}

/// Runs the body with AVX2 where the processor has it; the arithmetic is the same.
macro_rules! accelerated {
    ($name:ident, $body:ident, ($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn fast($($arg: $ty),*) -> $ret {
                    $body($($arg),*)
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: the required processor features were just checked.
                    return unsafe { fast($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

accelerated!(solve_pair, solve_pair_body, (task: &Task, t: &Tile, s: usize, ap: &(isize, Vec<f32>), iterations: usize, ids: [u16; 2]) -> TileOut);
accelerated!(solve_many, solve_many_body, (task: &Task, t: &Tile, s: usize, ap: &(isize, Vec<f32>), iterations: usize, ids: &[u16]) -> TileOut);

/// Euclidean projection onto the probability simplex.
fn simplex(v: &mut [f32]) {
    let k = v.len();
    // Inside a fill one ink leads by more than the whole range.
    let (mut top, mut next, mut at) = (f32::MIN, f32::MIN, 0);
    for (i, &x) in v.iter().enumerate() {
        if x > top {
            next = top;
            top = x;
            at = i;
        } else if x > next {
            next = x;
        }
    }
    if top - next >= 1.0 {
        v.fill(0.0);
        v[at] = 1.0;
        return;
    }
    let mut s = [0f32; 16];
    s[..k].copy_from_slice(v);
    s[..k].sort_unstable_by(|a, b| b.total_cmp(a));
    let (mut sum, mut th) = (0.0, 0.0);
    for (i, &x) in s[..k].iter().enumerate() {
        sum += x;
        let t = (sum - 1.0) / (i as f32 + 1.0);
        if x > t {
            th = t;
        }
    }
    v.iter_mut().for_each(|x| *x = (*x - th).max(0.0));
}

fn d2(a: C3, b: C3) -> f32 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum()
}

type TileOut = (Vec<u16>, Vec<u16>, Vec<[u8; 2]>);

/// Starting point: every pixel split between the two nearby inks that explain it best, then
/// interpolated. Partly covered pixels get their coverage on the side where it belongs.
fn start(task: &Task, t: &Tile, s: usize, ids: &[u16]) -> Vec<f32> {
    let k = ids.len();
    let (fw, fh) = (t.w * s, t.h * s);
    let mut coarse = vec![0f32; k * t.w * t.h];
    for y in 0..t.h {
        for x in 0..t.w {
            let (gx, gy) = (t.x0 + x, t.y0 + y);
            let p = task.image[gy * task.width + gx];
            let own = task.guess[gy * task.width + gx];
            let mut near = [false; 16];
            for yy in gy.saturating_sub(2)..=(gy + 2).min(task.height - 1) {
                for xx in gx.saturating_sub(2)..=(gx + 2).min(task.width - 1) {
                    let l = task.guess[yy * task.width + xx];
                    if let Some(q) = ids.iter().position(|&i| i == l) {
                        near[q] = true;
                    }
                }
            }
            let own = ids.iter().position(|&i| i == own).unwrap_or(0);
            let (mut err, mut best) = (d2(p, task.inks[ids[own] as usize]), (own, own, 1.0f32));
            for a in 0..k {
                for b in a + 1..k {
                    if !near[a] || !near[b] {
                        continue;
                    }
                    let (ca, cb) = (task.inks[ids[a] as usize], task.inks[ids[b] as usize]);
                    let l = d2(ca, cb).max(1.0);
                    let u = ((0..3).map(|c| (p[c] - cb[c]) * (ca[c] - cb[c])).sum::<f32>() / l).clamp(0.0, 1.0);
                    let q: C3 = std::array::from_fn(|c| cb[c] + u * (ca[c] - cb[c]));
                    let e = d2(p, q) + if a == own || b == own { 0.0 } else { 40.0 };
                    if e < err {
                        err = e;
                        best = (a, b, u);
                    }
                }
            }
            coarse[best.0 * t.w * t.h + y * t.w + x] += best.2;
            coarse[best.1 * t.w * t.h + y * t.w + x] += 1.0 - best.2;
        }
    }
    let mut u = vec![0f32; k * fw * fh];
    let split = |f: usize, n: usize| {
        let p = (f as f32 + 0.5) / s as f32 - 0.5;
        let a = p.floor().max(0.0) as usize;
        (a.min(n - 1), (a + 1).min(n - 1), (p - a as f32).clamp(0.0, 1.0))
    };
    for q in 0..k {
        let c = &coarse[q * t.w * t.h..(q + 1) * t.w * t.h];
        for y in 0..fh {
            let (y0, y1, v) = split(y, t.h);
            for x in 0..fw {
                let (x0, x1, h) = split(x, t.w);
                let top = c[y0 * t.w + x0] * (1.0 - h) + c[y0 * t.w + x1] * h;
                let bot = c[y1 * t.w + x0] * (1.0 - h) + c[y1 * t.w + x1] * h;
                u[q * fw * fh + y * fw + x] = top * (1.0 - v) + bot * v;
            }
        }
    }
    u
}

/// Every cell belongs to one ink in the end: this slowly rising push away from mixtures decides
/// where coverage inside a pixel goes when the data alone cannot.
fn decide(it: usize) -> f32 {
    0.07 * ((it as f32 - 40.0) / 40.0).clamp(0.0, 1.0)
}

/// Outline price for a unit contrast at the given noise level.
fn outline_price(noise: f32, contrast: f32) -> f32 {
    (0.018 + 0.9 * noise / contrast.max(1.0)).min(0.11)
}

/// Two inks: a single share field with perfectly conditioned data.
#[inline(always)]
fn solve_pair_body(task: &Task, t: &Tile, s: usize, ap: &(isize, Vec<f32>), iterations: usize, ids: [u16; 2]) -> TileOut {
    let (fw, fh) = (t.w * s, t.h * s);
    let n = fw * fh;
    let (a, b) = (task.inks[ids[0] as usize], task.inks[ids[1] as usize]);
    let dir: C3 = std::array::from_fn(|c| a[c] - b[c]);
    let len = dir.iter().map(|v| v * v).sum::<f32>().max(1.0);
    let mut obs = vec![0f32; t.w * t.h];
    for y in 0..t.h {
        for x in 0..t.w {
            let p = task.image[(t.y0 + y) * task.width + t.x0 + x];
            obs[y * t.w + x] = (0..3).map(|c| (p[c] - b[c]) * dir[c]).sum::<f32>() / len;
        }
    }
    let lim = 2.0 * outline_price(task.noise, len.sqrt());
    let sigma = 0.09f32;
    let tau = 1.0 / (0.5 + 8.0 * sigma);
    let gain = (s * s) as f32;
    let mut u = start(task, t, s, &ids);
    u.truncate(n);
    let mut ub = u.clone();
    let w1 = fw + 1;
    let mut px = vec![0f32; w1 * (fh + 1)];
    let mut py = vec![0f32; w1 * (fh + 1)];
    let mut grad = vec![0f32; n];
    let mut tmp = vec![0f32; t.h * fw];
    let mut res = vec![0f32; t.w * t.h];
    let mut old = Vec::new();
    for it in 0..iterations {
        let probe = it % 20 == 19;
        if probe {
            old.clone_from(&u);
        }
        let push = decide(it);
        down(&u, fw, t, s, ap, &mut tmp, &mut res);
        for (r, o) in res.iter_mut().zip(&obs) {
            *r = (*r - o) * gain;
        }
        up(&res, fw, t, s, ap, &mut tmp, &mut grad);
        for y in 0..fh {
            let r = y * fw..(y + 1) * fw;
            let above = &py[y * w1 + 1..(y + 1) * w1];
            let here = &py[(y + 1) * w1 + 1..(y + 2) * w1];
            let left = &px[(y + 1) * w1..(y + 2) * w1 - 1];
            let p = &px[(y + 1) * w1 + 1..(y + 2) * w1];
            let (uu, bb, g) = (&mut u[r.clone()], &mut ub[r.clone()], &grad[r]);
            for x in 0..fw {
                let v = uu[x] - tau * (g[x] - push * (2.0 * uu[x] - 1.0) - (p[x] - left[x] + here[x] - above[x]));
                let v = if v < 0.0 { 0.0 } else { v };
                let v = if v > 1.0 { 1.0 } else { v };
                bb[x] = 2.0 * v - uu[x];
                uu[x] = v;
            }
        }
        dual_step(&ub, &mut px, &mut py, fw, fh, sigma, lim);
        if probe && it > 90 && u.iter().zip(&old).all(|(a, b)| (a - b).abs() < 0.001) {
            break;
        }
    }
    let mut out: TileOut = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for v in u {
        let q = (v * 255.0).round() as u8;
        let w = (v < 0.5) as usize;
        out.0.push(ids[w]);
        out.1.push(ids[1 - w]);
        out.2.push(if w == 0 { [q, 255 - q] } else { [255 - q, q] });
    }
    out
}

fn solve(task: &Task, t: &Tile, s: usize, ap: &(isize, Vec<f32>), iterations: usize) -> TileOut {
    let (fw, fh) = (t.w * s, t.h * s);
    let n = fw * fh;
    let mut count: Vec<(u16, usize)> = Vec::new();
    for y in t.y0..t.y0 + t.h {
        for &l in &task.guess[y * task.width + t.x0..][..t.w] {
            match count.iter_mut().find(|c| c.0 == l) {
                Some(c) => c.1 += 1,
                None => count.push((l, 1)),
            }
        }
    }
    // Tiles whose own area is far from any edge need no solving.
    let cx = t.x0.next_multiple_of(CORE);
    let cy = t.y0.next_multiple_of(CORE);
    let l0 = task.guess[cy * task.width + cx];
    let reach = 4;
    let calm = (cy.saturating_sub(reach)..(cy + CORE + reach).min(task.height)).all(|y| {
        let r = cx.saturating_sub(reach)..(cx + CORE + reach).min(task.width);
        task.guess[y * task.width..][r].iter().all(|&l| l == l0)
    });
    if calm {
        return (vec![l0; n], vec![l0; n], vec![[255, 0]; n]);
    }
    count.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    count.truncate(12);
    let ids: Vec<u16> = count.iter().map(|c| c.0).collect();
    let k = ids.len();
    if k == 1 {
        return (vec![ids[0]; n], vec![ids[0]; n], vec![[255, 0]; n]);
    }
    // Only the part around the edges needs solving. Beyond it the inks just go on.
    let inner = busy(task, t);
    let part = match ids[..] {
        [a, b] => solve_pair(task, &inner, s, ap, iterations, [a, b]),
        _ => solve_many(task, &inner, s, ap, iterations, &ids),
    };
    if (inner.w, inner.h) == (t.w, t.h) {
        return part;
    }
    let mut out: TileOut = (Vec::with_capacity(n), Vec::with_capacity(n), vec![[255, 0]; n]);
    for y in 0..fh {
        out.0.extend((0..fw).map(|x| task.guess[(t.y0 + y / s) * task.width + t.x0 + x / s]));
    }
    out.1.clone_from(&out.0);
    let iw = inner.w * s;
    for y in 0..inner.h * s {
        let at = (y + (inner.y0 - t.y0) * s) * fw + (inner.x0 - t.x0) * s;
        out.0[at..at + iw].copy_from_slice(&part.0[y * iw..(y + 1) * iw]);
        out.1[at..at + iw].copy_from_slice(&part.1[y * iw..(y + 1) * iw]);
        out.2[at..at + iw].copy_from_slice(&part.2[y * iw..(y + 1) * iw]);
    }
    out
}

/// The part of a tile that has all its edges, with some room around them.
fn busy(task: &Task, t: &Tile) -> Tile {
    let (mut x0, mut y0, mut x1, mut y1) = (t.w, t.h, 0, 0);
    let at = |x: usize, y: usize| task.guess[(t.y0 + y) * task.width + t.x0 + x];
    for y in 0..t.h {
        for x in 0..t.w {
            if x + 1 < t.w && at(x, y) != at(x + 1, y) || y + 1 < t.h && at(x, y) != at(x, y + 1) {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 2), y1.max(y + 2));
            }
        }
    }
    let (x0, y0) = (x0.saturating_sub(MARGIN), y0.saturating_sub(MARGIN));
    Tile { x0: t.x0 + x0, y0: t.y0 + y0, w: (x1 + MARGIN).min(t.w) - x0, h: (y1 + MARGIN).min(t.h) - y0 }
}

#[inline(always)]
fn solve_many_body(task: &Task, t: &Tile, s: usize, ap: &(isize, Vec<f32>), iterations: usize, ids: &[u16]) -> TileOut {
    let (fw, fh) = (t.w * s, t.h * s);
    let n = fw * fh;
    let k = ids.len();

    // Colours centred and scaled so that the largest contrast in the tile is one.
    let raw: Vec<C3> = ids.iter().map(|&l| task.inks[l as usize]).collect();
    let mut big = 1.0f32;
    let mut near = vec![f32::MAX; k];
    for a in 0..k {
        for b in 0..k {
            if a != b {
                let d = d2(raw[a], raw[b]);
                big = big.max(d);
                near[a] = near[a].min(d);
            }
        }
    }
    let unit = 1.0 / big.sqrt();
    let mean: C3 = std::array::from_fn(|c| raw.iter().map(|r| r[c]).sum::<f32>() / k as f32);
    let col: Vec<C3> = raw.iter().map(|r| std::array::from_fn(|c| (r[c] - mean[c]) * unit)).collect();
    let mut obs = vec![vec![0f32; t.w * t.h]; 3];
    for y in 0..t.h {
        for x in 0..t.w {
            let p = task.image[(t.y0 + y) * task.width + t.x0 + x];
            for c in 0..3 {
                obs[c][y * t.w + x] = (p[c] - mean[c]) * unit;
            }
        }
    }
    // Outline price per ink, relative to its weakest contrast so faint strokes survive.
    let price: Vec<f32> = near
        .iter()
        .map(|&d| {
            let c = (d * unit * unit).max(0.004);
            c * outline_price(task.noise, d.sqrt())
        })
        .collect();

    let lip: f32 = col.iter().map(|c| c.iter().map(|v| v * v).sum::<f32>()).sum();
    let sigma = 0.06f32;
    let tau = 1.0 / (0.5 * lip + 8.0 * sigma);
    let mut u = start(task, t, s, ids);
    let mut ub = u.clone();
    let w1 = fw + 1;
    let m = w1 * (fh + 1);
    let mut px = vec![0f32; k * m];
    let mut py = vec![0f32; k * m];
    let mut tmp = vec![0f32; t.h * fw];
    let mut img = vec![0f32; n];
    let mut res = vec![0f32; t.w * t.h];
    let mut grad = vec![vec![0f32; n]; 3];
    let gain = (s * s) as f32;
    let mut row = vec![0f32; k * fw];
    let mut site = vec![0f32; k];
    let mut old = Vec::new();
    for it in 0..iterations {
        let probe = it % 20 == 19;
        if probe {
            old.clone_from(&u);
        }
        for c in 0..3 {
            img.fill(0.0);
            for q in 0..k {
                axpy(&mut img, col[q][c], &u[q * n..(q + 1) * n]);
            }
            down(&img, fw, t, s, ap, &mut tmp, &mut res);
            for (r, o) in res.iter_mut().zip(&obs[c]) {
                *r = (*r - o) * gain;
            }
            up(&res, fw, t, s, ap, &mut tmp, &mut grad[c]);
        }
        for y in 0..fh {
            let r = y * fw..(y + 1) * fw;
            for q in 0..k {
                let (px, py) = (&px[q * m..], &py[q * m..]);
                let above = &py[y * w1 + 1..(y + 1) * w1];
                let here = &py[(y + 1) * w1 + 1..(y + 2) * w1];
                let left = &px[(y + 1) * w1..(y + 2) * w1 - 1];
                let p = &px[(y + 1) * w1 + 1..(y + 2) * w1];
                let uu = &u[q * n + r.start..q * n + r.end];
                let (g0, g1, g2) = (&grad[0][r.clone()], &grad[1][r.clone()], &grad[2][r.clone()]);
                let c = col[q];
                let push = decide(it) * (near[q] * unit * unit).max(0.004);
                for (x, v) in row[q * fw..(q + 1) * fw].iter_mut().enumerate() {
                    let g = g0[x] * c[0] + g1[x] * c[1] + g2[x] * c[2];
                    *v = uu[x] - tau * (g - push * (2.0 * uu[x] - 1.0) - (p[x] - left[x] + here[x] - above[x]));
                }
            }
            for x in 0..fw {
                for q in 0..k {
                    site[q] = row[q * fw + x];
                }
                simplex(&mut site);
                for q in 0..k {
                    let j = q * n + y * fw + x;
                    ub[j] = 2.0 * site[q] - u[j];
                    u[j] = site[q];
                }
            }
        }
        for q in 0..k {
            dual_step(&ub[q * n..(q + 1) * n], &mut px[q * m..(q + 1) * m], &mut py[q * m..(q + 1) * m], fw, fh, sigma, price[q]);
        }
        if probe && it > 90 && u.iter().zip(&old).all(|(a, b)| (a - b).abs() < 0.0015) {
            break;
        }
    }

    let mut out: TileOut = (vec![0; n], vec![0; n], vec![[0; 2]; n]);
    for i in 0..n {
        let (mut a, mut b) = ((0usize, -1.0f32), (0usize, -1.0f32));
        for q in 0..k {
            let v = u[q * n + i];
            if v > a.1 {
                b = a;
                a = (q, v);
            } else if v > b.1 {
                b = (q, v);
            }
        }
        out.0[i] = ids[a.0];
        out.1[i] = ids[b.0];
        out.2[i] = [(a.1 * 255.0).round() as u8, (b.1 * 255.0).round() as u8];
    }
    out
}

pub fn reconstruct(task: &Task, scale: usize, iterations: usize) -> Fine {
    let (w, h) = (task.width, task.height);
    let ap = aperture(scale, task.blur);
    let (nx, ny) = (w.div_ceil(CORE), h.div_ceil(CORE));
    let tile_of = |k: usize| {
        let (cx, cy) = (k % nx * CORE, k / nx * CORE);
        let (x0, y0) = (cx.saturating_sub(MARGIN), cy.saturating_sub(MARGIN));
        let t = Tile { x0, y0, w: (cx + CORE + MARGIN).min(w) - x0, h: (cy + CORE + MARGIN).min(h) - y0 };
        (cx, cy, t)
    };
    let tiles = crate::relations::parallel(nx * ny, |k| {
        let (_, _, t) = tile_of(k);
        solve(task, &t, scale, &ap, iterations)
    });
    let (fw, fh) = (w * scale, h * scale);
    let mut f = Fine {
        width: fw,
        height: fh,
        scale,
        labels: vec![0; fw * fh],
        second: vec![0; fw * fh],
        share: vec![[0; 2]; fw * fh],
    };
    for (k, (l, sec, sh)) in tiles.into_iter().enumerate() {
        let (cx, cy, t) = tile_of(k);
        let tw = t.w * scale;
        let cw = ((cx + CORE).min(w) - cx) * scale;
        for y in cy * scale..(cy + CORE).min(h) * scale {
            let a = (y - t.y0 * scale) * tw + (cx - t.x0) * scale;
            let b = y * fw + cx * scale;
            f.labels[b..b + cw].copy_from_slice(&l[a..a + cw]);
            f.second[b..b + cw].copy_from_slice(&sec[a..a + cw]);
            f.share[b..b + cw].copy_from_slice(&sh[a..a + cw]);
        }
    }
    f
}

impl Fine {
    /// Lead of ink `a` over ink `b` at a fine cell, -1..1.
    fn lead(&self, i: usize, a: u16, b: u16) -> f64 {
        let of = |l: u16| {
            if self.labels[i] == l {
                self.share[i][0] as f64
            } else if self.second[i] == l {
                self.share[i][1] as f64
            } else {
                0.0
            }
        };
        (of(a) - of(b)) / 255.0
    }

    /// Gives islands smaller than `min` cells to the ink around them.
    /// So are islands up to `doubtful` cells that `real` does not vouch for; it gets the cells of
    /// the island, its ink and the ink around.
    pub fn drop_crumbs(&mut self, min: f64, doubtful: f64, real: impl Fn(&[usize], u16, u16) -> bool) {
        self.recolour(min.max(doubtful), |cells, own, around| {
            let b = around.iter().max_by_key(|a| a.1)?.0;
            ((cells.len() as f64) < min || !real(cells, own, b)).then_some(b)
        });
    }

    /// [`recolour_islands`] for the exact layout.
    pub fn recolour(&mut self, limit: f64, pick: impl Fn(&[usize], u16, &[(u16, usize)]) -> Option<u16>) {
        let changed = recolour_islands(&mut self.labels, self.width, limit, pick);
        changed.into_iter().for_each(|i| self.share[i] = [255, 0]);
    }

    /// Edge position between two neighbouring cells with inks `a` and `b`, as an offset from
    /// their shared border towards the second one.
    pub fn offset(&self, i: usize, j: usize, a: u16, b: u16) -> f64 {
        let (p, q) = (self.lead(i, a, b), self.lead(j, a, b));
        if p <= 0.0 || q >= 0.0 {
            return 0.0;
        }
        p / (p - q) - 0.5
    }
}

/// Asks `pick` for the ink of every island below `limit` cells. It gets the cells, their ink and
/// the inks around with the length of the shared border; `None` keeps the island. Returns the
/// cells that changed.
pub fn recolour_islands(labels: &mut [u16], w: usize, limit: f64, pick: impl Fn(&[usize], u16, &[(u16, usize)]) -> Option<u16>) -> Vec<usize> {
    let h = labels.len() / w;
    // Judged by the layout as it came, so that the order does not matter.
    let before = labels.to_vec();
    let mut seen = vec![false; w * h];
    let mut changed = Vec::new();
    for s in 0..w * h {
        if seen[s] {
            continue;
        }
        let l = before[s];
        let mut comp = vec![s];
        seen[s] = true;
        let mut around: Vec<(u16, usize)> = Vec::new();
        let mut q = 0;
        while q < comp.len() {
            let i = comp[q];
            q += 1;
            let (x, y) = (i % w, i / w);
            for j in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                .into_iter()
                .flatten()
            {
                if before[j] == l {
                    if !seen[j] {
                        seen[j] = true;
                        comp.push(j);
                    }
                } else if let Some(a) = around.iter_mut().find(|a| a.0 == before[j]) {
                    a.1 += 1;
                } else {
                    around.push((before[j], 1));
                }
            }
        }
        if (comp.len() as f64) < limit {
            if let Some(b) = pick(&comp, l, &around) {
                comp.iter().for_each(|&i| labels[i] = b);
                changed.extend(comp);
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small spot stays only if the picture vouches for it; a crumb goes either way.
    #[test]
    fn doubtful_spots_are_dropped() {
        let spots = |real: bool| {
            let mut f = Fine { width: 20, height: 20, scale: 1, labels: vec![0; 400], second: vec![0; 400], share: vec![[255, 0]; 400] };
            for i in [105, 106, 125, 126, 310] {
                f.labels[i] = 1;
            }
            f.drop_crumbs(2.0, 12.0, |cells, own, other| {
                assert_eq!((cells.len(), own, other), (4, 1, 0));
                real
            });
            f.labels.iter().filter(|&&l| l == 1).count()
        };
        assert_eq!((spots(true), spots(false)), (4, 0));
    }

    /// Three patches in a row that all ask for their right neighbour's ink: each gets the ink that
    /// neighbour had, in whatever order they are looked at.
    #[test]
    fn islands_are_judged_by_the_layout_as_it_came() {
        let row = [0u16, 0, 1, 1, 2, 2, 3, 3, 3];
        let pick = |cells: &[usize], own: u16, around: &[(u16, usize)]| (cells.len() == 2 && around.iter().any(|a| a.0 == own + 1)).then_some(own + 1);
        let mut there = row.to_vec();
        recolour_islands(&mut there, 9, 3.0, pick);
        let mut back: Vec<u16> = row.iter().rev().copied().collect();
        recolour_islands(&mut back, 9, 3.0, pick);
        back.reverse();
        assert_eq!(there, [1, 1, 2, 2, 3, 3, 3, 3, 3]);
        assert_eq!(there, back);
    }
}
