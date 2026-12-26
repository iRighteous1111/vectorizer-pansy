//! The network that reads a picture: small, soft and compressed in, four times larger and crisp
//! out. It also marks the borders between colours, which taught it to keep them in place. Trained by `ml/reader`.
//!
//! Plain convolutions, written for the processor: values lie pixel by pixel with all channels
//! together, and sixteen output channels of six pixels are summed up at a time.

use std::sync::OnceLock;

/// The picture goes on beyond its frame with the colours it ends with: with nothing around them,
/// the outermost pixels would be read as next to black.
const FRAME: usize = 16;
/// Edge of the squares a large picture is read in, and how far they overlap.
const TILE: usize = 448;
const OVERLAP: usize = 32;
pub const SCALE: usize = 4;

/// Values of a layer: rows of pixels, each with `c` channels.
struct Map {
    w: usize,
    h: usize,
    c: usize,
    v: Vec<f32>,
}

/// Memory of maps that are done with. Asking the system for it again takes longer than the sums.
#[derive(Default)]
struct Pool(Vec<Vec<f32>>);

impl Pool {
    /// A map with whatever values were left in the memory.
    fn map(&mut self, w: usize, h: usize, c: usize) -> Map {
        let n = w * h * c;
        let fit = (0..self.0.len()).filter(|&k| self.0[k].capacity() >= n).min_by_key(|&k| self.0[k].capacity());
        if fit.is_none() {
            // Squares only grow from the first one on. What is too small now would never be used again.
            let largest = (0..self.0.len()).max_by_key(|&k| self.0[k].capacity());
            largest.into_iter().for_each(|k| drop(self.0.swap_remove(k)));
        }
        let mut v = fit.map_or_else(|| Vec::with_capacity(n), |k| self.0.swap_remove(k));
        v.resize(n, 0.0);
        Map { w, h, c, v }
    }

    fn done(&mut self, m: Map) {
        self.0.push(m.v);
    }
}

const WIDE: usize = 16;

/// A convolution with square kernels of `k` pixels.
struct Conv {
    k: usize,
    input: usize,
    output: usize,
    /// Blocks of sixteen outputs; in each by kernel row, kernel column and input channel.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

/// Splits rows of a map among the processors.
fn by_rows(out: &mut Map, threads: usize, work: impl Fn(usize, &mut [f32]) + Sync) {
    let row = out.w * out.c;
    let part = out.h.div_ceil(threads.max(1) * 3).max(1);
    let next = std::sync::Mutex::new(out.v.chunks_mut(part * row).enumerate());
    let run = || loop {
        let Some((k, rows)) = next.lock().unwrap().next() else { break };
        rows.chunks_mut(row).enumerate().for_each(|(y, r)| work(k * part + y, r));
    };
    std::thread::scope(|s| {
        (1..threads).for_each(|_| {
            s.spawn(run);
        });
        run();
    });
}

/// `n` (up to six) neighbouring pixels of sixteen output channels. `src` holds for every kernel
/// row the start of its values for the first of the pixels.
#[inline(always)]
fn block<const N: usize>(src: &[&[f32]], step: usize, taps: usize, weight: &[f32], bias: &[f32], relu: bool, out: &mut [f32], stride: usize, left: usize) {
    let mut acc = [[0f32; WIDE]; N];
    acc.iter_mut().for_each(|a| a.copy_from_slice(&bias[..WIDE]));
    for (row, w) in src.iter().zip(weight.chunks_exact(taps * WIDE)) {
        let row = &row[..(N - 1) * step + taps];
        for (t, w) in w.chunks_exact(WIDE).enumerate() {
            let w: &[f32; WIDE] = w.try_into().unwrap();
            for (n, a) in acc.iter_mut().enumerate() {
                let x = row[n * step + t];
                let x = if relu { x.max(0.0) } else { x };
                for q in 0..WIDE {
                    a[q] += x * w[q];
                }
            }
        }
    }
    for (n, a) in acc.iter().enumerate() {
        let len = WIDE.min(left);
        out[n * stride..][..len].copy_from_slice(&a[..len]);
    }
}

/// Calls `kernel` for groups of pixels: kernel(rows at the first pixel, weights, biases, output,
/// channels to write), once for six pixels and once for a single one.
#[inline(always)]
fn along(c: &Conv, src: &[&[f32]], stride: usize, out: &mut [f32], mut kernel: impl FnMut(usize, &[&[f32]], &[f32], &[f32], &mut [f32], usize)) {
    let (step, taps) = (stride * c.input, c.k * c.input);
    let n = out.len() / c.output;
    let size = c.k * taps * WIDE;
    for b in 0..c.output.div_ceil(WIDE) {
        let (weight, bias) = (&c.weight[b * size..(b + 1) * size], &c.bias[b * WIDE..(b + 1) * WIDE]);
        let left = (c.output - b * WIDE).min(WIDE);
        let mut x = 0;
        let mut rows: [&[f32]; 3] = [&[]; 3];
        while x < n {
            (0..c.k).for_each(|k| rows[k] = &src[k][x * step..]);
            let some = if x + 6 <= n { 6 } else { 1 };
            kernel(some, &rows[..c.k], weight, bias, &mut out[x * c.output + b * WIDE..], left);
            x += some;
        }
    }
}

fn line_plain(c: &Conv, src: &[&[f32]], stride: usize, relu: bool, out: &mut [f32]) {
    let (step, taps) = (stride * c.input, c.k * c.input);
    along(c, src, stride, out, |some, rows, weight, bias, out, left| {
        if some == 6 {
            block::<6>(rows, step, taps, weight, bias, relu, out, c.output, left);
        } else {
            block::<1>(rows, step, taps, weight, bias, relu, out, c.output, left);
        }
    });
}

/// The same as [`block`] in the processor's own terms: twelve sums stay in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn block_fast<const N: usize>(src: &[&[f32]], step: usize, taps: usize, weight: &[f32], bias: &[f32], relu: bool, out: &mut [f32], stride: usize, left: usize) {
    use std::arch::x86_64::*;
    assert!(weight.len() >= src.len() * taps * WIDE && bias.len() >= WIDE && left <= WIDE);
    assert!(src.iter().all(|r| r.len() >= (N - 1) * step + taps) && out.len() >= (N - 1) * stride + left);
    // SAFETY: every read and write below stays within the lengths checked above.
    unsafe {
        let mut low = [_mm256_loadu_ps(bias.as_ptr()); N];
        let mut high = [_mm256_loadu_ps(bias.as_ptr().add(8)); N];
        let floor = if relu { _mm256_setzero_ps() } else { _mm256_set1_ps(f32::NEG_INFINITY) };
        let mut w = weight.as_ptr();
        for row in src {
            let row = row.as_ptr();
            for t in 0..taps {
                let (a, b) = (_mm256_loadu_ps(w), _mm256_loadu_ps(w.add(8)));
                w = w.add(WIDE);
                for n in 0..N {
                    let x = _mm256_max_ps(_mm256_broadcast_ss(&*row.add(n * step + t)), floor);
                    low[n] = _mm256_fmadd_ps(x, a, low[n]);
                    high[n] = _mm256_fmadd_ps(x, b, high[n]);
                }
            }
        }
        for n in 0..N {
            let o = out.as_mut_ptr().add(n * stride);
            if left == WIDE {
                _mm256_storeu_ps(o, low[n]);
                _mm256_storeu_ps(o.add(8), high[n]);
            } else {
                let mut v = [0f32; WIDE];
                _mm256_storeu_ps(v.as_mut_ptr(), low[n]);
                _mm256_storeu_ps(v.as_mut_ptr().add(8), high[n]);
                std::ptr::copy_nonoverlapping(v.as_ptr(), o, left);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn line_fast(c: &Conv, src: &[&[f32]], stride: usize, relu: bool, out: &mut [f32]) {
    let (step, taps) = (stride * c.input, c.k * c.input);
    // SAFETY: called only where the processor has these features.
    along(c, src, stride, out, |some, rows, weight, bias, out, left| unsafe {
        if some == 6 {
            block_fast::<6>(rows, step, taps, weight, bias, relu, out, c.output, left);
        } else {
            block_fast::<1>(rows, step, taps, weight, bias, relu, out, c.output, left);
        }
    });
}

/// One row of output from the rows of input under the kernel.
fn line(c: &Conv, src: &[&[f32]], stride: usize, relu: bool, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the required processor features were just checked.
        return unsafe { line_fast(c, src, stride, relu, out) };
    }
    line_plain(c, src, stride, relu, out)
}

impl Conv {
    /// `relu`: negative inputs count as zero.
    /// `plus`: a map that is added to the result.
    fn run(&self, x: &Map, stride: usize, relu: bool, plus: Option<&Map>, pool: &mut Pool, threads: usize) -> Map {
        debug_assert_eq!(x.c, self.input);
        let pad = if stride == 1 { self.k / 2 } else { 0 };
        let wide = (x.w + 2 * pad) * x.c;
        let mut out = pool.map(x.w / stride, x.h / stride, self.output);
        let nothing = vec![0f32; wide];
        by_rows(&mut out, threads, |y, row| {
            // Beyond the picture everything is zero.
            let mut padded: Vec<Vec<f32>> = Vec::new();
            let at = |k: usize| (y * stride + k).checked_sub(pad).filter(|&r| r < x.h);
            if pad > 0 {
                for r in (0..self.k).filter_map(at) {
                    let mut p = vec![0f32; wide];
                    p[pad * x.c..][..x.w * x.c].copy_from_slice(&x.v[r * x.w * x.c..(r + 1) * x.w * x.c]);
                    padded.push(p);
                }
            }
            let mut ready = padded.iter();
            let src: Vec<&[f32]> = (0..self.k)
                .map(|k| match at(k) {
                    Some(r) if pad == 0 => &x.v[r * x.w * x.c..(r + 1) * x.w * x.c],
                    Some(_) => &ready.next().unwrap()[..],
                    None => &nothing[..],
                })
                .collect();
            line(self, &src, stride, relu, row);
            if let Some(m) = plus {
                row.iter_mut().zip(&m.v[y * m.w * m.c..]).for_each(|(o, v)| *o += v);
            }
        });
        out
    }
}

/// Every four channels become the four halves of a pixel.
fn unfold(x: &Map, pool: &mut Pool, threads: usize) -> Map {
    let c = x.c / 4;
    let mut out = pool.map(x.w * 2, x.h * 2, c);
    by_rows(&mut out, threads, |y, row| {
        let from = &x.v[y / 2 * x.w * x.c..];
        for (i, o) in row.chunks_exact_mut(c).enumerate() {
            let p = &from[i / 2 * x.c..][..x.c];
            let half = y % 2 * 2 + i % 2;
            o.iter_mut().enumerate().for_each(|(k, o)| *o = p[k * 4 + half]);
        }
    });
    out
}

pub struct Reader {
    stem: Conv,
    /// Pairs of convolutions of the way down, the way up, and at double size.
    enc: Vec<Vec<[Conv; 2]>>,
    down: Vec<Conv>,
    up: Vec<Conv>,
    dec: Vec<Vec<[Conv; 2]>>,
    wide: Conv,
    mid: [Conv; 2],
    last: Conv,
}

/// Half precision, as the weights are stored.
fn half(b: [u8; 2]) -> f32 {
    let v = u16::from_le_bytes(b) as u32;
    let (sign, exp, frac) = ((v & 0x8000) << 16, v >> 10 & 31, v & 0x3ff);
    if exp == 0 {
        let small = frac as f32 / (1u32 << 24) as f32;
        return if sign != 0 { -small } else { small };
    }
    f32::from_bits(sign | (exp + 112) << 23 | frac << 13)
}

impl Reader {
    /// The model that comes with the program.
    pub fn global() -> &'static Reader {
        static NET: OnceLock<Reader> = OnceLock::new();
        NET.get_or_init(|| Reader::from_bytes(include_bytes!("../../../models/reader_v1.bin")).expect("a sound model"))
    }

    pub fn from_bytes(b: &[u8]) -> Result<Reader, String> {
        if b.get(..4) != Some(&b"OKU1"[..]) {
            return Err("not a reader model".into());
        }
        let mut at = 4;
        let mut take = |n: usize| -> Result<&[u8], String> {
            at += n;
            b.get(at - n..at).ok_or_else(|| "the model is cut off".to_string())
        };
        let mut numbers = |n: usize| -> Result<Vec<usize>, String> { Ok(take(n)?.iter().map(|&v| v as usize).collect()) };
        let levels = numbers(1)?[0];
        let (width, down, up) = (numbers(levels)?, numbers(levels)?, numbers(levels - 1)?);
        let mut conv = |input: usize, output: usize, k: usize| -> Result<Conv, String> {
            let blocks = output.div_ceil(WIDE);
            let taps = k * k * input;
            let mut c = Conv { k, input, output, weight: vec![0.0; blocks * WIDE * taps], bias: vec![0.0; blocks * WIDE] };
            let raw = take((output * taps + output) * 2)?;
            let value = |i: usize| half([raw[2 * i], raw[2 * i + 1]]);
            for o in 0..output {
                for i in 0..input {
                    for t in 0..k * k {
                        c.weight[o / WIDE * WIDE * taps + (t * input + i) * WIDE + o % WIDE] = value((o * input + i) * k * k + t);
                    }
                }
                c.bias[o] = value(output * taps + o);
            }
            Ok(c)
        };
        // Widths are stored in eighths to fit a byte.
        let width: Vec<usize> = width.iter().map(|w| w * 8).collect();
        let stem = conv(3, width[0], 3)?;
        let mut pairs = |c: usize, n: usize| -> Result<Vec<[Conv; 2]>, String> { (0..n).map(|_| Ok([conv(c, c, 3)?, conv(c, c, 3)?])).collect() };
        let enc = (0..levels).map(|l| pairs(width[l], down[l])).collect::<Result<_, _>>()?;
        let dec = (0..levels - 1).map(|l| pairs(width[l], up[l])).collect::<Result<_, _>>()?;
        let mid = pairs(24, 1)?.remove(0);
        let down = (0..levels - 1).map(|l| conv(width[l], width[l + 1], 2)).collect::<Result<_, _>>()?;
        let up = (0..levels - 1).map(|l| conv(width[l + 1], width[l], 1)).collect::<Result<_, _>>()?;
        let (wide, last) = (conv(width[0], 96, 3)?, conv(24, 20, 3)?);
        Ok(Reader { stem, enc, down, up, dec, wide, mid, last })
    }

    /// Red, green and blue less a half. Both sides must be multiples of eight.
    fn tile(&self, x: &Map, pool: &mut Pool, threads: usize) -> Map {
        fn pair(x: Map, p: &[Conv; 2], pool: &mut Pool, threads: usize) -> Map {
            let y = p[0].run(&x, 1, false, None, pool, threads);
            let z = p[1].run(&y, 1, true, Some(&x), pool, threads);
            pool.done(x);
            pool.done(y);
            z
        }
        let mut h = self.stem.run(x, 1, false, None, pool, threads);
        let mut kept = Vec::new();
        for (l, pairs) in self.enc.iter().enumerate() {
            for p in pairs {
                h = pair(h, p, pool, threads);
            }
            if let Some(d) = self.down.get(l) {
                let next = d.run(&h, 2, true, None, pool, threads);
                kept.push(std::mem::replace(&mut h, next));
            }
        }
        for l in (0..self.up.len()).rev() {
            let small = self.up[l].run(&h, 1, false, None, pool, threads);
            pool.done(std::mem::replace(&mut h, kept.pop().expect("one map per level")));
            let (w, c) = (h.w, h.c);
            by_rows(&mut h, threads, |y, row| {
                for (i, o) in row.chunks_exact_mut(c).enumerate() {
                    let s = &small.v[(y / 2 * (w / 2) + i / 2) * c..][..c];
                    o.iter_mut().zip(s).for_each(|(o, s)| *o += s);
                }
            });
            pool.done(small);
            for p in &self.dec[l] {
                h = pair(h, p, pool, threads);
            }
        }
        let wide = self.wide.run(&h, 1, true, None, pool, threads);
        pool.done(h);
        let h = unfold(&wide, pool, threads);
        pool.done(wide);
        let h = pair(h, &self.mid, pool, threads);
        let last = self.last.run(&h, 1, true, None, pool, threads);
        pool.done(h);
        let out = unfold(&last, pool, threads);
        pool.done(last);
        out
    }

    /// The crisp picture of one with `w` by `h` pixels, [`SCALE`] times as wide and high.
    pub fn read(&self, rgb: impl Fn(usize) -> [u8; 3], w: usize, h: usize, threads: usize) -> Vec<[u8; 3]> {
        let (fw, fh) = (w * SCALE, h * SCALE);
        let mut seen = vec![[0; 3]; fw * fh];
        let mut pool = Pool::default();
        for ty in (0..h).step_by(TILE) {
            for tx in (0..w).step_by(TILE) {
                // Where the square begins, counted from a frame's width before the picture.
                let (x0, y0) = ((tx + FRAME).saturating_sub(OVERLAP), (ty + FRAME).saturating_sub(OVERLAP));
                let (x1, y1) = ((tx + TILE).min(w), (ty + TILE).min(h));
                let tw = ((x1 + OVERLAP).min(w + FRAME) + FRAME - x0).next_multiple_of(8);
                let th = ((y1 + OVERLAP).min(h + FRAME) + FRAME - y0).next_multiple_of(8);
                let mut x = pool.map(tw, th, 3);
                for (i, p) in x.v.chunks_exact_mut(3).enumerate() {
                    let inside = |v: usize, size: usize| v.saturating_sub(FRAME).min(size - 1);
                    let at = inside(y0 + i / tw, h) * w + inside(x0 + i % tw, w);
                    p.copy_from_slice(&rgb(at).map(|v| v as f32 / 255.0 - 0.5));
                }
                let y = self.tile(&x, &mut pool, threads);
                let rows = ty * SCALE..y1 * SCALE;
                let range = rows.start * fw..rows.end * fw;
                let work = std::sync::Mutex::new(rows.zip(seen[range].chunks_mut(fw)));
                let run = || loop {
                    let Some((fy, color)) = work.lock().unwrap().next() else { break };
                    let ly = fy + FRAME * SCALE - y0 * SCALE;
                    for fx in tx * SCALE..x1 * SCALE {
                        let lx = fx + FRAME * SCALE - x0 * SCALE;
                        let v = &y.v[(ly * y.w + lx) * 5..][..5];
                        let own = &x.v[(ly / SCALE * tw + lx / SCALE) * 3..][..3];
                        color[fx] = std::array::from_fn(|c| ((own[c] + 0.5 + v[c]).clamp(0.0, 1.0) * 255.0).round() as u8);
                    }
                };
                std::thread::scope(|s| {
                    (1..threads).for_each(|_| {
                        s.spawn(run);
                    });
                    run();
                });
                pool.done(x);
                pool.done(y);
            }
        }
        seen
    }
}
