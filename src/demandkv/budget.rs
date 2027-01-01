use super::{MIN, PAGE};
use std::collections::BinaryHeap;

// Slopes of the lower convex envelope, expanded to the 16-token grid.
fn marginal(curve: &[f32]) -> Vec<f32> {
    let mut hull: Vec<usize> = Vec::new();
    let gain = |i: usize, j: usize| (curve[i] - curve[j]) / (j - i) as f32;
    for i in 0..curve.len() {
        while let [.., a, b] = hull.as_slice() {
            if gain(*a, *b) > gain(*b, i) {
                break;
            }
            hull.pop();
        }
        hull.push(i);
    }
    let mut gains = Vec::new();
    for pair in hull.windows(2) {
        gains.resize(pair[1], gain(pair[0], pair[1]));
    }
    gains
}

// Equation 3. Each curve starts at the pinned floor. Its final sample is k_max.
pub(super) fn allocate(mean: usize, curves: &[Vec<f32>]) -> Result<Vec<usize>, String> {
    let gains: Vec<_> = curves.iter().map(|c| marginal(c)).collect();
    water_fill(mean, curves.len(), |i, k| {
        gains[i].get((k - MIN) / 16).copied().map(f64::from)
    })
}

fn water_fill(
    mean: usize,
    layers: usize,
    gain: impl Fn(usize, usize) -> Option<f64>,
) -> Result<Vec<usize>, String> {
    let mut out = vec![MIN; layers];
    let mut heap = BinaryHeap::new();
    let candidate = |i, k| {
        gain(i, k).map(|v| {
            // Map finite float gains into lexicographically ordered integers.
            let b = v.to_bits();
            let key = if v.is_sign_negative() {
                !b
            } else {
                b ^ (1 << 63)
            };
            (key, std::cmp::Reverse(k), i)
        })
    };
    heap.extend((0..layers).filter_map(|i| candidate(i, MIN)));
    for _ in 0..(mean - MIN) / 16 * layers {
        let (_, _, i) = heap
            .pop()
            .ok_or("DemandKV distortion curves do not cover the requested budget")?;
        out[i] += 16;
        if let Some(next) = candidate(i, out[i]) {
            heap.push(next);
        }
    }
    Ok(out)
}

pub(super) struct Quotas {
    pub base: Vec<usize>,
    pub profile: Option<Vec<Vec<f32>>>,
    pub pages: Vec<usize>,
    ema: Vec<f32>,
}
impl Quotas {
    pub fn new(tokens: Vec<usize>) -> Self {
        let base: Vec<_> = tokens.iter().map(|n| n / PAGE).collect();
        Self {
            profile: None,
            pages: base.clone(),
            ema: vec![0.; base.len()],
            base,
        }
    }
    // One page per pair per step. Apply transfers only after the last layer
    // so no decode step observes a mix of old and new quotas.
    pub fn observe(&mut self, layer: usize, miss: f32) {
        self.ema[layer] = 0.9 * self.ema[layer] + 0.1 * miss;
        if layer + 1 != self.pages.len() {
            return;
        }
        let mut order: Vec<_> = (0..self.pages.len()).collect();
        order.sort_unstable_by(|&a, &b| self.ema[a].total_cmp(&self.ema[b]));
        for (&a, &b) in order.iter().zip(order.iter().rev()).take(order.len() / 2) {
            if self.ema[b] - self.ema[a] > 0.001
                && self.pages[a] > (self.base[a] * 3).div_ceil(4).max(MIN / PAGE)
                && self.pages[b] < self.base[b] * 135 / 100
            {
                self.pages[a] -= 1;
                self.pages[b] += 1;
            }
        }
    }
}

// Use the smaller of W'W and WW'. They have identical nonzero eigenvalues.
// Accelerate's double-precision symmetric rank-k product computes the complete
// upper triangle without sampling or forming a singular value decomposition.
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_dsyrk(
        order: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

fn spectral(w: &[f64], cols: usize) -> Result<f64, String> {
    if cols == 0 || w.is_empty() || !w.len().is_multiple_of(cols) {
        return Err("invalid DemandKV projection dimensions".into());
    }
    let rows = w.len() / cols;
    let n = rows.min(cols);
    let k = i32::try_from(rows.max(cols)).map_err(|_| "oversized DemandKV projection")?;
    let mut gram = vec![0.; n * n];
    // SAFETY: row-major input is rows x cols with stride cols. The output
    // has n rows of stride n and both dimensions fit the LP64 BLAS ABI.
    unsafe {
        cblas_dsyrk(
            101,
            121,
            if rows <= cols { 111 } else { 112 },
            n as i32,
            k,
            1.,
            w.as_ptr(),
            cols as i32,
            0.,
            gram.as_mut_ptr(),
            n as i32,
        );
    }
    let (mut trace, mut square) = (0., 0.);
    for (i, row) in gram.chunks_exact(n).enumerate() {
        trace += row[i];
        square += row[i] * row[i] + 2. * row[i + 1..].iter().map(|x| x * x).sum::<f64>();
    }
    if !square.is_finite() || !trace.is_finite() {
        return Err("non-finite DemandKV Gram matrix".into());
    }
    Ok(if square == 0. {
        0.
    } else {
        (trace.powi(3) / square).sqrt()
    })
}

pub(super) fn score(c: &crate::Checkpoint, base: &str, heads: usize) -> Result<f64, String> {
    let q_width = c.inspect_matrix(&format!("{base}.o_proj"))?.width;
    if heads == 0 || q_width == 0 || !q_width.is_multiple_of(heads) {
        return Err(format!("{base}: invalid query head width"));
    }
    let mut score = 0.;
    for name in ["q", "k", "v", "o"] {
        let path = format!("{base}.{name}_proj");
        let m = c.inspect_matrix(&path)?;
        // Some projections interleave a sigmoid gate after each query head.
        let gated = name == "q" && m.rows == 2 * q_width;
        let mut w = Vec::with_capacity(m.rows * m.width / if gated { 2 } else { 1 });
        let mut row = Vec::with_capacity(m.width);
        for i in 0..m.rows {
            if gated && (i / (q_width / heads)) % 2 == 1 {
                continue;
            }
            row.clear();
            c.row_matrix_into(m, &path, i, &mut row)?;
            w.extend(row.iter().copied().map(f64::from));
        }
        score += spectral(&w, m.width)?;
    }
    Ok(score)
}

// D_l(k) = score_l / k is convex. Compute each exact marginal on demand,
// keeping the heap bounded by layer count even for million-token budgets.
pub(super) fn static_allocation(mean: usize, scores: &[f64]) -> Result<Vec<usize>, String> {
    if scores.len() < 2 || scores.iter().all(|&s| s == 0.) {
        return Ok(vec![mean; scores.len()]);
    }
    water_fill(mean, scores.len(), |i, k| {
        (k < 2 * mean).then(|| scores[i] * 16. / (k * (k + 16)) as f64)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp64_spectral_energy_rank_and_permutation() {
        // Equal energy, rank one vs three, followed by a higher-energy layer.
        let scores: Vec<_> = [
            vec![1., 1., 1., 0., 0., 0., 0., 0., 0.],
            vec![1., 0., 0., 0., 1., 0., 0., 0., 1.],
            vec![2., 0., 0., 0., 2., 0., 0., 0., 2.],
        ]
        .iter()
        .map(|w| spectral(w, 3).unwrap())
        .collect();
        let err = scores
            .iter()
            .zip([3f64.sqrt(), 3., 6.])
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        let mut budgets = static_allocation(1024, &scores).unwrap();
        eprintln!("FP64 spectral max abs={err:e}, budgets={budgets:?}");
        assert!(err < 1e-13);
        assert!(budgets.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(budgets.iter().sum::<usize>(), 1024 * scores.len());
        budgets.reverse();
        assert_eq!(
            static_allocation(1024, &scores.into_iter().rev().collect::<Vec<_>>()).unwrap(),
            budgets
        );
        assert_eq!(spectral(&[0.; 6], 2).unwrap(), 0.);
        let w = [1., 2., 3., 4., 5., 6.];
        assert!(
            (spectral(&w, 2).unwrap() - spectral(&[1., 3., 5., 2., 4., 6.], 3).unwrap()).abs()
                < 1e-13
        );
    }
}
