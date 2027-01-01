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
    let mut out = vec![MIN; curves.len()];
    let gains: Vec<_> = curves.iter().map(|c| marginal(c)).collect();
    let mut heap = BinaryHeap::new();
    // Map finite float gains into lexicographically ordered integers.
    let key = |v: f32| {
        let b = v.to_bits();
        if v.is_sign_negative() {
            !b
        } else {
            b ^ (1 << 31)
        }
    };
    for (i, g) in gains.iter().enumerate() {
        if let Some(&v) = g.first() {
            heap.push((key(v), std::cmp::Reverse(out[i]), i));
        }
    }
    for _ in 0..(mean - MIN) / 16 * curves.len() {
        let (_, _, i) = heap
            .pop()
            .ok_or("DemandKV distortion curves do not cover the requested budget")?;
        out[i] += 16;
        if let Some(&v) = gains[i].get((out[i] - MIN) / 16) {
            heap.push((key(v), std::cmp::Reverse(out[i]), i));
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
