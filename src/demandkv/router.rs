//! Equations 1 and 2. Meaning uses unrotated channels. The planar branch
//! always reads the original post-RoPE pair, including for strided partial RoPE.
use half::f16;
use serde::Deserialize;

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub nq: usize,
    pub nk: usize,
    pub d: usize,
    pub pairs: usize,
    pub stride: usize,
    pub theta: f32,
    pub long: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Weights {
    pub q: Vec<f32>,
    pub kv: Vec<f32>,
    pub planes: Vec<[f32; 2]>,
    pub gamma: Vec<f32>,
    pub decay: Vec<[f32; 4]>,
}

impl Weights {
    pub fn validate(&self, s: Shape) -> Result<(), String> {
        let m = if s.pairs == 0 { 64 } else { 32 };
        if self.q.len() != s.nq * m * s.d
            || self.kv.len() != s.nk * m * 2 * s.d
            || self.planes.len() != if s.pairs == 0 { 0 } else { 16 * s.nq }
            || self.gamma.len() != s.nq
            || self.decay.len() != s.nq
            || self.gamma.iter().any(|&v| v <= 0. || !v.is_finite())
            || self
                .q
                .iter()
                .chain(&self.kv)
                .chain(self.planes.iter().flatten())
                .chain(self.decay.iter().flatten())
                .any(|x| !x.is_finite())
        {
            return Err("invalid DemandKV router dimensions or weights".into());
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Index {
    data: [i8; 64],
    scale: [f16; 2],
}
const _: () = assert!(size_of::<Index>() == 68);

impl Index {
    pub fn pack(x: &[f32; 64]) -> Result<Self, String> {
        let mut out = Self {
            data: [0; 64],
            scale: [f16::ZERO; 2],
        };
        for (i, group) in x.chunks_exact(32).enumerate() {
            let peak = group.iter().fold(0f32, |p, x| p.max(x.abs()));
            let scale = f16::from_f32((peak / 127.).max(f16::from_bits(1).to_f32()));
            if !scale.is_finite() || group.iter().any(|x| !x.is_finite()) {
                return Err("DemandKV sketch overflow".into());
            }
            out.scale[i] = scale;
            for (dst, v) in out.data[i * 32..].iter_mut().zip(group) {
                *dst = (v / scale.to_f32()).round().clamp(-127., 127.) as i8;
            }
        }
        Ok(out)
    }

    pub fn dot(&self, q: &[f32; 64]) -> f32 {
        let mut sum = 0.;
        for i in 0..2 {
            let mut partial = 0.;
            for j in i * 32..i * 32 + 32 {
                partial += self.data[j] as f32 * q[j];
            }
            sum += self.scale[i].to_f32() * partial;
        }
        sum
    }
}

impl Shape {
    // LFM3 rotates only the first d/4 pairs spaced d/2 apart. Qwen uses
    // adjacent halves of the rotary subvector and a different exponent.
    pub fn angles(&self, pos: usize) -> Vec<(f32, f32)> {
        (0..self.pairs)
            .map(|i| {
                let f = if self.stride == self.pairs {
                    self.theta.powf(-(i as f32) / self.stride as f32)
                } else {
                    1. / self.theta.powf(i as f32 / self.stride as f32)
                };
                (pos as f32 * f).sin_cos()
            })
            .collect()
    }

    pub(super) fn project(
        &self,
        x: &[f32],
        v: Option<&[f32]>,
        head: usize,
        angles: &[(f32, f32)],
        weights: Option<&Weights>,
    ) -> [f32; 64] {
        let mut out = [0.; 64];
        let m = if self.pairs == 0 { 64 } else { 32 };
        let mut raw = x.to_vec();
        for (i, &(s, c)) in angles.iter().enumerate() {
            let j = self.stride + i;
            raw[i] = c * x[i] + s * x[j];
            raw[j] = c * x[j] - s * x[i];
        }
        if let Some(w) = weights {
            let matrix = if let Some(values) = v {
                raw.extend_from_slice(values);
                &w.kv
            } else {
                &w.q
            };
            for (dst, row) in out[..m]
                .iter_mut()
                .zip(matrix[head * m * raw.len()..].chunks_exact(raw.len()))
            {
                *dst = row.iter().zip(&raw).map(|(a, b)| a * b).sum();
            }
        } else {
            // Fixed signed feature hashing. Preserve unrotated dimensions
            // exactly when they fit. On full RoPE use the unsampled planes.
            let mut n = 0;
            for (i, &a) in raw.iter().enumerate() {
                let plane = if i < self.stride { i } else { i - self.stride };
                if plane < self.pairs
                    && (2 * self.pairs < self.d || (0..16).any(|p| p * self.pairs / 16 == plane))
                {
                    continue;
                }
                let bucket = (n * 13 + (n / m) * 7) % m;
                let sign = if (n * 0x9e3779b1usize).count_ones().is_multiple_of(2) {
                    1.
                } else {
                    -1.
                };
                out[bucket] += sign * a;
                n += 1;
            }
            if n > m {
                let gain = (m as f32 / n as f32).sqrt();
                for a in &mut out[..m] {
                    *a *= gain;
                }
            }
        }
        let count = self.pairs.min(16);
        for p in 0..count {
            let i = p * self.pairs / count;
            let (x, y) = (x[i], x[i + self.stride]);
            let [a, b] = if v.is_some() {
                [1., 0.]
            } else {
                weights.map_or([(self.pairs as f32 / count as f32).sqrt(), 0.], |w| {
                    w.planes[head * 16 + p]
                })
            };
            out[32 + 2 * p] = a * x - b * y;
            out[33 + 2 * p] = b * x + a * y;
        }
        out
    }

    pub(super) fn logit(
        &self,
        dot: f32,
        delta: usize,
        head: usize,
        weights: Option<&Weights>,
    ) -> f32 {
        let Some(w) = weights else {
            return dot / (self.d as f32).sqrt();
        };
        let t = delta as f32;
        let (c, tau) = if self.long {
            (14., [16., 512., 16384.])
        } else {
            (12., [4., 64., 1024.])
        };
        let b = w.decay[head];
        let mut score = dot + b[0] * t.ln_1p() / c;
        for i in 0..3 {
            score += b[i + 1] / (1. + t / tau[i]);
        }
        w.gamma[head] * score
    }
}

pub(super) fn lse(scores: &[f32]) -> f32 {
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    peak + scores.iter().map(|x| (x - peak).exp()).sum::<f32>().ln()
}
