//! DemandKV (arXiv:2612.35756), single-device Apple Silicon runtime.
//! All mutable state belongs to one decoder. Only calibration is shared.
mod budget;
mod decode;
mod router;
mod stage;
mod store;
pub(crate) use stage::Stage;

use crate::{Checkpoint, KvCacheMode};
use blake2::{Blake2b, Digest, digest::consts::U16};
use budget::Quotas;
use half::f16;
pub(crate) use router::Shape;
use router::{Index, Weights, lse};
use serde::Deserialize;
use std::{
    cell::{Cell, RefCell},
    path::PathBuf,
    rc::Rc,
};
use store::{Clock, Cold};

const PAGE: usize = 4;
const SINK: usize = 64;
const RECENT: usize = 256;
const MIN: usize = SINK + RECENT;
const BLOCK: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Mean tokens per KV head and global layer, including pinned tokens.
    pub budget: usize,
    /// Directory for transient file mappings. None keeps the master in RAM.
    pub cold_dir: Option<PathBuf>,
    /// Optional per-layer calibrated projections and L1 distortion table.
    pub router: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            budget: 1024,
            cold_dir: None,
            router: None,
        }
    }
}

impl Config {
    pub(crate) fn validate_mode(&self, mode: KvCacheMode) -> Result<(), String> {
        if !matches!(mode, KvCacheMode::Fp16 | KvCacheMode::Fp32) {
            return Err("--demandkv cannot be combined with quantized --kv-cache".into());
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(MIN..=1_048_576).contains(&self.budget) || !self.budget.is_multiple_of(16) {
            return Err(
                "--demandkv-budget must be a multiple of 16 between 320 and 1048576 tokens".into(),
            );
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    layers: Vec<Weights>,
    #[serde(default)]
    distortion: Option<Vec<Vec<f32>>>,
}

pub(crate) struct Plan {
    pub(crate) config: Config,
    weights: Vec<Rc<Weights>>,
    allocation: std::cell::OnceCell<Vec<usize>>,
}

impl Checkpoint {
    /// Configure future decoders. Read calibrated projections once per model.
    pub fn set_demandkv(&mut self, config: Option<Config>) -> Result<(), String> {
        let Some(config) = config else {
            self.demandkv = None;
            return Ok(());
        };
        config.validate()?;
        let kind = self.text()["model_type"].as_str().unwrap_or("unknown");
        if !matches!(
            kind,
            "lfm3"
                | "qwen4_moe_text"
                | "qwen3_5_text"
                | "qwen3_5_moe_text"
                | "qwen3_5"
                | "qwen3_5_moe"
                | "qwen3_next"
        ) {
            return Err(format!(
                "--demandkv requires LFM3 or Qwen full attention, got {kind}"
            ));
        }
        let mut weights = Vec::new();
        let allocation = std::cell::OnceCell::new();
        if let Some(path) = &config.router {
            let file = std::fs::File::open(path)
                .map_err(|e| format!("--demandkv-router {}: {e}", path.display()))?;
            let cal: Calibration = serde_json::from_reader(std::io::BufReader::new(file))
                .map_err(|e| format!("--demandkv-router: {e}"))?;
            if cal.layers.is_empty() {
                return Err("empty DemandKV router".into());
            }
            if let Some(curves) = cal.distortion {
                if curves.len() != cal.layers.len()
                    || curves
                        .iter()
                        .any(|c| c.is_empty() || c.iter().any(|x| !x.is_finite() || *x < 0.))
                {
                    return Err("invalid DemandKV L1 distortion table".into());
                }
                let _ = allocation.set(budget::allocate(config.budget, &curves)?);
            }
            weights = cal.layers.into_iter().map(Rc::new).collect();
        }
        self.demandkv = Some(Plan {
            config,
            weights,
            allocation,
        });
        Ok(())
    }
}

impl Plan {
    // Decoder construction supplies the actual execution order, including
    // repeated visits. Cache the static allocation across requests.
    pub fn load(
        &self,
        c: &Checkpoint,
        s: Shape,
        names: &[String],
        prefill: Rc<Cell<usize>>,
    ) -> Result<Vec<Layer>, String> {
        if self.config.router.is_none() && self.allocation.get().is_none() {
            let mut seen = std::collections::HashMap::new();
            let mut scores = Vec::with_capacity(names.len());
            for name in names {
                if !seen.contains_key(name) {
                    seen.insert(name, budget::score(c, name, s.nq)?);
                }
                scores.push(seen[name]);
            }
            let _ = self
                .allocation
                .set(budget::static_allocation(self.config.budget, &scores)?);
        }
        self.layers(s, names.len(), prefill)
    }

    fn layers(
        &self,
        s: Shape,
        count: usize,
        prefill: Rc<Cell<usize>>,
    ) -> Result<Vec<Layer>, String> {
        if count == 0 || (!self.weights.is_empty() && count != self.weights.len()) {
            return Err(format!(
                "DemandKV needs one router per full-attention layer ({count})"
            ));
        }
        if s.d == 0
            || s.nq == 0
            || s.nk == 0
            || !s.nq.is_multiple_of(s.nk)
            || s.stride == 0
            || s.stride + s.pairs > s.d
        {
            return Err("invalid DemandKV GQA shape".into());
        }
        let base = self
            .allocation
            .get()
            .cloned()
            .unwrap_or_else(|| vec![self.config.budget; count]);
        if base.len() != count {
            return Err("DemandKV global layer count changed".into());
        }
        let mut quotas = Quotas::new(base.clone());
        if self.allocation.get().is_none() && count > 1 && self.config.budget > MIN {
            quotas.profile = Some(vec![vec![]; count]);
        }
        let quotas = Rc::new(RefCell::new(quotas));
        (0..count)
            .map(|i| {
                let weights = self.weights.get(i).cloned();
                if let Some(w) = &weights {
                    w.validate(s)?;
                }
                Ok(Layer {
                    shape: s,
                    weights,
                    number: i,
                    quotas: quotas.clone(),
                    prefill: prefill.clone(),
                    decode: Default::default(),
                    cold: Cold::new(self.config.cold_dir.as_deref())?,
                    hot: (0..s.nk).map(|_| Clock::new(3 * base[i] / PAGE)).collect(),
                    index: (0..s.nk).map(|_| Vec::new()).collect(),
                    sum: vec![0.; s.d * s.nk],
                    len: 0,
                })
            })
            .collect()
    }
}

// Chain complete blocks, including the parent digest in every key. The
// scheduler still checks token equality before transferring a live decoder.
pub(crate) fn hashes(tokens: &[u32]) -> Vec<[u8; 16]> {
    let mut parent = [0; 16];
    tokens
        .chunks_exact(BLOCK)
        .map(|block| {
            let mut h = Blake2b::<U16>::new();
            h.update(parent);
            for id in block {
                h.update(id.to_le_bytes());
            }
            parent = h.finalize().into();
            parent
        })
        .collect()
}

pub(crate) struct Layer {
    shape: Shape,
    weights: Option<Rc<Weights>>,
    number: usize,
    quotas: Rc<RefCell<Quotas>>,
    // End of the current multi-token prefill, or zero during decode.
    prefill: Rc<Cell<usize>>,
    // Drop the zero-copy Metal view before the backing store.
    decode: decode::Decode,
    cold: Cold,
    hot: Vec<Clock>,
    index: Vec<Vec<Index>>,
    // One FP32 accumulator per value channel (4 KiB at KV width 1024).
    sum: Vec<f32>,
    len: usize,
}

#[derive(Default)]
struct Selection {
    pages: Vec<Vec<usize>>,
    logits: Vec<Vec<f32>>,
    full: Vec<f32>,
}

fn tail_mass(selected: f32, full: f32) -> f32 {
    1. - (selected - full).min(0.).exp()
}

impl Layer {
    pub fn prefilling(&self) -> bool {
        self.prefill.get() != 0
    }

    pub fn needs_query(&self, end: usize) -> bool {
        let q = self.quotas.borrow();
        self.prefill.get() == end && q.profile.is_some() && end > q.base[0] * PAGE
    }

    pub fn append(&mut self, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        let s = self.shape;
        let width = s.nk * s.d;
        if pos != self.len || k.len() != v.len() || !k.len().is_multiple_of(width) {
            return Err(format!("inconsistent DemandKV cache at position {pos}"));
        }
        let mut rows = Vec::with_capacity(k.len() * 2);
        for (keys, values) in k.chunks_exact(width).zip(v.chunks_exact(width)) {
            let angles = s.angles(self.len);
            for (h, (key, value)) in keys
                .chunks_exact(s.d)
                .zip(values.chunks_exact(s.d))
                .enumerate()
            {
                let sketch = s.project(key, Some(value), h, &angles, self.weights.as_deref());
                self.index[h].push(Index::pack(&sketch)?);
                rows.extend(key.iter().chain(value).copied().map(f16::from_f32));
                for (sum, x) in self.sum[h * s.d..]
                    .iter_mut()
                    .zip(&rows[rows.len() - s.d..])
                {
                    *sum += x.to_f32();
                }
            }
            self.len += 1;
        }
        if rows.iter().any(|x| !x.is_finite()) {
            return Err("DemandKV FP16 KV overflow".into());
        }
        self.decode.view = None;
        self.cold
            .append(&rows)
            .map_err(|e| format!("DemandKV cold write: {e}"))
    }

    // Deinterleave only the current layer into shared Metal prefill staging.
    pub fn stage(&self, keys: &mut [f16], values: &mut [f16]) {
        let d = self.shape.d;
        for ((row, k), v) in self
            .cold
            .rows()
            .chunks_exact(2 * d)
            .zip(keys.chunks_exact_mut(d))
            .zip(values.chunks_exact_mut(d))
        {
            k.copy_from_slice(&row[..d]);
            v.copy_from_slice(&row[d..]);
        }
    }

    fn score_head(
        &self,
        query: &[f32],
        h: usize,
        angles: &[(f32, f32)],
        result: &mut Selection,
    ) -> Result<Vec<f32>, String> {
        let s = self.shape;
        let groups = s.nq / s.nk;
        let n = self.len;
        let mut probabilities = vec![0.; n];
        for g in h * groups..(h + 1) * groups {
            let q = s.project(
                &query[g * s.d..][..s.d],
                None,
                g,
                angles,
                self.weights.as_deref(),
            );
            let scores: Vec<_> = self.index[h]
                .iter()
                .enumerate()
                .map(|(i, k)| s.logit(k.dot(&q), n - 1 - i, g, self.weights.as_deref()))
                .collect();
            let z = lse(&scores);
            if !z.is_finite() {
                return Err("non-finite DemandKV router score".into());
            }
            // Log-sum-exp across normalized GQA subheads, before page max.
            for (p, &x) in probabilities.iter_mut().zip(&scores) {
                let a = x - z;
                *p = if g % groups == 0 {
                    a
                } else {
                    a.max(*p) + (-(a - *p).abs()).exp().ln_1p()
                };
            }
            result.logits.push(scores);
            result.full.push(z);
        }
        Ok(probabilities)
    }

    // With no offline distortion table, measure one frozen query at the end
    // of the first long prefill. Accumulate exact attention in router order
    // once, snapshotting the sparse output every four pages. No cold scan
    // for calibration ever occurs during decode.
    pub fn profile(&self, query: &[f32]) -> Result<(), String> {
        if self.prefill.get() != self.len {
            return Ok(());
        }
        let mean = {
            let quotas = self.quotas.borrow();
            if quotas.profile.is_none() {
                return Ok(());
            }
            quotas.base[0] * PAGE
        };
        let n = self.len;
        if n <= mean {
            return Ok(());
        }
        let s = self.shape;
        let mut curve = vec![0.; (n.min(2 * mean) - MIN) / 16 + 1];
        let angles = s.angles(n - 1);
        let groups = s.nq / s.nk;
        for h in 0..s.nk {
            let probs = self.score_head(query, h, &angles, &mut Selection::default())?;
            let recent = (n - RECENT) / PAGE;
            let mut far: Vec<_> = (SINK / PAGE..recent).collect();
            let peak = |p: usize| {
                probs[p * PAGE..][..PAGE]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
            };
            far.sort_unstable_by(|&a, &b| peak(b).total_cmp(&peak(a)));
            // Visit pinned tokens first, then whole far pages, then the
            // unused part of the oldest partially pinned page.
            let order: Vec<_> = (0..SINK)
                .chain(n - RECENT..n)
                .chain(far.into_iter().flat_map(|p| p * PAGE..(p + 1) * PAGE))
                .chain(recent * PAGE..n - RECENT)
                .collect();
            for g in h * groups..(h + 1) * groups {
                let q = &query[g * s.d..][..s.d];
                let mut sum = vec![0.; s.d];
                let mut z = 0.;
                let mut max = f32::NEG_INFINITY;
                let mut snapshots = Vec::with_capacity(curve.len() * s.d);
                for (i, &t) in order.iter().enumerate() {
                    let row = &self.cold.rows()[(t * s.nk + h) * 2 * s.d..][..2 * s.d];
                    let logit = q.iter().zip(row).map(|(a, b)| a * b.to_f32()).sum::<f32>()
                        / (s.d as f32).sqrt();
                    let next = max.max(logit);
                    let old = (max - next).exp();
                    let p = (logit - next).exp();
                    max = next;
                    z = z * old + p;
                    for (dst, val) in sum.iter_mut().zip(&row[s.d..]) {
                        *dst = *dst * old + p * val.to_f32();
                    }
                    if i + 1 >= MIN
                        && (i + 1 - MIN).is_multiple_of(16)
                        && snapshots.len() < curve.len() * s.d
                    {
                        snapshots.extend(sum.iter().map(|x| x / z));
                    }
                }
                for (loss, out) in curve.iter_mut().zip(snapshots.chunks_exact(s.d)) {
                    *loss += out
                        .iter()
                        .zip(&sum)
                        .map(|(a, b)| (a - b / z).abs())
                        .sum::<f32>();
                }
            }
        }
        let mut quotas = self.quotas.borrow_mut();
        let curves = quotas.profile.as_mut().unwrap();
        curves[self.number] = curve;
        if curves.iter().all(|c| !c.is_empty()) {
            *quotas = Quotas::new(budget::allocate(mean, curves)?);
        }
        Ok(())
    }

    fn select(&self, query: &[f32], quota: usize) -> Result<Selection, String> {
        let angles = self.shape.angles(self.len - 1);
        let mut result = Selection::default();
        let mut pooled = Vec::with_capacity(self.len * self.shape.nk);
        for h in 0..self.shape.nk {
            pooled.extend(self.score_head(query, h, &angles, &mut result)?);
        }
        result.pages = self.select_pages(quota, &pooled);
        Ok(result)
    }

    fn select_pages(&self, quota: usize, pooled: &[f32]) -> Vec<Vec<usize>> {
        let s = self.shape;
        let n = self.len;
        let pages = n.div_ceil(PAGE);
        let recent = n.saturating_sub(RECENT) / PAGE;
        let pinned = SINK / PAGE + pages - recent;
        let mut result = vec![Vec::new(); s.nk];
        let mut pool = Vec::new();
        let far = quota.saturating_sub(pinned);
        for (h, active) in result.iter_mut().enumerate() {
            let probabilities = &pooled[h * n..][..n];
            active.extend(0..SINK / PAGE);
            active.extend(recent..pages);
            let mut candidates: Vec<_> = (SINK / PAGE..recent)
                .map(|p| {
                    let score = probabilities[p * PAGE..][..PAGE]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    (score, h, p)
                })
                .collect();
            // Reserve half the far slots per head, then compete for the rest.
            let floor = far / 2;
            if candidates.is_empty() {
                continue;
            }
            candidates.select_nth_unstable_by(floor, |a, b| b.0.total_cmp(&a.0));
            active.extend(candidates[..floor].iter().map(|c| c.2));
            pool.extend_from_slice(&candidates[floor..]);
        }
        let take = (far - far / 2) * s.nk;
        if take < pool.len() {
            pool.select_nth_unstable_by(take, |a, b| b.0.total_cmp(&a.0));
        }
        for &(_, h, p) in &pool[..take] {
            result[h].push(p);
        }
        for active in &mut result {
            active.sort_unstable();
        }
        result
    }

    pub fn attend(&mut self, q: &[f32], out: &mut [f32]) -> Result<(), String> {
        let s = self.shape;
        self.profile(q)?;
        let quota = self.quotas.borrow().pages[self.number];
        let n = self.len;
        let sparse = self.prefill.get() == 0 && n > quota * PAGE;
        let selection = if sparse {
            Some(self.select(q, quota)?)
        } else {
            None
        };
        let mut missing = 0.;
        let mut gathered = Vec::new();
        let mut ids = Vec::new();
        let mut scores = Vec::new();
        for h in 0..s.nk {
            gathered.clear();
            ids.clear();
            if let Some(sel) = &selection {
                let capacity = 3 * self.quotas.borrow().base[self.number];
                if self.hot[h].capacity() != capacity {
                    self.hot[h] = Clock::new(capacity);
                }
                for &page in &sel.pages[h] {
                    let data = self.hot[h].get(page, self.cold.rows(), h, s.nk, s.d);
                    // An unaligned recent window straddles 65 pages. At the
                    // minimum budget mask the leading fragment of that page.
                    let skip = if quota == MIN / PAGE && page == (n - RECENT) / PAGE {
                        (n - RECENT) % PAGE
                    } else {
                        0
                    };
                    ids.extend(page * PAGE + skip..((page + 1) * PAGE).min(n));
                    gathered.extend(data[skip * 2 * s.d..].iter().map(|x| x.to_f32()));
                }
            } else {
                for row in self.cold.rows().chunks_exact(2 * s.d * s.nk) {
                    gathered.extend(row[h * 2 * s.d..][..2 * s.d].iter().map(|x| x.to_f32()));
                }
            }
            let groups = s.nq / s.nk;
            for g in h * groups..(h + 1) * groups {
                let query = &q[g * s.d..][..s.d];
                let dst = &mut out[g * s.d..][..s.d];
                scores.clear();
                for row in gathered.chunks_exact(2 * s.d) {
                    scores.push(
                        query.iter().zip(row).map(|(a, b)| a * b).sum::<f32>()
                            / (s.d as f32).sqrt(),
                    );
                }
                let norm = lse(&scores);
                if !norm.is_finite() {
                    return Err("non-finite DemandKV attention".into());
                }
                dst.fill(0.);
                for (row, &score) in gathered.chunks_exact(2 * s.d).zip(&scores) {
                    let p = (score - norm).exp();
                    for (o, &v) in dst.iter_mut().zip(&row[s.d..]) {
                        *o += p * v;
                    }
                }
                if let Some(sel) = &selection {
                    // Both LSEs must use the same predicted logits. Exact KV
                    // scores are used only for the selected attention output.
                    scores.clear();
                    scores.extend(ids.iter().map(|&i| sel.logits[g][i]));
                    let tail = tail_mass(lse(&scores), sel.full[g]);
                    missing += tail;
                    let w = (0.5 * tail).clamp(0., 0.35);
                    for (o, sum) in dst.iter_mut().zip(&self.sum[h * s.d..]) {
                        *o = (1. - w) * *o + w * (*sum / n as f32);
                    }
                }
            }
        }
        if self.prefill.get() == 0 {
            self.quotas
                .borrow_mut()
                .observe(self.number, missing / s.nq as f32);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
