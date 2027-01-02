//! Per-sequence KV storage for the OpsTape attention kernels.
use super::{Linear, OpsBuffer, OpsTape};
use crate::KvCacheMode;

pub(crate) const KV_FP32: u32 = 6;

fn kv_slot_bytes(nk: usize, hd: usize, kv_mode: u32) -> (usize, usize, usize, usize) {
    match kv_mode {
        KV_FP32 => (nk * hd * 4, nk * hd * 4, 0, 0),
        5 => (nk * (hd / 32) * 12, nk * (hd / 32) * 8, nk * 4, nk * 2),
        3 | 4 => (nk * (hd / 32) * 12, nk * (hd / 32) * 12, nk * 2, nk * 2),
        2 => (nk * (hd / 2), nk * (hd / 2), nk * (hd / 32) * 4, nk * (hd / 32) * 4),
        1 => (nk * hd, nk * hd, nk * 2, nk * 2),
        _ => (nk * hd * 2, nk * hd * 2, 0, 0),
    }
}

pub(crate) struct LayerCache {
    pub(crate) is_sliding: bool,
    pub(crate) nk: usize,
    pub(crate) hd: usize,
    pub(crate) kv_mode: u32,
    pub(crate) kv_cap: usize,
    pub(crate) k_cache: OpsBuffer,
    pub(crate) v_cache: OpsBuffer,
    pub(crate) k_scales: Option<OpsBuffer>,
    pub(crate) v_scales: Option<OpsBuffer>,
}

impl LayerCache {
    pub(crate) fn new(gpu: &Linear, nk: usize, hd: usize, sliding: usize, kv_mode: u32, chunk: usize) -> Result<Self, String> {
        if (2..=5).contains(&kv_mode) && !hd.is_multiple_of(32) {
            return Err(format!("quantized KV mode {kv_mode} requires head_dim % 32 == 0, got {hd}"));
        }
        let is_sliding = sliding > 0;
        let kv_cap = if is_sliding {
            (sliding + chunk).next_power_of_two()
        } else {
            256
        };
        let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = kv_slot_bytes(nk, hd, kv_mode);
        let k_cache = OpsBuffer::new(gpu, kv_cap * k_slot_kv, false)?;
        let v_cache = OpsBuffer::new(gpu, kv_cap * v_slot_kv, false)?;
        let (k_scales, v_scales) = if k_slot_sc > 0 {
            (
                Some(OpsBuffer::new(gpu, kv_cap * k_slot_sc, false)?),
                Some(OpsBuffer::new(gpu, kv_cap * v_slot_sc, false)?),
            )
        } else {
            (None, None)
        };
        Ok(Self { is_sliding, nk, hd, kv_mode, kv_cap, k_cache, v_cache, k_scales, v_scales })
    }

    pub(crate) fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        if self.is_sliding || need_pos <= self.kv_cap {
            return Ok(());
        }
        let mut new_cap = self.kv_cap.max(256);
        while new_cap < need_pos {
            new_cap *= 2;
        }
        let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = kv_slot_bytes(self.nk, self.hd, self.kv_mode);
        let new_k = OpsBuffer::new(gpu, new_cap * k_slot_kv, false)?;
        let new_v = OpsBuffer::new(gpu, new_cap * v_slot_kv, false)?;
        let mut tape = OpsTape::default();
        if used_pos > 0 {
            tape.copy_buf(self.k_cache.as_buf(), new_k.as_buf(), used_pos * k_slot_kv);
            tape.copy_buf(self.v_cache.as_buf(), new_v.as_buf(), used_pos * v_slot_kv);
        }
        let (new_ks, new_vs) = if k_slot_sc > 0 {
            let ks = OpsBuffer::new(gpu, new_cap * k_slot_sc, false)?;
            let vs = OpsBuffer::new(gpu, new_cap * v_slot_sc, false)?;
            if used_pos > 0 {
                tape.copy_buf(self.k_scales.as_ref().unwrap().as_buf(), ks.as_buf(), used_pos * k_slot_sc);
                tape.copy_buf(self.v_scales.as_ref().unwrap().as_buf(), vs.as_buf(), used_pos * v_slot_sc);
            }
            (Some(ks), Some(vs))
        } else {
            (None, None)
        };
        if !tape.is_empty() {
            tape.execute(gpu, &[])?;
        }
        self.k_cache = new_k;
        self.v_cache = new_v;
        self.k_scales = new_ks;
        self.v_scales = new_vs;
        self.kv_cap = new_cap;
        Ok(())
    }

    pub(crate) fn raw_ptrs(&self, out: &mut Vec<*mut std::ffi::c_void>) {
        out.push(self.k_cache.raw());
        out.push(self.v_cache.raw());
        if let (Some(ks), Some(vs)) = (&self.k_scales, &self.v_scales) {
            out.push(ks.raw());
            out.push(vs.raw());
        }
    }
}

pub(crate) fn kv_mode_id(mode: KvCacheMode) -> u32 {
    match mode {
        KvCacheMode::Fp32 | KvCacheMode::Fp16 => 0,
        KvCacheMode::Int8 => 1,
        KvCacheMode::Int4 => 2,
        KvCacheMode::Turbo3 => 3,
        KvCacheMode::Polar3 => 4,
        KvCacheMode::Qjl2 => 5,
    }
}

/// Shared FP16 staging for one global attention layer. The caller drains the
/// previous tape before recycling these buffers for the next layer.
pub(crate) struct PrefillStage {
    pub k: OpsBuffer,
    pub v: OpsBuffer,
    pub capacity: usize,
}

impl PrefillStage {
    pub fn new(gpu: &Linear, tokens: usize, width: usize) -> Result<Self, String> {
        let capacity = tokens.next_power_of_two();
        let bytes = capacity * width * 2;
        Ok(Self {
            k: OpsBuffer::new(gpu, bytes, true)?,
            v: OpsBuffer::new(gpu, bytes, true)?,
            capacity,
        })
    }
}
